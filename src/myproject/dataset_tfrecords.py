import logging
import os

import tensorflow as tf

# Disable TensorFlow GPU visibility (useful if you only want PyTorch to use GPUs,
# or you want TF to stay on CPU to avoid CUDA memory contention).
tf.config.set_visible_devices([], "GPU")

import random
from queue import Queue
from threading import Thread
from typing import List, Optional

import numpy as np
import pandas as pd
import pyBigWig
import torch
import webdataset as wds
from enformer_pytorch.data import seq_indices_to_one_hot
from grelu.io.genome import get_genome
from torch.utils.data import IterableDataset, get_worker_info
from utils import get_mapa, get_repeat_mask, get_mapa_complet


# -----------------------------
# TFRecord feature schema
# -----------------------------
# Each TFRecord example stores two byte strings:
# - "sequence": encoded sequence indices (uint8)
# - "target":   encoded target values (float16)
FEATURE_DESCRIPTION = {
    "sequence": tf.io.FixedLenFeature([], tf.string),
    "target": tf.io.FixedLenFeature([], tf.string),
}


def parse_tf_raw_record(raw_record):
    """
    Parse a single TFRecord example into numpy/torch-friendly tensors.

    Returns
    -------
    dict with:
      - "seq": one-hot encoded DNA sequence, typically shaped (L,4) or (4,L) depending on upstream
      - "labels": target tensor reshaped to (6144, n_tracks)
    """
    parsed = tf.io.parse_single_example(raw_record, FEATURE_DESCRIPTION)

    # -----------------------------
    # Decode sequence
    # -----------------------------
    # 'sequence' is stored as raw bytes representing uint8 indices (e.g., 0..3 for A/C/G/T, maybe -1 for padding)
    sequence = np.frombuffer(parsed["sequence"].numpy(), dtype=np.uint8)

    # Convert to torch long indices, then to one-hot (Enformer utility).
    # seq_indices_to_one_hot handles padding indices via padding=-1.
    t = torch.tensor(sequence, dtype=torch.long)
    sequence = seq_indices_to_one_hot(t, padding=-1)

    # Depending on the output convention, ensure correct axis ordering.
    # If length is 524288, keep as (L,4), otherwise transpose.
    if sequence.shape[0] == 524288:
        sequence = sequence.numpy()  # (L,4)
    else:
        sequence = sequence.numpy().T  # (4,L) -> (L,4) style adjustment (depends on upstream)

    # -----------------------------
    # Decode target
    # -----------------------------
    # 'target' is stored as raw bytes representing float16 values.
    target = np.frombuffer(parsed["target"].numpy(), dtype=np.float16)

    # Convert to torch and reshape:
    target = torch.from_numpy(target.copy()).reshape(6144, -1)

    return {"seq": sequence, "labels": target}


def apply_shift(seq, shift):
    """
    Apply a left/right shift to the sequence tensor (padding with zeros).

    """
    if shift > 0:
        # Shift right: pad zeros on the left, drop last 'shift' positions.
        seq_s = torch.cat(
            [
                torch.zeros(seq.size(0), shift, dtype=seq.dtype, device=seq.device),
                seq[:, :-shift],
            ],
            dim=1,
        )
    else:
        # Shift left: drop first 's' positions, pad zeros on the right.
        s = -shift
        seq_s = torch.cat(
            [
                seq[:, s:],
                torch.zeros(seq.size(0), s, dtype=seq.dtype, device=seq.device),
            ],
            dim=1,
        )

    return seq_s


class BufferedIterableDataset(IterableDataset):
    """
    Wrap an existing iterable dataset with a background prefetch buffer.

    Why:
    - If the underlying dataset does expensive IO / parsing, prefetching can smooth training.
    - A producer thread fills a queue; the consumer yields items.

    Caveats:
    - Threading here helps mostly with IO-bound operations (GIL may limit CPU-bound speedups).
    - If ds raises exceptions inside producer, they won't automatically propagate cleanly.
    """

    def __init__(self, ds, prefetch_size=50):
        """
        Parameters
        ----------
        ds : Iterable
            The underlying dataset/iterator that yields items.
        prefetch_size : int
            Max number of prefetched items stored in the queue.
        """
        super().__init__()
        self.ds = ds
        self.prefetch_size = prefetch_size

    def __iter__(self):
        """
        Create a producer thread that pushes dataset items into a queue,
        then yield items from that queue until a sentinel is reached.
        """
        queue = Queue(maxsize=self.prefetch_size)
        sentinel = object()

        def producer():
            for item in self.ds:
                queue.put(item)
            queue.put(sentinel)  # Signal end of data

        # Start producer in a daemon thread so it won't block process exit.
        thread = Thread(target=producer, daemon=True)
        thread.start()

        # Consumer loop
        while True:
            item = queue.get()
            if item is sentinel:
                break
            yield item


class TFRecordIterableDataset_(IterableDataset):
    """
    Iterable dataset that reads sharded TFRecord files and yields training examples.

    Sharding strategy:
    - First shard across DDP processes (rank/world_size) so each GPU process reads a distinct subset of files.
    - Then shard across DataLoader workers (worker_id/num_workers) within each process.

    Each yielded item includes:
    - "seq": one-hot sequence
    - "labels": targets
    - "mappability": mask from a bigWig track (if provided)
    - "interval": dict with chrom/start/end from the interval jsonl sidecar
    """

    def __init__(
        self,
        tfrecord_files: List[str],
        json_dirs: List[str],
        mappability_bw: Optional[str],
        shuffle_files: bool = True,
        buffer_size: int = 100,
        max_samples: Optional[int] = None,
        seed: Optional[int] = None,
        augment_rc: bool = False,
        augment_shift: int = 0,
        stage: Optional[str] = None,
        shift_strategy: Optional[str] = None,
    ):
        """
        Parameters
        ----------
        tfrecord_files : List[str]
            List of TFRecord file paths.
        json_dirs : List[str] or str
            Directory containing matching ".intervals.jsonl" files.
        mappability_bw : Optional[str]
            Path to a mappability bigWig file.
        shuffle_files : bool
            Shuffle file order (before sharding) for stochasticity.
        buffer_size : int
            Shuffle buffer size within each TFRecord file using tf.data shuffle().
        max_samples : Optional[int]
            Hard cap on number of yielded samples (useful for debugging).
        seed : Optional[int]
            Seed used for file-level and record-level shuffle.
        augment_rc : bool
            Whether to apply reverse-complement augmentation (not implemented in this snippet).
        augment_shift : int
            Max shift magnitude for shift augmentation (not implemented in this snippet).
        stage : Optional[str]
            Stage string (not used in this snippet, but may be used elsewhere).
        shift_strategy : Optional[str]
            Strategy for picking shifts (not implemented in this snippet).
        """
        super().__init__()
        self.tfrecord_files = tfrecord_files
        self.jsonl_dir = json_dirs
        self.mappability_bw = mappability_bw
        self.shuffle_files = shuffle_files
        self.buffer_size = buffer_size
        self.max_samples = max_samples
        self.seed = seed
        self.augment_rc = augment_rc
        self.augment_shift = augment_shift
        self.shift_strategy = shift_strategy

    def __iter__(self):
        """
        Iterate over sharded TFRecord files, parse each example, and attach metadata/masks.
        """
        # -----------------------------
        # Worker sharding (DataLoader workers)
        # -----------------------------
        worker = get_worker_info()
        if worker is None:
            worker_id, num_workers = 0, 1
        else:
            worker_id, num_workers = worker.id, worker.num_workers

        # -----------------------------
        # DDP sharding (distributed training)
        # -----------------------------
        if torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
            world_size = torch.distributed.get_world_size()
        else:
            rank, world_size = 0, 1

        # Copy file list so we can shuffle without mutating original
        files = self.tfrecord_files.copy()

        # Optional file-order shuffling (before sharding)
        if self.shuffle_files:
            rnd = np.random.RandomState(self.seed or 0)
            rnd.shuffle(files)

        # Shard across DDP ranks: each rank takes every world_size-th file
        files = files[rank::world_size]

        # Shard across workers inside each rank
        files = files[worker_id::num_workers]

        # Genome and auxiliary tracks (hard-coded assembly here)
        assembly = "hg38"
        genome = get_genome(assembly)

        # Open mappability bigWig if provided
        mappa_bw = pyBigWig.open(self.mappability_bw) if self.mappability_bw else None

        samples = 0

        # -----------------------------
        # Main loop over TFRecord shards
        # -----------------------------
        for file_path in files:
            base_name = os.path.basename(file_path)
            stem = os.path.splitext(base_name)[0]

            # Interval metadata sidecar: one line per TFRecord example
            jsonl_path = os.path.join(self.jsonl_dir, stem + ".intervals.jsonl")

            if not os.path.exists(jsonl_path):
                raise FileNotFoundError(f"Interval file {jsonl_path} does not exist.")

            intervals = pd.read_json(jsonl_path, lines=True)

            # Build TF dataset with ZLIB compression
            ds = tf.data.TFRecordDataset(
                file_path,
                compression_type="ZLIB",
                num_parallel_reads=tf.data.AUTOTUNE
            )

            # Optional record-order shuffling within the TFRecord file
            if self.shuffle_files:
                ds = ds.shuffle(
                    buffer_size=self.buffer_size,
                    seed=(self.seed or 0) + worker_id
                )

            # Iterate through serialized TFRecord examples
            for idx, raw in enumerate(ds):

                # Retrieve interval row aligned with this record index
                if intervals is not None:
                    interval = intervals.iloc[idx]
                    chrom = interval["chrom"]
                    chrom_len = len(genome[chrom])

                # -----------------------------
                # Clamp / fix interval coordinates
                # -----------------------------
                if intervals.at[idx, "real_start"] < 0:
                    intervals.at[idx, "real_start"] = 0
                if intervals.at[idx, "real_end"] > chrom_len:
                    intervals.at[idx, "real_end"] = chrom_len
                if intervals.at[idx, "real_start"] >= intervals.at[idx, "real_end"]:
                    # Ensure at least a 1bp interval (avoid invalid start=end)
                    intervals.at[idx, "real_start"] = intervals.at[idx, "real_start"] + 1

                # Parse TFRecord -> seq + targets
                ex = parse_tf_raw_record(raw)
                seq, tgt = ex["seq"], ex["labels"]

                # -----------------------------
                # Compute mappability mask for this interval
                # -----------------------------
                mask, chrom = get_mapa(interval, mappa_bw)
                mask = torch.from_numpy(mask)

                # Record interval metadata in a lightweight dict
                interval_rec = {
                    "chrom": str(interval["chrom"]),
                    "start": int(interval["real_start"]),
                    "end": int(interval["real_end"]),
                }

                yield {
                    "seq": seq,
                    "labels": tgt,
                    "mappability": mask,
                    "interval": interval_rec,
                    # "chrom": chrom,
                    # "repeat_mask": mask,  # placeholder if you compute repeat masks instead
                }

                samples += 1
                if self.max_samples and samples >= self.max_samples:
                    # Stop early if a maximum number of samples is requested (debug mode)
                    return
