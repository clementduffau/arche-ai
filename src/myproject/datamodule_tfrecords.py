from typing import List, Literal, Optional

import pytorch_lightning as pl
from dataset_tfrecords import (
    BufferedIterableDataset,
    TFRecordIterableDataset_,
)
import torch
from grelu.io.genome import get_genome
from torch.utils.data import DataLoader
from utils import *
from pyfaidx import Fasta

from datasets import Dataset
import pandas as pd
import numpy as np


class BorzoiDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule that builds train/val/test dataloaders for Borzoi-like data.

    This implementation supports a "tfrecord" mode (and contains the hooks for "webdataset",
    but currently only "tfrecord" is implemented in setup()).

    It can optionally handle multiple species heads (e.g. ["human", "mouse"]) by constructing
    one dataset per head and returning an AlternatingDataLoader that alternates batches.
    """
    def __init__(
        self,
        mode: Literal["webdataset", "tfrecord"],
        batch_size_train: int = 1,
        batch_size_val: int = 1,
        num_workers: int = 1,
        pin_memory: bool = True,
        persistent_workers: bool = True,
        prefetch_factor: int = 4,
        tfrecord_train_files: Optional[List[str]] = None,
        tfrecord_val_files: Optional[List[str]] = None,
        tfrecord_test_files: Optional[List[str]] = None,
        tfrecord_train_mouse_files: Optional[List[str]] = None,
        tfrecord_val_mouse_files: Optional[List[str]] = None,
        tfrecord_test_mouse_files: Optional[List[str]] = None,
        jsonl_dir: Optional[str] = None,
        jsonl_mouse_dir: Optional[str] = None,
        mappability_bw: Optional[str] = None,
        mappability_mouse_bw: Optional[str] = None,
        tfrecord_shuffle: bool = False,
        tfrecord_buffer_size: int = 10,
        tfrecord_max_samples: Optional[int] = None,
        tfrecord_prefetch: int = 50,
        augment_rc: bool = False,
        augment_shift: int = 0,
        shift_strategy: Optional[str] = None,
        heads: Optional[List[str]] = None,
    ):
        super().__init__()
        self.mode = mode

        # -------------------------
        # General dataloader params
        # -------------------------
        self.batch_size_train = batch_size_train
        self.batch_size_val = batch_size_val
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.prefetch_factor = prefetch_factor

        # List of "heads" / domains to train on, e.g. ["human", "mouse"]
        self.heads = heads

        # -------------------------
        # TFRecord configuration
        # -------------------------
        self.tfrecord_train_files = tfrecord_train_files
        self.tfrecord_val_files = tfrecord_val_files
        self.tfrecord_test_files = tfrecord_test_files

        # Separate TFRecord sets for mouse (if used)
        self.tfrecord_train_mouse_files = tfrecord_train_mouse_files
        self.tfrecord_val_mouse_files = tfrecord_val_mouse_files
        self.tfrecord_test_mouse_files = tfrecord_test_mouse_files

        # JSON sidecar directories (metadata / targets)
        self.jsonl_dir = jsonl_dir
        self.jsonl_mouse_dir = jsonl_mouse_dir

        # Mappability bigWig paths
        self.mappability_bw = mappability_bw
        self.mappability_mouse_bw = mappability_mouse_bw

        # TFRecord reading options
        self.tfrecord_shuffle = tfrecord_shuffle
        self.tfrecord_buffer_size = tfrecord_buffer_size
        self.tfrecord_max_samples = tfrecord_max_samples

        # Additional buffering in Python (prefetch items from iterable dataset)
        self.tfrecord_prefetch = tfrecord_prefetch

        # Data augmentation options
        self.augment_rc = augment_rc          # reverse-complement augmentation
        self.augment_shift = augment_shift    # shift augmentation (bp)
        self.shift_strategy = shift_strategy  # custom strategy for choosing shifts

        # Containers for per-head datasets
        self.train_datasets = {}
        self.val_datasets = {}
        self.test_datasets = {}

    def setup(self, stage=None):
        """
        Called by Lightning to build datasets.
        stage can be: None, "fit", or "test".
        """
        print(f"[DM] Setup stage: {stage}")

        if self.mode == "tfrecord":
            # Build datasets for each "head" (species)
            for species in self.heads:
                # Select the proper files / dirs based on species
                if species == "mouse":
                    tf_train = self.tfrecord_train_mouse_files
                    tf_val = self.tfrecord_val_mouse_files
                    tf_test = self.tfrecord_test_mouse_files
                    jsonl = self.jsonl_mouse_dir
                    bw = self.mappability_mouse_bw
                    DatasetClass = TFRecordIterableDataset_
                else:
                    tf_train = self.tfrecord_train_files
                    tf_val = self.tfrecord_val_files
                    tf_test = self.tfrecord_test_files
                    jsonl = self.jsonl_dir
                    bw = self.mappability_bw
                    DatasetClass = TFRecordIterableDataset_

                # -------------------------
                # Train + Val datasets
                # -------------------------
                if stage in (None, "fit"):
                    # Raw iterable dataset reading TFRecords, applying augmentation if configured
                    raw_tr = DatasetClass(
                        tfrecord_files=tf_train,
                        json_dirs=jsonl,
                        mappability_bw=bw,
                        shuffle_files=self.tfrecord_shuffle,
                        buffer_size=self.tfrecord_buffer_size,
                        max_samples=self.tfrecord_max_samples,
                        augment_rc=self.augment_rc,
                        augment_shift=self.augment_shift,
                        shift_strategy=self.shift_strategy,
                    )
                    # Wrap with additional buffering/prefetching to smooth IO
                    self.train_datasets[species] = BufferedIterableDataset(
                        ds=raw_tr, prefetch_size=self.tfrecord_prefetch
                    )

                    # Validation dataset: no shuffling, no augmentation
                    raw_val = DatasetClass(
                        tfrecord_files=tf_val,
                        json_dirs=jsonl,
                        mappability_bw=bw,
                        shuffle_files=False,
                        buffer_size=self.tfrecord_buffer_size,
                        max_samples=self.tfrecord_max_samples,
                        augment_rc=False,
                        augment_shift=0,
                        shift_strategy=None,
                    )
                    self.val_datasets[species] = BufferedIterableDataset(
                        ds=raw_val, prefetch_size=self.tfrecord_prefetch
                    )

                # -------------------------
                # Test dataset
                # -------------------------
                if stage in (None, "test"):
                    raw_test = DatasetClass(
                        tfrecord_files=tf_test,
                        json_dirs=jsonl,
                        mappability_bw=bw,
                        shuffle_files=False,
                        buffer_size=self.tfrecord_buffer_size,
                        max_samples=self.tfrecord_max_samples,
                        augment_rc=False,
                        augment_shift=0,
                        shift_strategy=None,
                    )
                    self.test_datasets[species] = BufferedIterableDataset(
                        ds=raw_test, prefetch_size=self.tfrecord_prefetch
                    )

        else:
            # The dataloader methods contain logic for "webdataset", but setup() does not implement it.
            raise ValueError(f"Unknown mode: {self.mode}")

    def train_dataloader(self):
        """
        Build training DataLoader(s).
        If multiple heads are provided, returns an AlternatingDataLoader that alternates
        human/mouse batches and wraps them with a dict identifying the species.
        """
        loaders = [
            DataLoader(
                self.train_datasets[sp],
                batch_size=None if self.mode == "webdataset" else self.batch_size_train,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                prefetch_factor=self.prefetch_factor,
                persistent_workers=self.persistent_workers,
            )
            for sp in self.heads
        ]
        return AlternatingDataLoader(*loaders) if len(loaders) > 1 else loaders[0]

    def val_dataloader(self):
        """
        Build validation DataLoader(s). No persistent workers by default for val.
        """
        loaders = [
            DataLoader(
                self.val_datasets[sp],
                batch_size=None if self.mode == "webdataset" else self.batch_size_val,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                prefetch_factor=self.prefetch_factor,
                persistent_workers=False,
            )
            for sp in self.heads
        ]
        return AlternatingDataLoader(*loaders) if len(loaders) > 1 else loaders[0]

    def test_dataloader(self):
        """
        Build test DataLoader(s).
        """
        loaders = [
            DataLoader(
                self.test_datasets[sp],
                batch_size=None if self.mode == "webdataset" else self.batch_size_val,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                prefetch_factor=self.prefetch_factor,
                persistent_workers=False,
            )
            for sp in self.heads
        ]
        return AlternatingDataLoader(*loaders) if len(loaders) > 1 else loaders[0]


class AlternatingDataLoader:
    """
    Custom iterator that alternates between two dataloaders (human then mouse then human...).

    It yields a dictionary:
        {"species": "human" or "mouse", "batch": <batch>}
    until both dataloaders are exhausted.

    Notes:
    - It assumes exactly two dataloaders (human, mouse) as written.
    - If one dataloader ends early, it continues consuming the other until it ends.
    """
    def __init__(self, dataloader_human, dataloader_mouse):
        self.dataloader_human = dataloader_human
        self.dataloader_mouse = dataloader_mouse

    def __iter__(self):
        # Create iterators for each dataloader at the start of an epoch/iteration
        self.iter_human = iter(self.dataloader_human)
        self.iter_mouse = iter(self.dataloader_mouse)
        self.next_is_human = True
        return self

    def __next__(self):
        # Try to yield a human batch if it is "human's turn"
        if self.next_is_human:
            try:
                batch_h = next(self.iter_human)
                self.next_is_human = False
                return {"species": "human", "batch": batch_h}
            except StopIteration:
                # Human iterator is exhausted
                self.iter_human = None

        # Otherwise (or if human exhausted), try to yield a mouse batch
        try:
            batch_m = next(self.iter_mouse)
            self.next_is_human = True
            return {"species": "mouse", "batch": batch_m}
        except StopIteration:
            # Mouse iterator is exhausted
            self.iter_mouse = None

        # If both are exhausted, end iteration
        if self.iter_human is None and self.iter_mouse is None:
            raise StopIteration


class DataModule_bigWig(pl.LightningDataModule):
    """
    Lightning DataModule that builds datasets from genomic intervals and bigWig tracks.

    High-level flow:
    - Build genomic windows (train/val/test) from chosen chromosomes and window parameters.
    - Read signal values from bigWig(s) and optionally a mappability bigWig.
    - Convert the resulting pandas tables into HuggingFace Datasets.
    - Convert intervals into one-hot sequences (process_sequences / process_sequences_t2t).
    - Provide PyTorch DataLoaders for training/validation/testing.

    Supports:
    - mm10: uses grelu.get_genome for genome access
    - T2T: uses a FASTA file via pyfaidx.Fasta and contig name mapping utilities
    """
    def __init__(self, args, train_params, cfg_model):
        super().__init__()
        # Save hyperparameters for checkpointing / logging
        self.save_hyperparameters()

        self.args = args
        self.train_params = train_params
        self.cfg_model = cfg_model

        # Will be filled in setup()
        self.train_ds = None
        self.val_ds = None
        self.test_ds = None

    def setup(self, stage=None):
        """
        Build datasets for a given stage:
        - stage == "fit": creates self.train_ds and self.val_ds
        - stage == "test": creates self.test_ds
        """

        if stage == "fit":
            # -------------------------
            # Build windows for mm10
            # -------------------------
            if self.args.assembly == "mm10":
                genome = get_genome(self.args.assembly)

                # Get candidate intervals on train+eval chromosomes
                intervals = get_defined_intervals(
                    genome,
                    self.args.train_chroms + self.args.eval_chroms,
                    # min_length=self.args.seq_length,
                )

                # Create fixed-length windows sampled from those intervals
                windows = create_interval_n(
                    intervals,
                    self.args.seq_length,
                    self.args.bin_size,
                    self.args.target_length_b,
                    self.args.n,
                )

                # Concatenate per-chrom windows into train and val DataFrames
                df_train = pd.concat(
                    [windows[chrom] for chrom in self.args.train_chroms], axis=0
                )
                df_val = pd.concat(
                    [windows[chrom] for chrom in self.args.eval_chroms], axis=0
                )

            # -------------------------
            # Build windows for T2T
            # -------------------------
            else:
                # Load the T2T FASTA genome
                genome = Fasta("/home/clement/retrain_borzoi/src/myproject/analyse_model_predictions/T2T-CHM13v2.0.fa")
                contigs = list(genome.keys())

                # Map UCSC names (chr1, chr2, ...) to actual FASTA contig names
                train_map = {ucsc: pick_contig(ucsc, contigs) for ucsc in self.args.train_chroms}
                eval_map  = {ucsc: pick_contig(ucsc, contigs) for ucsc in self.args.eval_chroms}

                # Find intervals that pass filters (e.g., min N count constraint)
                interval_df = get_defined_intervals(
                    genome, list(train_map.values()) + list(eval_map.values()), min_n_count=10
                )

                # Create windows on contig naming space
                windows = create_interval_n(
                    interval_df,
                    self.args.seq_length,
                    self.args.bin_size,
                    self.args.target_length_b,
                    self.args.n,
                )

                # Convert window DataFrames back to UCSC chromosome labels (keep contig column too)
                windows_ucsc = {}
                for ucsc, contig in {**train_map, **eval_map}.items():
                    df = windows[contig].copy()
                    df["chrom"] = ucsc
                    df["contig"] = contig
                    windows_ucsc[ucsc] = df

                # Concatenate into final train/val sets
                df_train = pd.concat([windows_ucsc[c] for c in self.args.train_chroms], axis=0, ignore_index=True)
                df_val  = pd.concat([windows_ucsc[c] for c in self.args.eval_chroms], axis=0, ignore_index=True)
                print(df_train)

            # -------------------------
            # Fetch bigWig signal values for train/val windows
            # -------------------------
            train_data, val_data, _ = get_value_bw_old(
                self.args.signal_bw_paths,
                self.args.mappability_bw_path,
                stage,
                self.args.bin_size,
                df_train=df_train,
                df_val=df_val,
            )
            print(val_data)


            # Convert pandas -> HuggingFace datasets and make them return torch tensors
            train_ds = Dataset.from_pandas(train_data)
            train_ds.set_format("torch")
            val_ds = Dataset.from_pandas(val_data)
            val_ds.set_format("torch")

            # Convert intervals into model-ready one-hot sequences
            if self.args.assembly == "mm10":
                self.train_ds = process_sequences(train_ds, genome)
                self.val_ds = process_sequences(val_ds, genome)
            else:
                self.train_ds = process_sequences_t2t(train_ds, genome)
                self.val_ds = process_sequences_t2t(val_ds, genome)

        if stage == "test":
            # -------------------------
            # Build test windows for mm10
            # -------------------------
            if self.args.assembly == "mm10":
                genome = get_genome(self.args.assembly)
                intervals = get_defined_intervals(
                    genome,
                    self.args.test_chroms,
                    # min_length=self.args.seq_length,
                )
                windows = create_interval_n(
                    intervals,
                    self.args.seq_length,
                    self.args.bin_size,
                    self.args.target_length_b,
                    self.args.n,
                )
                df_test = pd.concat(
                    [windows[chrom] for chrom in self.args.test_chroms], axis=0
                )

            # -------------------------
            # Build test windows for T2T
            # -------------------------
            else:
                genome = Fasta("/home/clement/retrain_borzoi/src/myproject/analyse_model_predictions/T2T-CHM13v2.0.fa")
                contigs = list(genome.keys())

                # Map UCSC chroms to contigs in FASTA
                test_map = {ucsc: pick_contig(ucsc, contigs) for ucsc in self.args.test_chroms}

                interval_df = get_defined_intervals(
                    genome, list(test_map.values()), min_n_count=10
                )

                windows = create_interval_n(
                    interval_df,
                    self.args.seq_length,
                    self.args.bin_size,
                    self.args.target_length_b,
                    self.args.n,
                )

                # Restore UCSC labels for output consistency
                windows_ucsc = {}
                for ucsc, contig in {**test_map}.items():
                    df = windows[contig].copy()
                    df["chrom"] = ucsc
                    df["contig"] = contig
                    windows_ucsc[ucsc] = df

                df_test = pd.concat([windows_ucsc[c] for c in self.args.test_chroms], axis=0, ignore_index=True)

            # -------------------------
            # Fetch bigWig signal values for test windows
            # -------------------------
            _, _, test_data = get_value_bw_old(
                self.args.signal_bw_paths,
                self.args.mappability_bw_path,
                stage,
                self.args.bin_size,
                df_test=df_test,
            )
            print(df_test)

            # Convert to dataset and generate sequences
            test_ds = Dataset.from_pandas(test_data)
            test_ds.set_format("torch")

            if self.args.assembly == "mm10":
                self.test_ds = process_sequences(test_ds, genome)
            else:
                self.test_ds = process_sequences_t2t(test_ds, genome)

    def train_dataloader(self):
        """
        Standard PyTorch DataLoader for training.
        shuffle=True because the dataset is a map-style HF Dataset after preprocessing.
        """
        return DataLoader(
            self.train_ds,
            batch_size=self.args.batch_size_train,
            num_workers=self.args.num_workers,
            shuffle=True,
            persistent_workers=True,
            pin_memory=True
        )

    def val_dataloader(self):
        """
        Validation DataLoader. No shuffling.
        """
        return DataLoader(
            self.val_ds,
            batch_size=self.train_params.batch_size_val,
            num_workers=self.train_params.num_workers,
            shuffle=False,
            persistent_workers=True,
            pin_memory=True
        )

    def test_dataloader(self):
        """
        Test DataLoader. No shuffling.
        """
        return DataLoader(
            self.test_ds,
            batch_size=self.train_params.batch_size_val,
            num_workers=self.train_params.num_workers,
            shuffle=False,
        )
