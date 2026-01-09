import logging
import os
from collections import defaultdict
from pathlib import Path

import bioframe as bf
import numpy as np
import pandas as pd
import pyBigWig
import torch
from tangermeme.utils import one_hot_encode
import torch.nn.functional as F



def get_n_intervals(genome, chroms, min_n_count=10):
    n_intervals = []

    for chrom in chroms:
        seq = str(genome[chrom])
        starts = np.where(np.array(list(seq)) == "N")[0]

        if len(starts) == 0:
            continue

        diffs = np.diff(starts)
        split_points = np.where(diffs > 1)[0] + 1
        intervals = np.split(starts, split_points)

        intervals = [(i[0], i[-1] + 1) for i in intervals if len(i) >= min_n_count]
        n_intervals.extend([(chrom, start, end) for start, end in intervals])

    return (
        pd.DataFrame(n_intervals, columns=["chrom", "start", "end"])
        if n_intervals
        else None
    )


def get_defined_intervals(genome, chroms, min_length=None, min_n_count=10):
    intervals = pd.DataFrame(
        [(chrom, 0, len(genome[chrom])) for chrom in chroms],
        columns=["chrom", "start", "end"],
    )

    n_intervals = get_n_intervals(genome, chroms, min_n_count)
    if n_intervals is not None:
        intervals = bf.subtract(intervals, n_intervals)

    if min_length:
        intervals = intervals[(intervals.end - intervals.start) > min_length]

    return intervals


def create_interval_n(interval_df, seq_length, bin_size, target_length, n):
    chrom_intervals = {}
    for idx, row in interval_df.iterrows():
        chrom = row["chrom"]
        start = row["start"]
        end = row["end"]
        intervals = []
        for inter_start in range(start, end - seq_length, target_length * bin_size):
            inter_end = min(inter_start + seq_length, end)
            predic_start = inter_start + bin_size * n
            predic_end = inter_end - n * bin_size
            intervals.append((chrom, inter_start, inter_end, predic_start, predic_end))
        new_intervals_df = pd.DataFrame(
            intervals, columns=["chrom", "start", "end", "predic_start", "predic_end"]
        )
        if chrom in chrom_intervals:
            chrom_intervals[chrom] = pd.concat(
                [chrom_intervals[chrom], new_intervals_df], ignore_index=True
            )
        else:
            chrom_intervals[chrom] = new_intervals_df
    return chrom_intervals


def expression_bw(expression_values, bin_size):
    expression_values = np.nan_to_num(expression_values)
    valid_size = (expression_values.size // bin_size) * bin_size
    if valid_size > 0:
        expression_values = expression_values[:valid_size]
        binned_expression = expression_values.reshape(-1, bin_size).mean(axis=1)
    else:
        binned_expression = np.array([expression_values.mean()])
    return binned_expression.astype(np.float32)

def expression_val_histone_binned(df, bw, bin_size=32):
    out_vals, out_mask = [], []
    with pyBigWig.open(bw) as bwf:
        chrom_sizes = bwf.chroms()
        for _, row in df.iterrows():
            chrom = row["chrom"]; start = int(row["predic_start"]); end = int(row["predic_end"])
            L = chrom_sizes.get(chrom, 0)
            expected_bins = max((end - start)//bin_size, 1)

            if L == 0 or start >= L or end <= 0:
                out_vals.append(np.zeros(expected_bins, np.float32))
                out_mask.append(np.zeros(expected_bins, np.bool_))
                continue

            s = max(0, start); e = min(L, end)
            vals = np.asarray(bwf.values(chrom, s, e, numpy=True), dtype=np.float32)
            np.nan_to_num(vals, copy=False)

            valid = (vals.size // bin_size) * bin_size
            if valid == 0:
                out_vals.append(np.zeros(expected_bins, np.float32))
                out_mask.append(np.zeros(expected_bins, np.bool_))
                continue

            binned = vals[:valid].reshape(-1, bin_size).mean(axis=1).astype(np.float32)
            mask   = (binned > 0).astype(np.bool_)   # masque “non-zero brut”

            # pad/troncature
            nb = binned.size
            if nb < expected_bins:
                binned = np.pad(binned, (0, expected_bins-nb))
                mask   = np.pad(mask,   (0, expected_bins-nb))
            elif nb > expected_bins:
                binned = binned[:expected_bins]
                mask   = mask[:expected_bins]

            out_vals.append(binned)
            out_mask.append(mask)

    return out_vals, out_mask



def expression_val_histone(df,bin_size, bws):
    
    results = {}  

    for idx, bw in enumerate(bws):
        bw = pyBigWig.open(bw) 
        chrom_sizes = bw.chroms()  
        binned_expression_list = []
        max_bins = 0

        for _, row in df.iterrows():
            chrom, start, end = row["chrom"], row["predic_start"], row["predic_end"]
            chrom_length = chrom_sizes.get(chrom, 0)

            if chrom_length == 0 or start >= chrom_length or end <= 0:
                binned_expression_list.append(np.zeros(1, dtype=np.float32))
                continue

            start, end = max(0, start), min(chrom_length, end)

            expression_values = bw.values(chrom, start, end, numpy=True)
            expression_values = np.nan_to_num(expression_values)  

            valid_size = (expression_values.size // bin_size) * bin_size
            if valid_size > 0:
                expression_values = expression_values[:valid_size]
                binned_expression = expression_values.reshape(-1, bin_size).mean(axis=1)
            else:
                binned_expression = np.array([expression_values.mean()], dtype=np.float32)

            max_bins = max(max_bins, len(binned_expression))
            binned_expression_list.append(binned_expression)

        for i in range(len(binned_expression_list)):
            diff = max_bins - len(binned_expression_list[i])
            if diff > 0:
                binned_expression_list[i] = np.pad(binned_expression_list[i], (0, diff), mode='constant', constant_values=0)

        results[f"bw_{idx}"] = binned_expression_list  

        bw.close()  

    return pd.DataFrame(results, index=df.index) 





def get_mapability(df, bin_size, bw):
    bw = pyBigWig.open(bw)
    chrom_sizes = bw.chroms()
    mapability_list = []

    for _, row in df.iterrows():
        chrom, start, end = row["chrom"], row["predic_start"], row["predic_end"]
        chrom_length = chrom_sizes.get(chrom, 0)

        if chrom_length == 0 or start >= chrom_length or end <= 0:
            mapability_list.append(np.zeros(1, dtype=bool))
            continue

        start, end = max(0, start), min(chrom_length, end)

        mapability_values = bw.values(chrom, start, end, numpy=True)
        mapability_values = np.nan_to_num(mapability_values)

        valid_size = (mapability_values.size // bin_size) * bin_size
        if valid_size > 0:
            mapability_values = mapability_values[:valid_size]
            mapability = mapability_values.reshape(-1, bin_size).mean(axis=1)
        else:
            mapability = np.array([mapability_values.mean()])

        mapability = (mapability > 0.9).astype(float)

        mapability_list.append(mapability)

    bw.close()

    return mapability_list


def process_sequences(ds, genome):
    return ds.map(
        lambda x: {
            "input_oh": one_hot_encode(
                genome.get_seq(
                    x["chrom"], int(x["start"]) + 1, int(x["end"])
                ).seq.upper(),
            ).to(torch.int8),
            "mask": 1
            if any(
                c.islower()
                for c in genome.get_seq(
                    x["chrom"], int(x["start"]) , int(x["end"])
                ).seq
            )
            else 0,
        }
    )


def get_value_bw_old( signal_bw_paths,mappability_bw_path,stage,bin_size,df_train=None,df_val=None, df_test=None):
    
    if stage == "fit":
        for i, bw_path in enumerate(signal_bw_paths):
            train_expression = expression_val_histone(df_train, bin_size=bin_size, bws=[bw_path])
            df_train.loc[:, f'labels_{i}'] = train_expression

            val_expression = expression_val_histone(df_val, bin_size=bin_size, bws=[bw_path])
            df_val.loc[:, f'labels_{i}'] = val_expression

        
    elif stage == "test":
        for i, bw_path in enumerate(signal_bw_paths):
            test_expression = expression_val_histone(df_test, bin_size=bin_size, bws=[bw_path])
            df_test.loc[:, f'labels_{i}'] = test_expression

        

    return df_train, df_val, df_test

        

    return df_train, df_val, df_test


def get_value_bw(
    signal_bw_paths, mappability_bw_path, df_train, df_val, df_test, stage, bin_size
):
    if stage == "fit":
        for i, bw_path in enumerate(signal_bw_paths):
            train_vals, train_masks = expression_val_histone_binned(df_train, bw=bw_path)
            df_train[f"labels_{i}"] = [v for v in train_vals]
            df_train[f"mask_{i}"]   = [m for m in train_masks]

            val_vals, val_masks = expression_val_histone_binned(df_val, bw=bw_path)
            df_val[f"labels_{i}"] = [v for v in val_vals]
            df_val[f"mask_{i}"]   = [m for m in val_masks]


        # train_map = get_mapability(df_train, bin_size=bin_size, bw=mappability_bw_path)
        # df_train["mappability"] = train_map

        # val_map = get_mapability(df_val, bin_size=bin_size, bw=mappability_bw_path)
        # df_val["mappability"] = val_map

    elif stage == "test":
        for i, bw_path in enumerate(signal_bw_paths):
            test_expression = expression_val_histone(
                df_test, bw=bw_path
            )
            df_test[f"labels_{i}"] = test_expression

        test_map = get_mapability(df_test, bin_size=bin_size, bws=mappability_bw_path)
        df_test.loc[:, "mappabilty"] = test_map

    return df_train, df_val, df_test


def preprocess_targets(
    targets: np.ndarray,
    scale_factor: float = 2,
    soft_clip: float = 32,
    hard_clip: float = 128,
):
    if isinstance(targets, pd.DataFrame):
        targets = targets.squeeze().to_numpy()
    targets = np.array(targets, dtype=np.float32)

    targets = targets * scale_factor

    soft_clip_mask = targets > soft_clip
    targets[soft_clip_mask] = soft_clip + np.sqrt(targets[soft_clip_mask] - soft_clip)

    targets = np.clip(targets, -hard_clip, hard_clip)

    clip_extrem = np.percentile(targets, 100 * 0.9999999)
    targets = np.clip(targets, -clip_extrem, clip_extrem)

    return targets


def get_mapa(interval, mappability_bw, bin_size=32, kmer=36):
    chrom = interval["chrom"]
    start = interval["start"]
    end = interval["end"]

    chrom_sizes = mappability_bw.chroms()
    chrom_length = chrom_sizes.get(chrom, 0)

    if chrom_length == 0 or start >= chrom_length or end <= 0:
        return np.zeros(6144, dtype=np.float32)

    start = max(0, start)
    end = min(chrom_length, end)

    values = mappability_bw.values(chrom, start, end, numpy=True)
    values = np.nan_to_num(values)

    # valid_size = (values.size // bin_size) * bin_size
    # if valid_size > 0:
    #     values = values[:valid_size]
    #     mapability = values.reshape(-1, bin_size).mean(axis=1)
    n = values.size
    if n % bin_size != 0:
        raise ValueError(
            f"Length {n} not divisible by bin_size {bin_size}; cannot bin exactly."
        )

    shift = kmer // 2
    shifted = np.zeros_like(values)

    shifted = np.full_like(values, np.nan, dtype=np.float32)
    shifted[: n - shift] = values[shift:]
    mapability = shifted.reshape(n // bin_size, bin_size).mean(axis=1)
    # else:
    #     print(
    #         f"Warning: No valid mappability values for {chrom}:{start}-{end}. Using mean value.")
    # mapability = np.array([values.mean()])

    mask = (mapability > 0.9).astype(np.float16)

    return mask, chrom


def get_mapa_complet(interval, mappability_bw, bin_size=32, kmer=36):
    chrom = interval["chrom"]
    start = interval["real_start"]
    end = interval["real_end"]

    chrom_sizes = mappability_bw.chroms()
    chrom_length = chrom_sizes.get(chrom, 0)

    if chrom_length == 0 or start >= chrom_length or end <= 0:
        return np.zeros(6144, dtype=np.float32)

    start = max(0, start)
    end = min(chrom_length, end)

    values = mappability_bw.values(chrom, start, end, numpy=True)
    values = np.nan_to_num(values)

    # valid_size = (values.size // bin_size) * bin_size
    # if valid_size > 0:
    #     values = values[:valid_size]
    #     mapability = values.reshape(-1, bin_size).mean(axis=1)
    n = values.size
    if n % bin_size != 0:
        raise ValueError(
            f"Length {n} not divisible by bin_size {bin_size}; cannot bin exactly."
        )

    shift = kmer // 2
    shifted = np.zeros_like(values)

    shifted = np.full_like(values, np.nan, dtype=np.float32)
    shifted[: n - shift] = values[shift:]
    # mapability = shifted.reshape(n // bin_size, bin_size).mean(axis=1)
    # else:
    #     print(
    #         f"Warning: No valid mappability values for {chrom}:{start}-{end}. Using mean value.")
    # mapability = np.array([values.mean()])

    mask = (shifted > 0.9).astype(np.float16)

    return mask, chrom


def get_assay_type(desc):
    """ """
    chip_histone_starts = ["CHIP:H3", "CHIP:H2A", "CHIP:H2B", "CHIP:H4"]
    if desc.startswith("DNASE:"):
        return "dnase"
    elif desc.startswith("CAGE:"):
        return "cage"
    elif any(desc.startswith(x) for x in chip_histone_starts):
        return "chip_histone"
    elif desc.startswith("RNA:"):
        return "rna"
    elif desc.startswith("ATAC:"):
        return "atac"
    else:
        return "chip_tf"


def get_borzoi_targets_df(organism: str = "human", config=None):
    """ """
    if config == "jean-zay":
        scratch = os.environ.get("ALL_CCFRSCRATCH")
        targets_path = os.path.join(
            scratch, "partage_borzoi_data", "human_folds", "targets.txt"
        )
    else:
        # targets_path = f"https://raw.githubusercontent.com/calico/borzoi/main/data/targets_{organism}.txt.gz"
        targets_path = "/home/clement/DATA/targets_human.txt.gz"

    df = pd.read_csv(targets_path, sep="\t", index_col=0).drop(
        columns=["file", "clip", "scale"]
    )
    df["assay"] = df.description.map(lambda x: get_assay_type(x))
    df["source"] = df.identifier.map(
        lambda x: "encode" if x.startswith("ENC") else None
    )
    df["mark"] = df.description.str.split(":").map(
        lambda x: x[1] if x[1].startswith("H") else None
    )
    df["source"] = df.identifier.map(
        lambda x: "encode" if x.startswith("ENC") else None
    )
    #
    return df


def get_borzoi_targets_df_mouse(organism: str = "mouse", config=None):
    """ """
    if config == "jean-zay":
        scratch = os.environ.get("ALL_CCFRSCRATCH")
        targets_path = os.path.join(
            scratch, "partage_borzoi_data", "mouse_data", "targets.txt"
        )
    else:
        # targets_path = f"https://raw.githubusercontent.com/calico/borzoi/main/data/targets_{organism}.txt.gz"
        targets_path = "/home/clement/DATA/targets_mouse.txt.gz"


    df = pd.read_csv(targets_path, sep="\t", index_col=0).drop(
        columns=["file", "clip", "scale"]
    )
    df["assay"] = df.description.map(lambda x: get_assay_type(x))
    df["source"] = df.identifier.map(
        lambda x: "encode" if x.startswith("ENC") else None
    )
    df["mark"] = df.description.str.split(":").map(
        lambda x: x[1] if x[1].startswith("H") else None
    )
    df["source"] = df.identifier.map(
        lambda x: "encode" if x.startswith("ENC") else None
    )
    #
    return df


def compute_family_mapping(targets_df):
    """ """
    family_mapping = {}
    for family in targets_df["assay"].unique():
        indices = targets_df.index[targets_df["assay"] == family].tolist()
        family_mapping[family] = indices
    return family_mapping


def get_fold_data(
    mode_dataset: str,
    fold_val: int,
    n_folds: int,
    fold_test: int,
    cross_validation: bool,
    train_subset_ratio: float,
    val_subset_ratio: float,
    test_subset_ratio: float,
    tfrecord_base_path: Path,
    tfrecord_rest_path: Path,
    webdataset_base_path: Path,
    file_suffix: str = ".tfr",
):
    fold_to_files = defaultdict(list)
    base_path = (
        tfrecord_base_path + tfrecord_base_path
        if mode_dataset == "tfrecord"
        else webdataset_base_path
    )
    suffix = file_suffix if mode_dataset == "tfrecord" else ".tar.gz"
    all_files = sorted(base_path.rglob(f"*{suffix}"))
    for file in all_files:
        for i in range(n_folds):
            if f"fold{i}" in file.name:
                fold_to_files[i].append(file)
                break

    # fold_to_test = defaultdict(list)
    # all_files_test = sorted(tfrecord_test_base_path.rglob(f"*{suffix}"))
    # test_files = [f for f in all_files_test if f"fold{fold_test}" in f.name]
    # for fpath in all_files_test:
    #     for i in range(n_folds):
    #         if f"fold{i}" in fpath.name:
    #             fold_to_test[i].append(fpath)
    #             break

    if cross_validation:
        fold_splits = []
        for i in range(n_folds):
            val_files = fold_to_files[i]
            train_files = [
                file for j, files in fold_to_files.items() if j != i for file in files
            ]

            train_files = train_files[: int(len(train_files) * train_subset_ratio)]
            val_files = val_files[: int(len(val_files) * val_subset_ratio)]

            fold_splits.append((train_files, val_files))

        return fold_splits

    else:
        val_files = fold_to_files[fold_val]
        test_files = fold_to_files[fold_test]
        train_files = [
            file
            for i, files in fold_to_files.items()
            if i != fold_val
            for file in files
        ]

        train_files = train_files[: int(len(train_files) * train_subset_ratio)]
        val_files = val_files[: int(len(val_files) * val_subset_ratio)]
        test_files = test_files[: int(len(test_files) * test_subset_ratio)]

        return [(train_files, val_files, test_files)]


def get_fold_data_all(
    mode_dataset: str,
    fold_val: int,
    n_folds: int,
    fold_test: int,
    cross_validation: bool,
    train_subset_ratio: float,
    val_subset_ratio: float,
    test_subset_ratio: float,
    tfrecord_base_path: Path,
    tfrecord_rest_path: Path,
    tfrecord_mouse_base_path: Path,
    # tfrecord_test_base_path: Path,
    webdataset_base_path: Path,
    file_suffix: str = ".tfr",
    config: str = None,
):
    fold_to_files = defaultdict(list)
    fold_to_files_mouse = defaultdict(list)
    base_paths = (
        [tfrecord_base_path]
        if config == "jean-zay"
        else [tfrecord_base_path, tfrecord_rest_path]
        if mode_dataset == "tfrecord"
        else [webdataset_base_path]
    )
    base_mouse_path = [tfrecord_mouse_base_path]

    suffix = file_suffix if mode_dataset == "tfrecord" else ".tar.gz"
    all_files = []
    for base_path in base_paths:
        if base_path is not None and base_path.exists():
            all_files.extend(sorted(base_path.rglob(f"*{suffix}")))
    for file in all_files:
        for i in range(n_folds):
            if f"fold{i}" in file.name:
                fold_to_files[i].append(file)
                break

    all_files_mouse = []
    for base_path in base_mouse_path:
        if base_path is not None and base_path.exists():
            all_files_mouse.extend(sorted(base_path.rglob(f"*{suffix}")))

    for file in all_files_mouse:
        for i in range(n_folds):
            if f"fold{i}" in file.name:
                fold_to_files_mouse[i].append(file)
                break

    if cross_validation:
        fold_splits = []
        for i in range(n_folds):
            val_files = fold_to_files[i]
            train_files = [
                file for j, files in fold_to_files.items() if j != i for file in files
            ]

            train_files = train_files[: int(len(train_files) * train_subset_ratio)]
            val_files = val_files[: int(len(val_files) * val_subset_ratio)]

            fold_splits.append((train_files, val_files))

        return fold_splits

    else:
        val_files = fold_to_files[fold_val]
        test_files = fold_to_files[fold_test]
        val_mouse_files = fold_to_files_mouse[fold_val]  # que quand c'est sur ssd
        test_mouse_files = fold_to_files_mouse[fold_test]
        train_files = [
            file
            for i, files in fold_to_files.items()
            if i != fold_val
            for file in files
        ]
        train_mouse_files = [
            file
            for i, files in fold_to_files_mouse.items()
            if i != fold_val
            for file in files
        ]

        train_files = train_files[: int(len(train_files) * train_subset_ratio)]
        val_files = val_files[: int(len(val_files) * val_subset_ratio)]
        test_files = test_files[: int(len(test_files) * test_subset_ratio)]

        train_mouse_files = train_mouse_files[
            : int(len(train_mouse_files) * train_subset_ratio)
        ]
        val_mouse_files = val_mouse_files[
            : int(len(val_mouse_files) * val_subset_ratio)
        ]
        test_mouse_files = test_mouse_files[
            : int(len(test_mouse_files) * test_subset_ratio)
        ]

        return [
            (train_files, val_files, test_files),
            (train_mouse_files, val_mouse_files, test_mouse_files),
        ]


def pearson_corr(x, y):
    x_mean = torch.mean(x)
    y_mean = torch.mean(y)
    xm = x - x_mean
    ym = y - y_mean
    r_num = torch.sum(xm * ym)
    r_den = torch.sqrt(torch.sum(xm**2)) * torch.sqrt(torch.sum(ym**2))
    return r_num / (r_den + 1e-8)


def shift_mappability(z: torch.Tensor, shift_bins: int):
    if shift_bins <= 0:
        return z
    out = torch.zeros_like(z)
    out[:, shift_bins:] = z[:, :-shift_bins]
    return out


def compute_celltype_mapping(assay_name):
    df_targets = pd.read_csv(
        "/home/clement/DATA/Enformer - Tracks.xlsx - borzoi_human.csv", index_col=0
    )
    sub = df_targets[df_targets["assay"] == assay_name]
    mapping = {
        cell: sub.index[sub["bs_term_name"] == cell].tolist()
        for cell in sub["bs_term_name"].unique()
    }
    return mapping




def load_partial_from_ckpt(model, ckpt_path, ignore_prefixes=("heads.",), key_map=None):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    ckpt_sd = ckpt["state_dict"]
    model_sd = model.state_dict()

    keep = {}
    for k, v in ckpt_sd.items():
        if any(k.startswith(p) for p in ignore_prefixes):
            continue
        k_new = key_map.get(k, k) if key_map else k
        if k_new in model_sd and model_sd[k_new].shape == v.shape:
            keep[k_new] = v
    model.load_state_dict(keep, strict=False)
    print(f" {len(keep)} tensors chargés depuis {ckpt_path} (warm start)")



import numpy as np
import pandas as pd
import pyranges as pr

def get_repeat_mask(interval: dict, repeats: pr.PyRanges, bin_size: int = 32):
    
    chrom = str(interval["chrom"])

    start = int(interval["start"])
    end   = int(interval["end"])

    if start >= end:
        return np.zeros(1, dtype=np.float16), chrom

    n_bp = end - start
    if n_bp % bin_size != 0:
        raise ValueError(f"Length {n_bp} not divisible by bin_size {bin_size}; cannot bin exactly.")

    n_bins = n_bp // bin_size
    mask = np.zeros(n_bins, dtype=np.float16)

    if chrom not in repeats.chromosomes:
        return mask, chrom

    bin_starts = np.arange(start, end, bin_size, dtype=np.int64)
    bins_df = pd.DataFrame(
        {"Chromosome": chrom, "Start": bin_starts, "End": bin_starts + bin_size}
    )
    bins_ranges = pr.PyRanges(bins_df)

    overlap = bins_ranges.join(repeats[chrom])
    if overlap.df.empty:
        return mask, chrom

    ov_starts = overlap.df["Start"].to_numpy()
    idx = ((ov_starts - start) // bin_size).astype(int)
    idx = idx[(idx >= 0) & (idx < n_bins)]
    if idx.size > 0:
        mask[idx] = 1.0

    return mask, chrom


def track_count_from_df(df: pd.DataFrame) -> int:
    return max(int(col.split("_")[1]) for col in df.columns if col.startswith("labels_")) + 1

def compute_label_stats_per_track(df_train: pd.DataFrame):
    num_tracks = track_count_from_df(df_train)
    means = np.zeros(num_tracks, dtype=np.float64)
    stds  = np.ones(num_tracks, dtype=np.float64)

    for i in range(num_tracks):
        col = f"labels_{i}"
        all_vals = np.concatenate([np.asarray(x, dtype=np.float64) for x in df_train[col].values])
        all_vals = np.clip(all_vals, 0, None)           
        all_vals = np.log1p(all_vals)                  
        means[i] = all_vals.mean()
        stds[i]  = all_vals.std() if all_vals.std() > 1e-8 else 1.0
    return means, stds

def apply_label_transform(df: pd.DataFrame, means: np.ndarray, stds: np.ndarray):
    num_tracks = len(means)
    for i in range(num_tracks):
        col = f"labels_{i}"
        df[col] = df[col].apply(lambda arr: ((np.log1p(np.clip(np.asarray(arr, dtype=np.float32), 0, None)) - means[i]) / stds[i]).astype(np.float32))
    return df



def compute_clip_thresholds_per_track(df: pd.DataFrame, num_tracks: int, perc: float = 99.0, ignore_zeros: bool = True) -> np.ndarray:
    highs = np.full(num_tracks, np.inf, dtype=np.float32)
    for i in range(num_tracks):
        col = f"labels_{i}"
        if col not in df.columns:
            continue
        # concatène tous les vecteurs de la colonne
        arr = np.concatenate([np.asarray(x).ravel() for x in df[col].values], dtype=np.float64)
        if ignore_zeros:
            arr = arr[arr > 0]
        if arr.size > 0:
            highs[i] = np.percentile(arr, perc)
    return highs

def apply_clip_per_track(df: pd.DataFrame, highs: np.ndarray) -> pd.DataFrame:
    for i, hi in enumerate(highs):
        col = f"labels_{i}"
        if col not in df.columns or not np.isfinite(hi):
            continue
        df[col] = df[col].apply(lambda a: np.clip(np.asarray(a), None, float(hi)).astype(np.float32))
    return df

def chr_index(name: str) -> int:
    s = name.replace("chr", "")
    special = {"X": 23, "Y": 24, "M": 25, "MT": 25}
    return special.get(s, int(s)) 

def pick_contig(name: str, contigs):
    i = chr_index(name) - 1
    if i < 0 or i >= len(contigs):
        raise IndexError(f"{name}: index {i+1} hors plage pour {len(contigs)} contigs")
    c = contigs[i]
    return c



def get_defined_intervals_t2t(fasta, chroms, min_length=None, min_n_count=10):
    # use our sizes lookup instead of genome.sizes
    sizes = {c: int(len(fasta[c])) for c in chroms} 
    intervals = pd.DataFrame(
        [(c, 0, sizes[c]) for c in chroms], columns=["chrom", "start", "end"]
    )
    n_int = get_n_intervals(fasta, chroms, min_n_count)
    if n_int is not None:
        intervals = bf.subtract(intervals, n_int)
    if min_length:
        intervals = intervals[(intervals.end - intervals.start) > min_length]
    return intervals


def create_interval_n_t2t(interval_df, seq_length, target_length, bin_size, n):
    chrom_intervals = {}
    step = target_length * bin_size  

    for _, row in interval_df.iterrows():
        chrom, start, end = row["chrom"], int(row["start"]), int(row["end"])
        intervals = []
        for inter_start in range(start, end - seq_length + 1, step):
            inter_end = inter_start + seq_length  
            predic_start = inter_start + bin_size * n
            predic_end   = inter_end   - bin_size * n
            intervals.append((chrom, inter_start, inter_end, predic_start, predic_end))

        if not intervals:
            continue

        new_df = pd.DataFrame(
            intervals, columns=["chrom","start","end","predic_start","predic_end"]
        )
        chrom_intervals[chrom] = (
            pd.concat([chrom_intervals[chrom], new_df], ignore_index=True)
            if chrom in chrom_intervals else new_df
        )
    return chrom_intervals


def process_sequences_t2t(ds, fasta):
    return ds.map(
        lambda x: {
            "input_oh": one_hot_encode(
                fasta[x["contig"]][int(x["start"]) : int(x["end"])].seq.upper()
            ).to(torch.float16),
        }
    )


def expression_val_histone_t2t(df, bin_size, bw_files, target_len_bins=6144, pad_value=0.0):
    import numpy as np, pyBigWig, pandas as pd
    all_binned = {}

    for i, path in enumerate(bw_files):
        bw = pyBigWig.open(path)
        chrom_sizes = bw.chroms()
        binned = []

        for _, row in df.iterrows():
            chrom = row["chrom_uc"]
            start = int(row["predic_start"])
            end   = int(row["predic_end"])

            if chrom not in chrom_sizes:
                arr = np.full(target_len_bins, pad_value, dtype=np.float32)
                binned.append(arr); continue

            start = max(0, start)
            end   = min(chrom_sizes[chrom], end)
            if start >= end:
                arr = np.full(target_len_bins, pad_value, dtype=np.float32)
                binned.append(arr); continue

            vals = np.nan_to_num(bw.values(chrom, start, end, numpy=True))
            valid = (len(vals) // bin_size) * bin_size
            if valid > 0:
                arr = vals[:valid].reshape(-1, bin_size).mean(axis=1).astype(np.float32)
            else:
                arr = np.array([vals.mean()], dtype=np.float32)

            # pad / tronque à target_len_bins
            if len(arr) < target_len_bins:
                arr = np.pad(arr, (0, target_len_bins - len(arr)), constant_values=pad_value)
            elif len(arr) > target_len_bins:
                arr = arr[:target_len_bins]

            binned.append(arr)

        bw.close()
        all_binned[f"labels_{i}"] = binned

    return pd.DataFrame(all_binned, index=df.index)



def centered_moving_avg(y: torch.Tensor, win_bins: int) -> torch.Tensor:
    # y: (B, T, C)
    if win_bins <= 1:
        return y

    B, T, C = y.shape
    k = torch.ones(1, 1, win_bins, device=y.device, dtype=y.dtype) / float(win_bins)
    left  = win_bins // 2
    right = win_bins - 1 - left

    y_bc1t = y.permute(0,2,1).contiguous().view(B*C, 1, T)          # (B*C,1,T)
    y_p = F.pad(y_bc1t, (left, right), mode="replicate")            # pad sur T
    y_s = F.conv1d(y_p, k)                                          # (B*C,1,T)
    y_s = y_s.view(B, C, T).permute(0,2,1).contiguous()             # (B,T,C)
    return y_s



def bp_to_bins(win_bp: int, bin_size: int) -> int:
    if win_bp <= 0:
        return 1
    return max(1, int(round(win_bp / bin_size)))


def make_multi_smooth_targets(y_all: torch.Tensor, index_tracks, smoothing_windows_bp, bin_size: int):
    outs, combos = [], []
    for i in index_tracks:
        y_src = y_all[..., i:i+1]
        for win_bp in smoothing_windows_bp:
            win_bins = bp_to_bins(win_bp, bin_size)
            y_sm = centered_moving_avg(y_src, win_bins)  # (B,T,1)
            outs.append(y_sm)
            combos.append((i, win_bp, win_bins, win_bins*bin_size))
    y_out = torch.cat(outs,  dim=-1)  # (B,T,N)
    return y_out, combos