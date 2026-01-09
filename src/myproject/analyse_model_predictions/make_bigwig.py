import os
import glob
import numpy as np
import pyBigWig as pbw
from tqdm.auto import tqdm


bed_dir = "/data/clement/BED/BED"  
out_dir = os.path.join(bed_dir, "BW") 
window_size = 1000
eps = 1e-12


def moving_average_centered(x: np.ndarray, win: int) -> np.ndarray:
    if win % 2 == 0:
        win += 1
    n = x.size
    if n < win:
        return x.astype(np.float64, copy=True)
    half = win // 2
    pad_left  = x[:1].repeat(half)   
    pad_right = x[-1:].repeat(half)
    xp = np.concatenate([pad_left, x.astype(np.float64, copy=False), pad_right])
    c = np.cumsum(np.concatenate([[0.0], xp]))
    s = c[win:] - c[:-win]
    y = (s / win)

    # y[:half]  = x[:half]
    # y[-half:] = x[-half:]

    return y

def read_positions_generic(path):
    pos_by_chrom = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(("#", "track", "browser")):
                continue

            parts = line.split()

            if len(parts) < 2:
                continue

            if parts[0].startswith("chr"):
                if len(parts) < 2:
                    continue
                chrom = parts[0]
                pos_str = parts[1]
            else:
                if len(parts) < 3:
                    continue
                chrom = parts[1]
                pos_str = parts[2]

            try:
                pos = int(pos_str) - 1  
            except ValueError:
                continue

            if pos < 0:
                continue

            if chrom not in pos_by_chrom:
                pos_by_chrom[chrom] = []
            pos_by_chrom[chrom].append(pos)

    return pos_by_chrom


def positions_to_coverage(pos_by_chrom, chrom_sizes, window_size):
    cov_by_chrom = {}
    half = window_size // 2

    for chrom, chrom_len in chrom_sizes.items():
        diff = np.zeros(chrom_len + 1, dtype=np.int64)

        for pos in pos_by_chrom.get(chrom, []):
            center = pos

            start = center - half
            end   = center + half

            start = max(start, 0)
            end   = min(end, chrom_len)

            if start >= end:
                continue 

            diff[start] += 1
            diff[end]   -= 1

        cov = np.cumsum(diff[:-1]).astype(np.float64)
        cov_by_chrom[chrom] = cov

    return cov_by_chrom


def is_normal_chrom(chrom):

    if not chrom.startswith("chr"):
        return False
    if "_" in chrom:
        return False
    return True



ip_files = sorted(glob.glob(os.path.join(bed_dir, "IP_*.bed")))
input_files = sorted(glob.glob(os.path.join(bed_dir, "INPUT_*.bed")))

ip_map = {os.path.basename(f)[3:]: f for f in ip_files}      
in_map = {os.path.basename(f)[6:]: f for f in input_files}  

common_suffixes = sorted(set(ip_map.keys()) & set(in_map.keys()))

print("Paires trouvées :")
for suf in common_suffixes:
    print(f"  {suf} -> IP={ip_map[suf]} | INPUT={in_map[suf]}")




for suffix in common_suffixes:
    chemin_ip_bed = ip_map[suffix]
    chemin_input_bed = in_map[suffix]

    base = os.path.splitext(suffix)[0]  
    chemin_out_bw = os.path.join(out_dir, f"KL_{base}_smooth.bw")

    print("\n============================")
    print(f"Traitement de la paire : {base}")
    print("IP     :", chemin_ip_bed)
    print("INPUT  :", chemin_input_bed)
    print("OUT BW :", chemin_out_bw)
    # if os.path.exists(chemin_out_bw):
    #     print("Le fichier de sortie existe déjà, on saute cette paire.")
    #     continue
    
    pos_in = read_positions_generic(chemin_input_bed)
    pos_ip = read_positions_generic(chemin_ip_bed)

    all_chroms = sorted(set(pos_in.keys()) | set(pos_ip.keys()))
    all_chroms = [c for c in all_chroms if is_normal_chrom(c)]
    print("Chromosomes gardés :", all_chroms)

    if not all_chroms:
        print("Aucun chromosome 'normal' trouvé, on saute cette paire.")
        continue

    chrom_sizes = {}
    for chrom in all_chroms:
        max_pos_in = max(pos_in.get(chrom, [0]))
        max_pos_ip = max(pos_ip.get(chrom, [0]))
        max_pos = max(max_pos_in, max_pos_ip)
        chrom_sizes[chrom] = max_pos + window_size

    chrom_sizes_list = [(c, chrom_sizes[c]) for c in all_chroms]

    cov_in = positions_to_coverage(pos_in, chrom_sizes, window_size)
    cov_ip = positions_to_coverage(pos_ip, chrom_sizes, window_size)

    bw_out = pbw.open(chemin_out_bw, "w")
    bw_out.addHeader(chrom_sizes_list)

    total_bp = int(sum(chrom_sizes.values()))
    pbar = tqdm(total=total_bp, unit="bp", desc=f"Building KL bigWig ({base})")

    for chrom, chrom_len in chrom_sizes_list:
        arr_in = cov_in[chrom]
        arr_ip = cov_ip[chrom]

        np.nan_to_num(arr_in, copy=False)
        np.nan_to_num(arr_ip, copy=False)

        ip_smooth = moving_average_centered(arr_ip, 10000)
        in_smooth = moving_average_centered(arr_in, 10000)

        ip_plus = np.maximum(ip_smooth, eps)
        in_plus = np.maximum(in_smooth, eps)

        p = ip_plus / ip_plus.sum()
        q = in_plus / in_plus.sum()

        scores = p * np.log(p / q) * 1e9
        scores = np.maximum(scores, float(0.0))  

        bw_out.addEntries(chrom, 0, values=scores, span=1, step=1)

        pbar.update(chrom_len)

    pbar.close()
    bw_out.close()
    print("BigWig écrit :", chemin_out_bw)

print("\nTous les fichiers ont été traités.")
