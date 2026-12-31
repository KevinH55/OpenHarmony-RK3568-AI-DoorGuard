"""
Prepare LFW 8,606-image clean union (all 6,000 official pairs.txt images +
up to 6 images per person for all 311 identities with >= 6 images) AND
a controlled degraded doorway stress-test probe set (folds 0-1 = 1,200 pairs,
Wait: better — ALL 10 folds' probe images sampled cleanly? Let's make 1,000 unique
probe images across ALL 10 folds OR all 2,000 pairs = 200 pairs/fold so we can evaluate
degradation cleanly across 10-fold CV with ZERO identity leakage!).

Degradations (realistic RK3568 doorway camera corruptions):
  1. blur_mild   : GaussianBlur radius=1.5
  2. blur_mod    : GaussianBlur radius=2.8
  3. blur_sev    : GaussianBlur radius=4.2
  4. motion_blur : horizontal linear motion blur kernel length=13 px
  5. lowlight    : gamma=2.4 darkening (*0.55) + Poisson/Gaussian sensor noise (std=6)
  6. occlude     : lower-face dark rectangular occlusion (mask/scarf, bottom 34% of face region)
"""

import os
import tarfile
import json
import numpy as np
from PIL import Image, ImageFilter

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA_DIR = os.environ.get("PRML_DATA_DIR", os.path.join(BASE_DIR, "data"))
RAW_DIR = os.path.join(DATA_DIR, "raw")
LFW_ROOT = os.path.join(DATA_DIR, "lfw_raw", "lfw")
OUT_DIR = os.path.join(DATA_DIR, "lfw_prep")


def parse_pairs(pairs_path):
    pairs = []
    with open(pairs_path, "r") as f:
        n_folds, n_per_class = map(int, f.readline().strip().split())
        for fold in range(n_folds):
            for _ in range(n_per_class):
                p, i1, i2 = f.readline().strip().split("\t")
                pairs.append({
                    "fold": fold, "label": 1,
                    "p1": p, "p2": p,
                    "img1": f"{p}/{p}_{int(i1):04d}.jpg",
                    "img2": f"{p}/{p}_{int(i2):04d}.jpg",
                })
            for _ in range(n_per_class):
                p1, i1, p2, i2 = f.readline().strip().split("\t")
                pairs.append({
                    "fold": fold, "label": 0,
                    "p1": p1, "p2": p2,
                    "img1": f"{p1}/{p1}_{int(i1):04d}.jpg",
                    "img2": f"{p2}/{p2}_{int(i2):04d}.jpg",
                })
    return pairs


def apply_motion_blur(arr, length=13):
    # Horizontal convolution kernel with edge replicate padding
    pad = length // 2
    padded = np.pad(arr.astype(np.float32), ((0, 0), (pad, pad), (0, 0)), mode="edge")
    out = np.zeros_like(arr, dtype=np.float32)
    for k in range(length):
        out += padded[:, k:k + arr.shape[1], :]
    return np.clip(out / length, 0, 255).astype(np.uint8)


def apply_lowlight(arr, rng, gamma=2.4, scale=0.55, noise_std=6.0):
    x = np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
    x = (x ** gamma) * scale * 255.0
    x = x + rng.normal(0.0, noise_std, size=x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def apply_occlude(arr):
    out = arr.copy()
    h, w, _ = out.shape
    # LFW face occupies roughly y in [60, 195], x in [70, 180]
    y1, y2 = int(0.56 * h), int(0.86 * h)
    x1, x2 = int(0.24 * w), int(0.76 * w)
    out[y1:y2, x1:x2, :] = 28  # dark mask color
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pairs = parse_pairs(os.path.join(RAW_DIR, "pairs.txt"))
    print(f"Parsed {len(pairs)} official pairs across {len(set(p['fold'] for p in pairs))} folds.")

    # Save pairs metadata
    with open(os.path.join(OUT_DIR, "pairs_6000.json"), "w") as f:
        json.dump(pairs, f)

    # Clean union: all pairs.txt images + up to 6 imgs for every person with >= 6 imgs
    clean_set = set()
    for pr in pairs:
        clean_set.add(pr["img1"])
        clean_set.add(pr["img2"])

    multi6_people = {}
    for p in sorted(os.listdir(LFW_ROOT)):
        pdir = os.path.join(LFW_ROOT, p)
        if not os.path.isdir(pdir):
            continue
        imgs = sorted([f for f in os.listdir(pdir) if f.endswith(".jpg")])
        if len(imgs) >= 6:
            multi6_people[p] = [f"{p}/{fn}" for fn in imgs[:8]]  # up to 8 for extra richness? let's use 6
            for fn in imgs[:6]:
                clean_set.add(f"{p}/{fn}")

    clean_list = sorted(clean_set)
    print(f"Clean union unique images: {len(clean_list)} (multi6 people: {len(multi6_people)})")
    with open(os.path.join(OUT_DIR, "clean_list_local.txt"), "w") as f:
        for rel in clean_list:
            f.write(rel + "\n")
    with open(os.path.join(OUT_DIR, "clean_list_board.txt"), "w", newline="\n") as f:
        for rel in clean_list:
            f.write(f"/data/rknn_env/lfw_clean/{rel}\n")

    # Pack clean tar
    tar_path = os.path.join(OUT_DIR, "lfw_clean_8606.tar")
    if not os.path.exists(tar_path):
        print(f"Packing {tar_path}...")
        with tarfile.open(tar_path, "w") as tf:
            for rel in clean_list:
                tf.add(os.path.join(LFW_ROOT, rel), arcname=rel)
        print(f"Packed {os.path.getsize(tar_path)/1e6:.1f} MB")

    # Select balanced stress-test pairs: 200 pairs/fold (100 pos + 100 neg) = 2,000 pairs across all 10 folds!
    # Apply degradation ONLY to img2 (probe frame), keeping img1 (enrolled gallery) clean!
    # Wait: how many unique img2s? At most 2,000 (usually ~1,800). Also include ALL probe frames of multi6_people (5th/6th imgs)?
    # Even simpler: keep multi6 extra 100-person seqs using same degradations!
    rng = np.random.default_rng(2026)
    deg_pair_idx = []
    for fold in range(10):
        pos_idx = [i for i, pr in enumerate(pairs) if pr["fold"] == fold and pr["label"] == 1]
        neg_idx = [i for i, pr in enumerate(pairs) if pr["fold"] == fold and pr["label"] == 0]
        deg_pair_idx.extend(pos_idx[:100])
        deg_pair_idx.extend(neg_idx[:100])
    deg_probe_imgs = sorted(set(pairs[i]["img2"] for i in deg_pair_idx))
    # Also include images [1..5] of first 150 multi6 people? Actually check overlap!
    seq_people = sorted(multi6_people.keys())[:200]
    seq_info = {p: multi6_people[p][:6] for p in seq_people}
    for p, flist in seq_info.items():
        for rel in flist[1:6]:
            deg_probe_imgs.append(rel)
    deg_probe_imgs = sorted(set(deg_probe_imgs))
    print(f"Degraded stress-test: {len(deg_pair_idx)} pairs across 10 folds, {len(deg_probe_imgs)} unique probe imgs.")

    with open(os.path.join(OUT_DIR, "deg_meta.json"), "w") as f:
        json.dump({"deg_pair_idx": deg_pair_idx, "deg_probe_imgs": deg_probe_imgs, "seq_info": seq_info}, f)

    # Generate 5 degraded versions (we'll evaluate blur_mild, blur_mod, blur_sev, motion_blur, lowlight, occlude!)
    # To keep total board NPU time tight (~15-18 min total), generate 4 primary severities:
    #   motion_blur (len=13), blur_mod (r=2.8), lowlight (gamma=2.4), occlude (mask 30%)
    # plus blur_mild (r=1.5) & blur_sev (r=4.2) — let's check total count:
    #   6 x ~1,400? Wait, 2000 pairs -> unique img2 ≈ 1,800 + ~800 seq = ~2,500!
    #   Wait: 2,500 * 6 = 15,000 imgs too slow! Let's trim to 100 pairs/fold (1,000 pairs total across 10 folds = 500 pos + 500 neg)
    #   + 120 seq people (only degrade 1-2 imgs per person? No, use 100 pairs/fold + first 100 seq people) -> ~1,200 unique probe imgs!
    #   Then 6 degradations x 1,200 = 7,200 imgs in INT8-only mode (21.5 img/s = 5.5 min total!!).
    deg_pair_idx = []
    for fold in range(10):
        pos_idx = [i for i, pr in enumerate(pairs) if pr["fold"] == fold and pr["label"] == 1]
        neg_idx = [i for i, pr in enumerate(pairs) if pr["fold"] == fold and pr["label"] == 0]
        deg_pair_idx.extend(pos_idx[:50])
        deg_pair_idx.extend(neg_idx[:50])
    # Also ensure every multi6 sequence person's 5 probe frames are available in clean (already!) + motion_blur & lowlight
    deg_base_imgs = sorted(set(pairs[i]["img2"] for i in deg_pair_idx))
    seq_people = sorted(multi6_people.keys())[:150]
    seq_info = {p: multi6_people[p][:6] for p in seq_people}
    seq_probe_set = set()
    for p, flist in seq_info.items():
        for rel in flist[1:6]:
            seq_probe_set.add(rel)

    deg_types_all = ["blur_mild", "blur_mod", "blur_sev", "motion_blur", "lowlight", "occlude"]
    deg_root = os.path.join(OUT_DIR, "deg_imgs")
    os.makedirs(deg_root, exist_ok=True)
    deg_list_board = []

    for dtype in deg_types_all:
        # For seq probes, we need motion_blur and blur_mod and lowlight; for the 1,000 stress pairs, ALL 6 types!
        target_imgs = sorted(set(deg_base_imgs) | seq_probe_set) if dtype in ("motion_blur", "lowlight", "occlude") else deg_base_imgs
        out_sub = os.path.join(deg_root, dtype)
        os.makedirs(out_sub, exist_ok=True)
        for idx, rel in enumerate(target_imgs):
            out_name = f"{idx:04d}.jpg"
            out_path = os.path.join(out_sub, out_name)
            if not os.path.exists(out_path):
                im = Image.open(os.path.join(LFW_ROOT, rel)).convert("RGB")
                if dtype == "blur_mild":
                    im_d = im.filter(ImageFilter.GaussianBlur(radius=1.5))
                elif dtype == "blur_mod":
                    im_d = im.filter(ImageFilter.GaussianBlur(radius=2.8))
                elif dtype == "blur_sev":
                    im_d = im.filter(ImageFilter.GaussianBlur(radius=4.2))
                elif dtype == "motion_blur":
                    im_d = Image.fromarray(apply_motion_blur(np.array(im), length=13))
                elif dtype == "lowlight":
                    im_d = Image.fromarray(apply_lowlight(np.array(im), rng, gamma=2.4, scale=0.55, noise_std=6.0))
                elif dtype == "occlude":
                    im_d = Image.fromarray(apply_occlude(np.array(im)))
                im_d.save(out_path, quality=92)
            deg_list_board.append((dtype, rel, f"/data/rknn_env/lfw_deg/{dtype}/{out_name}"))

    with open(os.path.join(OUT_DIR, "deg_meta.json"), "w") as f:
        json.dump({
            "deg_pair_idx": deg_pair_idx,
            "deg_base_imgs": deg_base_imgs,
            "deg_types": deg_types_all,
            "seq_info": seq_info,
            "deg_entries": deg_list_board,
        }, f)
    with open(os.path.join(OUT_DIR, "deg_list_board.txt"), "w", newline="\n") as f:
        for _, _, bpath in deg_list_board:
            f.write(bpath + "\n")
    print(f"Total degraded images generated: {len(deg_list_board)}")

    deg_tar = os.path.join(OUT_DIR, "lfw_deg.tar")
    if not os.path.exists(deg_tar):
        print(f"Packing {deg_tar}...")
        with tarfile.open(deg_tar, "w") as tf:
            for dtype in deg_types_all:
                tf.add(os.path.join(deg_root, dtype), arcname=dtype)
        print(f"Packed {os.path.getsize(deg_tar)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
