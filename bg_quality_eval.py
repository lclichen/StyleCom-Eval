"""
Background preservation: SSIM and LPIPS on the background region.

For each method in method_comparison/, for each sample:
  1. Load generated image  (method_comparison/{method}/{split}_{idx:04d}.png)
  2. Load background image (from TF-ICON JSON -> background_image)
  3. Load mask             (mask_bg_fg_fix.png), invert -> background region
  4. Optional: erode bg mask by --border px to avoid edge artifacts
  5. Compute BG-SSIM (higher=better) and BG-LPIPS (lower=better) on bg region only
"""

import os
import sys
import csv
import json
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import lpips
from skimage.metrics import structural_similarity as sk_ssim

EVAL_ROOT = Path(__file__).resolve().parent
SPLITS = ["Real-Cartoon", "Real-Painting", "Real-Sketch"]
JSON_MAP = {
    "Real-Cartoon": "TF-ICON_json/examples_cartoon.json",
    "Real-Painting": "TF-ICON_json/examples_painting.json",
    "Real-Sketch": "TF-ICON_json/examples_sketch.json",
}


def load_split_manifest(split: str):
    json_path = EVAL_ROOT / JSON_MAP[split]
    with open(json_path) as f:
        items = json.load(f)
    manifest = {}
    for item in items:
        idx = item["id"]
        bg_path = EVAL_ROOT / item["background_image"]
        mask_dir = (EVAL_ROOT / item["background_mask"]).parent
        mask_path = mask_dir / "mask_bg_fg_fix.png"
        manifest[idx] = {"bg": str(bg_path), "mask": str(mask_path)}
    return manifest


def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask_binary(path):
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise ValueError(f"Cannot read mask: {path}")
    if m.ndim == 3:
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY) if m.shape[2] == 3 else cv2.cvtColor(m, cv2.COLOR_BGRA2GRAY)
    return (m > 127).astype(np.uint8)


def get_bg_mask(fg_mask, border):
    bg = 1 - fg_mask
    if border > 0:
        kernel = np.ones((2 * border + 1, 2 * border + 1), np.uint8)
        bg = cv2.erode(bg, kernel, iterations=1)
    return bg


def compute_bg_ssim(gen, bg, bg_mask, win_size=11):
    """Multichannel SSIM via skimage, masked to bg region only."""
    _, ssim_map = sk_ssim(
        gen, bg,
        channel_axis=2,
        data_range=255,
        win_size=win_size,
        full=True,
    )
    valid = bg_mask.astype(bool)
    if not valid.any():
        return float("nan")
    return float(ssim_map[valid].mean())


@torch.no_grad()
def compute_bg_lpips(gen, bg, bg_mask, lpips_model, device):
    t_gen = torch.from_numpy(gen).permute(2, 0, 1).float() / 127.5 - 1.0
    t_bg = torch.from_numpy(bg).permute(2, 0, 1).float() / 127.5 - 1.0
    lpips_map = lpips_model(t_gen.unsqueeze(0).to(device), t_bg.unsqueeze(0).to(device))
    lpips_map = lpips_map.squeeze().cpu().numpy()
    valid = bg_mask.astype(bool)
    if not valid.any():
        return float("nan")
    return float(lpips_map[valid].mean())


def discover_methods(method_dir: Path):
    return sorted([d.name for d in method_dir.iterdir() if d.is_dir()])


def eval_method(method, method_dir, manifests, lpips_model, device, border):
    method_path = method_dir / method
    if not method_path.is_dir():
        return None, []

    gen_files = sorted(method_path.glob("*.png"))
    if not gen_files:
        gen_files = sorted(method_path.glob("*.jpg"))

    split_ssim = {s: [] for s in SPLITS}
    split_lpips = {s: [] for s in SPLITS}
    details = []

    for gen_file in gen_files:
        stem = gen_file.stem
        parts = stem.rsplit("_", 1)
        if len(parts) != 2:
            continue
        split_name, idx_str = parts
        if split_name not in manifests:
            continue
        idx = int(idx_str)
        info = manifests[split_name].get(idx)
        if info is None:
            continue

        try:
            gen_img = read_rgb(str(gen_file))
            bg_img = read_rgb(info["bg"])
            fg_mask = read_mask_binary(info["mask"])

            if gen_img.shape[:2] != bg_img.shape[:2]:
                bg_img = cv2.resize(bg_img, (gen_img.shape[1], gen_img.shape[0]), interpolation=cv2.INTER_CUBIC)
            if fg_mask.shape[:2] != gen_img.shape[:2]:
                fg_mask = cv2.resize(fg_mask, (gen_img.shape[1], gen_img.shape[0]), interpolation=cv2.INTER_NEAREST)

            bg_mask = get_bg_mask(fg_mask, border)
            if bg_mask.sum() == 0:
                continue

            ssim_val = compute_bg_ssim(gen_img, bg_img, bg_mask)
            lpips_val = compute_bg_lpips(gen_img, bg_img, bg_mask, lpips_model, device)

            split_ssim[split_name].append(ssim_val)
            split_lpips[split_name].append(lpips_val)
            details.append({"sample": stem, "split": split_name, "bg_ssim": ssim_val, "bg_lpips": lpips_val})
        except Exception as e:
            print(f"  [ERR] {stem}: {e}")

    result = {"method": method}
    for split in SPLITS:
        if split_ssim[split]:
            result[split] = {
                "n": len(split_ssim[split]),
                "bg_ssim": float(np.mean(split_ssim[split])),
                "bg_lpips": float(np.mean(split_lpips[split])),
            }
    all_ssim = [s for lst in split_ssim.values() for s in lst]
    all_lpips = [s for lst in split_lpips.values() for s in lst]
    if all_ssim:
        result["overall"] = {
            "n": len(all_ssim),
            "bg_ssim": float(np.mean(all_ssim)),
            "bg_lpips": float(np.mean(all_lpips)),
        }
    return result, details


def print_and_save(all_results, save_dir):
    overall_table = []
    for r in all_results:
        if "overall" in r:
            o = r["overall"]
            overall_table.append((r["method"], o["bg_ssim"], o["bg_lpips"], o["n"]))
    overall_table.sort(key=lambda x: -x[1])

    print("\n" + "=" * 78)
    print(f"  {'Method':<42s}  {'BG-SSIM':>8s}  {'BG-LPIPS':>9s}  {'N':>4s}")
    print("-" * 78)
    for method, ssim, lp, n in overall_table:
        print(f"  {method:<42s}  {ssim:8.4f}  {lp:9.6f}  {n:4d}")
    print("=" * 78)

    print("\n--- Per-split details ---")
    for r in all_results:
        print(f"\n  {r['method']}:")
        for split in SPLITS:
            if split in r:
                s = r[split]
                print(f"    {split:15s}  N={s['n']:2d}  SSIM={s['bg_ssim']:.4f}  LPIPS={s['bg_lpips']:.6f}")

    rows = []
    for r in all_results:
        if "overall" in r:
            o = r["overall"]
            rows.append({"method": r["method"], "split": "overall", "n": o["n"],
                          "bg_ssim": o["bg_ssim"], "bg_lpips": o["bg_lpips"]})
    rows.sort(key=lambda x: -x["bg_ssim"])
    for r in all_results:
        for split in SPLITS + ["overall"]:
            if split in r:
                s = r[split]
                rows.append({"method": r["method"], "split": split, "n": s["n"],
                              "bg_ssim": s["bg_ssim"], "bg_lpips": s["bg_lpips"]})

    summary_csv = save_dir / "bg_quality_summary.csv"
    with open(summary_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "split", "n", "bg_ssim", "bg_lpips"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved -> {summary_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method_dir", type=str, default=str(EVAL_ROOT / "method_comparison"))
    parser.add_argument("--methods", type=str, nargs="*", default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--net", type=str, default="alex", choices=["alex", "vgg", "squeeze"])
    parser.add_argument("--border", type=int, default=0)
    parser.add_argument("--save_dir", type=str, default=str(EVAL_ROOT / "bg_quality_results"))
    args = parser.parse_args()

    method_dir = Path(args.method_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    all_methods = discover_methods(method_dir)
    methods = args.methods if args.methods else all_methods

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}, LPIPS net: {args.net}, border erode: {args.border}px")
    lpips_model = lpips.LPIPS(net=args.net, spatial=True).to(device).eval()

    manifests = {}
    for split in SPLITS:
        manifests[split] = load_split_manifest(split)

    all_results = []
    for method in methods:
        print(f"[{method}] ...")
        result, details = eval_method(method, method_dir, manifests, lpips_model, device, args.border)
        if result and "overall" in result:
            all_results.append(result)
            detail_csv = save_dir / f"{method}_bg_details.csv"
            with open(detail_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["sample", "split", "bg_ssim", "bg_lpips"])
                w.writeheader()
                w.writerows(details)

    print_and_save(all_results, save_dir)


if __name__ == "__main__":
    main()
