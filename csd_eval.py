"""
CSD evaluation: style consistency between generated foreground and background image.

For each method in method_comparison/, for each sample:
  1. Load generated image  (method_comparison/{method}/{split}_{idx:04d}.png)
  2. Load background image (from TF-ICON JSON -> background_image)
  3. Load mask             (mask_bg_fg_fix.png in the benchmark folder)
  4. Crop foreground from generated image using mask bbox
  5. Compute CSD = cosine(style_embed(crop), style_embed(background))
"""

import os
import sys
import csv
import json
import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "CSD"))
from CSD.model import CSD_CLIP
from CSD.utils import convert_state_dict
from CSD.loss_utils import transforms_branch0


EVAL_ROOT = Path(__file__).resolve().parent
SPLITS = ["Real-Cartoon", "Real-Painting", "Real-Sketch"]
JSON_MAP = {
    "Real-Cartoon": "TF-ICON_json/examples_cartoon.json",
    "Real-Painting": "TF-ICON_json/examples_painting.json",
    "Real-Sketch": "TF-ICON_json/examples_sketch.json",
}

@torch.no_grad()
def load_model(ckpt_path: str, device: str):
    """ckpt_path: .bin/.pth file, or directory containing pytorch_model.bin."""
    path = os.path.abspath(os.path.expanduser(ckpt_path))
    if os.path.isdir(path):
        for name in ("pytorch_model.bin", "model.safetensors", "model.bin"):
            cand = os.path.join(path, name)
            if os.path.isfile(cand):
                path = cand
                break
        else:
            raise FileNotFoundError(f"No pytorch_model.bin found in {path}")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"--ckpt not found: {path}")
    model = CSD_CLIP("vit_large", "default").to(device).eval()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    else:
        state_dict = ckpt
    state_dict = convert_state_dict(state_dict)
    model.load_state_dict(state_dict, strict=False)
    return model


@torch.no_grad()
def embed_pil(model, pil_img: Image.Image, device: str) -> torch.Tensor:
    x = transforms_branch0(pil_img).unsqueeze(0).to(device)
    _, _, style_output = model(x)
    return style_output[0]


def crop_fg_by_mask(img: Image.Image, mask: Image.Image, pad: int = 0) -> Image.Image:
    mask_np = np.array(mask.convert("L")) > 127
    if mask_np.sum() == 0:
        raise ValueError("Empty mask")
    if mask.size != img.size:
        mask_np = np.array(
            mask.convert("L").resize(img.size, Image.NEAREST)
        ) > 127
    ys, xs = np.where(mask_np)
    h, w = mask_np.shape
    x1 = max(0, xs.min() - pad)
    y1 = max(0, ys.min() - pad)
    x2 = min(w - 1, xs.max() + pad)
    y2 = min(h - 1, ys.max() + pad)
    return img.crop((x1, y1, x2 + 1, y2 + 1))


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
        manifest[idx] = {
            "bg": str(bg_path),
            "mask": str(mask_path),
        }
    return manifest


def discover_methods(method_dir: Path):
    methods = []
    for d in sorted(method_dir.iterdir()):
        if d.is_dir():
            methods.append(d.name)
    return methods


def eval_single_method(method, method_dir, manifests, model, device, pad, save_dir):
    method_path = method_dir / method
    if not method_path.is_dir():
        print(f"[WARN] {method} not found in {method_dir}, skipping")
        return None

    gen_files = sorted(method_path.glob("*.png"))
    if not gen_files:
        gen_files = sorted(method_path.glob("*.jpg"))

    method_scores = {s: [] for s in SPLITS}
    detail_rows = []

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

        gen_img = Image.open(str(gen_file)).convert("RGB")
        bg_img = Image.open(info["bg"]).convert("RGB")
        mask_img = Image.open(info["mask"])
        fg_crop = crop_fg_by_mask(gen_img, mask_img, pad=pad)

        eg = embed_pil(model, fg_crop, device)
        eb = embed_pil(model, bg_img, device)
        score = torch.sum(eg * eb).item()

        method_scores[split_name].append(score)
        detail_rows.append({"sample": stem, "split": split_name, "csd": score})

    detail_csv = save_dir / f"{method}_csd_details.csv"
    with open(detail_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample", "split", "csd"])
        w.writeheader()
        w.writerows(detail_rows)

    result = {"method": method}
    for split in SPLITS:
        scores = method_scores[split]
        if scores:
            result[split] = {"n": len(scores), "mean": float(np.mean(scores)), "std": float(np.std(scores))}
    all_scores = [s for lst in method_scores.values() for s in lst]
    if all_scores:
        result["overall"] = {"n": len(all_scores), "mean": float(np.mean(all_scores)), "std": float(np.std(all_scores))}
    return result


def print_and_save_summary(all_results, save_dir):
    overall_table = []
    for r in all_results:
        if "overall" in r:
            overall_table.append((r["method"], r["overall"]["mean"], r["overall"]["std"], r["overall"]["n"]))
    overall_table.sort(key=lambda x: -x[1])

    print("\n" + "=" * 70)
    print(f"  {'Method':<42s}  {'CSD':>8s}  {'Std':>8s}  {'N':>4s}")
    print("-" * 70)
    for method, mean, std, n in overall_table:
        print(f"  {method:<42s}  {mean:8.4f}  {std:8.4f}  {n:4d}")
    print("=" * 70)

    print("\n--- Per-split details ---")
    for r in all_results:
        print(f"\n  {r['method']}:")
        for split in SPLITS:
            if split in r:
                s = r[split]
                print(f"    {split:15s}  N={s['n']:2d}  mean={s['mean']:.6f}  std={s['std']:.6f}")

    summary_rows = []
    for r in all_results:
        for split in SPLITS + ["overall"]:
            if split in r:
                s = r[split]
                summary_rows.append({"method": r["method"], "split": split, "n": s["n"], "mean": s["mean"], "std": s["std"]})

    summary_csv = save_dir / "csd_summary.csv"
    with open(summary_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "split", "n", "mean", "std"])
        w.writeheader()
        w.writerows(summary_rows)
    print(f"\nSaved -> {summary_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True,
                        help="CSD weights: .bin/.pth file, or local model folder")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--method_dir", type=str,
                        default=str(EVAL_ROOT / "method_comparison"))
    parser.add_argument("--methods", type=str, nargs="*", default=None,
                        help="Specific methods to evaluate; default=all")
    parser.add_argument("--pad", type=int, default=0)
    parser.add_argument("--save_dir", type=str,
                        default=str(EVAL_ROOT / "csd_results"))
    parser.add_argument("--gpu", type=int, default=None,
                        help="(internal) run a single method on this GPU id")
    parser.add_argument("--single-method", type=str, default=None,
                        help="(internal) evaluate only this method")
    parser.add_argument("--result-json", type=str, default=None,
                        help="(internal) write result to this JSON file")
    parser.add_argument("--num-gpus", type=int, default=1,
                        help="Number of GPUs to use in parallel (default=1)")
    args = parser.parse_args()

    method_dir = Path(args.method_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # --- worker mode: single method on single GPU ---
    if args.single_method is not None:
        device = f"cuda:{args.gpu}" if args.gpu is not None else args.device
        manifests = {}
        for split in SPLITS:
            manifests[split] = load_split_manifest(split)
        model = load_model(args.ckpt, device)
        result = eval_single_method(
            args.single_method, method_dir, manifests, model, device, args.pad, save_dir
        )
        if args.result_json and result:
            with open(args.result_json, "w") as f:
                json.dump(result, f)
        return

    # --- dispatcher mode ---
    all_methods = discover_methods(method_dir)
    methods = args.methods if args.methods else all_methods
    num_gpus = min(args.num_gpus, len(methods), torch.cuda.device_count()) if torch.cuda.is_available() else 1

    if num_gpus <= 1:
        manifests = {}
        for split in SPLITS:
            manifests[split] = load_split_manifest(split)
        device = args.device if torch.cuda.is_available() else "cpu"
        model = load_model(args.ckpt, device)
        all_results = []
        for method in methods:
            print(f"[{method}] ...")
            r = eval_single_method(method, method_dir, manifests, model, device, args.pad, save_dir)
            if r:
                all_results.append(r)
        print_and_save_summary(all_results, save_dir)
        return

    # --- multi-GPU: spawn one subprocess per method, round-robin GPUs ---
    print(f"Multi-GPU mode: {num_gpus} GPUs, {len(methods)} methods")
    tmp_dir = save_dir / "_tmp_results"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    procs = []
    result_files = []
    for i, method in enumerate(methods):
        gpu_id = i % num_gpus
        result_json = str(tmp_dir / f"{method}.json")
        result_files.append(result_json)
        cmd = [
            sys.executable, __file__,
            "--ckpt", args.ckpt,
            "--method_dir", str(method_dir),
            "--save_dir", str(save_dir),
            "--pad", str(args.pad),
            "--gpu", str(gpu_id),
            "--single-method", method,
            "--result-json", result_json,
        ]
        print(f"  GPU {gpu_id}: {method}")
        procs.append(subprocess.Popen(cmd))

    for p in procs:
        p.wait()

    all_results = []
    for rf in result_files:
        if os.path.isfile(rf):
            with open(rf) as f:
                all_results.append(json.load(f))
            os.remove(rf)
    tmp_dir.rmdir()

    print_and_save_summary(all_results, save_dir)


if __name__ == "__main__":
    main()
