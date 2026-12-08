#!/usr/bin/env python3
"""DINOv2 patch self-similarity (standard_format): ref **object fg** vs **generated fg** (``_fix`` mask).

Reference: ``ref_image`` + ``ref_mask``. Generated: ``method_comparison/<method>/`` + per-sample mask (default
``mask_bg_fg_fix.png``; use ``--gen-mask-filename mask_bg_fg.jpg`` for the non-_fix mask).

**Masking:** mask is resized to the RGB image (nearest) if sizes differ; pixels outside the fg
(``L > 127``) are set to black, then the image is cropped to the fg bounding box.

The DINO ``processor`` then resizes that crop to the model input size (standard ViT preprocessing).

Metric = cosine of flattened patch self-similarity matrices.

With ``--methods all`` (default), every subdirectory of ``method_comparison/`` is evaluated.
After adding new method folders, re-run this script to emit new ``*_dino_patch_selfsim_*.json``
files under the output directory; existing JSON files are not updated automatically.

Requires: torch, transformers, PIL.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(x, **kwargs):
        return x


# --- manifest / method_comparison helpers (formerly dino_foreground_for_standard_format) ---

CATEGORY_NAME_MAP = {
    "cartoon": "Real-Cartoon",
    "painting": "Real-Painting",
    "sketch": "Real-Sketch",
}

JSON_NAME_MAP = {
    "cartoon": "examples_cartoon.json",
    "painting": "examples_painting.json",
    "sketch": "examples_sketch.json",
}

METHOD_KEY_ALIASES: Dict[str, str] = {
    "tale": "TALE",
    "tficon": "TF-ICON",
    "aicomposer": "AIComposer",
    "aicomposer_np": "AIComposer-NP",
    "insert_anything": "Insert_Anything",
    "ours_stitch": "ours_stitch_prompt-3000step",
    "tficon_stitch_2800": "tficon_outputs_stitch-2800step",
    "tficon_stitch_3000": "tficon_outputs_stitch-3000step",
    "tficon_style600k_3000": "tficon_outputs_style600k-3000step",
    "tficon_only_stitch_3000": "tficon_outputs_only_stitch-3000step",
}

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _abspath(eval_root: str, rel: str) -> str:
    rel = rel.strip()
    return rel if os.path.isabs(rel) else os.path.join(eval_root, rel)


def discover_method_subdirs(standard_root: str) -> List[str]:
    if not os.path.isdir(standard_root):
        return []
    out: List[str] = []
    for name in sorted(os.listdir(standard_root)):
        if name.startswith("."):
            continue
        p = os.path.join(standard_root, name)
        if os.path.isdir(p):
            out.append(name)
    return out


def resolve_method_subdir(token: str, available: List[str]) -> Optional[str]:
    t = token.strip()
    if not t:
        return None
    if t in METHOD_KEY_ALIASES:
        folder = METHOD_KEY_ALIASES[t]
        return folder if folder in available else None
    return t if t in available else None


def resolve_method_list(methods_arg: str, standard_root: str) -> Tuple[List[str], Optional[str]]:
    available = discover_method_subdirs(standard_root)
    if not available:
        return [], f"no subdirectories under {standard_root}"
    arg = methods_arg.strip().lower()
    if arg == "all":
        return available, None
    folders: List[str] = []
    for raw in methods_arg.split(","):
        tok = raw.strip()
        if not tok:
            continue
        sub = resolve_method_subdir(tok, available)
        if sub is None:
            aliases = ", ".join(sorted(METHOD_KEY_ALIASES.keys()))
            return [], (
                f"unknown method {tok!r}; subdirs: {available}; aliases: {aliases}"
            )
        folders.append(sub)
    seen = set()
    uniq = [x for x in folders if not (x in seen or seen.add(x))]
    return uniq, None


def parse_debug_vis_stem(stem_arg: str) -> Tuple[str, int]:
    s = stem_arg.strip()
    if "_" not in s:
        raise ValueError(f"bad --debug-vis-stem {stem_arg!r}, expect e.g. Real-Cartoon_0019")
    category, idx_s = s.rsplit("_", 1)
    if category not in CATEGORY_NAME_MAP.values():
        raise ValueError(f"unknown category in stem {stem_arg!r}")
    try:
        idx = int(idx_s, 10)
    except ValueError as e:
        raise ValueError(f"bad index in stem {stem_arg!r}") from e
    return category, idx


def standard_format_gen_stems(category: str, idx: int) -> Tuple[str, str]:
    """Basenames without ext: zero-padded (canonical) then unpadded (some TF-ICON exports)."""
    return (f"{category}_{idx:04d}", f"{category}_{idx}")


def find_generated_image(
    standard_root: str, method_subdir: str, category: str, idx: int
) -> Optional[str]:
    base = os.path.join(standard_root, method_subdir)
    for stem in standard_format_gen_stems(category, idx):
        for ext in (".png", ".PNG", ".jpg", ".jpeg", ".JPG", ".JPEG", ".webp"):
            p = os.path.join(base, stem + ext)
            if os.path.isfile(p):
                return p
    return None


def get_sample_by_category_idx(
    samples: List[Dict[str, Any]], category: str, idx: int
) -> Optional[Dict[str, Any]]:
    for s in samples:
        if s["category"] == category and int(s["idx"]) == int(idx):
            return s
    return None


def first_sample_covered_by_all_methods(
    samples: List[Dict[str, Any]],
    standard_root: str,
    method_folders: List[str],
) -> Optional[Tuple[str, int]]:
    for s in samples:
        ok = True
        for m in method_folders:
            if not find_generated_image(standard_root, m, s["category"], s["idx"]):
                ok = False
                break
        if ok:
            return (s["category"], int(s["idx"]))
    return None


def _crop_fg_by_mask(rgb: Image.Image, mask_l: Image.Image) -> Optional[Image.Image]:
    """Apply binary mask (fg > 127), zero background, then crop to fg bbox."""
    if mask_l.size != rgb.size:
        mask_l = mask_l.resize(rgb.size, Image.NEAREST)
    m = np.array(mask_l.convert("L")) > 127
    if not m.any():
        return None
    arr = np.array(rgb.convert("RGB"), dtype=np.uint8)
    mask3 = np.stack([m, m, m], axis=-1)
    arr = np.where(mask3, arr, 0).astype(np.uint8)
    rgb_masked = Image.fromarray(arr, mode="RGB")
    ys, xs = np.where(m)
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())
    return rgb_masked.crop((x1, y1, x2 + 1, y2 + 1))


def extract_ref_foreground(sample: Dict[str, Any]) -> Optional[Image.Image]:
    rgb = Image.open(sample["ref_image"]).convert("RGB")
    mask = Image.open(sample["ref_mask"])
    return _crop_fg_by_mask(rgb, mask)


def extract_gen_foreground(sample: Dict[str, Any], gen_path: str) -> Optional[Image.Image]:
    rgb = Image.open(gen_path).convert("RGB")
    mask = Image.open(sample["gen_mask"])
    return _crop_fg_by_mask(rgb, mask)


def build_sample_info(
    eval_root: str, manifest_dir: str, gen_mask_filename: str
) -> List[Dict[str, Any]]:
    eval_root = os.path.abspath(eval_root)
    manifest_dir = (
        os.path.abspath(manifest_dir)
        if os.path.isabs(manifest_dir)
        else os.path.join(eval_root, manifest_dir)
    )
    out: List[Dict[str, Any]] = []
    for short, category_full in CATEGORY_NAME_MAP.items():
        json_path = os.path.join(manifest_dir, JSON_NAME_MAP[short])
        if not os.path.isfile(json_path):
            continue
        with open(json_path, encoding="utf-8") as f:
            examples = json.load(f)
        for item in examples:
            idx = int(item["id"])
            ref_image = _abspath(eval_root, item["ref_image"])
            ref_mask = _abspath(eval_root, item["ref_mask"])
            bg_image = _abspath(eval_root, item["background_image"])
            case_dir = os.path.dirname(bg_image)
            gen_mask = os.path.join(case_dir, gen_mask_filename)
            if not os.path.isfile(ref_image) or not os.path.isfile(ref_mask):
                continue
            if not os.path.isfile(gen_mask):
                continue
            out.append(
                {
                    "category": category_full,
                    "idx": idx,
                    "ref_image": ref_image,
                    "ref_mask": ref_mask,
                    "gen_mask": gen_mask,
                }
            )
    out.sort(key=lambda x: (x["category"], x["idx"]))
    return out


def _resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    m = max(w, h)
    if m <= max_side:
        return img
    scale = max_side / m
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    try:
        resample = Image.Resampling.LANCZOS
    except AttributeError:
        resample = Image.LANCZOS  # type: ignore[attr-defined]
    return img.resize((nw, nh), resample)


def compute_self_similarity(patch_tokens: torch.Tensor) -> torch.Tensor:
    feat = F.normalize(patch_tokens, dim=-1)
    return feat @ feat.T


def self_similarity_cosine_score(patches_a: torch.Tensor, patches_b: torch.Tensor) -> float:
    ss_a = compute_self_similarity(patches_a).flatten()
    ss_b = compute_self_similarity(patches_b).flatten()
    return F.cosine_similarity(ss_a.unsqueeze(0), ss_b.unsqueeze(0)).item()


def self_similarity_frobenius_rmse(patches_a: torch.Tensor, patches_b: torch.Tensor) -> float:
    ss_a = compute_self_similarity(patches_a)
    ss_b = compute_self_similarity(patches_b)
    return (ss_a - ss_b).pow(2).mean().sqrt().item()


class DinoPatchFeatureExtractor:
    def __init__(self, model_path: str, device: str):
        from transformers import AutoImageProcessor, AutoModel

        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).eval().to(device)

    @torch.no_grad()
    def extract_patches(self, pil_img: Image.Image) -> torch.Tensor:
        inputs = self.processor(images=[pil_img], return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        return outputs.last_hidden_state[:, 1:, :].squeeze(0)

    @torch.no_grad()
    def extract_cls(self, pil_img: Image.Image) -> torch.Tensor:
        inputs = self.processor(images=[pil_img], return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        return outputs.last_hidden_state[:, 0, :].squeeze(0)


def save_cross_method_figure(
    out_path: str,
    *,
    category: str,
    idx: int,
    ref_fg: Image.Image,
    ref_basename: str,
    columns: List[Tuple[str, str, Image.Image, float]],
    gen_mask_caption: str = "mask_bg_fg_fix.png",
    panel_max_side: int = 200,
) -> None:
    from PIL import ImageDraw, ImageFont

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None  # type: ignore[assignment]

    gap = 10
    ref_r = _resize_max_side(ref_fg.convert("RGB"), panel_max_side)
    resized_gens: List[Image.Image] = []
    for _m, _bn, g_fg, _sc in columns:
        resized_gens.append(_resize_max_side(g_fg.convert("RGB"), panel_max_side))

    ph = max([ref_r.height] + [g.height for g in resized_gens])
    col_w = [ref_r.width] + [g.width for g in resized_gens]
    total_w = sum(col_w) + gap * (len(col_w) + 1)
    line_h = 14
    header_h = 8 + line_h * 4
    caption_h = 50
    footer_h = 18
    h = header_h + ph + caption_h + footer_h + 12
    canvas = Image.new("RGB", (max(total_w + 16, 640), h), (28, 28, 32))
    draw = ImageDraw.Draw(canvas)

    y = 6
    draw.text(
        (8, y),
        f"Patch-SS | {category} id={idx:04d} | ref=fg / gen={gen_mask_caption}",
        fill=(235, 235, 240),
        font=font,
    )
    y += line_h
    draw.text(
        (8, y),
        f"REF: ref_image + ref_mask | GEN: method_comparison + {gen_mask_caption}",
        fill=(200, 200, 210),
        font=font,
    )
    y += line_h
    draw.text((8, y), f"ref: {ref_basename}", fill=(170, 175, 190), font=font)

    y0 = header_h + 6
    x = gap
    canvas.paste(ref_r, (x, y0 + (ph - ref_r.height) // 2))
    x += ref_r.width + gap
    for gen_r in resized_gens:
        canvas.paste(gen_r, (x, y0 + (ph - gen_r.height) // 2))
        x += gen_r.width + gap

    x = gap
    draw.rectangle((x - 2, y0 - 2, x + ref_r.width + 1, y0 + ph + 1), outline=(120, 120, 135))
    x += ref_r.width + gap
    for gen_r in resized_gens:
        draw.rectangle((x - 2, y0 - 2, x + gen_r.width + 1, y0 + ph + 1), outline=(90, 90, 105))
        x += gen_r.width + gap

    cap_y = y0 + ph + 8
    x = gap
    draw.text((x, cap_y), "REF_FG", fill=(220, 220, 230), font=font)
    x += ref_r.width + gap
    for (method_subdir, gen_bn, _g, pss), gen_r in zip(columns, resized_gens):
        label = method_subdir
        if len(label) > 22:
            label = label[:10] + "…" + label[-10:]
        draw.text((x, cap_y), label, fill=(210, 210, 225), font=font)
        draw.text((x, cap_y + 14), f"patchSS={pss:.3f}", fill=(160, 200, 170), font=font)
        bn = gen_bn if len(gen_bn) <= 28 else gen_bn[:14] + "…" + gen_bn[-12:]
        draw.text((x, cap_y + 28), bn, fill=(130, 135, 150), font=font)
        x += gen_r.width + gap

    draw.text(
        (8, h - footer_h - 4),
        "patchSS = cos(flat SS(ref_fg_patches), flat SS(gen_fg_patches))",
        fill=(150, 150, 165),
        font=font,
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    canvas.save(out_path, format="PNG")


@torch.no_grad()
def write_cross_method_debug_png(
    extractor: DinoPatchFeatureExtractor,
    samples: List[Dict[str, Any]],
    standard_root: str,
    method_folders: List[str],
    debug_vis_dir: str,
    stem_arg: Optional[str],
    also_cls: bool,
    gen_mask_caption: str,
    debug_vis_file_tag: str,
) -> Optional[str]:
    if stem_arg and stem_arg.strip():
        try:
            category, idx = parse_debug_vis_stem(stem_arg)
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return None
    else:
        picked = first_sample_covered_by_all_methods(samples, standard_root, method_folders)
        if not picked:
            print(
                "debug vis: no sample has all methods; set --debug-vis-stem Real-Cartoon_0019",
                file=sys.stderr,
            )
            return None
        category, idx = picked

    s = get_sample_by_category_idx(samples, category, idx)
    if not s:
        print(f"debug vis: unknown sample {category} id={idx:04d}", file=sys.stderr)
        return None

    ref_fg = extract_ref_foreground(s)
    if ref_fg is None:
        print(f"debug vis: empty ref foreground {category} id={idx:04d}", file=sys.stderr)
        return None

    ref_rgb = ref_fg.convert("RGB")
    p_ref = extractor.extract_patches(ref_rgb)
    columns: List[Tuple[str, str, Image.Image, float]] = []

    for m in method_folders:
        gen_path = find_generated_image(standard_root, m, category, idx)
        if not gen_path:
            print(f"debug vis: missing gen for method={m!r}", file=sys.stderr)
            return None
        gen_fg = extract_gen_foreground(s, gen_path)
        if gen_fg is None:
            print(f"debug vis: empty gen fg method={m!r}", file=sys.stderr)
            return None
        gen_rgb = gen_fg.convert("RGB")
        p_gen = extractor.extract_patches(gen_rgb)
        if p_ref.shape[0] != p_gen.shape[0]:
            print(
                f"debug vis: patch count ref={p_ref.shape[0]} gen={p_gen.shape[0]} ({m})",
                file=sys.stderr,
            )
            return None
        pss = self_similarity_cosine_score(p_ref, p_gen)
        if also_cls:
            c0 = F.cosine_similarity(
                extractor.extract_cls(ref_rgb).unsqueeze(0),
                extractor.extract_cls(gen_rgb).unsqueeze(0),
            ).item()
            print(f"    [{m}] patchSS={pss:.4f} cls_cos={c0:.4f}")
        columns.append((m, os.path.basename(gen_path), gen_rgb, pss))

    stem_safe = f"{category.replace(' ', '_')}_{idx:04d}"
    out_path = os.path.join(
        debug_vis_dir, f"cross_method_patchss_fgref_{debug_vis_file_tag}_{stem_safe}.png"
    )
    save_cross_method_figure(
        out_path,
        category=category,
        idx=idx,
        ref_fg=ref_rgb,
        ref_basename=os.path.basename(s["ref_image"]),
        columns=columns,
        gen_mask_caption=gen_mask_caption,
    )
    return out_path


@torch.no_grad()
def evaluate_patch_selfsim(
    extractor: DinoPatchFeatureExtractor,
    samples: List[Dict[str, Any]],
    standard_root: str,
    method_subdir: str,
    also_cls: bool,
    store_frobenius: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    categories = list(CATEGORY_NAME_MAP.values())
    category_scores: Dict[str, List[float]] = {c: [] for c in categories}
    details: List[Dict[str, Any]] = []

    for s in tqdm(samples):
        gen_path = find_generated_image(standard_root, method_subdir, s["category"], s["idx"])
        if not gen_path:
            continue
        try:
            ref_fg = extract_ref_foreground(s)
            gen_fg = extract_gen_foreground(s, gen_path)
            if ref_fg is None or gen_fg is None:
                continue
            ref_rgb = ref_fg.convert("RGB")
            gen_rgb = gen_fg.convert("RGB")
            p_ref = extractor.extract_patches(ref_rgb)
            p_gen = extractor.extract_patches(gen_rgb)
            if p_ref.shape[0] != p_gen.shape[0]:
                print(
                    f"skip {s['category']} idx={s['idx']}: patch mismatch",
                    file=sys.stderr,
                )
                continue
            pss = self_similarity_cosine_score(p_ref, p_gen)
            row: Dict[str, Any] = {
                "category": s["category"],
                "idx": s["idx"],
                "patch_selfsim_cos": round(pss, 6),
            }
            if store_frobenius:
                row["patch_ss_frob_rmse"] = round(
                    self_similarity_frobenius_rmse(p_ref, p_gen), 6
                )
            if also_cls:
                row["dino_fg_sim_cls"] = round(
                    F.cosine_similarity(
                        extractor.extract_cls(ref_rgb).unsqueeze(0),
                        extractor.extract_cls(gen_rgb).unsqueeze(0),
                    ).item(),
                    6,
                )
            details.append(row)
            category_scores[s["category"]].append(pss)
        except Exception as e:
            print(f"Error {s['category']} idx={s['idx']}: {e}")

    summary: Dict[str, Any] = {}
    all_scores: List[float] = []
    for cat in categories:
        sc = category_scores[cat]
        if not sc:
            continue
        summary[cat] = {"patch_selfsim_cos": float(statistics.mean(sc)), "count": len(sc)}
        all_scores.extend(sc)
    if all_scores:
        summary["Overall"] = {
            "patch_selfsim_cos": float(statistics.mean(all_scores)),
            "count": len(all_scores),
        }
    return details, summary


DEFAULT_OUT_SUBDIR = "dino_fg_patch_selfsim_fgref_genfixmask_results_standard"


def _default_output_subdir_for_gen_mask(gen_mask_filename: str) -> str:
    if gen_mask_filename == "mask_bg_fg_fix.png":
        return DEFAULT_OUT_SUBDIR
    stem = os.path.splitext(gen_mask_filename)[0].replace(".", "_")
    return f"dino_fg_patch_selfsim_fgref_{stem}_results_standard"


def _json_results_suffix(gen_mask_filename: str) -> str:
    if gen_mask_filename == "mask_bg_fg_fix.png":
        return "genfixmask"
    stem = os.path.splitext(gen_mask_filename)[0].replace(".", "_")
    return f"gen_{stem}"


def _debug_vis_file_tag(gen_mask_filename: str) -> str:
    if gen_mask_filename == "mask_bg_fg_fix.png":
        return "genfix"
    if gen_mask_filename == "mask_bg_fg.jpg":
        return "jpgmask"
    return os.path.splitext(gen_mask_filename)[0].replace(".", "_")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DINOv2 patch SS: ref=ref_image+ref_mask, gen foreground via --gen-mask-filename"
    )
    p.add_argument("--eval-root", type=str, default=SCRIPT_DIR)
    p.add_argument("--standard-root", type=str, default="method_comparison")
    p.add_argument("--manifest-dir", type=str, default="TF-ICON_json")
    p.add_argument(
        "--gen-mask-filename",
        type=str,
        default="mask_bg_fg_fix.png",
        help="Mask file in each sample folder, e.g. mask_bg_fg_fix.png or mask_bg_fg.jpg.",
    )
    p.add_argument("--methods", type=str, default="all")
    p.add_argument(
        "--dino-model",
        type=str,
        default="checkpoints/dinov2-base",
    )
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--also-cls", action="store_true")
    p.add_argument("--store-frobenius", action="store_true")
    p.add_argument("--debug-vis-dir", type=str, default=None)
    p.add_argument("--debug-vis-stem", type=str, default="")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    eval_root = os.path.abspath(args.eval_root)
    standard_root = (
        os.path.abspath(args.standard_root)
        if os.path.isabs(args.standard_root)
        else os.path.join(eval_root, args.standard_root)
    )
    manifest_dir = (
        os.path.abspath(args.manifest_dir)
        if os.path.isabs(args.manifest_dir)
        else os.path.join(eval_root, args.manifest_dir)
    )

    method_folders, err = resolve_method_list(args.methods, standard_root)
    if err:
        print(err, file=sys.stderr)
        return 1

    print(
        f"DINO patch-SS: {len(method_folders)} method folder(s) under {standard_root}",
        file=sys.stderr,
    )
    for folder in method_folders:
        print(f"  - {folder}", file=sys.stderr)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = DinoPatchFeatureExtractor(args.dino_model, device)

    samples = build_sample_info(eval_root, manifest_dir, args.gen_mask_filename)
    if not samples:
        print(
            f"No samples (need ref_image, ref_mask, {args.gen_mask_filename} on disk).",
            file=sys.stderr,
        )
        return 1
    print(f"Found {len(samples)} samples (ref fg + gen with {args.gen_mask_filename}).")

    out_subdir = args.output_dir or _default_output_subdir_for_gen_mask(args.gen_mask_filename)
    out_dir = (
        os.path.abspath(out_subdir)
        if os.path.isabs(out_subdir)
        else os.path.join(eval_root, out_subdir)
    )
    os.makedirs(out_dir, exist_ok=True)

    if args.debug_vis_dir:
        debug_vis_dir = (
            os.path.abspath(args.debug_vis_dir)
            if os.path.isabs(args.debug_vis_dir)
            else os.path.join(eval_root, args.debug_vis_dir)
        )
        os.makedirs(debug_vis_dir, exist_ok=True)
        stem_opt = (args.debug_vis_stem or "").strip() or None
        p = write_cross_method_debug_png(
            extractor,
            samples,
            standard_root,
            method_folders,
            debug_vis_dir,
            stem_opt,
            args.also_cls,
            args.gen_mask_filename,
            _debug_vis_file_tag(args.gen_mask_filename),
        )
        if p:
            print(f"Debug figure -> {p}")

    for folder in method_folders:
        print(f"[{folder}] patch self-sim (gen mask={args.gen_mask_filename})...")
        details, summary = evaluate_patch_selfsim(
            extractor,
            samples,
            standard_root,
            folder,
            args.also_cls,
            args.store_frobenius,
        )
        if not details:
            print(f"[{folder}] skip")
            continue
        safe = folder.replace(os.sep, "_").replace("/", "_")
        jsuf = _json_results_suffix(args.gen_mask_filename)
        out_path = os.path.join(out_dir, f"{safe}_dino_patch_selfsim_fgref_{jsuf}.json")
        payload = {
            "method": folder,
            "label": folder,
            "dino_model": args.dino_model,
            "ref_source": "ref_image + ref_mask",
            "gen_source": f"method_comparison + {args.gen_mask_filename}",
            "gen_mask_filename": args.gen_mask_filename,
            "metric": "patch_selfsim_cos",
            "summary": summary,
            "details": details,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"[{folder}] -> {out_path}")
        for sk, sv in summary.items():
            print(f"    {sk:16} patch_selfsim_cos={sv['patch_selfsim_cos']:.4f} n={sv['count']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
