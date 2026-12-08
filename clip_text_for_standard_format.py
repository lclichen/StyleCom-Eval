#!/usr/bin/env python3
"""CLIP-T on method_comparison/<subdir>/ (standard_format layout).

``--methods all`` runs every immediate subdirectory under ``--standard-root``.
You can also pass comma-separated subfolder names, or short aliases (see METHOD_KEY_ALIASES).

Default: OpenCLIP ``create_model_and_transforms(..., pretrained=--weights)`` (local .bin / .pt / .safetensors or pretrained tag).
HuggingFace ``pytorch_model.bin`` in a folder: use ``--clip-backend auto`` or ``transformers``.

Requires: torch, PIL, open_clip; optional transformers, modelscope.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(x, **kwargs):
        return x

import open_clip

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

# Optional short CLI tokens -> actual folder name under standard_root (must exist when used).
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


def caption_from_item(item: Dict[str, Any]) -> str:
    t = item.get("caption") or item.get("prompt") or ""
    return t.strip() if isinstance(t, str) else ""


def download_weights_modelscope(
    model_id: str,
    eval_root: str,
    cache_rel: str,
    weights_filename: str = "pytorch_model.bin",
) -> str:
    try:
        from modelscope import snapshot_download
    except ImportError:
        try:
            from modelscope.hub.snapshot_download import snapshot_download
        except ImportError:
            print("pip install modelscope", file=sys.stderr)
            raise SystemExit(1) from None

    cache_root = (
        os.path.abspath(cache_rel)
        if os.path.isabs(cache_rel)
        else os.path.join(eval_root, cache_rel)
    )
    os.makedirs(cache_root, exist_ok=True)
    model_dir = snapshot_download(model_id, cache_dir=cache_root)
    bin_path = os.path.join(model_dir, weights_filename)
    if not os.path.isfile(bin_path):
        raise FileNotFoundError(f"missing {weights_filename} under {model_dir}")
    return bin_path


def resolve_hf_clip_model_dir(weights_path: str) -> str:
    p = os.path.abspath(weights_path)
    if os.path.isdir(p):
        return p
    if os.path.isfile(p):
        return os.path.dirname(p)
    raise FileNotFoundError(f"not a file or directory: {weights_path}")


def infer_clip_backend(weights_path: Optional[str]) -> str:
    if not weights_path or not os.path.exists(weights_path):
        return "open_clip"
    try:
        model_dir = resolve_hf_clip_model_dir(weights_path)
    except FileNotFoundError:
        return "open_clip"
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return "open_clip"
    try:
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, json.JSONDecodeError):
        return "open_clip"
    if cfg.get("model_type") == "clip":
        return "transformers"
    if any(a == "CLIPModel" for a in (cfg.get("architectures") or [])):
        return "transformers"
    return "open_clip"


def load_openclip(model_name: str, weights_path: Optional[str], device: str):
    """Same as passing ``pretrained=`` to ``create_model_and_transforms`` (local file or Hub tag)."""
    ckpt: Optional[str] = None
    if weights_path:
        wp = weights_path
        if os.path.isfile(wp):
            ckpt = wp
        elif os.path.isdir(wp):
            for name in ("open_clip_pytorch_model.bin", "open_clip_model.safetensors"):
                p = os.path.join(wp, name)
                if os.path.isfile(p):
                    ckpt = p
                    break
            if ckpt is None:
                saf = sorted(glob.glob(os.path.join(wp, "*.safetensors")))
                if saf:
                    ckpt = saf[0]
                else:
                    pts = sorted(glob.glob(os.path.join(wp, "*.pt")))
                    if pts:
                        ckpt = pts[0]
            if ckpt is None and os.path.isfile(os.path.join(wp, "pytorch_model.bin")):
                raise SystemExit(
                    "Directory only has HuggingFace pytorch_model.bin; OpenCLIP cannot load it. "
                    "Use --clip-backend auto or transformers, or put open_clip_pytorch_model.bin here."
                )
            if ckpt is None:
                raise SystemExit(f"No OpenCLIP checkpoint (.bin/.safetensors/.pt) in: {wp}")

    if ckpt and os.path.isfile(ckpt):
        if infer_clip_backend(ckpt) == "transformers":
            raise SystemExit(
                "Weights appear to be a Hugging Face CLIP checkpoint (config.json found in the same directory) "
                "and cannot be loaded with OpenCLIP. Please pass --clip-backend auto or --clip-backend transformers."
            )
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=ckpt, device=device
        )
    else:
        pretrained = weights_path if weights_path else "openai"
        if weights_path and not ckpt:
            looks_like_path = os.path.sep in weights_path or weights_path.endswith(
                (".bin", ".pt", ".pth", ".safetensors")
            )
            if looks_like_path and not os.path.isfile(weights_path) and not os.path.isdir(weights_path):
                print(
                    f"OpenCLIP: missing file/dir {weights_path!r}, falling back to pretrained='openai'.",
                    file=sys.stderr,
                )
                pretrained = "openai"
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()
    return model, preprocess, tokenizer


def load_transformers_clip(model_dir: str, device: str):
    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as e:
        raise SystemExit("pip install transformers") from e

    model = CLIPModel.from_pretrained(model_dir).to(device)
    processor = CLIPProcessor.from_pretrained(model_dir)
    model.eval()
    return model, processor


@torch.no_grad()
def evaluate_mappings(
    mappings: List[Dict[str, Any]],
    weights_path: Optional[str],
    model_name: str = "ViT-B-32",
    device: Optional[str] = None,
    clip_backend: str = "open_clip",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if not mappings:
        return [], {}

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    categories = list(CATEGORY_NAME_MAP.values())
    category_scores = {cat: {"clip_txt": []} for cat in categories}
    results: List[Dict[str, Any]] = []

    if clip_backend == "transformers":
        if not weights_path:
            raise SystemExit("transformers backend needs --weights (dir or pytorch_model.bin beside config.json)")
        model_dir = resolve_hf_clip_model_dir(weights_path)
        if not os.path.isfile(os.path.join(model_dir, "config.json")):
            raise SystemExit(f"no config.json in {model_dir}")
        model, processor = load_transformers_clip(model_dir, device)
        for m in tqdm(mappings):
            try:
                image = Image.open(m["output_file"]).convert("RGB")
                cap = m["caption"] if m["caption"] else "a photo"
                inputs = processor(
                    text=[cap],
                    images=image,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}
                image_feat = model.get_image_features(pixel_values=inputs["pixel_values"])
                text_feat = model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                )
                image_feat = image_feat / image_feat.norm(dim=-1, keepdim=True)
                text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
                clip_txt = (image_feat @ text_feat.T).squeeze().item()
                results.append(
                    {"category": m["category"], "idx": m["idx"], "clip_text": clip_txt}
                )
                category_scores[m["category"]]["clip_txt"].append(clip_txt)
            except Exception as e:
                print(f"Error category={m['category']} idx={m['idx']}: {e}")
    else:
        model, preprocess, tokenizer = load_openclip(model_name, weights_path, device)
        for m in tqdm(mappings):
            try:
                out_img = preprocess(Image.open(m["output_file"]).convert("RGB")).unsqueeze(0).to(device)
                cap = m["caption"] if m["caption"] else "a photo"
                text_token = tokenizer([cap]).to(device)
                image_feat = model.encode_image(out_img)
                text_feat = model.encode_text(text_token)
                image_feat /= image_feat.norm(dim=-1, keepdim=True)
                text_feat /= text_feat.norm(dim=-1, keepdim=True)
                clip_txt = (image_feat @ text_feat.T).item()
                results.append(
                    {"category": m["category"], "idx": m["idx"], "clip_text": clip_txt}
                )
                category_scores[m["category"]]["clip_txt"].append(clip_txt)
            except Exception as e:
                print(f"Error category={m['category']} idx={m['idx']}: {e}")

    summary: Dict[str, Any] = {}
    all_txt: List[float] = []
    for cat, scores in category_scores.items():
        if not scores["clip_txt"]:
            continue
        summary[cat] = {
            "clip_text": float(statistics.mean(scores["clip_txt"])),
            "count": len(scores["clip_txt"]),
        }
        all_txt.extend(scores["clip_txt"])
    if all_txt:
        summary["Overall"] = {
            "clip_text": float(statistics.mean(all_txt)),
            "count": len(all_txt),
        }
    return results, summary


def build_standard_mappings(
    standard_root: str,
    manifest_dir: str,
    method_subdir: str,
) -> List[Dict[str, Any]]:
    base = os.path.join(standard_root, method_subdir)
    mappings: List[Dict[str, Any]] = []

    for short_name, category_full in CATEGORY_NAME_MAP.items():
        json_path = os.path.join(manifest_dir, JSON_NAME_MAP[short_name])
        if not os.path.isfile(json_path):
            continue
        with open(json_path, "r", encoding="utf-8") as f:
            examples = json.load(f)
        for item in examples:
            idx = int(item["id"])
            path = None
            for stem in (f"{category_full}_{idx:04d}", f"{category_full}_{idx}"):
                for ext in (".png", ".PNG", ".jpg", ".jpeg", ".JPG", ".JPEG"):
                    cand = os.path.join(base, stem + ext)
                    if os.path.isfile(cand):
                        path = cand
                        break
                if path:
                    break
            if not path:
                continue
            mappings.append(
                {
                    "category": category_full,
                    "idx": idx,
                    "output_file": path,
                    "caption": caption_from_item(item),
                }
            )
    mappings.sort(key=lambda x: (x["category"], x["idx"]))
    return mappings


def resolve_weights_and_backend(args, eval_root: str) -> Tuple[Optional[str], str]:
    if args.hf_cache:
        hf_path = (
            os.path.abspath(args.hf_cache)
            if os.path.isabs(args.hf_cache)
            else os.path.join(eval_root, args.hf_cache)
        )
        os.makedirs(hf_path, exist_ok=True)
        os.environ["HF_HUB_CACHE"] = hf_path

    w_arg = args.weights.strip() or None
    ms_id = (args.modelscope or "").strip()

    if w_arg and os.path.isfile(w_arg):
        weights = w_arg
    elif args.use_hf_openai:
        weights = w_arg
    elif ms_id:
        weights = download_weights_modelscope(
            ms_id, eval_root, args.modelscope_cache, weights_filename=args.modelscope_file
        )
    elif w_arg:
        weights = w_arg
    else:
        weights = None

    if weights and not os.path.isabs(weights):
        weights = os.path.join(eval_root, weights)

    if args.clip_backend == "auto":
        clip_backend = infer_clip_backend(weights)
    elif args.clip_backend == "transformers":
        clip_backend = "transformers"
    else:
        clip_backend = "open_clip"

    return weights, clip_backend


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CLIP-T on standard_format outputs")
    p.add_argument("--eval-root", type=str, default=SCRIPT_DIR)
    p.add_argument("--standard-root", type=str, default="method_comparison")
    p.add_argument(
        "--manifest-dir",
        type=str,
        default="TF-ICON_json",
        help="Directory containing examples_cartoon.json / painting / sketch (ids align with method_comparison names).",
    )
    p.add_argument(
        "--methods",
        type=str,
        default="all",
        help="all = every subdir under --standard-root; else comma-separated "
        "folder names or short aliases (%s)."
        % ",".join(sorted(METHOD_KEY_ALIASES.keys())),
    )
    p.add_argument("--weights", type=str, default=os.environ.get("OPEN_CLIP_WEIGHTS", ""))
    p.add_argument(
        "--clip-backend",
        type=str,
        choices=("auto", "open_clip", "transformers"),
        default=os.environ.get("CLIP_EVAL_BACKEND", "open_clip"),
        help="open_clip: pass --weights to open_clip pretrained=; auto: use transformers if HF config.json is present.",
    )
    p.add_argument("--model", type=str, default="ViT-B-32")
    p.add_argument("--hf-cache", type=str, default=None)
    p.add_argument("--use-hf-openai", action="store_true")
    p.add_argument("--modelscope", type=str, default=os.environ.get("CLIP_EVAL_MODELSCOPE", ""))
    p.add_argument("--modelscope-cache", type=str, default="modelscope_hub")
    p.add_argument("--modelscope-file", type=str, default="pytorch_model.bin")
    p.add_argument("--output-dir", type=str, default=None)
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
        f"CLIP-text: {len(method_folders)} method folder(s) under {standard_root}",
        file=sys.stderr,
    )
    for folder in method_folders:
        print(f"  - {folder}", file=sys.stderr)

    weights, clip_backend = resolve_weights_and_backend(args, eval_root)
    out_dir = args.output_dir or os.path.join(eval_root, "clip_eval_results_standard")
    os.makedirs(out_dir, exist_ok=True)

    for folder in method_folders:
        mappings = build_standard_mappings(standard_root, manifest_dir, folder)
        if not mappings:
            print(f"[{folder}] skip (no files under {standard_root}/{folder})")
            continue
        print(f"[{folder}] {len(mappings)} samples...")
        details, summary = evaluate_mappings(
            mappings, weights, model_name=args.model, clip_backend=clip_backend
        )
        safe_name = folder.replace(os.sep, "_").replace("/", "_")
        out_path = os.path.join(out_dir, f"{safe_name}_clip_standard.json")
        payload = {
            "method": folder,
            "label": folder,
            "standard_root": standard_root,
            "clip_backend": clip_backend,
            "summary": summary,
            "details": details,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"[{folder}] -> {out_path}")
        for sk, sv in summary.items():
            print(f"    {sk:16} clip_text={sv['clip_text']:.4f} n={sv['count']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
