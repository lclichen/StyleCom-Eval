#!/usr/bin/env python3
"""
Normalize raw method outputs into a unified flat naming scheme for multi-metric evaluation.

Each method is exported to its own subdirectory under the output root (default: method_comparison).
Files are copied (shutil.copy2) or symlinked (--symlink) without transcoding, preserving the
original file extension and renaming by manifest ID, e.g.:

    Real-Cartoon_0000.png
    Real-Painting_0000.jpg

TF-ICON raw outputs use a contiguous global index:
    Cartoon : 00000 ~ 00026   (27)
    Painting: 00027 ~ 00063   (37)
    Sketch  : 00064 ~ 00094   (31)

Because each split manifest starts its item IDs at 0, TF-ICON requires a category offset.

Usage:
    python standard_format.py --eval-root . --methods tficon --dry-run
    python standard_format.py --eval-root . --methods tficon
    python standard_format.py --eval-root . --methods tficon --overwrite
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Dataset / category mapping
# ---------------------------------------------------------------------------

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

OUTPUT_DIR_MAP = {
    "cartoon": "output_cartoon",
    "painting": "output_painting",
    "sketch": "output_sketch",
}

# TF-ICON raw outputs use global indices, while each manifest uses per-category local IDs.
TFICON_CATEGORY_OFFSET = {
    "Real-Cartoon": 0,
    "Real-Painting": 27,
    "Real-Sketch": 64,
}

TFICON_EXPECTED_COUNT = {
    "Real-Cartoon": 27,
    "Real-Painting": 37,
    "Real-Sketch": 31,
}

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Method configuration
# ---------------------------------------------------------------------------

# method_key -> output subdirectory name
METHOD_OUTPUT_SUBDIR: Dict[str, str] = {
    "tale": "TALE",
    "tficon": "TF-ICON",
    "aicomposer": "AIComposer",
    "aicomposer_np": "AIComposer-NP",
    "insert_anything": "Insert_Anything",
    "ours_stitch": "ours_stitch_prompt-3000step",
    "tficon_stitch_2800": "tficon_outputs_stitch-2800step",
}

# method_key -> raw source directory
METHOD_SOURCE_ROOT: Dict[str, str] = {
    "tale": "TALE results",
    "tficon": "TF-ICON_results",
    "aicomposer": "AIComposerResults",
    "aicomposer_np": "AIComposer-no-prompt",
    "insert_anything": "Insert Anything results",
    "ours_stitch": "tficon_outputs_stitch_prompt-3000step",
    "tficon_stitch_2800": "tficon_outputs_stitch-2800step",
}

DEFAULT_METHOD_KEYS = [
    "tale",
    "tficon",
    "aicomposer",
    "aicomposer_np",
    "insert_anything",
    "ours_stitch",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_category_and_case_folder(
    background_image: str,
) -> Tuple[str, str]:
    rel = background_image.replace(
        "TF-ICON Test Benchmark/", "", 1
    )
    parts = [p for p in rel.split("/") if p]

    if len(parts) < 2:
        raise ValueError(
            f"Cannot parse case folder from: {background_image}"
        )

    return parts[0], parts[1]


def folder_name_prompt_tail(name: str) -> str:
    s = re.sub(r"^\d+\s+", "", (name or "").strip())
    return " ".join(s.split()).lower()


def caption_from_item(item: Dict[str, Any]) -> str:
    t = item.get("caption") or item.get("prompt") or ""
    return t.strip() if isinstance(t, str) else ""


def _src_path(eval_root: str, rel: str) -> str:
    if os.path.isabs(rel):
        return rel
    return os.path.join(eval_root, rel)


# ---------------------------------------------------------------------------
# Resolvers
# ---------------------------------------------------------------------------

def resolve_tale(
    eval_root: str,
    src_root: str,
    item: Dict[str, Any],
    category_full: str,
    idx: int,
    short: str,
) -> Optional[str]:

    del category_full, idx, short

    root = _src_path(eval_root, src_root)

    _, case_folder = parse_category_and_case_folder(
        item["background_image"]
    )

    p = os.path.join(
        root,
        case_folder,
        "results.png",
    )

    if os.path.isfile(p):
        return p

    target = folder_name_prompt_tail(case_folder)

    if not target:
        return None

    try:
        entries = os.listdir(root)
    except OSError:
        return None

    for entry in entries:

        if folder_name_prompt_tail(entry) != target:
            continue

        cand = os.path.join(
            root,
            entry,
            "results.png",
        )

        if os.path.isfile(cand):
            return cand

    return None


def resolve_tficon(
    eval_root: str,
    src_root: str,
    item: Dict[str, Any],
    category_full: str,
    idx: int,
    short: str,
) -> Optional[str]:
    """
    TF-ICON raw outputs use contiguous global indices:

        Cartoon : 00000 ~ 00026
        Painting: 00027 ~ 00063
        Sketch  : 00064 ~ 00094

    Each split manifest starts item["id"] at 0, so:
        global_idx = category_offset + local_idx
    """

    del item, short

    root = _src_path(eval_root, src_root)

    if category_full not in TFICON_CATEGORY_OFFSET:
        print(
            f"[tficon] unknown category: {category_full}",
            file=sys.stderr,
        )
        return None

    local_idx = idx

    expected_count = TFICON_EXPECTED_COUNT[category_full]

    if local_idx < 0 or local_idx >= expected_count:
        print(
            f"[tficon] invalid local id: "
            f"category={category_full}, "
            f"id={local_idx}, "
            f"expected range=0..{expected_count - 1}",
            file=sys.stderr,
        )
        return None

    global_idx = (
        TFICON_CATEGORY_OFFSET[category_full]
        + local_idx
    )

    pattern = os.path.join(
        root,
        f"{global_idx:05d}_*.png",
    )

    matches = sorted(glob.glob(pattern))

    if len(matches) == 0:
        print(
            f"[tficon] missing: "
            f"{category_full} "
            f"local={local_idx:04d} "
            f"global={global_idx:05d} "
            f"pattern={pattern}",
            file=sys.stderr,
        )
        return None

    if len(matches) > 1:
        print(
            f"[tficon] WARNING: multiple matches for "
            f"{category_full} "
            f"local={local_idx:04d} "
            f"global={global_idx:05d}:",
            file=sys.stderr,
        )

        for m in matches:
            print(
                f"    {m}",
                file=sys.stderr,
            )

        print(
            f"    use: {matches[0]}",
            file=sys.stderr,
        )

    return matches[0]


def resolve_aicomposer_like(
    eval_root: str,
    src_root: str,
    item: Dict[str, Any],
    category_full: str,
    idx: int,
    short: str,
) -> Optional[str]:

    del item, category_full

    root = _src_path(eval_root, src_root)

    out_dir = OUTPUT_DIR_MAP.get(short)

    if not out_dir:
        return None

    p = os.path.join(
        root,
        out_dir,
        f"{idx}.png",
    )

    return p if os.path.isfile(p) else None


def resolve_insert_anything(
    eval_root: str,
    src_root: str,
    item: Dict[str, Any],
    category_full: str,
    idx: int,
    short: str,
) -> Optional[str]:

    del idx, short

    root = _src_path(eval_root, src_root)

    _, case_folder = parse_category_and_case_folder(
        item["background_image"]
    )

    cat_root = os.path.join(
        root,
        category_full,
    )

    for name in (
        "result_seed666.png",
        "result_seed666.jpg",
        "result_seed666.jpeg",
    ):
        p = os.path.join(
            cat_root,
            case_folder,
            name,
        )

        if os.path.isfile(p):
            return p

    target = folder_name_prompt_tail(case_folder)

    if not target:
        return None

    try:
        entries = os.listdir(cat_root)
    except OSError:
        return None

    for entry in entries:

        if folder_name_prompt_tail(entry) != target:
            continue

        for name in (
            "result_seed666.png",
            "result_seed666.jpg",
            "result_seed666.jpeg",
        ):
            cand = os.path.join(
                cat_root,
                entry,
                name,
            )

            if os.path.isfile(cand):
                return cand

    return None


def resolve_ours_stitch(
    eval_root: str,
    src_root: str,
    item: Dict[str, Any],
    category_full: str,
    idx: int,
    short: str,
) -> Optional[str]:

    del item, short

    root = _src_path(eval_root, src_root)

    stems = (
        f"{category_full}_{idx:04d}",
        f"{category_full}_{idx}",
    )

    for stem in stems:

        for ext in (
            ".jpg",
            ".jpeg",
            ".png",
        ):
            p = os.path.join(
                root,
                f"{stem}_composed{ext}",
            )

            if os.path.isfile(p):
                return p

        for ext in (
            ".jpg",
            ".jpeg",
            ".png",
        ):
            p = os.path.join(
                root,
                f"{stem}{ext}",
            )

            if os.path.isfile(p):
                return p

    return None


METHOD_RESOLVER: Dict[
    str,
    Callable[..., Optional[str]]
] = {
    "tale": resolve_tale,
    "tficon": resolve_tficon,
    "aicomposer": resolve_aicomposer_like,
    "aicomposer_np": resolve_aicomposer_like,
    "insert_anything": resolve_insert_anything,
    "ours_stitch": resolve_ours_stitch,
    "tficon_stitch_2800": resolve_ours_stitch,
}


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_copy_or_link(
    src: str,
    dst: str,
    use_symlink: bool,
    overwrite: bool,
) -> bool:

    if os.path.lexists(dst) and not overwrite:
        return False

    if os.path.lexists(dst):
        os.remove(dst)

    if use_symlink:
        os.symlink(
            os.path.abspath(src),
            dst,
            target_is_directory=False,
        )
    else:
        shutil.copy2(
            src,
            dst,
        )

    return True


def iter_manifest(manifest_dir: str):

    found_any_manifest = False

    for short_name, category_full in CATEGORY_NAME_MAP.items():

        json_path = os.path.join(
            manifest_dir,
            JSON_NAME_MAP[short_name],
        )

        if not os.path.isfile(json_path):
            print(
                f"[manifest] missing: {json_path}",
                file=sys.stderr,
            )
            continue

        found_any_manifest = True

        with open(
            json_path,
            "r",
            encoding="utf-8",
        ) as f:
            examples = json.load(f)

        print(
            f"[manifest] {category_full}: "
            f"{len(examples)} examples "
            f"({json_path})"
        )

        for item in examples:
            yield (
                short_name,
                category_full,
                item,
            )

    if not found_any_manifest:
        raise FileNotFoundError(
            f"No manifest JSON found in: {manifest_dir}"
        )


def run_export(
    eval_root: str,
    out_root: str,
    manifest_dir: str,
    method_keys: List[str],
    use_symlink: bool,
    overwrite: bool,
    dry_run: bool,
) -> Dict[str, Dict[str, int]]:

    eval_root = os.path.abspath(eval_root)
    out_root = os.path.abspath(out_root)

    if not os.path.isabs(manifest_dir):
        manifest_dir = os.path.join(
            eval_root,
            manifest_dir,
        )

    print(f"eval_root    : {eval_root}")
    print(f"out_root     : {out_root}")
    print(f"manifest_dir : {manifest_dir}")
    print()

    stats: Dict[str, Dict[str, int]] = {}

    for key in method_keys:

        if key not in METHOD_OUTPUT_SUBDIR:
            print(
                f"Unknown method key: {key}",
                file=sys.stderr,
            )
            continue

        subdir = METHOD_OUTPUT_SUBDIR[key]
        src_rel = METHOD_SOURCE_ROOT[key]
        resolver = METHOD_RESOLVER[key]

        source_dir = _src_path(
            eval_root,
            src_rel,
        )

        dest_dir = os.path.join(
            out_root,
            subdir,
        )

        print(
            f"[{key}] source: {source_dir}"
        )
        print(
            f"[{key}] output: {dest_dir}"
        )

        if not dry_run:
            os.makedirs(
                dest_dir,
                exist_ok=True,
            )

        n_ok = 0
        n_skip = 0
        n_miss = 0

        seen_sources: Dict[str, str] = {}

        for (
            short_name,
            category_full,
            item,
        ) in iter_manifest(manifest_dir):

            idx = int(item["id"])

            src = resolver(
                eval_root,
                src_rel,
                item,
                category_full,
                idx,
                short_name,
            )

            if not src:
                n_miss += 1
                continue

            ext = (
                os.path.splitext(src)[1]
                or ".png"
            )

            dst_name = (
                f"{category_full}_"
                f"{idx:04d}"
                f"{ext}"
            )

            dst = os.path.join(
                dest_dir,
                dst_name,
            )

            # Warn if the same source file is mapped to multiple outputs
            src_abs = os.path.abspath(src)

            if src_abs in seen_sources:
                print(
                    f"[WARNING] source reused:\n"
                    f"  source : {src_abs}\n"
                    f"  before : {seen_sources[src_abs]}\n"
                    f"  now    : {dst_name}",
                    file=sys.stderr,
                )
            else:
                seen_sources[src_abs] = dst_name

            if dry_run:
                print(
                    f"[dry-run] "
                    f"{src_abs} "
                    f"-> {dst_name}"
                )
                n_ok += 1
                continue

            try:
                if export_copy_or_link(
                    src,
                    dst,
                    use_symlink,
                    overwrite,
                ):
                    n_ok += 1
                else:
                    n_skip += 1

            except Exception as e:
                print(
                    f"[{key}] fail "
                    f"{dst_name}: {e}",
                    file=sys.stderr,
                )
                n_miss += 1

        stats[key] = {
            "exported": n_ok,
            "skipped_existing": n_skip,
            "missing_source": n_miss,
        }

        print()
        print(
            f"[{key}] -> {subdir}/ "
            f" exported={n_ok} "
            f"skipped={n_skip} "
            f"missing_src={n_miss}"
            + (
                " (dry-run)"
                if dry_run
                else ""
            )
        )
        print()

    # Write index file
    index_path = os.path.join(
        out_root,
        "standard_format_index.json",
    )

    if not dry_run:

        index = {
            "eval_root": eval_root,
            "manifest_dir": manifest_dir,
            "naming": (
                "{Real-Cartoon|Real-Painting|"
                "Real-Sketch}_{idx:04d}"
                "<source extension>"
            ),
            "note": (
                "Original bytes preserved "
                "(copy2 or symlink); no transcoding."
            ),
            "tficon_category_offset": (
                TFICON_CATEGORY_OFFSET
            ),
            "methods": {
                k: METHOD_OUTPUT_SUBDIR[k]
                for k in method_keys
                if k in METHOD_OUTPUT_SUBDIR
            },
        }

        os.makedirs(
            out_root,
            exist_ok=True,
        )

        with open(
            index_path,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                index,
                f,
                indent=2,
                ensure_ascii=False,
            )

        print(
            f"Wrote {index_path}"
        )

    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(
    argv: Optional[List[str]] = None,
) -> argparse.Namespace:

    p = argparse.ArgumentParser(
        description=(
            "Normalize method outputs "
            "under method_comparison/"
        )
    )

    p.add_argument(
        "--eval-root",
        type=str,
        default=SCRIPT_DIR,
    )

    p.add_argument(
        "--out",
        type=str,
        default="method_comparison",
        help=(
            "Output root "
            "(relative to eval-root unless absolute)"
        ),
    )

    p.add_argument(
        "--manifest-dir",
        type=str,
        default="TF-ICON_json",
        help=(
            "Directory containing "
            "examples_cartoon.json, "
            "examples_painting.json, "
            "examples_sketch.json"
        ),
    )

    p.add_argument(
        "--methods",
        type=str,
        default=",".join(
            DEFAULT_METHOD_KEYS
        ),
        help=(
            "Comma-separated method keys"
        ),
    )

    p.add_argument(
        "--symlink",
        action="store_true",
        help=(
            "Use symlink instead of copy"
        ),
    )

    p.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Overwrite existing normalized files"
        ),
    )

    p.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Only check mapping; "
            "do not write files"
        ),
    )

    return p.parse_args(argv)


def main(
    argv: Optional[List[str]] = None,
) -> int:

    args = parse_args(argv)

    eval_root = os.path.abspath(
        args.eval_root
    )

    if os.path.isabs(args.out):
        out_root = args.out
    else:
        out_root = os.path.join(
            eval_root,
            args.out,
        )

    keys = [
        k.strip()
        for k in args.methods.split(",")
        if k.strip()
    ]

    for k in keys:

        if k not in METHOD_OUTPUT_SUBDIR:
            print(
                f"Invalid --methods key: {k}",
                file=sys.stderr,
            )
            print(
                f"Valid: "
                f"{list(METHOD_OUTPUT_SUBDIR.keys())}",
                file=sys.stderr,
            )
            return 1

    run_export(
        eval_root=eval_root,
        out_root=out_root,
        manifest_dir=args.manifest_dir,
        method_keys=keys,
        use_symlink=args.symlink,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())