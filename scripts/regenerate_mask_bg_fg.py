"""
Regenerate mask_bg_fg_fix.png from dccf_image.jpg (bbox mask) for TF-ICON folders.

Supports:
  - TF_ICON_Test_Benchmark: case dirs are pure digits ("0", "28", ...).
  - TF-ICON: case dirs are "0000 <text prompt>", ...
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from PIL import Image

_SCRIPT_DIR = Path(__file__).resolve().parent

_PREFIX_PROMPT = re.compile(r"^(\d+)\s+(.+)$")


def _list_case_dirnames(style_dir: Path, layout: str) -> list[str]:
    """Return sorted case folder names under one style directory."""
    if not style_dir.is_dir():
        return []
    names = [p.name for p in style_dir.iterdir() if p.is_dir()]

    if layout == "digit":
        digit = [d for d in names if d.isdigit()]
        digit.sort(key=lambda x: int(x))
        return digit

    if layout == "prefix_prompt":
        keyed: list[tuple[int, str]] = []
        for d in names:
            m = _PREFIX_PROMPT.match(d)
            if m:
                keyed.append((int(m.group(1)), d))
        keyed.sort(key=lambda x: x[0])
        return [d for _, d in keyed]

    raise ValueError(f"Unknown layout: {layout!r} (use 'digit' or 'prefix_prompt')")


def make_mask_from_dccf(dccf_path: Path, out_path: Path, threshold: int = 128) -> bool:
    if not dccf_path.exists():
        return False
    img = Image.open(dccf_path).convert("L")
    binary = img.point(lambda x: 255 if x > threshold else 0, mode="L")
    bbox = binary.getbbox()
    if bbox is None:
        return False
    mask = Image.new("L", binary.size, 0)
    mask.paste(255, bbox)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mask.save(out_path)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate mask_bg_fg_fix.png from dccf_image.jpg")
    parser.add_argument(
        "--root",
        type=Path,
        default=_SCRIPT_DIR.parent / "TF-ICON Test Benchmark",
        help="Dataset root containing style subfolders (default: <repo_root>/TF-ICON Test Benchmark).",
    )
    parser.add_argument(
        "--layout",
        choices=("digit", "prefix_prompt"),
        default="prefix_prompt",
        help="digit: folders named '0','1',... | prefix_prompt: '0000 prompt text...'",
    )
    parser.add_argument(
        "--styles",
        nargs="*",
        default=["Real-Cartoon", "Real-Painting", "Real-Sketch"],
        help="Style subfolders to scan.",
    )
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument(
        "--write-mask-bg-fg-jpg",
        action="store_true",
        help="Also save the same mask as mask_bg_fg.jpg (for tooling that expects that name).",
    )
    args = parser.parse_args()

    total = 0
    written_fix = 0
    written_jpg = 0
    skipped = 0

    for style in args.styles:
        style_dir = args.root / style
        if not style_dir.is_dir():
            print(f"Skip missing style dir: {style_dir}")
            continue
        for dirname in _list_case_dirnames(style_dir, args.layout):
            total += 1
            case_dir = style_dir / dirname
            dccf_path = case_dir / "dccf_image.jpg"
            out_fix = case_dir / "mask_bg_fg_fix.png"
            ok = make_mask_from_dccf(dccf_path, out_fix, threshold=args.threshold)
            if ok:
                written_fix += 1
                if args.write_mask_bg_fg_jpg:
                    jpg_path = case_dir / "mask_bg_fg.jpg"
                    Image.open(out_fix).convert("L").save(jpg_path, quality=95)
                    written_jpg += 1
            else:
                skipped += 1

    print(f"Cases scanned: {total}")
    print(f"mask_bg_fg_fix.png written: {written_fix}")
    if args.write_mask_bg_fg_jpg:
        print(f"mask_bg_fg.jpg written: {written_jpg}")
    print(f"Cases skipped (no dccf_image.jpg or empty bbox): {skipped}")


if __name__ == "__main__":
    main()
