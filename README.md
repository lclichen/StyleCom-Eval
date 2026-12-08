# StyleCom-Eval

Official evaluation suite for **[StyleCom: Taming Style Transfer and Collage Prior for Training-Based Cross-Domain Image Composition](https://dl.acm.org/doi/10.1145/3767308.3835612)** (ACM MM 2026).

Training code, inference pipeline, and the **OpenImages-Style-600k** dataset are available in the main [StyleCom repository](https://github.com/fikry102/StyleCom).

## Metrics

StyleCom evaluates cross-domain image composition along five quantitative metrics. Let $`I_c`$ denote the generated composite, $`I_b`$ the input background, $`F`$ the foreground mask, $`M_{bg} = 1 - F`$ the background region, and $`p`$ the text prompt.

| Metric | Measures | Script | Direction |
|---|---|---|---|
| **CSD** | Style consistency between composited foreground and input background | `csd_eval.py` | ↑ |
| **CLIP-T** | Semantic alignment between composite and prompt | `clip_text_for_standard_format.py` | ↑ |
| **DINO-fg** | Structural fidelity of generated foreground to the reference object | `dino_patch_selfsim_for_standard_format.py` | ↑ |
| **SSIM-bg** | Structural preservation of the background | `bg_quality_eval.py` | ↑ |
| **LPIPS-bg** | Perceptual distance of the background | `bg_quality_eval.py` | ↓ |

- **CSD.** Cosine similarity between $L_2$-normalized style embeddings of the cropped foreground and the original background:

$$
\mathrm{CSD}(I_c, I_b, F) = e_g^\top e_b = \cos(e_g, e_b).
$$

- **CLIP-T.** Cosine similarity between CLIP image and text embeddings:

$$
\frac{v_I^\top v_p}{\|v_I\|_2 \, \|v_p\|_2}.
$$

- **DINO-fg.** DINOv2 patch features of the reference and generated foreground are $L_2$-normalized; the score is the cosine similarity of their patch-to-patch self-similarity matrices $S_X = \tilde X \tilde X^\top$, $S_Y = \tilde Y \tilde Y^\top$:

$$
\frac{\mathrm{vec}(S_X)^\top \mathrm{vec}(S_Y)}
{\|\mathrm{vec}(S_X)\|_2 \, \|\mathrm{vec}(S_Y)\|_2}.
$$

- **SSIM-bg.** SSIM map $S(u,v)$ averaged over the background region:

$$
\frac{\sum_{u,v} M_{bg}(u,v)\, S(u,v)}
{\sum_{u,v} M_{bg}(u,v)}.
$$

- **LPIPS-bg.** Spatial LPIPS map $L_{sp}(I_c,I_b)(u,v)$ averaged over the background region:

$$
\frac{\sum_{u,v} M_{bg}(u,v)\, L_{sp}(I_c,I_b)(u,v)}
{\sum_{u,v} M_{bg}(u,v)}.
$$

Background metrics use the complement of the foreground mask, with `--border` controlling mask erosion (default `0`).

## Repository Structure

```text
StyleCom-Eval/
├── eval_all.sh                                 # Run all five metrics (serial or parallel)
├── csd_eval.py / csd_eval.sh                   # CSD style consistency
├── clip_text_for_standard_format.py            # CLIP-T semantic alignment
├── clip_text_eval.sh                           # Shell wrapper for CLIP-T
├── dino_patch_selfsim_for_standard_format.py   # DINO-fg patch self-similarity
├── bg_quality_eval.py / bg_quality_eval.sh     # SSIM-bg and LPIPS-bg
├── standard_format.py                          # Optional helper to normalize baseline outputs
├── CSD/                                        # Minimal CSD ViT-L model definitions
├── TF-ICON_json/                               # Split manifests (Cartoon, Painting, Sketch)
├── scripts/
│   ├── download_clip.sh                        # Download CLIP ViT-B/32 weights (ModelScope)
│   ├── download_csd.sh                         # Download CSD-ViT-L weights (ModelScope)
│   └── regenerate_mask_bg_fg.py                # Regenerate mask_bg_fg_fix.png from TF-ICON masks
├── requirements.txt
├── LICENSE
├── TF-ICON Test Benchmark/                     # (git-ignored) Benchmark data placed during setup
├── method_comparison/                          # (git-ignored) Per-method generated images
├── checkpoints/                                # (git-ignored) CSD-ViT-L and DINOv2 weights
└── modelscope_hub/                             # (git-ignored) CLIP weights from ModelScope
```

## Installation

```bash
conda create -n stylecom-eval python=3.10 -y
conda activate stylecom-eval

pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
```

## Preparation

### 1. Benchmark Data

Evaluated on the **TF-ICON** benchmark (95 samples across `Real-Cartoon` (27), `Real-Painting` (37), and `Real-Sketch` (31)). Place the benchmark directory at `TF-ICON Test Benchmark/` matching the paths in `TF-ICON_json/examples_*.json`. If `mask_bg_fg_fix.png` is not present in each sample folder, generate it via:

```bash
python scripts/regenerate_mask_bg_fg.py --root "TF-ICON Test Benchmark"
```

Place each method's generated images under `method_comparison/<MethodName>/` using the standard flat naming `{Split}_{idx:04d}.png` (e.g., `Real-Cartoon_0000.png`). Outputs produced by `eval_tficon.py` in the main StyleCom repository already follow this flat format and can be placed directly under `method_comparison/StyleCom/`.

If you also evaluate external baselines with method-specific directory layouts, `standard_format.py` provides an optional normalization helper (adjust `METHOD_SOURCE_ROOT` in `standard_format.py` to match your local raw result folders):

```bash
python standard_format.py --eval-root . --methods tficon,tale,ours_stitch
```

### 2. Pretrained Checkpoints

Download the required model weights (or point the CLI flags to your local Hugging Face / ModelScope cache):

- **CLIP (`ViT-B/32`)**: `bash scripts/download_clip.sh` (or pass `--clip-backend open_clip` to use OpenCLIP pretrained weights)
- **CSD (`CSD-ViT-L`)**: `bash scripts/download_csd.sh` (saved under `checkpoints/CSD-ViT-L/`)
- **DINOv2 (`dinov2-base`)**: place Hugging Face `facebook/dinov2-base` weights under `checkpoints/dinov2-base`, or pass `--dino-model facebook/dinov2-base`

## Usage

Run all five metrics across every subdirectory in `method_comparison/`:

```bash
# Single-GPU / sequential execution (recommended)
SERIAL=1 NUM_GPUS=1 bash eval_all.sh

# Multi-GPU / parallel execution
bash eval_all.sh
```

Each metric can also be run standalone:

```bash
# DINO-fg
python dino_patch_selfsim_for_standard_format.py \
  --gen-mask-filename mask_bg_fg_fix.png \
  --dino-model checkpoints/dinov2-base

# CLIP-T
bash clip_text_eval.sh

# SSIM-bg & LPIPS-bg
python bg_quality_eval.py --border 0 --net alex

# CSD
NUM_GPUS=1 bash csd_eval.sh
```

Results are written to `dino_fg_patch_selfsim_fgref_genfixmask_results_standard/`, `clip_eval_results_standard/`, `bg_quality_results/`, and `csd_results/`. Samples that fail pairing or computation are excluded, and effective counts are reported alongside each score.

## Citation

If you find this work useful for your research, please consider citing our paper:

```bibtex
@inproceedings{lyu2026stylecom,
  title={StyleCom: Taming Style Transfer and Collage Prior for Training-Based Cross-Domain Image Composition},
  author={Lyu, Qiang and Yang, Tao and Wu, Kunze and Li, Yuheng and Liao, Yuanjun and Qiu, Zeyu and Shi, Haolin and Gong, Yuning and Si, Jianlou and Chen, Fangda and others},
  booktitle={Proceedings of the 34th ACM International Conference on Multimedia},
  pages={7410--7419},
  year={2026}
}
```

## Acknowledgments

This evaluation suite builds on [TF-ICON](https://github.com/Shilin-LU/TF-ICON), [CSD](https://github.com/learn2phoenix/CSD), [DINOv2](https://github.com/facebookresearch/dinov2), [CLIP](https://github.com/openai/CLIP), and [LPIPS](https://github.com/richzhang/PerceptualSimilarity).

## Star History

<a href="https://www.star-history.com/?repos=lclichen%2Fstylecom-eval&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=lclichen/stylecom-eval&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=lclichen/stylecom-eval&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=lclichen/stylecom-eval&type=date&legend=top-left" />
 </picture>
</a>
