# StyleCom-Eval

Evaluation code, metrics, and benchmarking tools for **[StyleCom: Taming Style Transfer and Collage Prior for Training-Based Cross-Domain Image Composition](https://dl.acm.org/doi/10.1145/3767308.3835612)** (ACM MM 2026).

Training code, model, and the **OpenImages-Style-600k** dataset are in the [StyleCom repository](https://github.com/fikry102/StyleCom).

> 🚧 Code release coming soon.

## Metrics

StyleCom evaluates cross-domain image composition along five metrics. $I_c$ is the generated composite, $I_b$ the input background, $F$ the foreground mask, $M_{bg} = 1 - F$ the background region, and $p$ the text prompt.

| Metric | Measures | Direction |
|---|---|---|
| **CSD** | Style consistency between composited foreground and input background | ↑ |
| **CLIP-T** | Semantic alignment between composite and prompt | ↑ |
| **DINO-fg** | Structural fidelity of generated foreground to the reference object | ↑ |
| **SSIM-bg** | Structural preservation of the background | ↑ |
| **LPIPS-bg** | Perceptual distance of the background | ↓ |

**CSD.** Cosine similarity between L2-normalized style embeddings of the cropped foreground and the original background:

$$
\mathrm{CSD}(I_c, I_b, F) = e_g^\top e_b = \cos(e_g, e_b).
$$

**CLIP-T.** Cosine similarity between CLIP image and text embeddings:

$$
\frac{v_I^\top v_p}{\|v_I\|_2 \, \|v_p\|_2}.
$$

**DINO-fg.** DINOv2 patch features of the reference and generated foreground are L2-normalized; the score is the cosine similarity of their patch-to-patch self-similarity matrices $S_X = \tilde X \tilde X^\top$, $S_Y = \tilde Y \tilde Y^\top$:

$$
\frac{\mathrm{vec}(S_X)^\top \mathrm{vec}(S_Y)}
{\|\mathrm{vec}(S_X)\|_2 \, \|\mathrm{vec}(S_Y)\|_2}.
$$

**SSIM-bg.** SSIM map $S(u,v)$ averaged over the background region:

$$
\frac{\sum_{u,v} M_{bg}(u,v)\, S(u,v)}
{\sum_{u,v} M_{bg}(u,v)}.
$$

**LPIPS-bg.** Spatial LPIPS map $L_{sp}(I_c,I_b)(u,v)$ averaged over the background region:

$$
\frac{\sum_{u,v} M_{bg}(u,v)\, L_{sp}(I_c,I_b)(u,v)}
{\sum_{u,v} M_{bg}(u,v)}.
$$

Background metrics use the complement of the foreground mask, with `--border` controlling mask erosion (default `0`).

## Benchmark

Evaluated on the TF-ICON benchmark: 95 samples across Real-Cartoon (27), Real-Painting (37), and Real-Sketch (31) splits, each with a foreground reference, background, and text prompt. Samples that fail pairing or computation are excluded, so effective counts are reported alongside each score.

## Usage

```bash
pip install torch torchvision transformers lpips scikit-image opencv-python pillow
SERIAL=1 bash eval_all.sh        # DINO-fg, CLIP-T, SSIM-bg / LPIPS-bg, CSD
```

Each task can also be run standalone via `csd_eval.py`, `clip_text_for_standard_format.py`, `dino_patch_selfsim_for_standard_format.py`, and `bg_quality_eval.py`. Results are written to per-script `*_results*` directories.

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
