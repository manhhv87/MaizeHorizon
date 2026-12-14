# Maize seedling detection range from a forward-looking camera

Code and labels for the paper

> **Maize seedling detection range from a forward-looking camera: minimum labelled plant size, labelling resolution and test-time input resolution**
> Manh V. Hoang, Nam Do, Hanh T. Bui and Thang M. Pham. Manuscript submitted to *Smart Agricultural Technology*.

The code trains every detector of the study, runs inference, scores the detections and writes the output tables listed below from the released frames and labels. The isotonic contrasts and the recovered shares of the paper are computed from these tables by a script that is not part of this release, as described in Sections 2.5 and 2.6 and Supplementary Section S4 of the paper.

## Contents

| Path | What it holds |
|---|---|
| `code/mt/` | The Python package: training label sets (arms), YOLO training data, training, inference, scoring and statistics. |
| `labels/` | The labels of both annotators (one JSON record per image and labelling task), `frames.csv` (the 58 analysed frames) and `tasks.csv` (the labelling tasks). |
| `config/` | Per-frame camera geometry (`frames_geom.csv`), fitted crop-row lines (`frames_rows.json`) and the field variables (`field_variables.csv`). |
| `requirements.txt` | The package versions used for the paper. |
| `LICENSE`, `LICENSE-CC-BY-4.0.txt`, `CITATION.cff` | The licence texts (see Licence) and the citation metadata. |

The frames are not stored in this repository. They are archived on Zenodo with a copy of this release (https://doi.org/10.5281/zenodo.25200132):

| File | Content |
|---|---|
| `T_frames_8K.zip` | The 34 frames of campaign T (seven fields), 7680 × 4320 px PNG, decoded from the 8K video. |
| `W_frames_1080p.zip` | The 24 frames of campaign W (three fields), 1920 × 1080 px PNG. |

Each frame is named by its identifier, e.g. `T_A_r1a_f00642.png`: campaign `T`, field `A`, pass `r1a`, frame 642 of the video.

## Set-up

1. Python 3.10 and the packages of `requirements.txt` (install the CUDA build of PyTorch that matches your GPU).
2. Download both frame archives from the Zenodo record and unzip them into `frames/` at the repository root, so that the frames are `frames/<image_id>.png`. `SHA256SUMS.txt` of the record gives their checksums.
3. Put the COCO-pretrained `yolo11s.pt` of Ultralytics (assets release v8.4.0; sha256 `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`) in `weights/yolo11s.pt`.

Other locations can be given with the environment variables `MT_LABELS`, `MT_CONFIG`, `MT_FRAMES`, `MT_WEIGHTS`, `MT_RUNS_ROOT` and `MT_RESULTS` (see `code/mt/paths.py`).

## Reproducing the results

```bash
cd code
python -m mt.run_all      # training data, training and inference of the 750 runs (GPU); resumable
python -m mt.score_run    # scoring and statistics of every run -> results/
```

`mt.run_all` trains 630 T runs (18 arms × 7 held-out fields × 5 seeds) and 120 W runs (8 arms × 3 held-out fields × 5 seeds), each in its own process, and skips the runs that are done; `--campaign`, `--arm`, `--fold` and `--seed` select a subset, and `--list` shows what is done. Training took about 14 min per T run and 4 min per W run on one NVIDIA GeForce RTX 5060 Ti (16 GB), about 160 GPU hours in all. Each run is written to `runs/<run_id>/`: `data/` (images and YOLO labels, class 1 = ignore boxes), `train/` (Ultralytics outputs, `weights/last.pt`) and `pred/<pass>/<image_id>.npy` (detections in native pixels: x1, y1, x2, y2, score).

`mt.score_run` scores 2250 cells (750 runs × the 1× input and the two size-gated 2× inputs) and writes `results/`:

| File | Content |
|---|---|
| `T/`, `W/` `fits_theta.csv.gz`, `fits_z.csv.gz` | Every detection fit of every cell, against plant size θ and against distance. |
| `T/`, `W/` `unit_values.csv` | Per held-out field: the mean over seeds of each reading, with its bound type. |
| `T/`, `W/` `fp_star.json` | FP*, the false positives per frame that set the operating points. |
| `T/negative_controls.csv`, `T/control_recalls.csv` | The negative controls. |
| `tables/decisions.csv` | The outcome of the four tests (P1–P4). |
| `tables/estimands.csv` | Every contrast between arms, per reading and matcher. |
| `tables/e2.csv` | Dose–response: the slope b, θ50 relative to the label floor and the knee. |
| `tables/routes.csv` | Z50 and Z90 (m) per labelling route. |
| `tables/annot_2x2.csv`, `self_theta.csv`, `annotator_ratio.csv`, `depth_reffree.csv`, `decomposition.csv`, `d1920_diag.csv` | The annotator comparison and the D_1920 diagnostics. |
| `tables/agro_counts_summary.csv`, `agro_recall_small.csv`, `agro_fp_units.csv`, `agro_fp_summary.csv` | Hill counts, recall of small near plants and false positives per 10 m of row. |
| `tables/bins_recall.csv`, `tables/bins_ap50.csv` | Recall and AP50 per plant-size bin. |
| `tables/w_claims.csv`, `tables/per_field.csv` | The W campaign check and the per-field table. |

Building the training data and scoring are deterministic. GPU training is reproducible only on the same hardware and software, so retrained detectors, and the numbers computed from them, can differ slightly from those of the paper.

## Labels

`labels/<annotator>/<task>/<image_id>.json` holds the labels of one image in one labelling task. Annotator A labelled the 34 T frames at 8K in five rounds (`A03_vong1` … `A07_vong5`), the seven comparison frames at 1920 px (`A02_anh_nho`) and the W frames at 1080p (`A08_nam2025_1`, `A09_nam2025_2`). Annotator B labelled the T frames at 1920 px (`B02_vong1` … `B06_vong5`) and the comparison frames at 8K (`B09_anh_8k`). (In the task names, `vong` = round, `anh_nho` = small image, `anh_8k` = 8K image and `nam2025` = year 2025.) `A05_vong3/first_submission/` holds that task's records as first submitted, which the annotator comparison uses; in every other task they equal the final records.

Fields of a record:

| Field | Meaning |
|---|---|
| `image_id`, `annotator`, `task` | Frame, annotator (A or B) and labelling task. |
| `kind`, `export_size`, `native_size`, `scale` | Image the labels were drawn on (`native` or `1920`), its size, the native frame size and the factor from label to native pixels (4 for 1920-px labels of T). |
| `f_px` | Focal length of the native frame in pixels. |
| `marks` | One entry per plant: `base` and `top` (the two clicks, native pixels), `h_px` (their distance), `box` (the derived box), `theta_mrad` (angular plant size), `border` (mark at the image edge), `hai_cay` (hill of two or more plants), `in_band` (inside the far band). |
| `bo_qua` | Skip boxes (regions left unlabelled), native pixels `[x1, y1, x2, y2]`. |
| `band` | Far edge of the labelled band, by strips (16 and 32 strips; the analyses use 16), with its polygon. |

`labels/frames.csv` lists the frames: `image_id`, `campaign` (T or W), `unit` (field or pass group), `video`, `frame`, `codec`, `role` (`dataset`, or `comparison` for the seven T frames labelled by both annotators at both resolutions), `f_px`, `width`, `height`. `labels/tasks.csv` lists the tasks with their annotator, resolution and images.

## Camera height and lengths in metres

The code writes lengths in metres for camera heights of 0.85 m (campaign T) and 0.45 m (campaign W) (`H_M` in `code/mt/geom.py`, column `h_m` of `config/frames_geom.csv`), and its length thresholds in metres (for example `NEAR_SMALL_M` and `MIN_CELL_M` in `code/mt/agro.py`) refer to these heights. The camera was 0.65 m above the ground in both campaigns. To obtain the values of the paper, multiply lengths by 0.65/0.85 = 0.7647 (T) or 0.65/0.45 = 1.4444 (W), and divide rates per length of row (false positives per 10 m, hill-count MAE per 5 m) by the same factor. Plant sizes in mrad, θ50, ratios, shares, counts and test outcomes do not depend on the camera height.

## Licence

The code (`code/`) is licensed under the GNU Affero General Public License v3.0 (`LICENSE`), the licence of Ultralytics YOLO, on which it builds. The labels, the configuration files (`labels/`, `config/`) and the frames are licensed under the Creative Commons Attribution 4.0 International licence (`LICENSE-CC-BY-4.0.txt`).

## Citation

Please cite the article and the archived release:

- Hoang, M.V., Do, N., Bui, H.T., Pham, T.M. Maize seedling detection range from a forward-looking camera: minimum labelled plant size, labelling resolution and test-time input resolution. Manuscript submitted to *Smart Agricultural Technology*.
- Hoang, M.V., Do, N., Bui, H.T., Pham, T.M. Maize seedling detection range from a forward-looking camera: code, labels and frames, version 1.0.0. Zenodo, 2026. https://doi.org/10.5281/zenodo.25200132
