# Vehicle detection in drone video

A vehicle detector under 500k parameters, trained on four drone clips and scored separately at 0–200 m and 200–400 m.

### Pipeline
Each step reads the latest version of its inputs and writes a new numbered version, so nothing is overwritten.

| # | Step | Script | Config | Output |
|---|---|---|---|---|
| 1 | Extract frames | `extract_frames.py` | `extract.json` | `data/frames/vN` |
| 2 | Auto-label with two large models | `autolabel.py` | `autolabel.json` | `data/labels/vN` |
| 3 | Correct labels from neighbouring frames | `refine_labels.py` | `refine.json` | `data/labels/vN+1` |
| 4 | Estimate distance bands | `estimate_distance.py` | `distance.json` | `data/distances/vN` |
| 5 | Build the tiled dataset and train | `train.py` | `train.json` | `data/dataset/vN`, `runs/<name>` |
| 6 | Tune thresholds and evaluate | `evaluate.py` | `evaluate.json` | `runs/<name>/eval_<split>` |

### How to run
You need Python 3.11, ffmpeg on PATH and an NVIDIA GPU.

```
python -m pip install -r requirements.txt

python scripts/extract_frames.py --config configs/extract.json
python scripts/autolabel.py
python scripts/refine_labels.py
python scripts/estimate_distance.py
python scripts/train.py
python scripts/evaluate.py --run-dir runs/<name> --tune
python scripts/evaluate.py --run-dir runs/<name> --config configs/evaluate_eval.json
```

- `train.py` builds a new dataset only when the data or settings changed; give every run a new `"name"` in `train.json`.
- `--tune` picks the thresholds on validation; the last command scores the eval clips with them.
- `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db` shows all runs; `register_models.py` registers the architectures; `draw_labels.py` draws labels on frames.

### Rules of the brief
| Rule | How it is met |
|---|---|
| Eval clips out of decisions | Checkpoint, thresholds and training length are all chosen on validation |
| Labels from a model, then corrected | Auto-labels, corrected automatically from neighbouring frames (counts under Labels) |
| No aerial datasets | The detector trains from scratch; labeling models use COCO and web weights |
| Both bands have data | `eval2` adds 200–400 m vehicles (see Data) |
| Under 500k parameters | 370,156 (267,940 as shipped, without the training-only head) |

#### All of it runs on one laptop: 32 GB RAM, 8 GB GPU.
#### Used only clips from the task
### Data
- Clips: `train_1`–`train_4` for training, `eval` and `eval2` for the final test.
- `eval` has no vehicles at 200–400 m, so `eval2` was made from `train_1` with `augment.py` (frames 288–575, centre crop, mirrored, rotated 90°, warmer). It shares scenes with training.
- `train_3` is cut at 13 s, where the camera tilts to the sky.
- Validation is the last 15% of each training clip (13 s in all), with a 1 s gap before it.
- All frames are extracted at 10 fps, so labels can be corrected over time and time-based metrics measured; training keeps every second frame (5 fps).
- Frames are scaled to a 1920 px long side and cut into 640 px tiles with 20% overlap; a label stays in a tile if at least half of it is visible and it is at least 3 px.
- Training set: 356 frames, 2,848 tiles, 31,362 boxes (12,441 at 0–200 m, 18,921 farther). Validation: 133 frames, 13,758 boxes.
- Every version records its settings and sources in `info.json`. Plain folders were enough; Label Studio and similar tools were too heavy.

### Labels
- RT-DETR-X and OWLv2 run on overlapping tiles plus the whole frame (2× upscaled for low-resolution clips); Weighted Boxes Fusion merges them.
- A box is accepted when both models find it or its fused score is at least 0.3; the rest stay as candidates.
- Correction from neighbouring frames: fix sudden size jumps, fill gaps up to 0.3 s (with a candidate box or an interpolated one), remove lone boxes.
- Counts: 37,321 boxes auto-accepted in 1,285 frames; correction added 4,031, removed 23, fixed 224.
- Re-extracted frames that are unchanged keep their labels.

### Distance bands
- Pinhole camera model on the box's longer side: 73° field of view across the long side, 4.5 m car length.
- Two bands: under 200 m, and 200 m or more (beyond 400 m counts as 200–400 m).
- Box size misjudges motorbikes, buses and tilted views.

### Training
- YOLO26-based; `yolo26_p34` (P3/P4 levels only) beat `yolo26_tiny` on equal data.
- From scratch, 100 epochs, best checkpoint on validation.
- Left-right and up-down flips plus 90° rotations (all 8 orientations); mosaic zoom limited to ±20% so far vehicles stay above about 12 px.
- Runs are tracked in MLflow (local SQLite); each architecture is a registered model.

### Evaluation
- Same scaling and tiling as training; a detection counts at IoU 0.5 or more.
- Each band has its own confidence threshold, the best F1 on validation (`--tune`).
- A labelled vehicle counts in its own band; a false detection in the band of its own size.
- False alarms per minute: the brief's formula (FP × 60 / N_frames), plus persistent false objects counted once.
- Time to first detection: labelled vehicles are followed across frames, from first appearance to first detection.

### Results
Final detector: `runs/yolo26_p34_5fps_refined/weights/best.pt`, thresholds 0.30 (0–200 m) and 0.34 (200–400 m). Measured once on the eval clips: 402 frames, 40 s of video.

| Metric | 0–200 m | 200–400 m |
|---|---|---|
| Labelled vehicle boxes | 848 | 1,379 |
| Detection rate | 0.689 | 0.820 |
| Precision | 0.346 | 0.626 |
| False alarms / min (FP × 60 / N_frames) | 164.5 | 100.9 |
| False objects per minute of video | 307.4 | 299.9 |
| Time to first detection, mean (median) | 0.01 s (0 s) | 0.13 s (0 s) |
| Vehicles detected / tracked | 16 / 21 | 53 / 65 |
| mAP@0.5 | 0.305 | 0.739 |

![eval](result_images/eval_random_frames.png)
![eval2](result_images/eval2_random_frames.png)

#### Why results on 0-200 are so bad
- **0–200 m is almost all `eval`, 200–400 m is all `eval2`.**
- **Far band holds up** (mAP 0.74), but `eval2` comes from `train_1`, so it is optimistic.
- **Near band is weak** (precision 0.35, mAP 0.31). `eval` is a low, top-down street view with vehicles far larger than in training: the detector fires on signs, bins and roofs and splits large vehicles. Validation is much better (mAP 0.83 / 0.64).
- **Strange looking vehicles for models:** `eval` vehicles are about 8× larger than in training. Roadside objects of 40–110 px (signs, grates, umbrellas, roofs) look like the nearest training vehicles: 70% of false alarms have no vehicle nearby, and they score as high as real hits, so a higher threshold does not help.
- **Large vehicles get cut by the tiling:** neighbouring 640 px tiles overlap by only about 200 px, so a 200–300 px vehicle crossing a seam is never whole in one tile; 30% of false alarms are fragments or second boxes on labelled vehicles.
- **Could be an architectural problem:** `yolo26_p34` has no stride-32 level, the one meant for large objects. `yolo26_tiny` kept it and still did worse on `eval`, so the data gap matters more.

#### The main conclusion is simple as possible - need more unique training data

**Training runs** (validation results below):

| # | Run | What changed |
|---|---|---|
| 1 | `yolo26_tiny` | P3–P5 levels, 406,718 parameters; 2 fps frames, raw auto-labels, 60 epochs |
| 2 | `yolo26_tiny_labels_v2` | Retrained after label correction; only validation labels changed, so identical to run 1 |
| 3 | `yolo26_p34` | P3/P4 only, 370,156 parameters; ties run 1, trains faster, chosen |
| 4 | `yolo26_p34_flip_rot90` | Up-down flips and 90° rotations, 100 epochs |
| 5 | `yolo26_p34_5fps_refined` (final) | `train_3` cut; corrected training labels at 5 fps (2.5× the data); mosaic zoom ±20%; tuned thresholds |

Runs 1–4 were measured on the earlier validation set (139 frames, `train_3` uncut) at confidence 0.25; run 5 on the current 133 frames at its tuned thresholds.

![Detection rate](result_images/detection_rate.png)
![Precision](result_images/precision.png)
![False alarms per minute](result_images/fa_brief.png)
![Time to first detection](result_images/ttfd_mean_s.png)
![mAP@0.5](result_images/map50.png)

### What's next
- Review the 200–400 m errors: missed labels and wrong bands versus real model mistakes.
- Build a zoomed-in validation set from the training clips' validation frames, simulating a low view, so the fixes below are judged without looking at `eval` (rule 1).
- Add a second pass on a downscaled whole frame, so large vehicles shrink into the 20–70 px range the model knows and are never cut by tiles; on a drone, rescale frames by the known altitude instead.
- Report a detection only after 2–3 frames, cutting flickering false alarms for about 0.1 s of delay.
- Set thresholds by a false-alarm budget instead of F1.
- Add rotated, blurred and colour-shifted validation copies, so validation rewards robustness.
- Add blur, noise, compression, low-resolution and colour augmentation.
- Add more 200–400 m examples of any kind.
- Train on zoomed-in crops (2–8× upscaled), so 100–300 px vehicles exist in training.
- Bring back a stride-32 level (P5) for large vehicles, within the 500k limit.
- Add a low-altitude street clip, so the model learns to reject street furniture (signs, grates, umbrellas) that the highway clips never show.
- Estimate distance per vehicle class and with camera tilt.
- Extend validation beyond 13 s of video.
- Distil from a larger teacher model.

### AI
- AI was used mainly to automate writing: hence the readable text and the unreadable code.
- It also acted as an expert reviewer, pointing out errors and proposing solutions; most proposals were not used because of time and their small effect on the result.
