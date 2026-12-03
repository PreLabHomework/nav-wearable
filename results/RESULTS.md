# Results

All numbers were measured on the Raspberry Pi 4 B. One run per model, so treat differences of about 0.01 as noise.

## Accuracy: FP32 vs INT8, 640 vs 320

Validation on a 105-image subset of COCO val2017 scored over the 54 COCO classes that appear in it, using `ml_pipeline/evaluate_model.py`.
The INT8 models were calibrated on 225 different COCO train2017 images. F1 is the validation-selected
best-F1 at IoU 0.5 (confidence floor 0.001), not a fixed deployment threshold.

| Model | mAP50 | mAP50-95 | Precision | Recall | F1 | Inference per image (Pi) |
|---|---|---|---|---|---|---|
| FP32 640 | 0.497 | 0.360 | 0.664 | 0.433 | 0.427 | 481 ms |
| INT8 640 | 0.478 | 0.347 | 0.646 | 0.422 | 0.408 | 202 ms |
| FP32 320 | 0.382 | 0.276 | 0.719 | 0.304 | 0.331 | 119 ms |
| INT8 320 | 0.371 | 0.268 | 0.658 | 0.296 | 0.316 | 52 ms |

- INT8 versus FP32 at the same size: about 0.02 mAP50 lower at 640 and 0.01 lower at 320.
- 640 versus 320: about 0.12 mAP50 lower, mostly lost recall (small objects are missed).
- INT8 320 versus the FP32 640 baseline: 0.127 lower mAP50, about 9x faster inference, 3.5x smaller.

### The nine navigation classes (AP50)

| Class | FP32 640 | INT8 640 | FP32 320 | INT8 320 |
|---|---|---|---|---|
| person | 0.666 | 0.671 | 0.485 | 0.477 |
| chair | 0.282 | 0.251 | 0.280 | 0.269 |
| bicycle | 0.618 | 0.622 | 0.443 | 0.430 |
| car | 0.646 | 0.635 | 0.372 | 0.383 |
| dog | 0.859 | 0.850 | 0.753 | 0.746 |
| bench | 0.421 | 0.414 | 0.373 | 0.367 |
| backpack | 0.169 | 0.191 | 0.042 | 0.051 |
| traffic light | 0.679 | 0.660 | 0.412 | 0.447 |
| stop sign | 0.791 | 0.818 | 0.644 | 0.654 |
| **mean of nine** | **0.570** | **0.568** | **0.423** | **0.425** |

INT8 costs almost nothing on these nine classes. The drop at 320 px is large for every class, and backpack
and chair are the weakest at either size. Precision, recall and AP50-95 for the nine classes are in
`per_class_nine_classes.csv`, and the 54-class summary is in `summary_metrics.csv`.

### Nine-class means (precision, recall, F1, mAP)

| Model | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| FP32 640 | 0.713 | 0.502 | 0.563 | 0.570 | 0.394 |
| INT8 640 | 0.678 | 0.503 | 0.553 | 0.568 | 0.388 |
| FP32 320 | 0.698 | 0.329 | 0.430 | 0.423 | 0.291 |
| INT8 320 | 0.665 | 0.340 | 0.437 | 0.425 | 0.291 |

These are unweighted means of the nine class rows. INT8 at 640 px keeps the nine-class recall (0.503), while
INT8 at 320 px loses about 0.16 of it. That is why the demo uses INT8 at 640 px, and 320 px is the option when
frame rate matters more than recall.

### Where the detector makes mistakes

From the confusion matrices (`figures/`): person is the largest category of predictions with no matching
object, followed by car. The 320 px runs miss more cars and traffic lights than the 640 px runs. At 640 px the
normalized matrices show backpack being confused with handbag. Backpack is the weakest of the nine classes by
F1 in every run (recall 0.03 for FP32 640 and 0.08 for INT8 640); chair reaches 0.24 recall for INT8 640.
Precision, recall and F1 use the validation-selected best-F1 operating point at IoU 0.5, so the confusion
matrices (drawn with their own plot settings) will not match those CSV recall values cell for cell.

### Figures

`figures/<model>/` holds the confusion matrix (raw and normalized), the precision-recall curve, and the F1,
precision and recall curves against confidence, for each of `fp32_640`, `int8_640`, `fp32_320` and
`int8_320`. `figures/val_examples/` has three validation images per model, with the ground-truth labels
(`labels_640_batch*.jpg`, `labels_320_batch*.jpg`) next to each model's predictions.

## Latency on the Pi

Median over 35 frames of a replay video (`ml_pipeline/wearable.py`, `ml_pipeline/replay.mp4`), one run each.
Throttle flag 0x0 and 46.7 C during the runs.

| Model | Size | Inference | Capture to detections | About FPS |
|---|---|---|---|---|
| FP32 640 | 12.8 MB | 513 ms | 531 ms | 1.9 |
| INT8 640 | 3.6 MB | 198 ms | 213 ms | 4.7 |
| FP32 320 | 12.8 MB | 109 ms | 119 ms | 8.4 |
| INT8 320 | 3.6 MB | 51 ms | 61 ms | 16.5 |

The accuracy-run timings above (481, 202, 119, 52 ms) agree with these within about 10 percent.

## Full-system run

An uncontrolled 30 s hardware run (INT8 640, camera, sensor and wristband live, 20 Hz loop) produced 582
control ticks in the CSV log written by `main.py` (columns are described in `logger.py`):

| Zone | Ticks | Average distance |
|---|---|---|
| STOP | 409 | 46 cm |
| SLOW | 130 | 187 cm |
| FAST | 36 | 155 cm |
| SILENT | 7 | 397 cm |

198 ticks were paired with a detection (194 person, 4 dog) and 384 had no pairing. This is a functional
check of the whole chain, not a controlled trial.

## Files

| Path | Contents |
|---|---|
| `summary_metrics.csv` | per model: overall (54 classes) and nine-class precision, recall, F1, mAP50, mAP50-95, plus inference and detector time and estimated detector FPS, at full precision |
| `per_class_metrics_all_54.csv` | precision, recall, F1, AP50 and AP50-95 for all 54 scored classes, all four models, at full precision |
| `per_class_nine_classes.csv` | the same columns for the nine navigation classes only |
| `figures/` | confusion matrices, PR / F1 / precision / recall curves and validation examples for each model |
