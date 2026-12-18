# Emotion Meter: a CNN built from scratch for facial happiness / sadness

**Independent CNN Project** · Computer Vision (2026-2, Prof. Aziz Hasanov) · Kyungsung University
**SHARMA SUTIHAR BISHNU KUMAR** (2024791041)

A convolutional neural network, designed and trained from scratch (**no pretrained model**), that classifies 48×48 face images as **happy, neutral or sad**. A real-time webcam app turns the three probabilities into a **mood score from −100 to +100**, shown as a live emoji, a percentage and a label from *Totally Sad* to *Totally Happy*.

![Experiment comparison](results/comparison.png)

## Results (FER-2013 test set, 4,254 images, used only once per model)

| Model | Parameters | Best epoch / run | Train acc | Val acc | Train–Val gap | **Test acc** | **Test macro F1** | F1 happy / neutral / sad |
|---|---|---|---|---|---|---|---|---|
| A · baseline | 683,011 | 15 / 23 | 0.901 | 0.705 | +0.196 | 0.711 | 0.694 | 0.83 / 0.61 / 0.64 |
| B · regularized | 684,067 | 23 / 31 | 0.682 | 0.722 | −0.040 | 0.716 | 0.690 | 0.86 / 0.65 / 0.56 |
| **C · final** | 1,766,179 | 18 / 26 | 0.766 | 0.765 | +0.000 | **0.763** | **0.747** | 0.89 / 0.67 / 0.68 |

What the experiments show:

- **A (plain CNN) overfits.** Training accuracy rises to 0.90 while validation stays at about 0.70, and validation loss climbs after epoch 4.
- **B (same size + BatchNorm, Dropout, data augmentation, class weights) removes the overfitting.** Train accuracy is now below validation, because dropout and augmentation are active only during training. Accuracy barely improves, though, and B tends to call sad faces neutral (sad recall 0.47): the small network lacks capacity.
- **C (deeper: 4 blocks × 2 convolutions, 32→256 filters, plus everything from B)** gives the best result: **+5.2 points test accuracy over the baseline**, with no train–validation gap. Its validation curve is unstable in the first 8 epochs at learning rate 1e-3. It settles after ReduceLROnPlateau halves the rate (epochs 8, 12, 16, …).

Final model: [test report](results/C_final/test_report.txt) · [confusion matrix](results/C_final/confusion_matrix.png) · [training curves](results/C_final/training_curves.png) · [most confident mistakes](results/C_final/mistakes.png)

**Error analysis.** *Happy* is easiest (F1 0.89). *Neutral* and *sad* are confused most often: 295 neutral faces are predicted sad, and 347 sad faces are predicted neutral. At 48×48 the difference is small (eyebrows, mouth corners). Many of the most confident "mistakes" are visibly **mislabelled images in FER-2013**, for example clearly smiling faces labelled *neutral* or *sad*. Others are side views, hands over the face, or extreme expressions (yawning, laughing-crying) that sit between classes.

## Dataset

[FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) (Kaggle): 48×48 grayscale faces. Only the `happy`, `neutral` and `sad` folders are used.

| Split | Images | happy / neutral / sad |
|---|---|---|
| train (85% of official train, stratified, seed 42) | 14,459 | 6,133 / 4,220 / 4,106 |
| validation (15%) | 2,551 | 1,082 / 745 / 724 |
| test (official test folder, untouched) | 4,254 | 1,774 / 1,233 / 1,247 |

The validation set is used for checkpointing, the learning-rate schedule and early stopping. The test set is never used for any decision. The dataset is not included in this repo: download it and unzip it to `fer2013/train/...` and `fer2013/test/...`.

## Final architecture (`src/models.py → build_final`)

```
Input 48×48×1 (pixels 0–255)
→ data augmentation (training only: flip, ±15° rotation, zoom, shift, contrast)
→ Rescaling 1/255
→ [Conv3×3(32)  → BN → ReLU] ×2 → MaxPool 2×2 → Dropout 0.25     48 → 24
→ [Conv3×3(64)  → BN → ReLU] ×2 → MaxPool 2×2 → Dropout 0.25     24 → 12
→ [Conv3×3(128) → BN → ReLU] ×2 → MaxPool 2×2 → Dropout 0.25     12 → 6
→ [Conv3×3(256) → BN → ReLU] ×2 → MaxPool 2×2 → Dropout 0.25      6 → 3
→ Flatten (3·3·256 = 2304) → Dense 256 → BN → ReLU → Dropout 0.5
→ Dense 3 + softmax  →  [P(happy), P(neutral), P(sad)]
```

Training setup:

- Adam (lr 1e-3), batch size 64, sparse categorical cross-entropy
- class weights `total / (3 · count)` against class imbalance: happy 0.79, neutral 1.14, sad 1.17
- ModelCheckpoint on best validation accuracy
- ReduceLROnPlateau (×0.5, patience 3)
- EarlyStopping (patience 8)

Training ran on CPU only.

## Mood score (webcam app)

```
score = (P(happy) − P(sad)) × 100            # −100 … +100
≥80 Totally Happy · ≥50 Very Happy · ≥20 Slightly Happy · −20…20 Neutral
≤−20 Slightly Sad · ≤−50 Very Sad · ≤−80 Totally Sad
```

**Phone version (no install):** open **https://bishnucodes.github.io/cnn-emotion-meter/** on a phone, then press *Start camera* and fit your face in the yellow box (or use *Use a photo*). It runs the same `emotion_model.onnx` in the browser with [ONNX Runtime Web](https://onnxruntime.ai/) (MIT licence, files in `docs/vendor/`). Nothing is uploaded. Source: `docs/index.html`.

Pipeline (laptop app): webcam frame → Haar cascade face detection → grayscale crop resized to 48×48 → CNN (ONNX, run with OpenCV DNN) → probabilities smoothed over frames → emoji, label, percentage and probability bars.

## How to run

```bash
pip install -r requirements.txt
python src/data.py                      # check the split
python src/models.py                    # print the 3 architectures
python src/train.py --model A_baseline --epochs 30
python src/train.py --model B_regularized --epochs 40
python src/train.py --model C_final --epochs 40
python src/evaluate.py --model C_final  # test report, confusion matrix, mistakes
python src/compare.py                   # results/comparison.md + .png
python src/export_onnx.py               # models/emotion_model.onnx
```

Webcam demo (needs only `opencv-python<5` and `numpy`; no TensorFlow):

```bash
pip install -r app/requirements.txt
python app/emotion_app.py               # keys: Q quit · S screenshot · C camera · R results · E live test-set evaluation · H help
python app/emotion_app.py --image face.jpg
```

## Repository layout

```
src/data.py         load FER-2013 (3 classes), stratified train/val split
src/models.py       the three CNN versions (A, B, C)
src/train.py        training loop, class weights, callbacks, curves
src/evaluate.py     test metrics, confusion matrix, most-confident mistakes
src/compare.py      comparison table + plot
src/export_onnx.py  Keras → ONNX (checked against Keras output)
app/emotion_app.py  real-time webcam emotion meter
models/             final model (ONNX)
results/            logs, curves, reports for each experiment
```

## Limitations and next steps

- FER-2013 has noisy labels and low resolution. Human accuracy on the full 7-class set is only about 65%.
- Webcam results depend on lighting, head pose and the Haar face detector.
- Possible improvements:
  - relabelled data (FER+), or extra data (RAF-DB)
  - face alignment before cropping
  - test-time averaging over flipped images

## Notes

A first prototype (Keras, single model) was built on 1 Dec 2026. This repository is the cleaned-up version with three controlled experiments. I used Claude (an AI assistant) to help write the code and run the experiments. I studied every part, and I can explain the design, the training and the results.
