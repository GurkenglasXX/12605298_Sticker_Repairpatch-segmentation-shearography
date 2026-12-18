# About This Project
This is a deep learning project for the VU Applied Deep Learning course. Shearographic 
tire inspection results can contain stickers and repair patches that must be identified. 
I want to build a neural network that segments these two object classes from tire 
measurement images, using both infrared (IR) and shearography (SG) images as complementary 
inputs to increase the available information.

# Assignment 1 - Initiate

## References
- Y. Y. Hung. Applications of digital shearography for testing of composite structures. 
  Composites Part B: Engineering 30(7), 765–773, 1999

- C. Zhang, Z. Yang, X. He, L. Deng. Deep multimodal fusion for semantic image 
  segmentation: A survey. Image and Vision Computing 105, 104042 (2021). 
  https://doi.org/10.1016/j.imavis.2020.104042

- Drygala, C., Rottmann, M., Gottschalk, H. et al. Background-foreground segmentation for 
  interior sensing in automotive industry. J.Math.Industry 12, 13 (2022). 
  https://doi.org/10.1186/s13362-022-00128-9

## Decision of a topic and project type

Title: **sticker and repair-patch segmentation in tire inspection images**

Type: **bring your own data**

## Summary

### Description
Shearographic tyre inspection produces measurement images in which two types of applied objects need to be identified: stickers and repair patches. These objects need to be detected in order to obtain information for downstream algorithms. The Shearographic Measurement System produces infrared (IR) images, which provide more information for distinguishing between the objects, as well as shearography images (SG). Rather than relying on a single modality, this project combines both types of image to provide the model with more information.  

### Approach
1. **Data collection** — obtain paired IR and SG tire measurement images from 
   the industrial partner.
2. **Annotation** — manually label the IR images (richer information) into the classes 
   sticker and repair patch to create segmentation masks; the SG images are 
   used as an additional input
3. **Model training** — train two models: a U-Net on the IR images as a 
   simple baseline, and a Enhanced U-Net with IR and SG Images with hyperparameter 
   optimization as the main approach.
4. **Validation** — evaluate the trained models on a separate, held-out test set that was 
   not used during training, to assess generalization to new images.
5. **Demo Application** — implement a GUI application capable of loading an image pair and 
   displaying the predicted sticker/repair-patch masks. Models should be switchable to 
   show differences in metrics.

### Evaluation
The models are evaluated on the held-out test set using standard segmentation metrics:

- **Primary:**
  - pixel-level F1-score
  - IoU (Intersection over Union) and mIoU (mean-IoU) between predicted and manually annotated masks, 
    reported per class (sticker, repair patch)
  - Precision
  - Recall
- **Secondary:**
  - qualitative inspection of predicted masks overlaid on the input images
  - single-modality U-Net baseline vs. Enhanced U-Net with both Image types, compared on the same 
    metrics and test set, to quantify the benefit of adding the second modality

### Dataset
Paired IR and SG tire measurement images from an industrial partner. The 
dataset cannot be shared in total, but some images will be included as examples and for 
the final presentation. Classes: sticker and repair patch.

### Work breakdown structure
| 1 | Dataset collection and preparation | Hours: 22-30 |
|----------|----------|----------|
| 1.1 | Data collection, splitting and evaluation | 5-7 |
| 1.2 | Annotation tooling & guideline setup | 3-5 |
| 1.3 | Annotation of data | 10-12 |
| 1.4 | Preprocessing pipeline (resize, normalize, mask format) | 4-6 |

| 2 | Designing and Training Model | Hours: 34-44 |
|----------|----------|----------|
| 2.1 | Training pipeline setup  | 5-7 |
| 2.2 | U-Net baseline implementation (IR only) | 8-10 |
| 2.3 | Enhanced U-Net with both Image types implementation + HPO | 15-19 |
| 2.4 | Benchmarking both models on same metric/test set | 6-8 |

| 3 | Application and Presentation | Hours: 22-30 |
|----------|----------|----------|
| 3.1 | Demo app with overlay | 10-14 |
| 3.2 | Writing the final report | 4-6 |
| 3.3 | Presentation preparation | 8-10 |

| # | # | Hours |
|----------|----------|----------|
| / | Sum | 78-104 |

# Assignment 2 - Hacking

## Decision on evaluation metrics

1. **mIoU** – über die 3 Vordergrundklassen 
2. **Precision** – pro klasse
3. **Recall** – pro klasse
4. **F1 score** – pro klasse 

goal: mIoU ≥ 0,70; Precision ≥ 0,70; Recall ≥ 0,70
(since i mainly will be training a untrained U-Net with just 1000 images, the goal of just 0,7 everywhere seems appropriate) 

### Results

1. **mIoU** 

| Infrared images only | Infrared and Shearogram | 
|----------|----------|
| 0,771 | 0,776 |

2. **Precision**

| Infrared images only | Infrared and Shearogram | 
|----------|----------|
| 0,864 | 0,863 |

3. **Recall** 

| Infrared images only | Infrared and Shearogram | 
|----------|----------|
| 0,866 | 0,874 |

4. **F1 score** 

| Infrared images only | Infrared and Shearogram | 
|----------|----------|
| 0,865 | 0,868 | 

## Time per Task

since i had help from collegues i was quit quick in coding, but underestimated the time for research, data set and training!

| 2 | Designing and Training Model | Hours: 50 |
|----------|----------|----------|
| 2.0 | Data set overhaul | 8h |
| 2.1 | Training pipeline setup  | ca. 5h + research 3h |
| 2.2 | U-Net implementation | ca. 4h + research 4h |
| 2.3 | Enhanced U-Net with both Image types implementation | did not happen |
| 2.4 | HPO | ca. 20h + research 4h |
| 2.5 | Benchmarking and checking results on test set | 2h |

## Project

### Dependencies

Dank meiner Kollegen, habe ich auf einem Windows 11 System mit RTX4060ti trainieren können, weshalb ich die CUDA gestützte Torch version verwenden und das Training beschleunigen konnte.
Ich habe allerdings darauf geachtet das es als fallback auch auf CPU trainiert.

| Paket | Version (`uv.lock`) | Zweck |
|---|---|---|
| torch | 2.11.0+cu128 (CUDA 12.8, Index `download.pytorch.org/whl/cu128`) | U-Net, Training |
| numpy | 2.4.6 | Arrays, Maskenverarbeitung |
| pillow | 13.0.0 | Bilder laden |
| pytest (dev) | 9.2.0 | Tests |
| ruff (dev) | 0.17.6 | Linting und Formatierung |

### Projektstruktur

```
├── src/stickerpatch/
│   ├── data.py        Datenladen, Padding, Gruppen-Split, Flips (TireDataset)
│   ├── model.py       U-Net (1 oder 2 Eingangskanäle)
│   ├── loss.py        Cross-Entropy mit Klassengewichten + Dice
│   ├── metrics.py     Konfusionsmatrix, IoU, Precision, Recall, F1, mIoU
│   ├── train.py       Config, Trainingsschleife, Checkpoint, CSV-Log
│   ├── hpo.py         Runner für einen Ordner von Configs, Zusammenfassung als CSV
│   └── evaluate.py    Auswertung auf Val/Test, Metriken-CSV, Overlays
├── configs/           TOML-Konfiguration pro Lauf
│   ├── baseline_ir.toml, ir_sg*.toml    Baselines und Ablationen
│   └── hpo/           screening, combination, lr_fine, finals
├── tests/             pytest (Daten, Modell, Loss, Metriken, Trainings-Test auf CPU)
│   └── data_bonuspoint/   Mini-Datensatz für den Trainings-Test
├── Research References/   Literatur
├── Data/              Datensatz (nicht im Git)
├── runs/              Trainingsergebnisse (nicht im Git)
├── pyproject.toml, uv.lock    Abhängigkeiten
```

## Befehle

**tests der methoden und klassen**

- uv run python -m pytest

**regelchecks und formatierungen**

- uv run python -m ruff check .

- uv run python -m ruff format --check .

**training starten mit Zugriff auf vollen Datensatz**

- uv run python -m stickerpatch.train configs/...

**training mit beispieldaten starten**

- uv run python -m pytest tests/test_training.py