# Lung Nodule Detection in Chest X-Ray Images (NoduloCC2026)

Deep learning pipeline for binary classification of pulmonary nodules in chest radiographs, developed for the **Machine Learning for Biomedical Image Processing (ONC0261A)** course at the **University of Turin**.

## Dataset & Problem Formulation
- **Task:** Binary image classification (`No Finding` vs. `Nodule`) under severe class imbalance (~4.46% positive samples).
- **Source:** Combined **NIH** and **LIDC** chest X-ray datasets (**63,179 images** total, 2,818 positive).
- **Splits:** Fixed challenge partitioning into **53,179** training, **5,000** validation, and **5,000** test images.

## Methodology
- **Architectures Compared:** ImageNet-pretrained Convolutional Neural Networks (`ResNet-18`, `DenseNet-121`, `EfficientNet-B0`, `EfficientNet-V2-S`) and Vision Transformers (`Swin-T`).
- **Imbalance & Regularization:** Class-weighted Binary Cross-Entropy loss, data augmentation, dropout, and learning rate scheduling with early stopping.
- **Evaluation:** Model selection based on validation AUROC/AP; decision threshold calibrated on the validation set to maximize F1-score. Primary test metrics: **AUROC**, **PR-AUC (Average Precision)**, **F1-Score**, **Precision**, and **Recall**.

## Test Set Results ($N = 5,000$)

| Model | Best Epoch | Threshold | AUROC | PR-AUC (AP) | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ResNet-18` | 14 | 0.7920 | 0.8141 | 0.3109 | 30.58% | 40.27% | 0.3477 |
| `DenseNet-121` | 8 | 0.8320 | 0.8140 | 0.3225 | 30.88% | 39.82% | 0.3478 |
| `EfficientNet-B0` | 11 | 0.8584 | **0.8235** | 0.2847 | 34.74% | **48.42%** | **0.4045** |
| `EfficientNet-V2-S` | 5 | 0.8628 | 0.8025 | **0.3351** | **38.99%** | 38.46% | 0.3872 |
| `Swin-T` *(WIP)* | - | - | - | - | - | - | - |
