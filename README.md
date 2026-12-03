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
