# Sparse Strain Field Prediction Using U-Net

This repository contains the workflow and training code for predicting physics-based strain fields (`exx`, `eyy`, `exy`) from highly sparse microscopic speckle images.

## Project Overview

The core objective is to train a Convolutional U-Net to map high-resolution speckle images (`700x2300` pixels) to three-channel structural strain values. 

A unique challenge of this dataset is **extreme sparsity**: out of 1.6 million pixels per image, only ~7,000 pixels contain valid strain data. Standard loss functions (like unmasked Mean Squared Error) fail because the network simply learns to predict zero everywhere.

## Methodology

### 1. Data Generation
The raw data is parsed and cropped using custom scripts located in the `data/` folder. The bounding boxes perfectly align the ground truth coordinates with the visual speckle TIF images. The coordinates are then converted into dense NumPy arrays (`.npy`).

### 2. Kaggle U-Net Pipeline (`kaggle_unet_strain.ipynb`)
The primary training code is contained in the `kaggle_unet_strain.ipynb` notebook, designed specifically for Kaggle's GPU environment.

Key features of the architecture include:
- **Custom Memory-Efficient Generator**: A custom `tf.keras.utils.Sequence` data generator lazily loads the massive `.tif` and `.npy` dataset from disk on a per-batch basis, preventing the Tesla T4 GPU from running out of RAM (OOM).
- **Automatic Target Scaling**: The physical strain values are extremely small ($10^{-3}$ to $10^{-4}$). The generator automatically scales the targets by `1000.0` to bring them within the `[-1.0, 1.0]` range, preventing vanishing gradients and precision underflow during Backpropagation.
- **Masked MSE Loss**: A custom `@tf.function` calculates Mean Squared Error *strictly* on the pixels where the ground truth is non-zero, ensuring the network focuses exclusively on the sparse active regions.
- **Progressive Visualization Callback**: A custom Keras callback visually renders the predicted Strain Heatmaps (using a focused bounding-box scatter plot) at the end of every epoch.

## Usage

1. Upload the `kaggle_unet_strain.ipynb` notebook to your Kaggle environment.
2. Mount your dataset containing the `images_cropped` and `gtruth_cropped_npy` folders.
3. Update the `BASE_DIR` variable in the first cell to point to your mounted Kaggle dataset path.
4. Run all cells.

*(Note: The actual data folders `data/` and `kaggle/` are excluded from this repository via `.gitignore` due to GitHub's size limits).*
