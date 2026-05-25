# Network-in-Network (NiN) Implementation

This repository contains clean, modular PyTorch implementations of the **Network-in-Network (NiN)** architecture, introduced by Lin et al. (2013). NiN replaces traditional linear convolutional layers with non-linear micro-networks to enhance local patch abstraction, and swaps out parameter-heavy Fully Connected (FC) layers for parameter-free Global Average Pooling (GAP).

## Core Architectural Concepts

### 1. The Mlpconv Layer
Traditional convolutional layers apply a linear filter followed by a non-linear activation function:

$$f_{i,j,k} = \max(0, w_k^T x_{i,j} + b_k)$$

NiN introduces a radial shift by embedding a multi-layer perceptron (MLP) within the local receptive field to compute more complex, non-linear feature abstractions:

$$f_{i,j,k}^1 = \max(0, {w_k^1}^T x_{i,j} + b_k^1)$$

$$f_{i,j,k}^l = \max(0, {w_k^l}^T f_{i,j}^{l-1} + b_k^l)$$

In practice, this nested MLP is structurally identical to a standard convolutional layer followed by one or more **$1 \times 1$ convolutions**. This can be viewed as cross-channel parametric pooling, allowing features to interact deeply across channels before moving to the next spatial downsampling layer.

### 2. Global Average Pooling (GAP)
Instead of flattening high-dimensional feature maps into massive vector blocks for classification, GAP takes the average activation of each entire feature map channel:

$$y_k = \frac{1}{H \times W} \sum_{i=1}^{H} \sum_{j=1}^{W} A_{i,j,k}$$

* **No Overfitting:** GAP reduces the network's parameter footprint drastically, removing the primary source of overfitting in classic CNN designs.
* **Structural Cleanliness:** It explicitly maps feature channel outputs directly to category confidence scores, making the network highly interpretable.

---

## Repository Structure

* `toy_nin.py`: Minimalist single-file script for testing on FashionMNIST.
* `moderate_nin.py`: Enhanced model for CIFAR-10 with Batch Normalization and proper evaluation.
* `complex_nin.py`: Fully optimized, production-grade training pipeline featuring Automatic Mixed Precision (AMP), structured configuration, and rich logging.