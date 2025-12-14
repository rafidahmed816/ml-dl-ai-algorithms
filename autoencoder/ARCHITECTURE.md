# Autoencoder Architecture Documentation

## 🎯 Overview

This document describes the **Autoencoder** model designed for MNIST digit reconstruction and anomaly detection. The autoencoder compresses 28×28 grayscale images into a 12-dimensional latent space and reconstructs them back to the original dimensions.

---

## 📊 Model Architecture

### **Network Type**: Fully Connected Autoencoder

```
Input (28×28) → Encoder → Latent Space (12D) → Decoder → Output (28×28)
```

### **Architecture Diagram**

```
┌─────────────────────────────────────────────────────────────────┐
│                         ENCODER                                  │
├─────────────────────────────────────────────────────────────────┤
│  Input: 28×28 Flattened → 784 dimensions                        │
│                                                                   │
│  Layer 1: Linear(784 → 128)                                      │
│           ├─ ReLU Activation                                     │
│           └─ Compression Ratio: 6.1:1                            │
│                                                                   │
│  Layer 2: Linear(128 → 64)                                       │
│           ├─ ReLU Activation                                     │
│           └─ Compression Ratio: 2:1                              │
│                                                                   │
│  Layer 3: Linear(64 → 12)  [BOTTLENECK/LATENT SPACE]            │
│           ├─ ReLU Activation                                     │
│           └─ Compression Ratio: 5.3:1                            │
│                                                                   │
│  Total Compression: 784 → 12 (65.3:1 ratio)                      │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                         DECODER                                  │
├─────────────────────────────────────────────────────────────────┤
│  Input: 12-dimensional latent vector                             │
│                                                                   │
│  Layer 1: Linear(12 → 64)                                        │
│           └─ ReLU Activation                                     │
│                                                                   │
│  Layer 2: Linear(64 → 128)                                       │
│           └─ ReLU Activation                                     │
│                                                                   │
│  Layer 3: Linear(128 → 784)                                      │
│           └─ Tanh Activation (outputs in [-1, 1])                │
│                                                                   │
│  Output: Reshape(784 → 28×28) → Reconstructed Image             │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🔢 Layer-by-Layer Breakdown

### **Encoder**

| Layer | Input Dim | Output Dim | Activation | Parameters | Purpose               |
| ----- | --------- | ---------- | ---------- | ---------- | --------------------- |
| FC1   | 784       | 128        | ReLU       | 100,480    | Initial compression   |
| FC2   | 128       | 64         | ReLU       | 8,256      | Intermediate features |
| FC3   | 64        | 12         | ReLU       | 780        | Latent representation |

**Total Encoder Parameters**: 109,516

### **Decoder**

| Layer | Input Dim | Output Dim | Activation | Parameters | Purpose                |
| ----- | --------- | ---------- | ---------- | ---------- | ---------------------- |
| FC1   | 12        | 64         | ReLU       | 832        | Latent expansion       |
| FC2   | 64        | 128        | ReLU       | 8,320      | Feature reconstruction |
| FC3   | 128       | 784        | Tanh       | 100,864    | Image reconstruction   |

**Total Decoder Parameters**: 110,016

### **Total Model Parameters**: 219,532

---

## ⚙️ Hyperparameters

```python
BATCH_SIZE = 64
LEARNING_RATE = 1e-3  # 0.001
EPOCHS = 20
OPTIMIZER = Adam
LOSS_FUNCTION = MSE (Mean Squared Error)
```

### **Data Preprocessing**

- **Input**: 28×28 grayscale images
- **Normalization**: `(pixel - 0.5) / 0.5` → Range: [-1, 1]
- **Dataset**: MNIST (60,000 training, 10,000 test)

---

## 🎯 Use Cases

### **1. Image Reconstruction**

- Learns to compress and reconstruct MNIST digits
- Preserves essential features while reducing dimensionality

### **2. Anomaly Detection**

- **Principle**: Low reconstruction error for MNIST digits, high error for out-of-distribution data
- **Threshold**: 0.1 MSE loss
  - Loss < 0.1 → **Valid MNIST digit**
  - Loss > 0.1 → **Anomaly/Unknown**

### **3. Dimensionality Reduction**

- Compresses 784D images → 12D latent vectors (65× compression)
- Latent space can be used for visualization, clustering, or downstream tasks

---

## 📈 Training Process

### **Training Loop**

1. **Forward Pass**: Image → Encoder → Latent → Decoder → Reconstruction
2. **Loss Calculation**: MSE(Reconstruction, Original Image)
3. **Backpropagation**: Update encoder and decoder weights
4. **Validation**: Evaluate on test set after each epoch

### **Metrics Tracked**

- **Training Loss**: MSE on training set
- **Validation Loss**: MSE on test set
- **Best Epoch**: Epoch with lowest validation loss

### **Expected Behavior**

- Training loss should decrease consistently
- Validation loss should plateau (indicates good generalization)
- Gap between train/val loss indicates overfitting

---

## 🧪 Testing & Evaluation

### **Detection Tests**

1. **Real MNIST Digit**: Should have low reconstruction error (< 0.1)
2. **Random Noise**: Should have high reconstruction error (> 0.1)

### **Visualizations Generated**

1. `training_history.png` - Loss curves over epochs
2. `detection_results.png` - Anomaly detection comparison
3. `test_samples.png` - Reconstruction quality on 6 test samples with error maps

---

## 🚀 Performance Considerations

### **GPU Acceleration**

- Model runs on NVIDIA RTX 4050 (CUDA-enabled)
- Fallback to CPU if GPU unavailable
- Training time: ~1-2 minutes on GPU for 20 epochs

### **Memory Usage**

- Model size: ~880 KB (219K parameters × 4 bytes)
- Batch processing: 64 images at a time

---

## 🔬 Technical Details

### **Why ReLU in Encoder/Decoder?**

- Prevents vanishing gradients
- Introduces non-linearity for feature learning
- Computationally efficient

### **Why Tanh in Final Layer?**

- Outputs match normalized input range [-1, 1]
- Symmetric around zero (better for reconstruction)

### **Why MSE Loss?**

- Pixel-wise reconstruction quality
- Differentiable (enables backpropagation)
- Penalizes large errors more than small ones

---

## 📂 File Structure

```
autoencoder/
├── ae_main.py              # Main training and testing script
├── ARCHITECTURE.md         # This file
├── training_history.png    # Generated: Loss curves
├── detection_results.png   # Generated: Anomaly detection
└── test_samples.png        # Generated: Reconstruction examples
```

---

## 🛠️ Future Improvements

1. **Convolutional Autoencoder**: Use CNNs instead of fully connected layers
2. **Variational Autoencoder (VAE)**: Add probabilistic latent space
3. **Denoising Autoencoder**: Train on noisy inputs
4. **Larger Latent Space**: Experiment with 32D or 64D bottlenecks
5. **Learning Rate Scheduling**: Decay learning rate over epochs
6. **Early Stopping**: Stop training when validation loss plateaus

---

## 📚 References

- **Original Paper**: Hinton & Salakhutdinov (2006) - "Reducing the Dimensionality of Data with Neural Networks"
- **Dataset**: [MNIST Database](http://yann.lecun.com/exdb/mnist/)
- **Framework**: PyTorch 2.x

---

**Last Updated**: December 15, 2025  
**Model Version**: 1.0  
**Author**: Autoencoder for MNIST Anomaly Detection
