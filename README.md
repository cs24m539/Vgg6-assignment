# VGG6 on CIFAR-10 - Deep Learning Assignment

This repository contains the implementation of VGG6 neural network trained on CIFAR-10 dataset with extensive hyperparameter exploration.

## 📋 Table of Contents
- [Overview](#overview)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Reproducing Results](#reproducing-results)
- [Project Structure](#project-structure)
- [Configuration Details](#configuration-details)
- [Results](#results)

## 🔍 Overview

This project trains a VGG6 convolutional neural network on the CIFAR-10 dataset and explores the impact of:
- **Activation functions**: ReLU, Sigmoid, Tanh, SiLU, GELU
- **Optimizers**: SGD, SGD+Momentum, Nesterov SGD, Adam, AdamW, RMSprop, AdaGrad
- **Hyperparameters**: Batch size, learning rate, number of epochs

## 💻 Requirements

- Python 3.8+
- CUDA-capable GPU (recommended, but CPU works)
- ~2GB disk space for data and models

### Dependencies
```
torch>=2.0.0
torchvision>=0.15.0
wandb>=0.15.0
numpy>=1.21.0
matplotlib>=3.5.0
```

## 🚀 Installation

### Step 1: Clone the repository
```bash
git clone https://github.com/cs24m539/Vgg6-assignment.git
cd assignment1
```

### Step 2: Create virtual environment
```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Setup Weights & Biases
```bash
# Login to W&B (create free account at wandb.ai)
wandb login
```

## 🎯 Quick Start

### Train with default configuration
```bash
python train.py --batch_size 128 --epochs 100 --lr 0.01 \
                --optimizer sgd_momentum --activation relu
```

### Run hyperparameter sweep
```bash
python run_sweep.py
```

## 🔄 Reproducing Results

### Best Configuration

To reproduce the **best validation accuracy**, run:

```bash
python train.py \
    --batch_size 64 \
    --epochs 100 \
    --lr 0.001 \
    --optimizer adam \
    --activation relu \
    --seed 42 \
    --momentum 0.9 \
    --weight_decay 0.0005
```

**Expected Results:**
- Training Accuracy: ~98.986%
- Validation Accuracy: ~92.09%
- Training time: ~2-3 hours on GPU / ~10-12 hours on CPU

### Testing the Trained Model

```bash
python test.py --model_path best_model.pth
```

## 📁 Project Structure

```
assignment1/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── model.py                  # VGG6 architecture definition
├── train.py                  # Main training script
├── run_sweep.py             # W&B sweep configuration
├── test.py            		 # Model evaluation script
├── run_sweep.py        	 # Alternative sweep config
├── best_model.pth           # Trained model weights
├── data/                    # CIFAR-10 dataset (auto-downloaded)
└── wandb/                   # W&B logs and artifacts
```

## ⚙️ Configuration Details

### Activation Functions Tested
- **ReLU**: Fast, most common, no vanishing gradient for positive values
- **Sigmoid**: Smooth, outputs [0,1], can suffer from vanishing gradients
- **Tanh**: Outputs [-1,1], zero-centered, better than sigmoid
- **SiLU (Swish)**: Smooth, self-gated, used in modern architectures
- **GELU**: Smooth approximation, used in Transformers

### Optimizers Tested
- **SGD**: Basic stochastic gradient descent
- **SGD + Momentum**: Accelerates SGD with momentum term
- **Nesterov SGD**: Look-ahead momentum variant
- **Adam**: Adaptive learning rates, most popular
- **AdamW**: Adam with decoupled weight decay
- **RMSprop**: Adaptive learning rate, good for RNNs
- **AdaGrad**: Adapts learning rate per parameter

### Hyperparameters
- **Batch Size**: [64, 128, 256]
- **Learning Rate**: [0.001, 0.01, 0.1]
- **Epochs**: [50, 100, 150]
- **Weight Decay**: 5e-4
- **Momentum**: 0.9

## 📊 Results

### Best Configuration
```yaml
Activation: relu
Optimizer: adam
Batch Size: 64
Learning Rate: 0.001
Epochs: 100
Validation Accuracy: 92.09%
```

### Key Findings

**Activation Functions:**
- ReLU and GELU performed best (fastest convergence, highest accuracy)
- Sigmoid struggled due to vanishing gradients in deeper layers
- Tanh performed better than Sigmoid but worse than ReLU
- SiLU showed comparable performance to ReLU

**Optimizers:**
- Adam converged fastest with stable training
- SGD with momentum required careful tuning but achieved good results
- RMSprop showed consistent but slower convergence
- AdaGrad learning rate decayed too quickly for longer training

**Hyperparameters:**
- Larger batch sizes (128-256) provided stable training
- Learning rate 0.01 worked best with momentum-based optimizers
- 100 epochs sufficient for convergence

## 🔧 Environment Details

### Hardware
- GPU: NVIDIA GPU with CUDA support (or CPU)
- RAM: 8GB minimum
- Storage: 5GB available space

### Software Versions
```
Python: 3.8+
PyTorch: 2.0.0
CUDA: 11.8 (if using GPU)
cuDNN: 8.7.0
```

### Reproducibility
- Random seed: 42 (set in all experiments)
- Deterministic algorithms enabled
- Same data splits across all runs

## 📈 Viewing Results

### Access W&B Dashboard
1. Visit: `https://wandb.ai/udhiyashankar-student/vgg6-cifar10`
2. View parallel coordinates plot for all configurations
3. Compare training curves across experiments
4. Download plots for your report

