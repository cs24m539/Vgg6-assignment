"""
train.py - Complete Training Script for VGG6 on CIFAR-10
CS6886W - System Engineering for Deep Learning - Assignment 1

This script trains VGG6 model with configurable parameters and logs to W&B.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import wandb
import argparse
import os
import random
import numpy as np
from model import VGG6  # Import your VGG6 model


def set_seed(seed):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_data_loaders(batch_size=128, num_workers=2):
    """
    Prepare CIFAR-10 data loaders with proper augmentation and normalization
    
    Data Augmentation (Training):
    - RandomCrop(32, padding=4): Adds 4 pixels of padding then randomly crops 32x32
    - RandomHorizontalFlip(): Flips image horizontally with 50% probability
    
    Normalization:
    - Mean: [0.4914, 0.4822, 0.4465] - CIFAR-10 dataset mean per channel (R,G,B)
    - Std:  [0.2470, 0.2435, 0.2616] - CIFAR-10 dataset std per channel (R,G,B)
    """
    
    # CIFAR-10 normalization values
    mean = [0.4914, 0.4822, 0.4465]
    std = [0.2470, 0.2435, 0.2616]
    
    # Training transforms with data augmentation
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    # Test transforms without augmentation
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    # Load CIFAR-10 datasets
    print("Loading CIFAR-10 dataset...")
    train_dataset = torchvision.datasets.CIFAR10(
        root='./data',
        train=True,
        download=True,
        transform=train_transform
    )
    
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=test_transform
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    return train_loader, test_loader


def get_optimizer(model, optimizer_name, lr, momentum=0.9, weight_decay=5e-4):
    """
    Create optimizer based on name
    
    Available optimizers:
    - sgd: Basic Stochastic Gradient Descent
    - sgd_momentum: SGD with momentum (accelerates learning)
    - sgd_nesterov: SGD with Nesterov momentum (look-ahead)
    - adam: Adaptive Moment Estimation (most popular)
    - adamw: Adam with decoupled weight decay
    - rmsprop: Root Mean Square Propagation
    - adagrad: Adaptive Gradient Algorithm
    """
    
    optimizer_name = optimizer_name.lower()
    
    if optimizer_name == 'sgd':
        return optim.SGD(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
    
    elif optimizer_name == 'sgd_momentum':
        return optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay
        )
    
    elif optimizer_name == 'sgd_nesterov':
        return optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=True
        )
    
    elif optimizer_name == 'adam':
        return optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
    
    elif optimizer_name == 'adamw':
        return optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
    
    elif optimizer_name == 'rmsprop':
        return optim.RMSprop(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay
        )
    
    elif optimizer_name == 'adagrad':
        return optim.Adagrad(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
    
    else:
        print(f"Warning: Unknown optimizer '{optimizer_name}', using Adam")
        return optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        # Move data to device
        inputs, targets = inputs.to(device), targets.to(device)
        
        # Zero the parameter gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()
        
        # Calculate statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    
    # Calculate epoch metrics
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100.0 * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, test_loader, criterion, device):
    """Validate the model"""
    model.eval()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            # Move data to device
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Calculate statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    # Calculate validation metrics
    val_loss = running_loss / len(test_loader)
    val_acc = 100.0 * correct / total
    
    return val_loss, val_acc


def main(config=None):
    """
    Main training function
    Can be called with config dict (for W&B sweep) or uses command-line args
    """
    
    # Parse command-line arguments if not using sweep
    if config is None:
        parser = argparse.ArgumentParser(description='Train VGG6 on CIFAR-10')
        
        # Model configuration
        parser.add_argument('--activation', type=str, default='relu',
                          choices=['relu', 'sigmoid', 'tanh', 'silu', 'gelu', 'leaky_relu'],
                          help='Activation function to use')
        
        # Optimizer configuration
        parser.add_argument('--optimizer', type=str, default='adam',
                          choices=['sgd', 'sgd_momentum', 'sgd_nesterov', 'adam', 'adamw', 'rmsprop', 'adagrad'],
                          help='Optimizer to use')
        
        # Hyperparameters
        parser.add_argument('--batch_size', type=int, default=128,
                          help='Batch size for training')
        parser.add_argument('--epochs', type=int, default=100,
                          help='Number of epochs to train')
        parser.add_argument('--lr', type=float, default=0.01,
                          help='Learning rate')
        parser.add_argument('--momentum', type=float, default=0.9,
                          help='Momentum for SGD-based optimizers')
        parser.add_argument('--weight_decay', type=float, default=5e-4,
                          help='Weight decay (L2 penalty)')
        
        # Other settings
        parser.add_argument('--seed', type=int, default=42,
                          help='Random seed for reproducibility')
        parser.add_argument('--num_workers', type=int, default=2,
                          help='Number of data loading workers')
        parser.add_argument('--no_wandb', action='store_true',
                          help='Disable Weights & Biases logging')
        
        args = parser.parse_args()
        config = vars(args)
    
    # Set random seed for reproducibility
    set_seed(config.get('seed', 42))
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Initialize Weights & Biases
    if not config.get('no_wandb', False):
        run_name = f"{config['activation']}-{config['optimizer']}-bs{config['batch_size']}-lr{config['lr']}"
        wandb.init(
            project="vgg6-cifar10",
            name=run_name,
            config=config,
            tags=[config['activation'], config['optimizer']]
        )
    
    # Print configuration
    print("\n" + "="*60)
    print("Configuration:")
    print("="*60)
    for key, value in config.items():
        print(f"  {key:20s}: {value}")
    print("="*60 + "\n")
    
    # Get data loaders
    train_loader, test_loader = get_data_loaders(
        batch_size=config['batch_size'],
        num_workers=config.get('num_workers', 2)
    )
    
    # Create model
    print(f"\nCreating VGG6 model with activation: {config['activation']}")
    model = VGG6(num_classes=10, activation=config['activation'])
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    optimizer = get_optimizer(
        model,
        config['optimizer'],
        config['lr'],
        momentum=config.get('momentum', 0.9),
        weight_decay=config.get('weight_decay', 5e-4)
    )
    print(f"Using optimizer: {config['optimizer']}")
    
    # Learning rate scheduler (cosine annealing)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['epochs']
    )
    
    # Training loop
    print(f"\nStarting training for {config['epochs']} epochs...")
    print("="*60)
    
    best_val_acc = 0.0
    best_epoch = 0
    
    for epoch in range(config['epochs']):
        # Train for one epoch
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Validate
        val_loss, val_acc = validate(
            model, test_loader, criterion, device
        )
        
        # Update learning rate
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        
        # Log metrics to W&B
        if not config.get('no_wandb', False):
            wandb.log({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'learning_rate': current_lr
            })
        
        # Print progress
        print(f"Epoch [{epoch+1:3d}/{config['epochs']:3d}] | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:6.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:6.2f}% | "
              f"LR: {current_lr:.6f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            
            # Save checkpoint
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'best_val_acc': best_val_acc,
                'config': config
            }
            
            torch.save(checkpoint, 'best_model.pth')
            print(f"  ? Saved best model (Val Acc: {val_acc:.2f}%)")
    
    # Training completed
    print("\n" + "="*60)
    print("Training Completed!")
    print("="*60)
    print(f"Best Validation Accuracy: {best_val_acc:.2f}% (Epoch {best_epoch})")
    print(f"Model saved to: best_model.pth")
    
    # Log best accuracy to W&B
    if not config.get('no_wandb', False):
        wandb.log({'best_val_acc': best_val_acc})
        wandb.finish()
    
    return best_val_acc


if __name__ == "__main__":
    main()
