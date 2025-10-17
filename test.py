# test_model.py
"""
Script to test the trained model on CIFAR-10 test set
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from model import VGG6
import argparse
import numpy as np


def test_model(model_path, batch_size=128):
    """
    Test the trained model and report detailed metrics
    """
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load checkpoint
    print(f"\nLoading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)
    
    # Print configuration
    print("\nModel Configuration:")
    config = checkpoint.get('config', {})
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Initialize model
    activation = config.get('activation', 'relu')
    model = VGG6(num_classes=10, activation=activation).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Prepare test data
    mean = [0.4914, 0.4822, 0.4465]
    std = [0.2470, 0.2435, 0.2616]
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=test_transform
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=True
    )
    
    # CIFAR-10 class names
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
    
    # Test the model
    print("\nTesting model...")
    correct = 0
    total = 0
    class_correct = [0] * 10
    class_total = [0] * 10
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Per-class accuracy
            for i in range(len(targets)):
                label = targets[i]
                class_correct[label] += (predicted[i] == label).item()
                class_total[label] += 1
    
    # Overall accuracy
    overall_acc = 100. * correct / total
    print(f"\n{'='*60}")
    print(f"Overall Test Accuracy: {overall_acc:.2f}%")
    print(f"Correct predictions: {correct}/{total}")
    print(f"{'='*60}")
    
    # Per-class accuracy
    print("\nPer-Class Accuracy:")
    print(f"{'Class':<15} {'Accuracy':<10} {'Correct/Total'}")
    print("-" * 45)
    
    for i in range(10):
        acc = 100. * class_correct[i] / class_total[i]
        print(f"{classes[i]:<15} {acc:>6.2f}%    {class_correct[i]:>4}/{class_total[i]:<4}")
    
    # Best and worst performing classes
    class_accs = [100. * class_correct[i] / class_total[i] for i in range(10)]
    best_idx = np.argmax(class_accs)
    worst_idx = np.argmin(class_accs)
    
    print(f"\nBest performing class: {classes[best_idx]} ({class_accs[best_idx]:.2f}%)")
    print(f"Worst performing class: {classes[worst_idx]} ({class_accs[worst_idx]:.2f}%)")
    
    return overall_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test trained VGG6 model')
    parser.add_argument('--model_path', type=str, default='best_model.pth',
                       help='Path to trained model checkpoint')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='Batch size for testing')
    
    args = parser.parse_args()
    
    test_model(args.model_path, args.batch_size)
