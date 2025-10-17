# model.py
"""
VGG6 Model for CIFAR-10 Classification
A simplified VGG architecture with 6 main layers
"""

import torch
import torch.nn as nn

class VGG6(nn.Module):
    """
    VGG6 architecture for CIFAR-10
    
    Architecture:
    - Conv layers with increasing channels: 64 -> 128 -> 256
    - Max pooling for downsampling
    - Fully connected layers for classification
    """
    
    def __init__(self, num_classes=10, activation='relu'):
        super(VGG6, self).__init__()
        
        # Choose activation function
        self.activation = self._get_activation(activation)
        
        # Feature extraction layers
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            self.activation,
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            self.activation,
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32x32 -> 16x16
            
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            self.activation,
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            self.activation,
            nn.MaxPool2d(kernel_size=2, stride=2),  # 16x16 -> 8x8
            
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            self.activation,
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            self.activation,
            nn.MaxPool2d(kernel_size=2, stride=2),  # 8x8 -> 4x4
        )
        
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(256 * 4 * 4, 512),
            self.activation,
            nn.Dropout(0.5),
            nn.Linear(512, 512),
            self.activation,
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _get_activation(self, activation):
        """Return the activation function based on name"""
        activations = {
            'relu': nn.ReLU(inplace=True),
            'sigmoid': nn.Sigmoid(),
            'tanh': nn.Tanh(),
            'silu': nn.SiLU(inplace=True),
            'gelu': nn.GELU(),
            'leaky_relu': nn.LeakyReLU(0.1, inplace=True),
        }
        
        if activation.lower() not in activations:
            print(f"Warning: Unknown activation '{activation}', using ReLU")
            return nn.ReLU(inplace=True)
        
        return activations[activation.lower()]
    
    def forward(self, x):
        """Forward pass through the network"""
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.classifier(x)
        return x
    
    def _initialize_weights(self):
        """Initialize network weights using Kaiming initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


def count_parameters(model):
    """Count the number of trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model
    model = VGG6(num_classes=10, activation='relu')
    print(f"Total parameters: {count_parameters(model):,}")
    
    # Test with dummy input
    x = torch.randn(1, 3, 32, 32)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
