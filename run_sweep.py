# run_sweep.py
"""
Script to run W&B sweep for hyperparameter search
This will automatically test different configurations
"""

import wandb
from train import main as train

# Define sweep configuration
sweep_config = {
    'method': 'grid',  # Can be 'grid', 'random', or 'bayes'
    'metric': {
        'name': 'val_acc',
        'goal': 'maximize'
    },
    'parameters': {
        # Test different activation functions
        'activation': {
            'values': ['relu', 'sigmoid', 'tanh', 'silu', 'gelu']
        },
        
        # Test different optimizers
        'optimizer': {
            'values': ['sgd_momentum', 'adam', 'rmsprop', 'sgd_nesterov', 'adamw']
        },
        
        # Test different batch sizes
        'batch_size': {
            'values': [64, 128]
        },
        
        # Test different learning rates
        'learning_rate': {
            'values': [0.001, 0.01]
        },
        
        # Test different epoch counts
        'epochs': {
            'values': [50, 100]
        },
        
        # Fixed parameters
        'seed': {'value': 42},
        'momentum': {'value': 0.9},
        'weight_decay': {'value': 5e-4}
    }
}

# Simplified config for quick testing (fewer combinations)
sweep_config_quick = {
    'method': 'grid',
    'metric': {
        'name': 'val_acc',
        'goal': 'maximize'
    },
    'parameters': {
        'activation': {
            'values': ['relu', 'gelu']
        },
        'optimizer': {
            'values': ['sgd_momentum', 'adam']
        },
        'batch_size': {'value': 128},
        'learning_rate': {
            'values': [0.01, 0.001]
        },
        'epochs': {'value': 50},
        'seed': {'value': 42},
        'momentum': {'value': 0.9},
        'weight_decay': {'value': 5e-4}
    }
}

def main():
    """Run the sweep"""
    
    # Choose configuration
    # Use sweep_config_quick for faster testing
    # Use sweep_config for full experiments
    config = sweep_config_quick
    
    # Initialize sweep
    sweep_id = wandb.sweep(
        sweep_config,
        project="vgg6-cifar10"  # Your project name
    )
    
    print(f"Sweep ID: {sweep_id}")
    print(f"Starting sweep with {len(config['parameters'])} parameter combinations")
    print("This may take several hours depending on your hardware...")
    
    # Run sweep agent
    # count parameter determines how many runs to execute
    wandb.agent(sweep_id, function=train, count=20)  # Adjust count as needed
    
    print("\nSweep completed!")
    print(f"View results at: https://wandb.ai/your-username/vgg6-cifar10")

if __name__ == "__main__":
    main()