"""
Simple W&B Data Extractor
Works even when config wasn't logged properly
Extracts data from run names and metrics
"""

import wandb
import pandas as pd
import re

print("="*60)
print("Simple W&B Data Extractor")
print("="*60)

# Login
wandb.login()

# Your project
USERNAME = "udhiyashankar-student"
PROJECT = "vgg6-cifar10"

print(f"\nFetching from: {USERNAME}/{PROJECT}\n")

# Get runs
api = wandb.Api()
runs = api.runs(f"{USERNAME}/{PROJECT}")

print(f"Found {len(runs)} runs\n")

# Extract data
data = []

for i, run in enumerate(runs, 1):
    print(f"[{i}/{len(runs)}] {run.name}")
    
    try:
        # Parse config from run NAME (since config object is broken)
        # Run names look like: "relu-adam-bs128-lr0.01"
        name = run.name
        
        # Extract activation
        activation = 'unknown'
        if name.startswith('relu'):
            activation = 'relu'
        elif name.startswith('sigmoid'):
            activation = 'sigmoid'
        elif name.startswith('tanh'):
            activation = 'tanh'
        elif name.startswith('silu'):
            activation = 'silu'
        elif name.startswith('gelu'):
            activation = 'gelu'
        
        # Extract optimizer
        optimizer = 'unknown'
        if 'adam' in name:
            optimizer = 'adam'
        elif 'sgd_momentum' in name:
            optimizer = 'sgd_momentum'
        elif 'sgd_nesterov' in name:
            optimizer = 'sgd_nesterov'
        elif 'sgd' in name:
            optimizer = 'sgd'
        elif 'rmsprop' in name:
            optimizer = 'rmsprop'
        elif 'adagrad' in name:
            optimizer = 'adagrad'
        elif 'adamw' in name:
            optimizer = 'adamw'
        elif 'nadam' in name:
            optimizer = 'nadam'
        
        # Extract batch size from name
        bs_match = re.search(r'bs(\d+)', name)
        batch_size = int(bs_match.group(1)) if bs_match else 128
        
        # Extract learning rate from name
        lr_match = re.search(r'lr([\d.]+)', name)
        learning_rate = float(lr_match.group(1)) if lr_match else 0.01
        
        # Get metrics from history (this is where your data actually is!)
        best_val_acc = 0
        final_train_acc = 0
        final_val_loss = 0
        
        try:
            # Get all logged metrics from history
            history = run.history(samples=10000)
            
            if len(history) > 0:
                # Get best validation accuracy
                if 'val_acc' in history.columns:
                    best_val_acc = float(history['val_acc'].max())
                elif 'best_val_acc' in history.columns:
                    best_val_acc = float(history['best_val_acc'].max())
                
                # Get final training accuracy
                if 'train_acc' in history.columns:
                    final_train_acc = float(history['train_acc'].iloc[-1])
                
                # Get final validation loss
                if 'val_loss' in history.columns:
                    final_val_loss = float(history['val_loss'].iloc[-1])
                
        except Exception as e:
            print(f"  ⚠️  Error getting metrics: {e}")
        
        # Build row
        row = {
            'run_name': name,
            'activation': activation,
            'optimizer': optimizer,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'best_val_acc': best_val_acc,
            'final_train_acc': final_train_acc,
            'final_val_loss': final_val_loss,
            'state': run.state,
        }
        
        data.append(row)
        print(f"  ✓ {activation}-{optimizer}, bs={batch_size}, lr={learning_rate}, acc={best_val_acc:.2f}%")
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        continue

# Create DataFrame
df = pd.DataFrame(data)

if len(df) == 0:
    print("\n❌ No data extracted!")
else:
    # Filter finished runs
    finished = df[df['state'] == 'finished']
    
    print(f"\n{'='*60}")
    print(f"Extracted {len(df)} runs")
    print(f"Finished: {len(finished)}")
    print(f"{'='*60}\n")
    
    # Use finished runs if available
    df_use = finished if len(finished) > 0 else df
    
    # Show results
    print("="*60)
    print("ALL EXPERIMENTS")
    print("="*60)
    
    display = df_use[['activation', 'optimizer', 'batch_size', 'learning_rate', 'best_val_acc']].copy()
    display = display.sort_values('best_val_acc', ascending=False)
    print(display.to_string(index=False))
    
    # Best config
    print("\n" + "="*60)
    print("BEST CONFIGURATION")
    print("="*60)
    
    best_idx = df_use['best_val_acc'].idxmax()
    best = df_use.loc[best_idx]
    
    print(f"\nBest Validation Accuracy: {best['best_val_acc']:.2f}%")
    print(f"Run: {best['run_name']}")
    print("\nConfiguration:")
    print(f"  Activation:     {best['activation']}")
    print(f"  Optimizer:      {best['optimizer']}")
    print(f"  Batch Size:     {best['batch_size']}")
    print(f"  Learning Rate:  {best['learning_rate']}")
    
    print("\nReproduction command:")
    print(f"python train.py \\")
    print(f"    --activation {best['activation']} \\")
    print(f"    --optimizer {best['optimizer']} \\")
    print(f"    --batch_size {int(best['batch_size'])} \\")
    print(f"    --lr {best['learning_rate']} \\")
    print(f"    --epochs 100 \\")
    print(f"    --seed 42")
    
    # Stats by activation
    if df_use['activation'].nunique() > 1:
        print("\n" + "="*60)
        print("BY ACTIVATION")
        print("="*60)
        
        stats = df_use.groupby('activation')['best_val_acc'].agg(['mean', 'count']).round(2)
        print(stats.sort_values('mean', ascending=False))
    
    # Stats by optimizer
    if df_use['optimizer'].nunique() > 1:
        print("\n" + "="*60)
        print("BY OPTIMIZER")
        print("="*60)
        
        stats = df_use.groupby('optimizer')['best_val_acc'].agg(['mean', 'count']).round(2)
        print(stats.sort_values('mean', ascending=False))
    
    # Save
    df_use.to_csv('results.csv', index=False)
    print("\n✓ Saved: results.csv")
    
    # Download if Colab
    try:
        from google.colab import files
        files.download('results.csv')
    except:
        pass

print("\n" + "="*60)
print("COMPLETE!")
print("="*60)