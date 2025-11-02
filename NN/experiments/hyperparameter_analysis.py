import pandas as pd
import matplotlib.pyplot as plt
from models import FeedForwardNN
from utils import train_model, plot_training_curves, prepare_data

def analyze_learning_rates(dataloaders, learning_rates, device):
    """Analyze different learning rates"""
    results = {}
    
    for lr in learning_rates:
        print(f"\n{'='*50}")
        print(f"Testing Learning Rate: {lr}")
        print(f"{'='*50}")
        
        model = FeedForwardNN(hidden_sizes=[256, 128]).to(device)
        train_loss, val_loss, train_acc, val_acc, train_time = train_model(
            model, 
            dataloaders['multi']['flat']['train'],
            dataloaders['multi']['flat']['val'],
            num_epochs=50,
            lr=lr,
            device=device
        )
        
        results[lr] = {
            'final_train_acc': train_acc[-1],
            'final_val_acc': val_acc[-1],
            'training_time': train_time,
            'train_losses': train_loss,
            'val_losses': val_loss
        }
        
        plot_training_curves(train_loss, val_loss, train_acc, val_acc, f"LR={lr}")
    
    # Summary
    df = pd.DataFrame(results).T
    print("\n" + "="*60)
    print("LEARNING RATE ANALYSIS SUMMARY")
    print("="*60)
    print(df[['final_train_acc', 'final_val_acc', 'training_time']].to_string())
    
    # Comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    for lr in learning_rates:
        axes[0].plot(results[lr]['train_losses'], label=f'LR={lr}', linewidth=2)
        axes[1].plot(results[lr]['val_losses'], label=f'LR={lr}', linewidth=2)
    
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Train Loss')
    axes[0].set_title('Training Loss - Learning Rate Comparison')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Val Loss')
    axes[1].set_title('Validation Loss - Learning Rate Comparison')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return results


def analyze_batch_sizes(batch_sizes, device):
    """Analyze different batch sizes"""
    results = {}
    
    for bs in batch_sizes:
        print(f"\n{'='*50}")
        print(f"Testing Batch Size: {bs}")
        print(f"{'='*50}")
        
        dataloaders = prepare_data(batch_size=bs)
        model = FeedForwardNN(hidden_sizes=[256, 128]).to(device)
        
        train_loss, val_loss, train_acc, val_acc, train_time = train_model(
            model,
            dataloaders['multi']['flat']['train'],
            dataloaders['multi']['flat']['val'],
            num_epochs=50,
            lr=0.01,
            device=device
        )
        
        results[bs] = {
            'final_train_loss': train_loss[-1],
            'final_val_loss': val_loss[-1],
            'final_train_acc': train_acc[-1],
            'final_val_acc': val_acc[-1],
            'training_time': train_time
        }
        
        plot_training_curves(train_loss, val_loss, train_acc, val_acc, f"Batch Size={bs}")
    
    # Summary
    df = pd.DataFrame(results).T
    print("\n" + "="*60)
    print("BATCH SIZE ANALYSIS SUMMARY")
    print("="*60)
    print(df.to_string())
    
    # Comparison plots
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    axes[0].plot(df.index, df['final_val_acc'], 'o-', linewidth=2, markersize=8)
    axes[0].set_xlabel('Batch Size')
    axes[0].set_ylabel('Final Val Accuracy')
    axes[0].set_title('Batch Size Effect on Validation Accuracy')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(df.index, df['training_time'], 's-', linewidth=2, markersize=8, color='orange')
    axes[1].set_xlabel('Batch Size')
    axes[1].set_ylabel('Training Time (seconds)')
    axes[1].set_title('Batch Size Effect on Training Time')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return results


def analyze_architectures(architectures, dataloaders, device):
    """Analyze different neural network architectures"""
    results = {}
    
    for arch in architectures:
        arch_name = f"[{', '.join(map(str, arch))}]"
        print(f"\n{'='*50}")
        print(f"Testing Architecture: {arch_name}")
        print(f"{'='*50}")
        
        model = FeedForwardNN(hidden_sizes=arch).to(device)
        num_params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters: {num_params:,}")
        
        train_loss, val_loss, train_acc, val_acc, train_time = train_model(
            model,
            dataloaders['multi']['flat']['train'],
            dataloaders['multi']['flat']['val'],
            num_epochs=50,
            lr=0.01,
            device=device
        )
        
        results[arch_name] = {
            'num_params': num_params,
            'final_train_loss': train_loss[-1],
            'final_val_loss': val_loss[-1],
            'final_train_acc': train_acc[-1],
            'final_val_acc': val_acc[-1],
            'overfitting': train_acc[-1] - val_acc[-1],
            'training_time': train_time
        }
        
        plot_training_curves(train_loss, val_loss, train_acc, val_acc, f"Architecture {arch_name}")
    
    # Summary
    df = pd.DataFrame(results).T
    print("\n" + "="*60)
    print("ARCHITECTURE ANALYSIS SUMMARY")
    print("="*60)
    print(df.to_string())
    
    best_arch = df['final_val_acc'].idxmax()
    print(f"\nBest Architecture: {best_arch}")
    print(f"   Validation Accuracy: {df.loc[best_arch, 'final_val_acc']:.4f}")
    
    return results