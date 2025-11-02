import pandas as pd
import matplotlib.pyplot as plt
from models import ImprovedConvNN
from utils import train_model, plot_training_curves

def analyze_dropout(dataloaders, dropout_rates, device):
    """Analyze different dropout rates"""
    results = []
    
    for dropout in dropout_rates:
        print(f"\n{'='*50}")
        print(f"Testing Dropout Rate: {dropout}")
        print(f"{'='*50}")
        
        model = ImprovedConvNN(dropout_rate=dropout).to(device)
        train_loss, val_loss, train_acc, val_acc, train_time = train_model(
            model,
            dataloaders['multi']['conv']['train'],
            dataloaders['multi']['conv']['val'],
            num_epochs=50,
            lr=0.01,
            device=device
        )
        
        results.append({
            'dropout': dropout,
            'final_train_acc': train_acc[-1],
            'final_val_acc': val_acc[-1],
            'overfitting': train_acc[-1] - val_acc[-1],
            'training_time': train_time
        })
        
        plot_training_curves(train_loss, val_loss, train_acc, val_acc, f"Dropout={dropout}")
    
    # Analysis plots
    df = pd.DataFrame(results)
    print("\n" + "="*60)
    print("DROPOUT ANALYSIS RESULTS")
    print("="*60)
    print(df.to_string(index=False))
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Accuracy comparison
    axes[0].plot(df['dropout'], df['final_train_acc'], 'o-', label='Train Acc', linewidth=2, markersize=8)
    axes[0].plot(df['dropout'], df['final_val_acc'], 's-', label='Val Acc', linewidth=2, markersize=8)
    axes[0].set_xlabel('Dropout Rate')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Dropout Effect on Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Overfitting analysis
    axes[1].plot(df['dropout'], df['overfitting'], 'o-', color='red', linewidth=2, markersize=8)
    axes[1].set_xlabel('Dropout Rate')
    axes[1].set_ylabel('Overfitting (Train - Val Acc)')
    axes[1].set_title('Dropout Effect on Overfitting')
    axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return results