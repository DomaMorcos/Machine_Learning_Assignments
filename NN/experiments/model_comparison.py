import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from models import FeedForwardNN, ImprovedConvNN
from utils import train_model, evaluate_model, get_predictions

def compare_models(dataloaders, device, best_ff_arch=[512, 256, 128], best_dropout=0.3):
    """
    Compare best Feedforward NN vs best CNN
    """
    criterion = nn.CrossEntropyLoss()
    comparison_results = {}
    
    # 1. Best Feedforward NN
    print("\n" + "="*60)
    print("Training Best Feedforward NN")
    print("="*60)
    ff_best = FeedForwardNN(hidden_sizes=best_ff_arch).to(device)
    ff_train_loss, ff_val_loss, ff_train_acc, ff_val_acc, ff_time = train_model(
        ff_best,
        dataloaders['multi']['flat']['train'],
        dataloaders['multi']['flat']['val'],
        num_epochs=100,
        lr=0.01,
        device=device
    )
    ff_test_loss, ff_test_acc = evaluate_model(
        ff_best, 
        dataloaders['multi']['flat']['test'], 
        criterion,
        device
    )
    y_true_ff, y_pred_ff = get_predictions(
        ff_best, 
        dataloaders['multi']['flat']['test'],
        device
    )
    cm_ff = confusion_matrix(y_true_ff, y_pred_ff)
    
    comparison_results['Feedforward_NN'] = {
        'architecture': str(best_ff_arch),
        'num_params': sum(p.numel() for p in ff_best.parameters()),
        'final_train_acc': ff_train_acc[-1],
        'final_val_acc': ff_val_acc[-1],
        'test_acc': ff_test_acc,
        'training_time': ff_time
    }
    
    # 2. Best CNN
    print("\n" + "="*60)
    print("Training Best CNN")
    print("="*60)
    cnn_best = ImprovedConvNN(dropout_rate=best_dropout).to(device)
    cnn_train_loss, cnn_val_loss, cnn_train_acc, cnn_val_acc, cnn_time = train_model(
        cnn_best,
        dataloaders['multi']['conv']['train'],
        dataloaders['multi']['conv']['val'],
        num_epochs=100,
        lr=0.01,
        device=device
    )
    cnn_test_loss, cnn_test_acc = evaluate_model(
        cnn_best, 
        dataloaders['multi']['conv']['test'], 
        criterion,
        device
    )
    y_true_cnn, y_pred_cnn = get_predictions(
        cnn_best, 
        dataloaders['multi']['conv']['test'],
        device
    )
    cm_cnn = confusion_matrix(y_true_cnn, y_pred_cnn)
    
    comparison_results['CNN'] = {
        'architecture': 'Conv(32,64,128) + FC(256)',
        'num_params': sum(p.numel() for p in cnn_best.parameters()),
        'final_train_acc': cnn_train_acc[-1],
        'final_val_acc': cnn_val_acc[-1],
        'test_acc': cnn_test_acc,
        'training_time': cnn_time
    }
    
    # Summary table
    print("\n" + "="*60)
    print("FINAL MODEL COMPARISON TABLE")
    print("="*60)
    df_comparison = pd.DataFrame(comparison_results).T
    print(df_comparison.to_string())
    
    # Determine best model
    best_model_name = max(comparison_results.items(), key=lambda x: x[1]['test_acc'])[0]
    print(f"\nBEST MODEL: {best_model_name}")
    print(f"   Test Accuracy: {comparison_results[best_model_name]['test_acc']:.4f}")
    
    # Side-by-side confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    sns.heatmap(cm_ff, annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title(f'Feedforward NN\nTest Acc: {ff_test_acc:.4f}', fontsize=14)
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('True')
    
    sns.heatmap(cm_cnn, annot=True, fmt='d', cmap='Greens', ax=axes[1])
    axes[1].set_title(f'CNN\nTest Acc: {cnn_test_acc:.4f}', fontsize=14)
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('True')
    
    plt.tight_layout()
    plt.show()
    
    return {
        'ff_model': ff_best,
        'cnn_model': cnn_best,
        'results': comparison_results,
        'confusion_matrices': {'ff': cm_ff, 'cnn': cm_cnn}
    }