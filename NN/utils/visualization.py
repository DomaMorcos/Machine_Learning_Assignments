import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
import torch.nn.functional as F

def plot_training_curves(train_losses, val_losses, train_accs, val_accs, title="Training Curves"):
    """Plot training and validation curves"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs = range(1, len(train_losses) + 1)
    
    axes[0].plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title(f'{title} - Loss', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(epochs, train_accs, 'b-', label='Train Acc', linewidth=2)
    axes[1].plot(epochs, val_accs, 'r-', label='Val Acc', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title(f'{title} - Accuracy', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_convergence_analysis(train_losses, val_losses, window=5):
    """
    Analyze convergence by plotting loss gradient and moving average
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs = range(1, len(train_losses) + 1)
    
    # Moving average
    train_ma = np.convolve(train_losses, np.ones(window)/window, mode='valid')
    val_ma = np.convolve(val_losses, np.ones(window)/window, mode='valid')
    ma_epochs = range(window, len(train_losses) + 1)
    
    axes[0].plot(epochs, train_losses, alpha=0.3, label='Train Loss (raw)')
    axes[0].plot(epochs, val_losses, alpha=0.3, label='Val Loss (raw)')
    axes[0].plot(ma_epochs, train_ma, linewidth=2, label=f'Train MA({window})')
    axes[0].plot(ma_epochs, val_ma, linewidth=2, label=f'Val MA({window})')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss with Moving Average')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss gradient (rate of change)
    train_grad = np.gradient(train_losses)
    val_grad = np.gradient(val_losses)
    
    axes[1].plot(epochs, train_grad, label='Train Loss Gradient', linewidth=2)
    axes[1].plot(epochs, val_grad, label='Val Loss Gradient', linewidth=2)
    axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss Gradient')
    axes[1].set_title('Convergence Speed (Loss Rate of Change)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Convergence metrics
    final_train_grad = np.abs(train_grad[-5:]).mean()
    final_val_grad = np.abs(val_grad[-5:]).mean()
    
    print("\n" + "="*50)
    print("CONVERGENCE ANALYSIS")
    print("="*50)
    print(f"Final Train Loss Gradient: {final_train_grad:.6f}")
    print(f"Final Val Loss Gradient: {final_val_grad:.6f}")
    
    if final_val_grad < 0.001:
        print("✓ Model has converged (stable)")
    elif final_val_grad < 0.01:
        print("⚠ Model is converging slowly")
    else:
        print("✗ Model has not converged")


def plot_confusion_matrix(cm, labels=list(range(10)), title="Confusion Matrix"):
    """Plot confusion matrix"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.title(title, fontsize=14)
    plt.tight_layout()
    plt.show()


def analyze_misclassifications(model, dataloader, device, num_examples=10, is_conv=True):
    """Analyze and visualize misclassified examples"""
    model.eval()
    misclassified = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images_device = images.to(device)
            outputs = model(images_device)
            probs = F.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            
            mask = preds.cpu() != labels
            if mask.any():
                for i in torch.where(mask)[0]:
                    misclassified.append({
                        'image': images[i].cpu().squeeze().numpy() if is_conv else images[i].cpu().numpy().reshape(28, 28),
                        'true': labels[i].item(),
                        'pred': preds[i].cpu().item(),
                        'confidence': probs[i].max().item()
                    })
                    if len(misclassified) >= num_examples:
                        break
            if len(misclassified) >= num_examples:
                break
    
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for idx, ax in enumerate(axes.flat):
        if idx < len(misclassified):
            ax.imshow(misclassified[idx]['image'], cmap='gray')
            ax.set_title(f"True: {misclassified[idx]['true']}\n"
                        f"Pred: {misclassified[idx]['pred']}\n"
                        f"Conf: {misclassified[idx]['confidence']:.2f}",
                        fontsize=10)
            ax.axis('off')
    plt.suptitle('Misclassified Examples', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    return misclassified


def per_class_accuracy(model, dataloader, device):
    """Calculate and plot per-class accuracy"""
    model.eval()
    class_correct = [0] * 10
    class_total = [0] * 10
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            
            for label, pred in zip(labels, preds.cpu()):
                if label == pred:
                    class_correct[label] += 1
                class_total[label] += 1
    
    class_acc = [100 * c / t if t > 0 else 0 for c, t in zip(class_correct, class_total)]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(10), class_acc, color='steelblue', alpha=0.8)
    
    for i, bar in enumerate(bars):
        if class_acc[i] >= 95:
            bar.set_color('green')
        elif class_acc[i] < 90:
            bar.set_color('red')
    
    ax.set_xlabel('Digit Class', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Per-Class Accuracy', fontsize=14)
    ax.set_xticks(range(10))
    ax.set_ylim([0, 105])
    ax.grid(True, alpha=0.3, axis='y')
    
    for i, v in enumerate(class_acc):
        ax.text(i, v + 1, f'{v:.1f}%', ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.show()
    
    return class_acc