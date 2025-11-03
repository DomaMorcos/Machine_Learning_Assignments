import torch
import torch.nn as nn
import time
import numpy as np
import os

def train_model(model, train_loader, val_loader, num_epochs, lr=0.01, device='cpu', 
                save_path='checkpoints', model_name='model'):
    """
    Custom training loop with early stopping and checkpointing
    Saves best model based on VALIDATION ACCURACY
    """
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    patience = 10
    counter = 0
    best_val_acc = 0.0
    
    # Create checkpoint directory
    os.makedirs(save_path, exist_ok=True)
    best_model_path = os.path.join(save_path, f'{model_name}_best.pth')
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc)
        
        val_loss, val_acc = evaluate_model(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        print(f'Epoch [{epoch+1}/{num_epochs}], '
              f'Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.4f}, '
              f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
        
        # Save best model based on HIGHEST validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': epoch_loss,
                'train_acc': epoch_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, best_model_path)
            print(f'✓ Best model saved (Val Acc: {val_acc:.4f})')
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
    
    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.2f} seconds")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best model saved at: {best_model_path}")
    
    return train_losses, val_losses, train_accs, val_accs, training_time


def load_checkpoint(model, checkpoint_path, device='cpu'):
    """
    Load saved model checkpoint (handles both training checkpoints and manual saves)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # ✅ FIXED: Handle both checkpoint formats
    if 'epoch' in checkpoint:
        # Format from train_model() auto-save
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        print(f"  Train Loss: {checkpoint.get('train_loss', 'N/A'):.4f}" if 'train_loss' in checkpoint else "")
        print(f"  Train Acc: {checkpoint.get('train_acc', 'N/A'):.4f}" if 'train_acc' in checkpoint else "")
        print(f"  Val Loss: {checkpoint['val_loss']:.4f}")
        print(f"  Val Acc: {checkpoint['val_acc']:.4f}")
    else:
        # Format from manual save (Cell 18)
        print(f"Loaded manually saved checkpoint")
        if 'architecture' in checkpoint:
            print(f"  Architecture: {checkpoint['architecture']}")
        if 'test_accuracy' in checkpoint:
            print(f"  Test Accuracy: {checkpoint['test_accuracy']:.4f}")
        if 'training_time' in checkpoint:
            print(f"  Training Time: {checkpoint['training_time']:.2f}s")
        if 'dropout_rate' in checkpoint:
            print(f"  Dropout Rate: {checkpoint['dropout_rate']}")
    
    return model


def evaluate_model(model, loader, criterion, device='cpu'):
    """Evaluate model on given dataset"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    return running_loss / total, correct / total


def get_predictions(model, loader, device='cpu'):
    """Get all predictions for confusion matrix"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    
    return np.array(all_labels), np.array(all_preds)