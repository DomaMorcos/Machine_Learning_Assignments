import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from sklearn.model_selection import train_test_split

def prepare_data(batch_size=64, binary_digits=(0,1)):
    """
    Prepare MNIST dataset with multiple dataloader configurations
    - binary: for logistic regression (2 classes)
    - multi/flat: for feedforward NN (flattened images)
    - multi/conv: for CNN (2D images)
    """
    transform = transforms.Compose([transforms.ToTensor()])
    full_train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    
    # Split: 60% train, 20% val, 20% test (stratified)
    X_temp, X_test, y_temp, y_test = train_test_split(
        full_train_data.data.numpy(), 
        full_train_data.targets.numpy(), 
        test_size=0.2, 
        stratify=full_train_data.targets.numpy(), 
        random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, 
        test_size=0.25,  # 0.25 * 0.8 = 0.2 of total
        stratify=y_temp, 
        random_state=42
    )
    
    class MNISTDataset():
        def __init__(self, images, labels, flatten=False, binary_class=None):
            self.images = images.astype(np.float32) / 255.0
            self.labels = labels
            self.flatten = flatten
            
            if binary_class:
                mask = np.isin(self.labels, binary_class)
                self.images = self.images[mask]
                self.labels = self.labels[mask]
                self.labels = np.where(self.labels == binary_class[0], 0, 1)
        
        def __len__(self):
            return len(self.labels)
        
        def __getitem__(self, idx):
            img = self.images[idx]
            if self.flatten:
                img = img.reshape(-1)
            else:
                img = img.reshape(1, 28, 28)
            label = self.labels[idx]
            return torch.tensor(img, dtype=torch.float32), torch.tensor(label, dtype=torch.long)
    
    # Create datasets
    train_binary = MNISTDataset(X_train, y_train, flatten=True, binary_class=binary_digits)
    val_binary = MNISTDataset(X_val, y_val, flatten=True, binary_class=binary_digits)
    test_binary = MNISTDataset(X_test, y_test, flatten=True, binary_class=binary_digits)
    
    train_multi_flat = MNISTDataset(X_train, y_train, flatten=True)
    val_multi_flat = MNISTDataset(X_val, y_val, flatten=True)
    test_multi_flat = MNISTDataset(X_test, y_test, flatten=True)
    
    train_multi = MNISTDataset(X_train, y_train, flatten=False)
    val_multi = MNISTDataset(X_val, y_val, flatten=False)
    test_multi = MNISTDataset(X_test, y_test, flatten=False)
    
    dataloaders = {
        'binary': {
            'train': DataLoader(train_binary, batch_size=batch_size, shuffle=True),
            'val': DataLoader(val_binary, batch_size=batch_size, shuffle=False),
            'test': DataLoader(test_binary, batch_size=batch_size, shuffle=False)
        },
        'multi': {
            'flat': {
                'train': DataLoader(train_multi_flat, batch_size=batch_size, shuffle=True),
                'val': DataLoader(val_multi_flat, batch_size=batch_size, shuffle=False),
                'test': DataLoader(test_multi_flat, batch_size=batch_size, shuffle=False)
            },
            'conv': {
                'train': DataLoader(train_multi, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True),
                'val': DataLoader(val_multi, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True),
                'test': DataLoader(test_multi, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
            }
        }
    }
    
    print(f"Dataset sizes:")
    print(f"  Train: {len(train_multi_flat)}")
    print(f"  Val: {len(val_multi_flat)}")
    print(f"  Test: {len(test_multi_flat)}")
    print(f"  Binary (train): {len(train_binary)}")
    
    return dataloaders