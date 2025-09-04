import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import os
from resnet import resnet18


class CIFAR10Trainer:
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = model.to(device)
        
        # Data transforms
        self.train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        self.test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        # Load datasets
        self.train_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=True, download=True, transform=self.train_transform
        )
        
        self.test_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=False, download=True, transform=self.test_transform
        )
        
        # Data loaders with optimized settings
        self.train_loader = DataLoader(
            self.train_dataset, batch_size=256, shuffle=True, num_workers=4, 
            persistent_workers=True, pin_memory=True, prefetch_factor=2
        )
        
        self.test_loader = DataLoader(
            self.test_dataset, batch_size=256, shuffle=False, num_workers=4, 
            persistent_workers=True, pin_memory=True, prefetch_factor=2
        )
        
        # CIFAR-10 class names
        self.classes = ('plane', 'car', 'bird', 'cat', 'deer', 
                       'dog', 'frog', 'horse', 'ship', 'truck')
        
        # Training history
        self.train_losses = []
        self.train_accuracies = []
        self.test_losses = []
        self.test_accuracies = []
        self.learning_rates = []
    
    def setup_training(self, lr=0.1, weight_decay=1e-4, epochs=50):
        """Setup optimizer and learning rate scheduler"""
        self.epochs = epochs
        
        # Optimizer
        self.optimizer = optim.SGD(
            self.model.parameters(), 
            lr=lr, 
            momentum=0.9, 
            weight_decay=weight_decay
        )
        
        # Cosine Annealing Learning Rate Scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer, 
            T_max=epochs, 
            eta_min=0
        )
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        progress_bar = tqdm(self.train_loader, desc='Training')
        for batch_idx, (inputs, targets) in enumerate(progress_bar):
            inputs, targets = inputs.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)
            
            # Zero gradients
            self.optimizer.zero_grad(set_to_none=True)  # More efficient than zero_grad()
            
            # Forward pass
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics - use more efficient computation
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f'{running_loss/(batch_idx+1):.3f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def test_epoch(self):
        """Test for one epoch"""
        self.model.eval()
        test_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in tqdm(self.test_loader, desc='Testing'):
                inputs, targets = inputs.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        epoch_loss = test_loss / len(self.test_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, epochs=50, save_checkpoint=True):
        """Full training loop"""
        print(f"Training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        self.setup_training(epochs=epochs)
        
        best_acc = 0
        
        for epoch in range(epochs):
            print(f'\nEpoch {epoch+1}/{epochs}')
            print('-' * 50)
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Test
            test_loss, test_acc = self.test_epoch()
            
            # Update learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            self.scheduler.step()
            
            # Store history
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            self.test_losses.append(test_loss)
            self.test_accuracies.append(test_acc)
            self.learning_rates.append(current_lr)
            
            # Print results
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')
            print(f'Learning Rate: {current_lr:.6f}')
            
            # Save best model
            if test_acc > best_acc and save_checkpoint:
                best_acc = test_acc
                self.save_checkpoint(epoch, test_acc, 'best_model.pth')
                print(f'New best accuracy: {best_acc:.2f}%')
        
        print(f'\nTraining completed! Best test accuracy: {best_acc:.2f}%')
        return self.train_losses, self.train_accuracies, self.test_losses, self.test_accuracies
    
    def save_checkpoint(self, epoch, accuracy, filename):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'accuracy': accuracy,
            'train_losses': self.train_losses,
            'train_accuracies': self.train_accuracies,
            'test_losses': self.test_losses,
            'test_accuracies': self.test_accuracies,
            'learning_rates': self.learning_rates
        }
        torch.save(checkpoint, filename)
    
    def load_checkpoint(self, filename):
        """Load model checkpoint"""
        checkpoint = torch.load(filename, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if 'train_losses' in checkpoint:
            self.train_losses = checkpoint['train_losses']
            self.train_accuracies = checkpoint['train_accuracies']
            self.test_losses = checkpoint['test_losses']
            self.test_accuracies = checkpoint['test_accuracies']
            self.learning_rates = checkpoint['learning_rates']
        
        return checkpoint['epoch'], checkpoint['accuracy']
    
    def plot_training_history(self, save_path='training_history.png'):
        """Plot training history"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss plots
        ax1.plot(self.train_losses, label='Train Loss', color='blue')
        ax1.plot(self.test_losses, label='Test Loss', color='red')
        ax1.set_title('Loss vs Epochs')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plots
        ax2.plot(self.train_accuracies, label='Train Accuracy', color='blue')
        ax2.plot(self.test_accuracies, label='Test Accuracy', color='red')
        ax2.set_title('Accuracy vs Epochs')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        # Learning rate plot
        ax3.plot(self.learning_rates, color='green')
        ax3.set_title('Learning Rate vs Epochs (Cosine Annealing)')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Learning Rate')
        ax3.grid(True)
        
        # Test accuracy zoom
        ax4.plot(self.test_accuracies, color='red', linewidth=2)
        ax4.set_title('Test Accuracy (Detailed)')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Test Accuracy (%)')
        ax4.grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """Main training function"""
    # Create model
    model = resnet18(num_classes=10)
    
    # Create trainer
    trainer = CIFAR10Trainer(model)
    
    # Train the model
    train_losses, train_accs, test_losses, test_accs = trainer.train(epochs=50)
    
    # Plot results
    trainer.plot_training_history()
    
    print("Training completed!")


if __name__ == "__main__":
    main()
