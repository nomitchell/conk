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
from phase1_analysis import Phase1Analyzer


class KMeansLoss(nn.Module):
    """L_kmeans loss combining in-cluster L2 distance and inter-cluster L∞ margin"""
    
    def __init__(self, gamma, num_classes=10):
        super(KMeansLoss, self).__init__()
        self.gamma = gamma  # Margin threshold from Phase 1
        self.num_classes = num_classes
    
    def forward(self, features, labels, centers):
        """
        Compute L_kmeans loss with correct distance norms
        
        Args:
            features: [batch_size, feature_dim] - output of g_φ
            labels: [batch_size] - ground truth labels  
            centers: [num_classes, feature_dim] - cluster centers
            
        Returns:
            intra_loss: L2-based in-cluster distance loss
            margin_loss: L∞-based between-class margin penalty
        """
        batch_size, feature_dim = features.shape
        device = features.device
        
        # ===== IN-CLUSTER DISTANCE TERM (L2 norm) =====
        # For each sample, compute L2 distance to its class center
        intra_loss = 0.0
        for class_id in range(self.num_classes):
            class_mask = (labels == class_id)
            if class_mask.sum() > 0:
                class_features = features[class_mask]  # [n_class_samples, feature_dim]
                class_center = centers[class_id]  # [feature_dim]
                
                # L2 distance: ||g_φ(x_i^(k)) - c_j^(k)||_2
                l2_distances = torch.norm(class_features - class_center, p=2, dim=1)
                intra_loss += l2_distances.sum()
        
        # Normalize by batch size
        intra_loss = intra_loss / batch_size
        
        # ===== BETWEEN-CLASS MARGIN PENALTY (L∞ norm) =====
        # Compute all pairwise L∞ distances between centers
        centers_i = centers.unsqueeze(1)  # [num_classes, 1, feature_dim]
        centers_j = centers.unsqueeze(0)  # [1, num_classes, feature_dim]
        
        # L∞ distances between all pairs: ||c_s^(k) - c_t^(k')||_∞
        diff = torch.abs(centers_i - centers_j)  # [num_classes, num_classes, feature_dim]
        l_inf_distances = diff.max(dim=2)[0]  # [num_classes, num_classes]
        
        # Set diagonal to large value to exclude self-distances
        l_inf_distances.fill_diagonal_(float('inf'))
        
        # Margin penalty: ReLU(γ - ||c_s^(k) - c_t^(k')||_∞)
        margin_violations = torch.relu(self.gamma - l_inf_distances)
        
        # Sum all violations (excluding diagonal)
        margin_loss = margin_violations.sum()
        
        return intra_loss, margin_loss


class Phase2Trainer:
    """Phase 2: Joint Training on Clean Data with L_kmeans loss"""
    
    def __init__(self, phase1_results_path='phase1_results.pth', 
                 model_path='best_model.pth', 
                 device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model_path = model_path
        
        # Load Phase 1 results to get baseline margin γ
        if os.path.exists(phase1_results_path):
            phase1_results = torch.load(phase1_results_path, map_location=device, weights_only=False)
            self.gamma = phase1_results['min_inter_class_distance']
            print(f"Loaded baseline margin γ = {self.gamma:.4f}")
        else:
            print("Warning: Phase 1 results not found. Running Phase 1 first...")
            analyzer = Phase1Analyzer(model_path=model_path, device=device)
            phase1_results = analyzer.run_analysis()
            self.gamma = phase1_results['min_inter_class_distance']
            torch.save(phase1_results, phase1_results_path)
        
        # Initialize model with Phase 0 weights
        self.model = self.initialize_from_phase0()
        
        # Setup data loaders (needed before initializing centers)
        self.setup_data_loaders()
        
        # Initialize centers from Phase 1
        self.centers = self.initialize_centers_from_phase1()
        
        # Initialize losses
        self.kmeans_loss = KMeansLoss(gamma=self.gamma, num_classes=10)
        self.cls_loss = nn.CrossEntropyLoss()
        
        # Training history
        self.train_losses = []
        self.train_accuracies = []
        self.test_losses = []
        self.test_accuracies = []
        self.kmeans_losses = []
        self.margin_violations = []
        self.intra_distances = []
        self.learning_rates = []
    
    def initialize_from_phase0(self):
        """Initialize network with Phase 0 weights"""
        model = resnet18(use_quantizer=False)  # No quantizer for joint training
        
        if os.path.exists(self.model_path):
            print(f"Initializing from Phase 0 model: {self.model_path}")
            checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded model with baseline accuracy: {checkpoint['accuracy']:.2f}%")
        else:
            print("Warning: Phase 0 model not found. Using random initialization.")
        
        model.to(self.device)
        return model
    
    def initialize_centers_from_phase1(self):
        """Initialize cluster centers from Phase 1 analysis"""
        print("Initializing centers from Phase 1...")
        
        # Run a quick Phase 1 analysis to get centers
        self.model.eval()
        
        # Extract features from training data
        all_features = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, targets in tqdm(self.train_loader, desc="Extracting features for center init"):
                inputs = inputs.to(self.device)
                features = self.model.get_features(inputs)
                all_features.append(features.cpu())
                all_labels.append(targets)
        
        train_features = torch.cat(all_features, dim=0).to(self.device)
        train_labels = torch.cat(all_labels, dim=0).to(self.device)
        
        # Compute class centers using k-means (L2 norm)
        centers = torch.zeros(10, self.model.feature_dim, device=self.device)
        
        for class_id in range(10):
            class_mask = (train_labels == class_id)
            if class_mask.sum() > 0:
                class_features = train_features[class_mask]
                centers[class_id] = class_features.mean(dim=0)
            else:
                # Fallback for empty classes
                centers[class_id] = train_features.mean(dim=0)
        
        # Make centers a learnable parameter
        centers = nn.Parameter(centers)
        print(f"Initialized {len(centers)} cluster centers")
        
        return centers
    
    def setup_data_loaders(self):
        """Setup data loaders for training"""
        # Data transforms
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        # Datasets
        train_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=True, download=True, transform=train_transform
        )
        
        test_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=False, download=True, transform=test_transform
        )
        
        # Data loaders
        self.train_loader = DataLoader(
            train_dataset, batch_size=256, shuffle=True, num_workers=4,
            persistent_workers=True, pin_memory=True, prefetch_factor=2
        )
        
        self.test_loader = DataLoader(
            test_dataset, batch_size=256, shuffle=False, num_workers=4,
            persistent_workers=True, pin_memory=True, prefetch_factor=2
        )
        
        print(f"Loaded {len(train_dataset)} training samples")
        print(f"Loaded {len(test_dataset)} test samples")
    
    def setup_training(self, lr=0.01, weight_decay=1e-4, epochs=100, 
                      lambda_cls=1.0, lambda_kmeans=0.1):
        """Setup optimizer and training parameters"""
        self.epochs = epochs
        self.lambda_cls = lambda_cls
        self.lambda_kmeans = lambda_kmeans
        
        # Optimizer for both network and centers
        model_params = list(self.model.parameters())
        center_params = [self.centers]
        all_params = model_params + center_params
        
        self.optimizer = optim.SGD(
            all_params, 
            lr=lr, 
            momentum=0.9, 
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer, 
            T_max=epochs, 
            eta_min=0
        )
        
        print(f"Training setup:")
        print(f"  λ_cls = {lambda_cls}, λ_kmeans = {lambda_kmeans}")
        print(f"  Baseline margin γ = {self.gamma:.4f}")
        print(f"  Learning rate = {lr}")
    
    def train_epoch(self):
        """Train for one epoch with EM-style loop"""
        self.model.train()
        total_loss = 0.0
        total_cls_loss = 0.0
        total_kmeans_loss = 0.0
        total_margin_loss = 0.0
        correct = 0
        total = 0
        
        progress_bar = tqdm(self.train_loader, desc='Phase 2 Training')
        
        for batch_idx, (inputs, targets) in enumerate(progress_bar):
            inputs, targets = inputs.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)
            
            # Zero gradients
            self.optimizer.zero_grad(set_to_none=True)
            
            # ===== E-STEP: Extract features and compute assignments =====
            features = self.model.get_features(inputs)  # g_φ(x)
            
            # Assign points to nearest centers (using L2 norm for consistency)
            distances_to_centers = torch.cdist(features, self.centers)  # [batch_size, num_classes]
            assignments = distances_to_centers.argmin(dim=1)  # [batch_size]
            
            # ===== M-STEP: Compute losses and update parameters =====
            
            # Classification loss
            logits = self.model.classify(features)  # g_θ(g_φ(x))
            cls_loss = self.cls_loss(logits, targets)
            
            # K-means loss
            intra_loss, margin_loss = self.kmeans_loss(features, targets, self.centers)
            kmeans_loss = intra_loss + margin_loss
            
            # Combined loss
            total_batch_loss = self.lambda_cls * cls_loss + self.lambda_kmeans * kmeans_loss
            
            # Backward pass
            total_batch_loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += total_batch_loss.item()
            total_cls_loss += cls_loss.item()
            total_kmeans_loss += kmeans_loss.item()
            total_margin_loss += margin_loss.item()
            
            _, predicted = logits.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f'{total_loss/(batch_idx+1):.3f}',
                'Cls': f'{total_cls_loss/(batch_idx+1):.3f}',
                'KM': f'{total_kmeans_loss/(batch_idx+1):.3f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
        
        # Epoch averages
        epoch_loss = total_loss / len(self.train_loader)
        epoch_cls_loss = total_cls_loss / len(self.train_loader)
        epoch_kmeans_loss = total_kmeans_loss / len(self.train_loader)
        epoch_margin_loss = total_margin_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_cls_loss, epoch_kmeans_loss, epoch_margin_loss, epoch_acc
    
    def test_epoch(self):
        """Test for one epoch"""
        self.model.eval()
        test_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in tqdm(self.test_loader, desc='Testing'):
                inputs, targets = inputs.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)
                
                # Standard forward pass (no quantizer)
                features = self.model.get_features(inputs)
                outputs = self.model.classify(features)
                loss = self.cls_loss(outputs, targets)
                
                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        epoch_loss = test_loss / len(self.test_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def compute_current_metrics(self):
        """Compute current geometric metrics"""
        self.model.eval()
        
        # Extract all training features
        all_features = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, targets in self.train_loader:
                inputs = inputs.to(self.device)
                features = self.model.get_features(inputs)
                all_features.append(features)
                all_labels.append(targets.to(self.device))
        
        train_features = torch.cat(all_features, dim=0)
        train_labels = torch.cat(all_labels, dim=0)
        
        # Compute average intra-class distance (L2)
        intra_distances = []
        for class_id in range(10):
            class_mask = (train_labels == class_id)
            if class_mask.sum() > 0:
                class_features = train_features[class_mask]
                class_center = self.centers[class_id]
                distances = torch.norm(class_features - class_center, p=2, dim=1)
                intra_distances.append(distances.mean().item())
        
        avg_intra_distance = np.mean(intra_distances)
        
        # Compute current margin violations (L∞)
        centers_i = self.centers.unsqueeze(1)
        centers_j = self.centers.unsqueeze(0)
        diff = torch.abs(centers_i - centers_j)
        l_inf_distances = diff.max(dim=2)[0]
        l_inf_distances.fill_diagonal_(float('inf'))
        
        margin_violations = torch.relu(self.gamma - l_inf_distances).sum().item()
        min_inter_distance = l_inf_distances.min().item()
        
        return avg_intra_distance, margin_violations, min_inter_distance
    
    def train(self, epochs=100, lambda_cls=1.0, lambda_kmeans=0.1, save_checkpoint=True):
        """Full training loop for Phase 2"""
        print(f"Starting Phase 2: Joint Training on Clean Data")
        print(f"Training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        self.setup_training(epochs=epochs, lambda_cls=lambda_cls, lambda_kmeans=lambda_kmeans)
        
        best_acc = 0
        
        for epoch in range(epochs):
            print(f'\\nEpoch {epoch+1}/{epochs}')
            print('-' * 60)
            
            # Train
            train_loss, cls_loss, kmeans_loss, margin_loss, train_acc = self.train_epoch()
            
            # Test
            test_loss, test_acc = self.test_epoch()
            
            # Compute current metrics
            avg_intra, margin_violations, min_inter = self.compute_current_metrics()
            
            # Update learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            self.scheduler.step()
            
            # Store history
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            self.test_losses.append(test_loss)
            self.test_accuracies.append(test_acc)
            self.kmeans_losses.append(kmeans_loss)
            self.margin_violations.append(margin_violations)
            self.intra_distances.append(avg_intra)
            self.learning_rates.append(current_lr)
            
            # Print results
            print(f'Train Loss: {train_loss:.4f} (Cls: {cls_loss:.4f}, KMeans: {kmeans_loss:.4f})')
            print(f'Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%')
            print(f'Intra-Class Dist (L2): {avg_intra:.4f}')
            print(f'Margin Violations (L∞): {margin_violations:.4f}')
            print(f'Min Inter-Class Dist: {min_inter:.4f} (target: {self.gamma:.4f})')
            print(f'Learning Rate: {current_lr:.6f}')
            
            # Save best model
            if test_acc > best_acc and save_checkpoint:
                best_acc = test_acc
                self.save_checkpoint(epoch, test_acc, 'phase2_best_model.pth')
                print(f'New best accuracy: {best_acc:.2f}%')
        
        print(f'\\nPhase 2 training completed! Best test accuracy: {best_acc:.2f}%')
        return self.train_losses, self.train_accuracies, self.test_losses, self.test_accuracies
    
    def save_checkpoint(self, epoch, accuracy, filename):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'centers': self.centers.data,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'accuracy': accuracy,
            'gamma': self.gamma,
            'lambda_cls': self.lambda_cls,
            'lambda_kmeans': self.lambda_kmeans,
            'train_losses': self.train_losses,
            'train_accuracies': self.train_accuracies,
            'test_losses': self.test_losses,
            'test_accuracies': self.test_accuracies,
            'kmeans_losses': self.kmeans_losses,
            'margin_violations': self.margin_violations,
            'intra_distances': self.intra_distances,
            'learning_rates': self.learning_rates
        }
        torch.save(checkpoint, filename)
    
    def visualize_training_progress(self, save_path='phase2_training.png'):
        """Visualize Phase 2 training progress"""
        fig, ((ax1, ax2), (ax3, ax4), (ax5, ax6)) = plt.subplots(3, 2, figsize=(15, 18))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        # Loss plots
        ax1.plot(epochs, self.train_losses, label='Total Loss', color='blue')
        ax1.set_title('Training Loss vs Epochs')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plots
        ax2.plot(epochs, self.train_accuracies, label='Train Accuracy', color='blue')
        ax2.plot(epochs, self.test_accuracies, label='Test Accuracy', color='red')
        ax2.set_title('Accuracy vs Epochs')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        # K-means loss
        ax3.plot(epochs, self.kmeans_losses, color='green')
        ax3.set_title('L_kmeans Loss vs Epochs')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('L_kmeans Loss')
        ax3.grid(True)
        
        # Margin violations
        ax4.plot(epochs, self.margin_violations, color='red')
        ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax4.set_title('Margin Violations (L∞) vs Epochs')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Margin Violation Sum')
        ax4.grid(True)
        
        # Intra-class distances
        ax5.plot(epochs, self.intra_distances, color='orange')
        ax5.set_title('Average Intra-Class Distance (L2) vs Epochs')
        ax5.set_xlabel('Epoch')
        ax5.set_ylabel('Average L2 Distance')
        ax5.grid(True)
        
        # Learning rate
        ax6.plot(epochs, self.learning_rates, color='purple')
        ax6.set_title('Learning Rate vs Epochs')
        ax6.set_xlabel('Epoch')
        ax6.set_ylabel('Learning Rate')
        ax6.grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """Main function to run Phase 2 training"""
    trainer = Phase2Trainer()
    
    # Train with joint loss
    train_losses, train_accs, test_losses, test_accs = trainer.train(
        epochs=100, 
        lambda_cls=1.0, 
        lambda_kmeans=0.1
    )
    
    # Visualize results
    trainer.visualize_training_progress()
    
    print("Phase 2 training completed!")


if __name__ == "__main__":
    main()
