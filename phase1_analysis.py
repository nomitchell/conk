import torch
import torch.nn as nn
import numpy as np
from sklearn.cluster import KMeans
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
from resnet import resnet18
from train import CIFAR10Trainer
import torchvision.transforms as transforms
import torchvision


class Phase1Analyzer:
    """Phase 1: Post-Hoc Quantization Analysis"""
    
    def __init__(self, model_path='best_model.pth', device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model_path = model_path
        
        # Load the baseline model
        self.baseline_model = self.load_baseline_model()
        
        # Create quantized model
        self.quantized_model = resnet18(use_quantizer=True, centers_per_class=1)
        self.quantized_model.to(device)
        
        # Copy weights from baseline (except quantizer)
        self.copy_baseline_weights()
        
        # Data transforms and loaders
        self.setup_data_loaders()
        
        # Storage for analysis results
        self.analysis_results = {}
        
    def load_baseline_model(self):
        """Load the pre-trained baseline model"""
        model = resnet18(use_quantizer=False)
        
        if os.path.exists(self.model_path):
            print(f"Loading model from {self.model_path}")
            checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded model with accuracy: {checkpoint['accuracy']:.2f}%")
        else:
            print(f"Warning: Model file {self.model_path} not found. Using random weights.")
            
        model.to(self.device)
        model.eval()
        return model
    
    def copy_baseline_weights(self):
        """Copy weights from baseline to quantized model (excluding quantizer)"""
        baseline_dict = self.baseline_model.state_dict()
        quantized_dict = self.quantized_model.state_dict()
        
        # Copy all weights except quantizer-related ones
        for key in quantized_dict.keys():
            if 'quantizer' not in key and key in baseline_dict:
                quantized_dict[key] = baseline_dict[key]
        
        self.quantized_model.load_state_dict(quantized_dict)
        print("Copied baseline weights to quantized model")
    
    def setup_data_loaders(self):
        """Setup data loaders for analysis"""
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        # Training set for extracting latent vectors
        self.train_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=True, download=True, transform=transform
        )
        
        # Test set for evaluation
        self.test_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=False, download=True, transform=transform
        )
        
        self.train_loader = torch.utils.data.DataLoader(
            self.train_dataset, batch_size=256, shuffle=False, num_workers=2, persistent_workers=True
        )
        
        self.test_loader = torch.utils.data.DataLoader(
            self.test_dataset, batch_size=256, shuffle=False, num_workers=2, persistent_workers=True
        )
        
        print(f"Loaded {len(self.train_dataset)} training samples")
        print(f"Loaded {len(self.test_dataset)} test samples")
    
    def extract_latent_vectors(self):
        """Extract latent vectors from the baseline model for all training data - Optimized"""
        print("Extracting latent vectors from baseline model...")
        
        # Use larger batch size for feature extraction
        feature_loader = torch.utils.data.DataLoader(
            self.train_dataset, batch_size=512, shuffle=False, num_workers=4, pin_memory=True
        )
        
        all_features = []
        all_labels = []
        
        self.baseline_model.eval()
        
        # Pre-allocate tensors for better memory efficiency
        total_samples = len(self.train_dataset)
        feature_dim = 512  # ResNet18 feature dimension
        
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(tqdm(feature_loader, desc="Extracting features")):
                inputs = inputs.to(self.device, non_blocking=True)
                
                # Extract features using g_phi (feature extractor)
                features = self.baseline_model.get_features(inputs)
                
                # Move to CPU immediately to save GPU memory
                all_features.append(features.cpu())
                all_labels.append(targets)
                
                # Clear GPU cache periodically
                if batch_idx % 20 == 0:
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        # Concatenate all features and labels efficiently
        self.train_features = torch.cat(all_features, dim=0)
        self.train_labels = torch.cat(all_labels, dim=0)
        
        print(f"Extracted features shape: {self.train_features.shape}")
        print(f"Feature dimension: {self.train_features.shape[1]}")
        print(f"Memory usage: {self.train_features.numel() * 4 / 1024**2:.1f} MB")
        
        return self.train_features, self.train_labels
    
    def fit_quantizer(self):
        """Fit the quantizer using k-means on extracted features"""
        print("Fitting quantizer with k-means...")
        
        # Freeze the quantized model (except quantizer)
        for param in self.quantized_model.parameters():
            param.requires_grad = False
        
        # Fit the quantizer
        self.quantized_model.quantizer.fit(
            self.train_features.to(self.device), 
            self.train_labels.to(self.device)
        )
        
        print("Quantizer fitted successfully")
    
    def evaluate_baseline_accuracy(self):
        """Evaluate baseline model accuracy - Optimized"""
        print("Evaluating baseline model...")
        
        # Use larger batch size for evaluation
        eval_loader = torch.utils.data.DataLoader(
            self.test_dataset, batch_size=512, shuffle=False, num_workers=4, pin_memory=True
        )
        
        correct = 0
        total = 0
        
        self.baseline_model.eval()
        with torch.no_grad():
            for inputs, targets in tqdm(eval_loader, desc="Baseline evaluation"):
                inputs, targets = inputs.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)
                outputs = self.baseline_model(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        baseline_accuracy = 100. * correct / total
        print(f"Baseline Test Accuracy: {baseline_accuracy:.2f}%")
        
        self.analysis_results['baseline_accuracy'] = baseline_accuracy
        return baseline_accuracy
    
    def evaluate_quantized_accuracy(self):
        """Evaluate quantized model accuracy using full pipeline - Optimized"""
        print("Evaluating quantized model...")
        
        # Use larger batch size for evaluation
        eval_loader = torch.utils.data.DataLoader(
            self.test_dataset, batch_size=512, shuffle=False, num_workers=4, pin_memory=True
        )
        
        correct = 0
        total = 0
        
        self.quantized_model.eval()
        with torch.no_grad():
            for inputs, targets in tqdm(eval_loader, desc="Quantized evaluation"):
                inputs, targets = inputs.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)
                
                # Full pipeline: g_theta(Q(g_phi(input)))
                outputs = self.quantized_model(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        quantized_accuracy = 100. * correct / total
        print(f"Quantized Test Accuracy: {quantized_accuracy:.2f}%")
        
        accuracy_drop = self.analysis_results['baseline_accuracy'] - quantized_accuracy
        print(f"Accuracy Drop: {accuracy_drop:.2f}%")
        
        self.analysis_results['quantized_accuracy'] = quantized_accuracy
        self.analysis_results['accuracy_drop'] = accuracy_drop
        
        return quantized_accuracy
    
    def compute_intra_class_distances(self):
        """Compute average intra-class distances (L2) - Vectorized implementation"""
        print("Computing intra-class distances...")
        
        centers = self.quantized_model.quantizer.centers.to(self.train_features.device)
        
        # Vectorized computation for all classes at once
        intra_class_distances = []
        
        # Create class masks for all classes
        class_masks = []
        valid_classes = []
        
        for class_id in range(10):
            class_mask = (self.train_labels == class_id)
            if class_mask.sum() > 0:
                class_masks.append(class_mask)
                valid_classes.append(class_id)
        
        # Compute distances for all valid classes
        for i, class_id in enumerate(valid_classes):
            class_mask = class_masks[i]
            class_features = self.train_features[class_mask].to(self.train_features.device)
            class_center = centers[class_id].unsqueeze(0)  # [1, feature_dim]
            
            # Vectorized L2 distance computation
            distances = torch.norm(class_features - class_center, p=2, dim=1)
            avg_distance = distances.mean().item()
            
            intra_class_distances.append(avg_distance)
            print(f"Class {class_id}: Avg intra-class distance = {avg_distance:.4f}")
        
        overall_avg_intra = np.mean(intra_class_distances)
        print(f"Overall Average Intra-Class Distance (L2): {overall_avg_intra:.4f}")
        
        self.analysis_results['intra_class_distances'] = intra_class_distances
        self.analysis_results['avg_intra_class_distance'] = overall_avg_intra
        
        return overall_avg_intra
    
    def compute_inter_class_center_distances(self):
        """Compute minimum inter-class center distances (L∞) - Vectorized implementation"""
        print("Computing inter-class center distances...")
        
        centers = self.quantized_model.quantizer.centers.cpu()  # [10, feature_dim]
        
        # Vectorized computation of all pairwise L∞ distances
        # Expand centers for broadcasting: [10, 1, feature_dim] and [1, 10, feature_dim]
        centers_i = centers.unsqueeze(1)  # [10, 1, feature_dim]
        centers_j = centers.unsqueeze(0)  # [1, 10, feature_dim]
        
        # Compute L∞ distances between all pairs: [10, 10]
        diff = torch.abs(centers_i - centers_j)  # [10, 10, feature_dim]
        l_inf_distances = diff.max(dim=2)[0]  # [10, 10]
        
        # Set diagonal to infinity to exclude self-distances
        l_inf_distances.fill_diagonal_(float('inf'))
        
        # Find minimum distance for each class
        min_inter_distances = l_inf_distances.min(dim=1)[0].tolist()
        
        for i, min_dist in enumerate(min_inter_distances):
            print(f"Class {i}: Min inter-class center distance (L∞) = {min_dist:.4f}")
        
        overall_min_inter = min(min_inter_distances)
        print(f"Minimum Inter-Class Center Distance (L∞): {overall_min_inter:.4f}")
        
        self.analysis_results['min_inter_distances'] = min_inter_distances
        self.analysis_results['min_inter_class_distance'] = overall_min_inter
        
        return overall_min_inter
    
    def visualize_results(self, save_path='phase1_analysis.png'):
        """Visualize analysis results"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy comparison
        accuracies = [self.analysis_results['baseline_accuracy'], 
                     self.analysis_results['quantized_accuracy']]
        ax1.bar(['Baseline', 'Quantized'], accuracies, color=['blue', 'red'])
        ax1.set_ylabel('Accuracy (%)')
        ax1.set_title('Baseline vs Quantized Accuracy')
        ax1.set_ylim([0, 100])
        for i, v in enumerate(accuracies):
            ax1.text(i, v + 1, f'{v:.2f}%', ha='center', va='bottom')
        
        # Intra-class distances per class
        if 'intra_class_distances' in self.analysis_results:
            ax2.bar(range(10), self.analysis_results['intra_class_distances'], color='green')
            ax2.set_xlabel('Class')
            ax2.set_ylabel('Average L2 Distance')
            ax2.set_title('Intra-Class Distances')
            ax2.set_xticks(range(10))
        
        # Inter-class minimum distances per class
        if 'min_inter_distances' in self.analysis_results:
            ax3.bar(range(10), self.analysis_results['min_inter_distances'], color='orange')
            ax3.set_xlabel('Class')
            ax3.set_ylabel('Min L∞ Distance to Other Centers')
            ax3.set_title('Inter-Class Center Distances')
            ax3.set_xticks(range(10))
        
        # Summary metrics
        metrics = ['Accuracy Drop', 'Avg Intra-Class Dist', 'Min Inter-Class Dist']
        values = [
            self.analysis_results.get('accuracy_drop', 0),
            self.analysis_results.get('avg_intra_class_distance', 0),
            self.analysis_results.get('min_inter_class_distance', 0)
        ]
        
        bars = ax4.bar(metrics, values, color=['red', 'green', 'orange'])
        ax4.set_ylabel('Value')
        ax4.set_title('Summary Metrics')
        ax4.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def print_summary(self):
        """Print a summary of Phase 1 analysis results"""
        print("\n" + "="*60)
        print("PHASE 1: POST-HOC QUANTIZATION ANALYSIS SUMMARY")
        print("="*60)
        
        print(f"Baseline Test Accuracy: {self.analysis_results['baseline_accuracy']:.2f}%")
        print(f"Quantized Test Accuracy: {self.analysis_results['quantized_accuracy']:.2f}%")
        print(f"Accuracy Drop: {self.analysis_results['accuracy_drop']:.2f}%")
        print()
        print(f"Average Intra-Class Distance (L2): {self.analysis_results['avg_intra_class_distance']:.4f}")
        print(f"Minimum Inter-Class Center Distance (L∞): {self.analysis_results['min_inter_class_distance']:.4f}")
        print()
        print("This minimum inter-class distance serves as the baseline margin γ for Phase 2.")
        print("="*60)
    
    def run_analysis(self):
        """Run the complete Phase 1 analysis"""
        print("Starting Phase 1: Post-Hoc Quantization Analysis")
        
        # Step 1: Extract latent vectors
        self.extract_latent_vectors()
        
        # Step 2: Fit quantizer
        self.fit_quantizer()
        
        # Step 3: Evaluate baseline accuracy
        self.evaluate_baseline_accuracy()
        
        # Step 4: Evaluate quantized accuracy
        self.evaluate_quantized_accuracy()
        
        # Step 5: Compute geometric properties
        self.compute_intra_class_distances()
        self.compute_inter_class_center_distances()
        
        # Step 6: Visualize and summarize
        self.visualize_results()
        self.print_summary()
        
        return self.analysis_results


def main():
    """Main function to run Phase 1 analysis"""
    analyzer = Phase1Analyzer()
    results = analyzer.run_analysis()
    
    # Save results
    torch.save(results, 'phase1_results.pth')
    print("Results saved to phase1_results.pth")


if __name__ == "__main__":
    main()
