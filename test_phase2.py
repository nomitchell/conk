"""
Test script to verify Phase 2 joint training implementation
"""
import torch
import torch.nn as nn
from phase2_training import Phase2Trainer, KMeansLoss
from resnet import resnet18
import numpy as np

def test_kmeans_loss():
    """Test the KMeansLoss implementation"""
    print("Testing KMeansLoss implementation...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create test data
    batch_size = 32
    feature_dim = 512
    num_classes = 10
    gamma = 2.0
    
    features = torch.randn(batch_size, feature_dim, device=device, requires_grad=True)
    labels = torch.randint(0, num_classes, (batch_size,), device=device)
    centers = torch.randn(num_classes, feature_dim, device=device, requires_grad=True)
    
    # Test loss computation
    kmeans_loss = KMeansLoss(gamma=gamma, num_classes=num_classes)
    intra_loss, margin_loss = kmeans_loss(features, labels, centers)
    
    print(f"✓ KMeansLoss computation successful")
    print(f"  Intra-class loss (L2): {intra_loss:.4f}")
    print(f"  Margin loss (L∞): {margin_loss:.4f}")
    
    # Test that losses are non-negative
    assert intra_loss >= 0, "Intra-class loss should be non-negative"
    assert margin_loss >= 0, "Margin loss should be non-negative"
    
    # Test that losses are differentiable
    total_loss = intra_loss + margin_loss
    total_loss.backward()
    
    print(f"✓ Gradient computation successful")

def test_phase2_initialization():
    """Test Phase 2 trainer initialization"""
    print("\\nTesting Phase 2 trainer initialization...")
    
    # Create a dummy Phase 1 results file
    dummy_results = {
        'baseline_accuracy': 92.5,
        'quantized_accuracy': 89.2,
        'accuracy_drop': 3.3,
        'avg_intra_class_distance': 1.234,
        'min_inter_class_distance': 2.567
    }
    torch.save(dummy_results, 'test_phase1_results.pth')
    
    # Create a dummy Phase 0 model
    dummy_model = resnet18(use_quantizer=False)
    dummy_checkpoint = {
        'epoch': 50,
        'model_state_dict': dummy_model.state_dict(),
        'accuracy': 92.5
    }
    torch.save(dummy_checkpoint, 'test_best_model.pth')
    
    try:
        # Test trainer initialization
        trainer = Phase2Trainer(
            phase1_results_path='test_phase1_results.pth',
            model_path='test_best_model.pth'
        )
        
        print(f"✓ Phase 2 trainer initialized successfully")
        print(f"  Loaded margin γ = {trainer.gamma:.4f}")
        print(f"  Model feature dim = {trainer.model.feature_dim}")
        print(f"  Centers shape = {trainer.centers.shape}")
        
        # Test that centers are learnable parameters
        assert trainer.centers.requires_grad, "Centers should be learnable parameters"
        
        # Test loss initialization
        assert trainer.kmeans_loss.gamma == trainer.gamma, "Loss gamma should match trainer gamma"
        
        print(f"✓ All initialization checks passed")
        
    finally:
        # Cleanup
        import os
        if os.path.exists('test_phase1_results.pth'):
            os.remove('test_phase1_results.pth')
        if os.path.exists('test_best_model.pth'):
            os.remove('test_best_model.pth')

def test_em_step_logic():
    """Test the EM-step logic in training"""
    print("\\nTesting EM-step logic...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create simplified test setup
    model = resnet18(use_quantizer=False).to(device)
    centers = nn.Parameter(torch.randn(10, 512, device=device))
    
    # Test data
    batch_size = 16
    test_input = torch.randn(batch_size, 3, 32, 32, device=device)
    test_labels = torch.randint(0, 10, (batch_size,), device=device)
    
    # E-step: Extract features and compute assignments
    model.eval()
    with torch.no_grad():
        features = model.get_features(test_input)
        distances_to_centers = torch.cdist(features, centers)
        assignments = distances_to_centers.argmin(dim=1)
    
    print(f"✓ E-step completed")
    print(f"  Features shape: {features.shape}")
    print(f"  Distance matrix shape: {distances_to_centers.shape}")
    print(f"  Assignments shape: {assignments.shape}")
    
    # M-step: Compute losses
    model.train()
    
    # Classification loss
    logits = model.classify(features)
    cls_loss = nn.CrossEntropyLoss()(logits, test_labels)
    
    # K-means loss
    kmeans_loss_fn = KMeansLoss(gamma=2.0, num_classes=10)
    intra_loss, margin_loss = kmeans_loss_fn(features, test_labels, centers)
    
    # Combined loss
    total_loss = cls_loss + 0.1 * (intra_loss + margin_loss)
    
    print(f"✓ M-step completed")
    print(f"  Classification loss: {cls_loss:.4f}")
    print(f"  Intra-class loss: {intra_loss:.4f}")
    print(f"  Margin loss: {margin_loss:.4f}")
    print(f"  Total loss: {total_loss:.4f}")
    
    # Test gradient computation
    total_loss.backward()
    
    # Check that both model and centers have gradients
    model_has_grad = any(p.grad is not None for p in model.parameters())
    centers_has_grad = centers.grad is not None
    
    assert model_has_grad, "Model parameters should have gradients"
    assert centers_has_grad, "Centers should have gradients"
    
    print(f"✓ Gradient computation successful")
    print(f"  Model gradients: {model_has_grad}")
    print(f"  Centers gradients: {centers_has_grad}")

def test_distance_norms():
    """Test that correct distance norms are used"""
    print("\\nTesting distance norm specifications...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Test data
    features = torch.randn(20, 512, device=device)
    labels = torch.randint(0, 10, (20,), device=device)
    centers = torch.randn(10, 512, device=device)
    
    kmeans_loss = KMeansLoss(gamma=2.0, num_classes=10)
    
    # Manually compute expected losses
    
    # 1. Intra-class loss should use L2 norm
    expected_intra = 0.0
    for class_id in range(10):
        class_mask = (labels == class_id)
        if class_mask.sum() > 0:
            class_features = features[class_mask]
            class_center = centers[class_id]
            # L2 distances
            l2_distances = torch.norm(class_features - class_center, p=2, dim=1)
            expected_intra += l2_distances.sum()
    expected_intra = expected_intra / len(features)
    
    # 2. Margin loss should use L∞ norm
    centers_i = centers.unsqueeze(1)
    centers_j = centers.unsqueeze(0)
    diff = torch.abs(centers_i - centers_j)
    l_inf_distances = diff.max(dim=2)[0]
    l_inf_distances.fill_diagonal_(float('inf'))
    expected_margin = torch.relu(2.0 - l_inf_distances).sum()
    
    # Compare with actual implementation
    actual_intra, actual_margin = kmeans_loss(features, labels, centers)
    
    print(f"✓ Distance norm verification:")
    print(f"  Expected intra (L2): {expected_intra:.4f}")
    print(f"  Actual intra (L2):   {actual_intra:.4f}")
    print(f"  Expected margin (L∞): {expected_margin:.4f}")
    print(f"  Actual margin (L∞):   {actual_margin:.4f}")
    
    # Allow small numerical differences
    assert torch.allclose(actual_intra, expected_intra, atol=1e-5), "Intra-class loss mismatch"
    assert torch.allclose(actual_margin, expected_margin, atol=1e-5), "Margin loss mismatch"
    
    print(f"✓ All distance norm tests passed")

def test_hyperparameter_effects():
    """Test that hyperparameters have expected effects"""
    print("\\nTesting hyperparameter effects...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    features = torch.randn(20, 512, device=device)
    labels = torch.randint(0, 10, (20,), device=device)
    centers = torch.randn(10, 512, device=device)
    
    # Test different gamma values
    gamma_low = KMeansLoss(gamma=0.5, num_classes=10)
    gamma_high = KMeansLoss(gamma=5.0, num_classes=10)
    
    _, margin_low = gamma_low(features, labels, centers)
    _, margin_high = gamma_high(features, labels, centers)
    
    print(f"✓ Gamma effect test:")
    print(f"  Low gamma (0.5) margin loss: {margin_low:.4f}")
    print(f"  High gamma (5.0) margin loss: {margin_high:.4f}")
    
    # Higher gamma should generally lead to higher margin loss
    # (since more centers will violate the larger margin)
    print(f"  Higher gamma leads to higher margin loss: {margin_high >= margin_low}")

if __name__ == "__main__":
    print("🧪 Testing Phase 2 Implementation")
    print("=" * 50)
    
    test_kmeans_loss()
    test_phase2_initialization()
    test_em_step_logic()
    test_distance_norms()
    test_hyperparameter_effects()
    
    print("\\n🎉 All Phase 2 tests passed!")
    print("Phase 2 implementation is ready for training.")
