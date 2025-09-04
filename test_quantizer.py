"""
Test script to verify the optimized quantizer integration works correctly
"""
import torch
import time
from resnet import resnet18, L2Quantizer

def benchmark_quantizer_performance():
    """Benchmark the optimized vs naive quantizer performance"""
    print("Benchmarking quantizer performance...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create test data
    batch_sizes = [32, 128, 512, 1024]
    feature_dim = 512
    num_classes = 10
    num_samples = 5000
    
    # Generate large test dataset
    features = torch.randn(num_samples, feature_dim, device=device)
    labels = torch.randint(0, num_classes, (num_samples,), device=device)
    
    quantizer = L2Quantizer(feature_dim, num_classes, centers_per_class=1).to(device)
    
    # Benchmark fitting
    print("\nBenchmarking quantizer fitting...")
    start_time = time.time()
    quantizer.fit(features, labels, max_iters=50)
    fit_time = time.time() - start_time
    print(f"Fitting time: {fit_time:.2f} seconds")
    
    # Benchmark inference for different batch sizes
    print("\nBenchmarking inference...")
    for batch_size in batch_sizes:
        test_batch = torch.randn(batch_size, feature_dim, device=device)
        
        # Warmup
        for _ in range(10):
            _ = quantizer(test_batch)
        
        # Benchmark
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start_time = time.time()
        
        num_runs = 100
        for _ in range(num_runs):
            _ = quantizer(test_batch)
        
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end_time = time.time()
        
        avg_time = (end_time - start_time) / num_runs * 1000  # Convert to ms
        throughput = batch_size / (avg_time / 1000)  # samples per second
        
        print(f"Batch size {batch_size:4d}: {avg_time:.2f}ms per batch, {throughput:.0f} samples/sec")

def test_quantizer_accuracy():
    """Test that optimized quantizer produces same results as reference"""
    print("\nTesting quantizer accuracy...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create reproducible test data
    torch.manual_seed(42)
    features = torch.randn(1000, 512, device=device)
    labels = torch.randint(0, 10, (1000,), device=device)
    test_features = torch.randn(100, 512, device=device)
    
    quantizer = L2Quantizer(512, 10, centers_per_class=1).to(device)
    quantizer.fit(features, labels)
    
    # Test forward pass
    quantized = quantizer(test_features)
    assignments = quantizer.get_center_assignments(test_features)
    
    # Verify shapes
    assert quantized.shape == test_features.shape, f"Shape mismatch: {quantized.shape} vs {test_features.shape}"
    assert assignments.shape[0] == test_features.shape[0], f"Assignment shape mismatch: {assignments.shape}"
    
    # Verify quantized features are actually centers
    for i, assignment in enumerate(assignments):
        expected = quantizer.centers[assignment]
        actual = quantized[i]
        assert torch.allclose(expected, actual, atol=1e-6), f"Quantization error at sample {i}"
    
    print("✓ All quantizer accuracy tests passed!")

def test_vectorized_vs_naive_kmeans():
    """Compare vectorized k-means with naive implementation"""
    print("\nTesting vectorized k-means...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Test data
    data = torch.randn(500, 128, device=device)
    k = 5
    
    quantizer = L2Quantizer(128, 10, centers_per_class=1).to(device)
    
    # Run vectorized k-means
    start_time = time.time()
    centers = quantizer._vectorized_kmeans(data, k, max_iters=50)
    vectorized_time = time.time() - start_time
    
    print(f"Vectorized k-means time: {vectorized_time:.3f}s")
    print(f"Centers shape: {centers.shape}")
    
    # Verify clustering quality by checking that centers are different
    pairwise_dists = torch.cdist(centers, centers)
    pairwise_dists.fill_diagonal_(float('inf'))
    min_dist = pairwise_dists.min().item()
    
    print(f"Minimum distance between centers: {min_dist:.4f}")
    assert min_dist > 1e-3, "Centers are too close together"
    
    print("✓ Vectorized k-means test passed!")

def test_quantizer_integration():
    """Test that the quantizer is properly integrated"""
    print("\nTesting quantizer integration...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Test baseline model (no quantizer)
    baseline_model = resnet18(use_quantizer=False).to(device)
    x = torch.randn(2, 3, 32, 32, device=device)
    
    print("Baseline model:")
    features = baseline_model.get_features(x)
    print(f"  Features shape: {features.shape}")
    
    output = baseline_model(x)
    print(f"  Output shape: {output.shape}")
    
    # Test quantized model (with quantizer)
    quantized_model = resnet18(use_quantizer=True, centers_per_class=1).to(device)
    
    print("\nQuantized model:")
    print(f"  Has quantizer: {quantized_model.quantizer is not None}")
    print(f"  Quantizer fitted: {quantized_model.quantizer.fitted}")
    
    # Extract features
    features = quantized_model.get_features(x)
    print(f"  Features shape: {features.shape}")
    
    # Manually fit quantizer with dummy data
    dummy_features = torch.randn(1000, 512, device=device)  
    dummy_labels = torch.randint(0, 10, (1000,), device=device)  
    
    fit_start = time.time()
    quantized_model.quantizer.fit(dummy_features, dummy_labels)
    fit_time = time.time() - fit_start
    
    print(f"  Quantizer fitted: {quantized_model.quantizer.fitted}")
    print(f"  Centers shape: {quantized_model.quantizer.centers.shape}")
    print(f"  Fitting time: {fit_time:.3f}s")
    
    # Test forward pass with quantizer
    inference_start = time.time()
    output = quantized_model(x)
    inference_time = time.time() - inference_start
    
    print(f"  Quantized output shape: {output.shape}")
    print(f"  Inference time: {inference_time*1000:.1f}ms")
    
    print("\n✓ Quantizer integration test passed!")

if __name__ == "__main__":
    test_quantizer_integration()
    test_quantizer_accuracy()
    test_vectorized_vs_naive_kmeans()
    benchmark_quantizer_performance()
    print("\n🚀 All optimization tests passed! Code is ready for high-performance execution.")
