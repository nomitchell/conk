"""
Complete pipeline demonstration: Phase 0 → Phase 1 → Phase 2
"""
import torch
import os
from train import CIFAR10Trainer
from phase1_analysis import Phase1Analyzer
from phase2_training import Phase2Trainer
from resnet import resnet18

def run_complete_pipeline(quick_test=False):
    """
    Run the complete 3-phase pipeline
    
    Args:
        quick_test: If True, use reduced epochs for testing
    """
    
    print("🚀 Starting Complete Multi-Phase Training Pipeline")
    print("=" * 60)
    
    # Phase parameters
    if quick_test:
        phase0_epochs = 5
        phase2_epochs = 10
        print("⚡ Quick test mode: reduced epochs")
    else:
        phase0_epochs = 50
        phase2_epochs = 100
        print("🏃 Full training mode")
    
    # ==================== PHASE 0: Baseline Training ====================
    print("\\n📈 PHASE 0: Establish High-Performance Baseline")
    print("-" * 40)
    
    if not os.path.exists('best_model.pth'):
        print("Training baseline model...")
        
        # Create and train baseline model
        baseline_model = resnet18(use_quantizer=False)
        trainer = CIFAR10Trainer(baseline_model)
        
        # Train the model
        trainer.train(epochs=phase0_epochs)
        
        print(f"✅ Phase 0 completed. Model saved to 'best_model.pth'")
    else:
        print("✅ Phase 0 model already exists. Loading...")
        checkpoint = torch.load('best_model.pth', map_location='cpu')
        print(f"   Baseline accuracy: {checkpoint['accuracy']:.2f}%")
    
    # ==================== PHASE 1: Post-Hoc Analysis ====================
    print("\\n🔍 PHASE 1: Post-Hoc Quantization Analysis")
    print("-" * 40)
    
    if not os.path.exists('phase1_results.pth'):
        print("Running post-hoc quantization analysis...")
        
        # Run Phase 1 analysis
        analyzer = Phase1Analyzer(model_path='best_model.pth')
        phase1_results = analyzer.run_analysis()
        
        print(f"✅ Phase 1 completed. Results saved to 'phase1_results.pth'")
    else:
        print("✅ Phase 1 results already exist. Loading...")
        phase1_results = torch.load('phase1_results.pth', map_location='cpu')
        print(f"   Baseline accuracy: {phase1_results['baseline_accuracy']:.2f}%")
        print(f"   Quantized accuracy: {phase1_results['quantized_accuracy']:.2f}%")
        print(f"   Accuracy drop: {phase1_results['accuracy_drop']:.2f}%")
        print(f"   Baseline margin γ: {phase1_results['min_inter_class_distance']:.4f}")
    
    # ==================== PHASE 2: Joint Training ====================
    print("\\n🎯 PHASE 2: Joint Training with L_kmeans Loss")
    print("-" * 40)
    
    print("Starting joint training...")
    
    # Create Phase 2 trainer
    phase2_trainer = Phase2Trainer(
        phase1_results_path='phase1_results.pth',
        model_path='best_model.pth'
    )
    
    # Train with joint loss
    print(f"Training for {phase2_epochs} epochs...")
    phase2_trainer.train(
        epochs=phase2_epochs,
        lambda_cls=1.0,
        lambda_kmeans=0.1
    )
    
    print(f"✅ Phase 2 completed. Model saved to 'phase2_best_model.pth'")
    
    # ==================== SUMMARY ====================
    print("\\n📊 PIPELINE SUMMARY")
    print("=" * 60)
    
    # Load all results
    phase0_checkpoint = torch.load('best_model.pth', map_location='cpu')
    phase1_results = torch.load('phase1_results.pth', map_location='cpu')
    
    print(f"Phase 0 (Baseline):")
    print(f"  ✓ Clean test accuracy: {phase0_checkpoint['accuracy']:.2f}%")
    
    print(f"\\nPhase 1 (Post-hoc Analysis):")
    print(f"  ✓ Quantized accuracy: {phase1_results['quantized_accuracy']:.2f}%")
    print(f"  ✓ Accuracy drop: {phase1_results['accuracy_drop']:.2f}%")
    print(f"  ✓ Baseline margin γ: {phase1_results['min_inter_class_distance']:.4f}")
    print(f"  ✓ Avg intra-class dist: {phase1_results['avg_intra_class_distance']:.4f}")
    
    print(f"\\nPhase 2 (Joint Training):")
    print(f"  ✓ Final test accuracy: {phase2_trainer.test_accuracies[-1]:.2f}%")
    print(f"  ✓ Final L_kmeans loss: {phase2_trainer.kmeans_losses[-1]:.4f}")
    print(f"  ✓ Final margin violations: {phase2_trainer.margin_violations[-1]:.4f}")
    print(f"  ✓ Final intra-class dist: {phase2_trainer.intra_distances[-1]:.4f}")
    
    # Performance comparison
    phase0_acc = phase0_checkpoint['accuracy']
    phase1_acc = phase1_results['quantized_accuracy']
    phase2_acc = phase2_trainer.test_accuracies[-1]
    
    print(f"\\n🎯 PERFORMANCE COMPARISON:")
    print(f"  Phase 0 → Phase 1: {phase0_acc:.2f}% → {phase1_acc:.2f}% ({phase1_acc - phase0_acc:+.2f}%)")
    print(f"  Phase 1 → Phase 2: {phase1_acc:.2f}% → {phase2_acc:.2f}% ({phase2_acc - phase1_acc:+.2f}%)")
    print(f"  Overall: {phase0_acc:.2f}% → {phase2_acc:.2f}% ({phase2_acc - phase0_acc:+.2f}%)")
    
    # Geometric improvements
    phase1_intra = phase1_results['avg_intra_class_distance']
    phase2_intra = phase2_trainer.intra_distances[-1]
    phase1_margin = phase1_results['min_inter_class_distance']
    phase2_margin_violations = phase2_trainer.margin_violations[-1]
    
    print(f"\\n📏 GEOMETRIC IMPROVEMENTS:")
    print(f"  Intra-class distance: {phase1_intra:.4f} → {phase2_intra:.4f} ({phase2_intra - phase1_intra:+.4f})")
    print(f"  Margin violations: N/A → {phase2_margin_violations:.4f}")
    print(f"  Target margin γ: {phase1_margin:.4f}")
    
    print("\\n🎉 Complete pipeline finished successfully!")
    
    return {
        'phase0_accuracy': phase0_acc,
        'phase1_accuracy': phase1_acc,
        'phase2_accuracy': phase2_acc,
        'phase1_intra_distance': phase1_intra,
        'phase2_intra_distance': phase2_intra,
        'baseline_margin': phase1_margin,
        'final_margin_violations': phase2_margin_violations
    }

def quick_pipeline_test():
    """Run a quick test of the pipeline with reduced epochs"""
    print("🧪 Running Quick Pipeline Test")
    print("=" * 40)
    
    results = run_complete_pipeline(quick_test=True)
    
    # Verify expected behaviors
    print("\\n✅ VERIFICATION:")
    
    # Check that Phase 2 maintained reasonable accuracy
    phase2_acc = results['phase2_accuracy']
    phase0_acc = results['phase0_accuracy']
    accuracy_retention = phase2_acc / phase0_acc
    
    print(f"  Accuracy retention: {accuracy_retention:.1%}")
    if accuracy_retention > 0.85:  # Should retain >85% of original accuracy
        print("  ✓ Good accuracy retention")
    else:
        print("  ⚠️  Low accuracy retention (may need more training)")
    
    # Check that intra-class distances improved
    intra_improvement = results['phase1_intra_distance'] - results['phase2_intra_distance']
    print(f"  Intra-class distance improvement: {intra_improvement:+.4f}")
    if intra_improvement > 0:
        print("  ✓ Intra-class distances decreased (clusters tightened)")
    else:
        print("  ⚠️  Intra-class distances increased (may need tuning)")
    
    # Check margin violations
    margin_violations = results['final_margin_violations']
    print(f"  Final margin violations: {margin_violations:.4f}")
    if margin_violations < results['baseline_margin']:
        print("  ✓ Margin violations under control")
    else:
        print("  ⚠️  High margin violations (may need stronger λ_kmeans)")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run the complete multi-phase training pipeline")
    parser.add_argument('--quick', action='store_true', help='Run quick test with reduced epochs')
    parser.add_argument('--test-only', action='store_true', help='Just run verification tests')
    
    args = parser.parse_args()
    
    if args.test_only:
        quick_pipeline_test()
    elif args.quick:
        run_complete_pipeline(quick_test=True)
    else:
        run_complete_pipeline(quick_test=False)
