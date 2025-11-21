"""
Test script to verify NaN fixes are working
"""

import os
import sys
import torch
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.models import SGWCNClassifier
from configs.sgwcn_config import ConfigPresets


def test_model_forward():
    """Test model forward pass for NaN values"""
    print("🧪 Testing model forward pass...")
    
    config = ConfigPresets.nan_fixed()
    model = SGWCNClassifier(
        input_dim=config.input_dim,
        hidden_dims=config.hidden_dims,
        num_classes=config.num_classes,
        num_time_steps=config.num_time_steps,
        k_neighbors=config.k_neighbors,
        chebyshev_order=config.chebyshev_order,
        beta=config.beta,
        lambda_param=config.lambda_param,
        epsilon=config.epsilon,
        tau_mem=config.tau_mem,
        theta_pos=config.theta_pos,
        theta_neg=config.theta_neg,
        dropout=config.dropout,
        use_faiss=config.use_faiss,
        readout_mode=config.readout_mode
    )
    
    model.eval()
    
    # Test with different input sizes
    test_cases = [
        (2, 256, 3),   # Small batch
        (4, 512, 3),   # Medium batch
        (8, 1024, 3),  # Large batch
    ]
    
    for batch_size, num_points, input_dim in test_cases:
        print(f"  Testing batch_size={batch_size}, num_points={num_points}")
        
        # Create dummy input
        dummy_input = torch.randn(batch_size, num_points, input_dim)
        
        # Check for NaN in input
        if torch.isnan(dummy_input).any():
            print(f"    ❌ NaN in input!")
            continue
        
        try:
            with torch.no_grad():
                output = model(dummy_input)
                
                # Check for NaN in output
                if torch.isnan(output).any():
                    print(f"    ❌ NaN in output!")
                    continue
                
                if torch.isinf(output).any():
                    print(f"    ❌ Inf in output!")
                    continue
                
                print(f"    ✅ Output shape: {output.shape}, range: [{output.min():.3f}, {output.max():.3f}]")
                
        except Exception as e:
            print(f"    ❌ Error: {e}")
            continue
    
    print("✅ Forward pass test completed")


def test_gradient_flow():
    """Test gradient flow for NaN values"""
    print("\n🧪 Testing gradient flow...")
    
    config = ConfigPresets.nan_fixed()
    model = SGWCNClassifier(
        input_dim=config.input_dim,
        hidden_dims=config.hidden_dims,
        num_classes=config.num_classes,
        num_time_steps=config.num_time_steps,
        k_neighbors=config.k_neighbors,
        chebyshev_order=config.chebyshev_order,
        beta=config.beta,
        lambda_param=config.lambda_param,
        epsilon=config.epsilon,
        tau_mem=config.tau_mem,
        theta_pos=config.theta_pos,
        theta_neg=config.theta_neg,
        dropout=config.dropout,
        use_faiss=config.use_faiss,
        readout_mode=config.readout_mode
    )
    
    model.train()
    
    # Create dummy data
    batch_size, num_points = 2, 256
    dummy_input = torch.randn(batch_size, num_points, 3, requires_grad=True)
    dummy_target = torch.randint(0, 40, (batch_size,))
    
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    print(f"  Testing gradient flow with batch_size={batch_size}, num_points={num_points}")
    
    for step in range(5):
        optimizer.zero_grad()
        
        try:
            # Forward pass
            output = model(dummy_input)
            
            # Check for NaN in output
            if torch.isnan(output).any():
                print(f"    ❌ Step {step}: NaN in output!")
                break
            
            # Compute loss
            loss = criterion(output, dummy_target)
            
            # Check for NaN in loss
            if torch.isnan(loss).any():
                print(f"    ❌ Step {step}: NaN in loss!")
                break
            
            # Backward pass
            loss.backward()
            
            # Check gradients
            total_grad_norm = 0.0
            nan_grads = 0
            
            for name, param in model.named_parameters():
                if param.grad is not None:
                    if torch.isnan(param.grad).any():
                        print(f"    ❌ Step {step}: NaN in gradient for {name}!")
                        nan_grads += 1
                    else:
                        total_grad_norm += param.grad.data.norm(2).item() ** 2
            
            if nan_grads > 0:
                print(f"    ❌ Step {step}: {nan_grads} parameters with NaN gradients!")
                break
            
            total_grad_norm = total_grad_norm ** 0.5
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            
            # Optimizer step
            optimizer.step()
            
            print(f"    ✅ Step {step}: Loss={loss.item():.4f}, GradNorm={total_grad_norm:.2f}")
            
        except Exception as e:
            print(f"    ❌ Step {step}: Error: {e}")
            break
    
    print("✅ Gradient flow test completed")


def test_spike_function():
    """Test spike function for numerical stability"""
    print("\n🧪 Testing spike function...")
    
    from src.utils.spike_utils import SpikeFunction
    
    # Test with extreme values
    test_cases = [
        (torch.tensor([[-10.0, -5.0, 0.0, 5.0, 10.0]]), 1.0, False),  # Positive threshold
        (torch.tensor([[-10.0, -5.0, 0.0, 5.0, 10.0]]), -1.0, True),  # Negative threshold
        (torch.tensor([[100.0, -100.0, 0.0]]), 0.5, False),  # Extreme values
    ]
    
    for membrane_pot, threshold, is_negative in test_cases:
        print(f"  Testing threshold={threshold}, is_negative={is_negative}")
        
        try:
            # Forward pass
            spikes = SpikeFunction.apply(membrane_pot, threshold, is_negative)
            
            if torch.isnan(spikes).any():
                print(f"    ❌ NaN in spikes!")
                continue
            
            print(f"    ✅ Spikes: {spikes}")
            
            # Test backward pass
            membrane_pot.requires_grad_(True)
            spikes = SpikeFunction.apply(membrane_pot, threshold, is_negative)
            loss = spikes.sum()
            loss.backward()
            
            if torch.isnan(membrane_pot.grad).any():
                print(f"    ❌ NaN in gradient!")
                continue
            
            print(f"    ✅ Gradient: {membrane_pot.grad}")
            
        except Exception as e:
            print(f"    ❌ Error: {e}")
            continue
    
    print("✅ Spike function test completed")


def main():
    """Run all tests"""
    print("🚀 SGWCN NaN Fix Verification")
    print("=" * 50)
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run tests
    test_model_forward()
    test_gradient_flow()
    test_spike_function()
    
    print("\n" + "=" * 50)
    print("🎉 All tests completed!")
    print("\nIf no NaN errors were reported, the fixes are working correctly.")
    print("You can now run: python run_sgwcn.py train --config nan_fixed")


if __name__ == "__main__":
    main()
