#!/usr/bin/env python3
"""
修复checkpoint中的状态不匹配问题
"""

import torch
import os
import sys

def fix_checkpoint_state_mismatch(checkpoint_path, output_path=None):
    """
    修复checkpoint中的状态不匹配问题
    
    Args:
        checkpoint_path: 原始checkpoint路径
        output_path: 修复后的checkpoint保存路径，如果为None则覆盖原文件
    """
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # 获取模型状态字典
    model_state_dict = checkpoint['model_state_dict']
    
    # 需要修复的键（membrane_potential状态）
    membrane_keys = [k for k in model_state_dict.keys() if 'membrane_potential' in k]
    
    print(f"Found membrane_potential keys: {membrane_keys}")
    
    # 修复每个membrane_potential状态
    for key in membrane_keys:
        original_shape = model_state_dict[key].shape
        print(f"Original shape for {key}: {original_shape}")
        
        # 重置为初始状态 [1, 1, 1, feature_dim]
        feature_dim = original_shape[-1]
        new_state = torch.zeros(1, 1, 1, feature_dim)
        model_state_dict[key] = new_state
        
        print(f"Fixed shape for {key}: {new_state.shape}")
    
    # 保存修复后的checkpoint
    if output_path is None:
        output_path = checkpoint_path
    
    print(f"Saving fixed checkpoint to {output_path}")
    torch.save(checkpoint, output_path)
    print("Checkpoint fixed successfully!")

def main():
    if len(sys.argv) < 2:
        print("Usage: python fix_checkpoint.py <checkpoint_path> [output_path]")
        print("Example: python fix_checkpoint.py checkpoints/latest.pth")
        return
    
    checkpoint_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint file not found: {checkpoint_path}")
        return
    
    fix_checkpoint_state_mismatch(checkpoint_path, output_path)

if __name__ == "__main__":
    main()
