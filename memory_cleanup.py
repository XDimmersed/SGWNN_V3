#!/usr/bin/env python3
"""
CUDA内存清理工具
解决CUDA out of memory问题
"""

import torch
import gc
import os
import subprocess
import sys

def clear_cuda_memory():
    """清理CUDA内存"""
    print("🧹 清理CUDA内存...")
    
    # 清理PyTorch缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print("✅ PyTorch CUDA缓存已清理")
    
    # 强制垃圾回收
    gc.collect()
    print("✅ Python垃圾回收完成")
    
    # 显示内存使用情况
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        free = total - allocated
        
        print(f"📊 GPU内存状态:")
        print(f"   - 总内存: {total:.2f} GB")
        print(f"   - 已分配: {allocated:.2f} GB")
        print(f"   - 已保留: {reserved:.2f} GB")
        print(f"   - 可用: {free:.2f} GB")

def kill_gpu_processes():
    """终止占用GPU的进程"""
    print("🔪 查找并终止GPU进程...")
    
    try:
        # 查找GPU进程
        result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader,nounits'], 
                              capture_output=True, text=True)
        
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            if lines and lines[0]:  # 如果有进程
                print("发现GPU进程:")
                for line in lines:
                    parts = line.split(', ')
                    if len(parts) >= 3:
                        pid, name, memory = parts[0], parts[1], parts[2]
                        print(f"   - PID: {pid}, 进程: {name}, 内存: {memory} MB")
                
                # 询问是否终止
                response = input("是否终止这些进程? (y/N): ").strip().lower()
                if response == 'y':
                    for line in lines:
                        parts = line.split(', ')
                        if len(parts) >= 1:
                            pid = parts[0]
                            try:
                                os.kill(int(pid), 9)
                                print(f"✅ 已终止进程 {pid}")
                            except (ProcessLookupError, PermissionError) as e:
                                print(f"❌ 无法终止进程 {pid}: {e}")
            else:
                print("✅ 没有发现GPU进程")
        else:
            print("❌ 无法查询GPU进程")
            
    except FileNotFoundError:
        print("❌ nvidia-smi 未找到，无法查询GPU进程")
    except Exception as e:
        print(f"❌ 查询GPU进程时出错: {e}")

def set_memory_fraction(fraction=0.8):
    """设置PyTorch内存使用比例"""
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(fraction)
        print(f"✅ 设置GPU内存使用比例为 {fraction*100}%")

def optimize_memory_settings():
    """优化内存设置"""
    print("⚙️ 优化内存设置...")
    
    # 设置内存使用比例
    set_memory_fraction(0.7)  # 只使用70%的GPU内存
    
    # 设置环境变量
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'
    print("✅ 设置PyTorch内存分配策略")
    
    # 禁用CUDA缓存
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    print("✅ 启用CUDA同步模式")

def main():
    """主函数"""
    print("🔧 CUDA内存清理工具")
    print("=" * 50)
    
    # 检查CUDA可用性
    if not torch.cuda.is_available():
        print("❌ CUDA不可用，无法进行内存清理")
        return
    
    print(f"✅ 检测到CUDA设备: {torch.cuda.get_device_name(0)}")
    
    # 显示初始内存状态
    clear_cuda_memory()
    
    # 询问是否终止其他进程
    print("\n" + "=" * 50)
    kill_gpu_processes()
    
    # 优化内存设置
    print("\n" + "=" * 50)
    optimize_memory_settings()
    
    # 最终内存状态
    print("\n" + "=" * 50)
    clear_cuda_memory()
    
    print("\n✅ 内存清理完成！")
    print("💡 建议使用以下命令训练:")
    print("   python train_emergency_fix.py --config memory")
    print("   python train_emergency_fix.py --config ultra_memory")

if __name__ == "__main__":
    main()
