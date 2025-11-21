#!/usr/bin/env python3
"""
强制停止训练脚本
用于在训练进程不响应Ctrl+C时强制终止
"""

import os
import signal
import subprocess
import sys
import time

def find_training_processes():
    """查找训练相关的进程"""
    try:
        # 查找包含train_sgwcn.py的进程
        result = subprocess.run(['pgrep', '-f', 'train_sgwcn.py'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            pids = result.stdout.strip().split('\n')
            return [int(pid) for pid in pids if pid]
        return []
    except Exception as e:
        print(f"Error finding processes: {e}")
        return []

def force_kill_process(pid):
    """强制终止进程"""
    try:
        # 首先尝试SIGTERM
        os.kill(pid, signal.SIGTERM)
        print(f"Sent SIGTERM to process {pid}")
        time.sleep(2)
        
        # 检查进程是否还在运行
        try:
            os.kill(pid, 0)  # 检查进程是否存在
            print(f"Process {pid} still running, sending SIGKILL...")
            os.kill(pid, signal.SIGKILL)
            print(f"Sent SIGKILL to process {pid}")
        except ProcessLookupError:
            print(f"Process {pid} terminated successfully")
            
    except ProcessLookupError:
        print(f"Process {pid} not found")
    except PermissionError:
        print(f"Permission denied to kill process {pid}. Try running with sudo:")
        print(f"sudo python {__file__}")
    except Exception as e:
        print(f"Error killing process {pid}: {e}")

def main():
    print("🔍 Searching for training processes...")
    
    pids = find_training_processes()
    
    if not pids:
        print("❌ No training processes found")
        return
    
    print(f"📋 Found {len(pids)} training process(es): {pids}")
    
    for pid in pids:
        print(f"\n🛑 Terminating process {pid}...")
        force_kill_process(pid)
    
    print("\n✅ All training processes terminated")
    print("🧹 GPU memory should be released now")

if __name__ == "__main__":
    main()
