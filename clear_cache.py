#!/usr/bin/env python3
"""
Simple script to clear RAM cache and free memory.
"""

import gc
import torch
import os
import subprocess
import sys

def clear_python_cache():
    """Clear Python garbage collection and PyTorch cache"""
    print("Clearing Python garbage collection...")
    collected = gc.collect()
    print(f"Collected {collected} objects")

    if torch.cuda.is_available():
        print("Clearing CUDA cache...")
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        # Print CUDA memory info
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            cached = torch.cuda.memory_reserved(i) / 1024**3
            print(f"GPU {i}: {allocated:.2f}GB allocated, {cached:.2f}GB cached")

def is_docker_container():
    """Check if running inside a Docker container"""
    try:
        # Check for .dockerenv file (most reliable)
        if os.path.exists('/.dockerenv'):
            return True

        # Check cgroup for docker
        with open('/proc/1/cgroup', 'r') as f:
            return 'docker' in f.read() or 'containerd' in f.read()
    except (FileNotFoundError, PermissionError):
        return False

def clear_system_cache():
    """Clear system page cache, dentries and inodes"""
    # Check if running in Docker
    in_docker = is_docker_container()
    if in_docker:
        print("Detected Docker container - system cache clearing may be limited")

    try:
        print("Clearing system caches...")
        # sync first to flush pending writes
        subprocess.run(['sync'], check=True)

        if not in_docker:
            # Try sysctl method first (jtop method) - works on native systems
            try:
                result = subprocess.run(['sysctl', 'vm.drop_caches=3'], check=True, capture_output=True, text=True)
                print("All system caches cleared using sysctl (page cache, dentries, inodes)")
                if result.stdout.strip():
                    print(f"sysctl output: {result.stdout.strip()}")
                return
            except (subprocess.CalledProcessError, FileNotFoundError):
                print("sysctl method failed, trying direct method...")

        # Direct method (works in some Docker containers with --privileged)
        try:
            with open('/proc/sys/vm/drop_caches', 'w') as f:
                f.write('3\n')
            print("System caches cleared using direct write method")
            return
        except (PermissionError, FileNotFoundError):
            if in_docker:
                print("Direct write failed - container needs --privileged or host access")
            else:
                print("Direct write failed, trying sudo method...")

        # Fallback to sudo method (for native systems)
        if not in_docker:
            try:
                subprocess.run(['sudo', 'sh', '-c', 'echo 3 > /proc/sys/vm/drop_caches'], check=True)
                print("System caches cleared using sudo method")
                return
            except subprocess.CalledProcessError as e:
                print(f"Sudo method failed: {e}")

        # If we get here, all methods failed
        if in_docker:
            print("⚠️  System cache clearing not available in this Docker container")
            print("   To enable: run container with --privileged flag")
            print("   Alternative: clear cache on host system")
        else:
            print("❌ All cache clearing methods failed")

    except Exception as e:
        print(f"Unexpected error during cache clearing: {e}")

def show_memory_info():
    """Show current memory usage"""
    try:
        # Show memory info
        result = subprocess.run(['free', '-h'], capture_output=True, text=True, check=True)
        print("\nMemory usage:")
        print(result.stdout)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Memory info not available")

def main():
    print("=" * 50)
    print("MEMORY CACHE CLEANER")
    print("=" * 50)

    # Show initial memory
    show_memory_info()

    # Clear Python/PyTorch cache
    clear_python_cache()

    # Ask for system cache clearing
    if len(sys.argv) > 1 and sys.argv[1] == "--system":
        clear_system_cache()
    else:
        print("\nTo also clear system cache, run: python clear_cache.py --system")

    # Show final memory
    show_memory_info()

    print("Cache clearing complete!")

if __name__ == "__main__":
    main()