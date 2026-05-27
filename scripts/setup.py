"""
Setup and Installation Script for Hybrid Bionic Navigation
=====================================================
"""

import os
import sys
import subprocess
import platform


def run_command(cmd, description=""):
    """Run a shell command and return success status."""
    print(f"Running: {description}...")
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"  [OK] {description}")
            return True
        else:
            print(f"  [FAIL] {description}")
            print(f"    Error: {result.stderr}")
            return False
    except Exception as e:
        print(f"  [ERROR] {description}: {e}")
        return False


def check_python():
    """Check Python version."""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("ERROR: Python 3.8+ required")
        return False
    
    return True


def install_dependencies():
    """Install required Python packages."""
    packages = [
        'numpy>=1.20.0',
        'opencv-python>=4.5.0',
        'scipy>=1.7.0',
        'matplotlib>=3.4.0',
        'pyyaml>=5.4.0',
        'python-docx>=0.8.10',
    ]
    
    for package in packages:
        run_command(f"pip3 install {package}", f"Installing {package}")


def install_ros2_packages():
    """Install ROS2 packages if available."""
    if not run_command("which ros2", "Checking for ROS2"):
        print("ROS2 not found - skipping ROS2 packages")
        return
    
    packages = [
        'ros-humble-cv-bridge',
        'ros-humble-vision-msgs',
        'ros-humble-sensor-msgs',
        'ros-humble-nav-msgs',
        'ros-humble-geometry-msgs',
        'ros-humble-robot-localization',
        'ros-humble-slam-toolbox',
        'ros-humble-navigation2',
        'ros-humble-nav2-bringup',
    ]
    
    for package in packages:
        run_command(f"sudo apt-get install -y {package}", f"Installing {package}")


def create_directories():
    """Create necessary directories."""
    dirs = [
        '~/hybrid_bionic_navigation',
        '~/hybrid_bionic_navigation/data',
        '~/hybrid_bionic_navigation/models',
        '~/hybrid_bionic_navigation/results',
        '~/hybrid_bionic_navigation/logs',
    ]
    
    for d in dirs:
        expanded = os.path.expanduser(d)
        os.makedirs(expanded, exist_ok=True)
        print(f"  Created: {expanded}")


def main():
    print("=" * 60)
    print("Hybrid Bionic Navigation - Setup")
    print("=" * 60)
    print()
    
    # Check Python
    if not check_python():
        sys.exit(1)
    
    print()
    print("Installing dependencies...")
    install_dependencies()
    
    print()
    print("Installing ROS2 packages...")
    install_ros2_packages()
    
    print()
    print("Creating directories...")
    create_directories()
    
    print()
    print("=" * 60)
    print("Setup complete!")
    print("=" * 60)
    print()
    print("Next steps:")
    print("  1. Run: cd ~/hybrid_bionic_navigation")
    print("  2. Run: bash scripts/quick_start.sh")
    print()


if __name__ == '__main__':
    main()
