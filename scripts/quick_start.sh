#!/bin/bash
# Quick Start Script for Hybrid Bionic Navigation
# ==============================================

set -e

echo "=========================================="
echo "Hybrid Bionic Navigation - Quick Start"
echo "=========================================="

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Create necessary directories
mkdir -p ~/hybrid_bionic_navigation/data
mkdir -p ~/hybrid_bionic_navigation/models
mkdir -p ~/hybrid_bionic_navigation/results

# Check for required packages
echo ""
echo "Checking dependencies..."

if python3 -c "import rclpy" 2>/dev/null; then
    echo "  [OK] rclpy (ROS2)"
else
    echo "  [WARN] rclpy not found - install ROS2"
fi

if python3 -c "import cv2" 2>/dev/null; then
    echo "  [OK] OpenCV"
else
    echo "  [WARN] OpenCV not found - install opencv-python"
fi

if python3 -c "import numpy" 2>/dev/null; then
    echo "  [OK] NumPy"
else
    echo "  [WARN] NumPy not found"
fi

# Install packages if missing
echo ""
echo "Installing Python dependencies..."
pip3 install --quiet numpy opencv-python python-docx matplotlib scipy

# Set up environment
export HYBRID_BIONIC_NAV_ROOT=~/hybrid_bionic_navigation
export PYTHONPATH=$PYTHONPATH:$HYBRID_BIONIC_NAV_ROOT/src

echo ""
echo "Environment setup complete!"
echo "  HYBRID_BIONIC_NAV_ROOT=$HYBRID_BIONIC_NAV_ROOT"

echo ""
echo "=========================================="
echo "Quick Start Commands:"
echo "=========================================="
echo ""
echo "1. Test Camera (simulation):"
echo "   cd ~/hybrid_bionic_navigation && python3 src/sensors/camera_sensor.py"
echo ""
echo "2. Test LiDAR (simulation):"
echo "   cd ~/hybrid_bionic_navigation && python3 src/sensors/lidar_sensor.py"
echo ""
echo "3. Test IMU (simulation):"
echo "   cd ~/hybrid_bionic_navigation && python3 src/sensors/imu_sensor.py"
echo ""
echo "4. Test Visual Odometry:"
echo "   cd ~/hybrid_bionic_navigation && python3 src/fusion/visual_odometry.py"
echo ""
echo "5. Test LiDAR Odometry:"
echo "   cd ~/hybrid_bionic_navigation && python3 src/fusion/lidar_odometry.py"
echo ""
echo "6. Test Bionic Navigator:"
echo "   cd ~/hybrid_bionic_navigation && python3 src/navigation/bionic_navigator.py"
echo ""
echo "7. Test Path Planning:"
echo "   cd ~/hybrid_bionic_navigation && python3 src/planning/path_planner.py"
echo ""
echo "8. Run Full System:"
echo "   ros2 launch hybrid_bionic_navigation hybrid_bionic_navigation.launch.py"
echo ""
echo "9. Run Experiments:"
echo "   cd ~/hybrid_bionic_navigation && python3 src/experiments/experiment_runner.py"
echo ""
echo "=========================================="
