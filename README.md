# Hybrid Bionic Navigation

A bio-inspired navigation system for autonomous robots, combining nature-inspired algorithms with sensor fusion.

## Features

- **Ant-Inspired Path Integration**: Dead reckoning navigation inspired by ant navigation
- **Rat-Inspired Place Cells**: Cognitive mapping based on rat hippocampus
- **Bee-Inspired Landmark Matching**: Visual localization using distinctive features
- **Multi-Sensor Fusion**: Extended Kalman Filter combining camera, LiDAR, and IMU

## Installation

```bash
# Install dependencies
pip install numpy opencv-python scipy

# For ROS2 integration
pip install rclpy sensor_msgs nav_msgs geometry_msgs
```

## Project Structure

```
hybrid_bionic_navigation/
├── src/
│   ├── sensors/          # Camera, LiDAR, IMU interfaces
│   ├── fusion/           # Sensor fusion (EKF, odometry)
│   ├── navigation/       # Bionic navigation algorithms
│   ├── planning/         # Path planning (A*, RRT)
│   ├── experiments/      # Data collection and analysis
│   └── hybrid_bionic_navigation_node.py
├── scripts/
│   ├── run.py            # Main entry point
│   ├── test_all.py      # Component tests
│   └── benchmark.py      # Performance benchmarking
├── config/
│   └── config.yaml       # System configuration
└── launch/
    └── hybrid_bionic_navigation.launch.py
```

## Usage

### Run Full System
```bash
python scripts/run.py --mode full --duration 60
```

### Run Navigation Only
```bash
python scripts/run.py --mode navigation
```

### Run Benchmark
```bash
python scripts/benchmark.py --duration 30
```

### Run Tests
```bash
python scripts/test_all.py
```

## Components

### Sensors
- Camera: RealSense, USB Camera, or Simulation
- LiDAR: RPLiDAR, Hokuyo, or Simulation
- IMU: MPU6050, BNO055, or Simulation

### Sensor Fusion
- Extended Kalman Filter (EKF)
- Complementary Filter

### Bionic Navigation
1. **Path Integrator**: Tracks position relative to starting point
2. **Place Cells**: Cognitive map of visited locations
3. **Landmark Matcher**: Visual features for localization
4. **Pheromone Map**: Ant colony optimization for path finding

### Path Planning
- A* Algorithm
- RRT (Rapidly-exploring Random Tree)

## Configuration

Edit `config/config.yaml` to customize:
- Sensor parameters
- Fusion algorithm settings
- Navigation behavior
- Hardware interface

## License

MIT License
