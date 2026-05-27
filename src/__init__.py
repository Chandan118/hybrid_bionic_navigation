"""
Hybrid Bionic Navigation System for GPS-Denied Environments
=========================================================
A complete navigation framework combining:
- Visual odometry (camera-based)
- LiDAR SLAM
- IMU-based inertial navigation
- Bio-inspired navigation algorithms

Target Platform: Jetson Orin Nano
Sensors: Camera, LiDAR, IMU
"""

__version__ = "1.0.0"
__author__ = "Chandan Sheikh"
__license__ = "MIT"

from .sensors import CameraSensor, LiDARSensor, IMUSensor
from .fusion import SensorFusion, ExtendedKalmanFilter
from .navigation import BionicNavigator, PathIntegrator, LandmarkMatcher
from .planning import PathPlanner, TrajectoryGenerator

__all__ = [
    "CameraSensor",
    "LiDARSensor", 
    "IMUSensor",
    "SensorFusion",
    "ExtendedKalmanFilter",
    "BionicNavigator",
    "PathIntegrator",
    "LandmarkMatcher",
    "PathPlanner",
    "TrajectoryGenerator",
]
