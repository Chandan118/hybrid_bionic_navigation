#!/usr/bin/env python3
"""
Main Integration Node for Hybrid Bionic Navigation
============================================
Integrates all navigation components: sensors, fusion, navigation, and planning.
"""

import rclpy
from rclpy.node import Node
import numpy as np
import threading
import time
from typing import Optional, Dict, Any

from .sensors.camera_sensor import CameraSensor
from .sensors.lidar_sensor import LiDARSensor
from .sensors.imu_sensor import IMUSensor

from .fusion.sensor_fusion import SensorFusion
from .fusion.visual_odometry import VisualOdometry
from .fusion.lidar_odometry import LidarOdometry

from .navigation.bionic_navigator import BionicNavigator

from .planning.path_planner import PathPlanner
from .planning.trajectory_generator import TrajectoryGenerator

from .experiments.data_collector import DataCollector


class HybridBionicNavigation(Node):
    """
    Main navigation node that integrates all components.
    """
    
    def __init__(self):
        super().__init__('hybrid_bionic_navigation')
        
        self.get_logger().info("Initializing Hybrid Bionic Navigation...")
        
        # Configuration
        self.declare_parameter('sensors.camera.type', 'simulation')
        self.declare_parameter('sensors.lidar.type', 'simulation')
        self.declare_parameter('sensors.imu.type', 'simulation')
        self.declare_parameter('system.data_dir', '/home/jetson/hybrid_bionic_navigation/data')
        
        # Initialize components
        self._init_sensors()
        self._init_fusion()
        self._init_navigation()
        self._init_planning()
        self._init_data_collection()
        
        # State
        self.running = False
        self.control_timer = None
        self.sensor_timer = None
        
        # Control state
        self.current_velocity = np.zeros(2)
        self.current_angular_velocity = 0.0
        self.goal_position = None
        self.navigate_to_goal = False
        
        # Thread safety
        self.state_lock = threading.Lock()
        
        self.get_logger().info("Hybrid Bionic Navigation initialized")
    
    def _init_sensors(self):
        """Initialize sensor interfaces."""
        camera_config = {
            'type': self.get_parameter('sensors.camera.type').value,
            'device_id': 0,
            'resolution': [640, 480],
            'fps': 30,
            'enable_depth': True
        }
        self.camera = CameraSensor(camera_config)
        
        lidar_config = {
            'type': self.get_parameter('sensors.lidar.type').value,
            'serial_port': '/dev/ttyUSB0',
            'scan_rate': 10
        }
        self.lidar = LiDARSensor(lidar_config)
        
        imu_config = {
            'type': self.get_parameter('sensors.imu.type').value,
            'serial_port': '/dev/ttyUSB1',
            'sample_rate': 100
        }
        self.imu = IMUSensor(imu_config)
        
        self.get_logger().info("Sensors initialized")
    
    def _init_fusion(self):
        """Initialize sensor fusion."""
        fusion_config = {
            'process_noise_position': 0.01,
            'process_noise_orientation': 0.01,
            'process_noise_velocity': 0.1,
            'measurement_noise_camera': 0.05,
            'measurement_noise_lidar': 0.02,
            'measurement_noise_imu': 0.1
        }
        self.sensor_fusion = SensorFusion({'fusion': fusion_config})
        
        # Visual odometry
        vo_config = {
            'fx': 525.0,
            'fy': 525.0,
            'cx': 319.5,
            'cy': 239.5
        }
        self.visual_odometry = VisualOdometry(vo_config)
        
        # LiDAR odometry
        lo_config = {
            'angle_min': -np.pi,
            'angle_max': np.pi,
            'range_min': 0.15,
            'range_max': 10.0
        }
        self.lidar_odometry = LidarOdometry(lo_config)
        
        self.get_logger().info("Sensor fusion initialized")
    
    def _init_navigation(self):
        """Initialize bionic navigation."""
        nav_config = {
            'bionic': {
                'ant_colony_optimization': {'enabled': True},
                'place_cells': {'enabled': True},
                'landmark_matching': {'enabled': True, 'min_landmarks': 5}
            }
        }
        self.bionic_navigator = BionicNavigator(nav_config)
        
        self.get_logger().info("Bionic navigation initialized")
    
    def _init_planning(self):
        """Initialize path planning."""
        planning_config = {
            'map_resolution': 0.05,
            'map_size': [200, 200],
            'inflation_radius': 0.3
        }
        self.path_planner = PathPlanner(planning_config)
        
        trajectory_config = {
            'max_linear_velocity': 0.5,
            'max_angular_velocity': 1.0,
            'acceleration_limit': 0.5,
            'dt': 0.1
        }
        self.trajectory_generator = TrajectoryGenerator(trajectory_config)
        
        self.get_logger().info("Path planning initialized")
    
    def _init_data_collection(self):
        """Initialize data collection."""
        data_dir = self.get_parameter('system.data_dir').value
        self.data_collector = DataCollector(data_dir)
        self.get_logger().info(f"Data collection initialized: {data_dir}")
    
    def start(self):
        """Start the navigation system."""
        if self.running:
            self.get_logger().warn("Navigation already running")
            return
        
        self.get_logger().info("Starting Hybrid Bionic Navigation...")
        
        # Start sensors
        self.camera.start()
        self.lidar.start()
        self.imu.start()
        
        # Start odometry
        self.visual_odometry.start()
        self.lidar_odometry.start()
        
        # Start bionic navigation
        self.bionic_navigator.start()
        
        self.running = True
        
        # Start control loop
        self.control_timer = self.create_timer(0.1, self._control_loop)
        
        self.get_logger().info("Hybrid Bionic Navigation started")
    
    def stop(self):
        """Stop the navigation system."""
        if not self.running:
            return
        
        self.get_logger().info("Stopping Hybrid Bionic Navigation...")
        
        self.running = False
        
        # Stop timers
        if self.control_timer:
            self.control_timer.cancel()
        
        # Stop sensors
        self.camera.stop()
        self.lidar.stop()
        self.imu.stop()
        
        # Stop odometry
        self.visual_odometry.stop()
        self.lidar_odometry.stop()
        
        # Stop navigation
        self.bionic_navigator.stop()
        
        # Save data
        self.data_collector.save_metadata()
        
        self.get_logger().info("Hybrid Bionic Navigation stopped")
    
    def _control_loop(self):
        """Main control loop."""
        try:
            # Read sensors
            rgb, depth = self.camera.read()
            lidar_scan = self.lidar.read()
            imu_data = self.imu.read()
            
            # Process visual odometry
            if rgb is not None:
                vo_pose, vo_conf = self.visual_odometry.process_frame(rgb, depth)
            else:
                vo_pose = np.zeros(3)
                vo_conf = 0.0
            
            # Process LiDAR odometry
            if lidar_scan is not None:
                lo_pose, lo_conf = self.lidar_odometry.process_scan(lidar_scan)
            else:
                lo_pose = np.zeros(3)
                lo_conf = 0.0
            
            # Update sensor fusion
            fusion_config = {
                'camera_pose': vo_pose if vo_conf > 0.3 else None,
                'lidar_pose': lo_pose if lo_conf > 0.3 else None,
                'imu_data': imu_data,
                'dt': 0.1
            }
            self.sensor_fusion.update(**fusion_config)
            
            # Update bionic navigation
            velocity = np.array([self.current_velocity[0], self.current_velocity[1]])
            self.bionic_navigator.update(
                velocity=velocity,
                angular_velocity=self.current_angular_velocity,
                image=rgb,
                dt=0.1
            )
            
            # Collect data
            fused_pose = self.sensor_fusion.get_fused_pose()
            self.data_collector.collect_frame(
                rgb=rgb,
                depth=depth,
                lidar_scan=lidar_scan,
                imu_data=imu_data,
                odometry=np.array(fused_pose)
            )
            
            # Publish status
            self.sensor_fusion.publish_odometry()
            
        except Exception as e:
            self.get_logger().error(f"Control loop error: {e}")
    
    def set_goal(self, x: float, y: float):
        """Set navigation goal."""
        self.goal_position = np.array([x, y])
        self.navigate_to_goal = True
        
        # Plan path to goal
        current_pose = self.bionic_navigator.get_current_pose()
        path = self.path_planner.plan_path(current_pose[:2], self.goal_position)
        
        if path:
            # Generate trajectory
            trajectory = self.trajectory_generator.generate_from_path(path)
            self.get_logger().info(f"Path planned: {len(trajectory)} points")
        else:
            self.get_logger().warn("No path found to goal")
    
    def stop_at_goal(self):
        """Stop navigation at current position."""
        self.navigate_to_goal = False
        self.goal_position = None
        self.current_velocity = np.zeros(2)
        self.current_angular_velocity = 0.0
    
    def get_status(self) -> Dict[str, Any]:
        """Get current navigation status."""
        status = {
            'running': self.running,
            'bionic_navigator': self.bionic_navigator.get_status(),
            'odometry': {
                'visual': self.visual_odometry.get_pose().tolist(),
                'lidar': self.lidar_odometry.get_pose().tolist(),
                'fused': self.sensor_fusion.get_fused_pose()
            }
        }
        return status
    
    def run_experiment(self, experiment_type: str, duration: float = 60.0):
        """Run a specific experiment."""
        self.get_logger().info(f"Running experiment: {experiment_type}")
        
        # Start data collection
        self.data_collector.reset()
        
        # Run for specified duration
        start_time = time.time()
        
        while time.time() - start_time < duration:
            # Continue control loop
            self._control_loop()
            time.sleep(0.1)
        
        # Save experiment data
        self.data_collector.save_metadata()
        
        self.get_logger().info(f"Experiment {experiment_type} completed")


def main(args=None):
    rclpy.init(args=args)
    
    navigation = HybridBionicNavigation()
    
    try:
        navigation.start()
        
        # Run for a while
        rate = navigation.create_rate(1)
        for i in range(30):
            status = navigation.get_status()
            pos = status['bionic_navigator']['position']
            conf = status['bionic_navigator']['confidence']
            navigation.get_logger().info(
                f"Status: pos=({float(pos[0]):.2f}, {float(pos[1]):.2f}), "
                f"confidence={float(conf):.2f}"
            )
            rate.sleep()
        
    except KeyboardInterrupt:
        pass
    
    finally:
        navigation.stop()
        navigation.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
