#!/usr/bin/env python3
"""
Main entry point for Hybrid Bionic Navigation
Run this to start the complete navigation system
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import argparse
import time

# Initialize ROS2 if available
try:
    import rclpy
    rclpy.init(args=None)
    ROS2_AVAILABLE = True
except Exception:
    ROS2_AVAILABLE = False
    print("Warning: ROS2 not available, some features may not work")


def main():
    parser = argparse.ArgumentParser(description='Hybrid Bionic Navigation System')
    parser.add_argument('--mode', type=str, default='full',
                      choices=['full', 'sensors', 'fusion', 'navigation', 'planning', 'experiment'],
                      help='Operation mode')
    parser.add_argument('--camera', type=str, default='simulation',
                      help='Camera type: simulation, realsense, usb_cam')
    parser.add_argument('--lidar', type=str, default='simulation',
                      help='LiDAR type: simulation, rplidar, hokuyo')
    parser.add_argument('--imu', type=str, default='simulation',
                      help='IMU type: simulation, mpu6050, bno055')
    parser.add_argument('--duration', type=int, default=60,
                      help='Run duration in seconds')
    args = parser.parse_args()
    
    print("="*60)
    print("HYBRID BIONIC NAVIGATION SYSTEM")
    print("="*60)
    print(f"Mode: {args.mode}")
    print(f"Sensors: Camera={args.camera}, LiDAR={args.lidar}, IMU={args.imu}")
    print("="*60)
    
    if args.mode == 'sensors':
        print("\nRunning Sensor Tests...")
        run_sensor_tests()
    
    elif args.mode == 'fusion':
        print("\nRunning Fusion Tests...")
        run_fusion_tests()
    
    elif args.mode == 'navigation':
        print("\nRunning Navigation Tests...")
        run_navigation_tests()
    
    elif args.mode == 'planning':
        print("\nRunning Planning Tests...")
        run_planning_tests()
    
    elif args.mode == 'experiment':
        print("\nRunning Experiments...")
        run_experiments()
    
    elif args.mode == 'full':
        print("\nRunning Full System...")
        run_full_system(args.duration)
    
    print("\nDone!")


def run_sensor_tests():
    """Test all sensors."""
    from sensors.camera_sensor import CameraSensor
    from sensors.lidar_sensor import LiDARSensor
    from sensors.imu_sensor import IMUSensor
    import numpy as np
    
    print("\n1. Testing Camera...")
    camera = CameraSensor({'type': 'simulation', 'device_id': 0, 'resolution': [640, 480], 'fps': 30, 'enable_depth': True})
    camera.start()
    rgb, depth = camera.read()
    print(f"   Camera OK: {rgb.shape if rgb is not None else 'No data'}")
    camera.stop()
    
    print("\n2. Testing LiDAR...")
    lidar = LiDARSensor({'type': 'simulation', 'scan_rate': 10})
    lidar.start()
    scan = lidar.read()
    print(f"   LiDAR OK: {len(scan) if scan is not None else 0} points")
    lidar.stop()
    
    print("\n3. Testing IMU...")
    imu = IMUSensor({'type': 'simulation', 'sample_rate': 100})
    imu.start()
    data = imu.read()
    print(f"   IMU OK: {data['accel'] if data else 'No data'}")
    imu.stop()


def run_fusion_tests():
    """Test sensor fusion."""
    from fusion.sensor_fusion import SensorFusion
    import numpy as np
    
    print("\nTesting Sensor Fusion...")
    fusion = SensorFusion({'fusion': {
        'process_noise_position': 0.01,
        'process_noise_orientation': 0.01,
        'process_noise_velocity': 0.1,
        'measurement_noise_camera': 0.05,
        'measurement_noise_lidar': 0.02,
        'measurement_noise_imu': 0.1
    }})
    fusion.start()
    
    for i in range(10):
        fusion.update(
            camera_pose=np.array([0.1 * i, 0.05 * i, 0.01 * i]),
            lidar_pose=np.array([0.1 * i, 0.04 * i, 0.008 * i]),
            dt=0.1
        )
        pose = fusion.get_fused_pose()
        if i % 5 == 0:
            print(f"   Step {i}: Pose = ({pose[0]:.3f}, {pose[1]:.3f}, {np.rad2deg(pose[2]):.1f}°)")
    
    fusion.stop()
    print("   Sensor Fusion OK")


def run_navigation_tests():
    """Test bionic navigation."""
    from navigation.bionic_navigator import BionicNavigator
    import numpy as np
    
    print("\nTesting Bionic Navigator...")
    navigator = BionicNavigator({
        'bionic': {
            'ant_colony_optimization': {'enabled': True},
            'place_cells': {'enabled': True},
            'landmark_matching': {'enabled': True}
        }
    })
    navigator.start()
    
    for i in range(20):
        velocity = np.array([0.5, 0.0])
        angular_velocity = 0.1 * np.sin(i * 0.1)
        navigator.update(velocity=velocity, angular_velocity=angular_velocity, dt=0.1)
        
        if i % 5 == 0:
            status = navigator.get_status()
            print(f"   Step {i}: pos=({status['position'][0]:.2f}, {status['position'][1]:.2f}), "
                  f"conf={status['confidence']:.2f}")
    
    navigator.stop()
    print("   Bionic Navigator OK")


def run_planning_tests():
    """Test path planning."""
    from planning.path_planner import PathPlanner
    from planning.trajectory_generator import TrajectoryGenerator
    import numpy as np
    
    print("\nTesting Path Planner...")
    planner = PathPlanner({'map_resolution': 0.1, 'map_size': (50, 50)})
    path = planner.plan_path(np.array([1.0, 1.0]), np.array([4.0, 4.0]))
    print(f"   Path length: {len(path) if path else 'No path found'}")
    
    print("\nTesting Trajectory Generator...")
    tg = TrajectoryGenerator({'max_linear_velocity': 0.5, 'max_angular_velocity': 1.0})
    path = [np.array([0, 0]), np.array([1, 0]), np.array([2, 1]), np.array([3, 1])]
    trajectory = tg.generate_from_path(path)
    print(f"   Trajectory points: {len(trajectory)}")
    print("   Planning OK")


def run_experiments():
    """Run navigation experiments."""
    from experiments.experiment_runner import ExperimentRunner
    
    print("\nRunning Experiments...")
    runner = ExperimentRunner({'data_dir': '/tmp/hbn_experiments'})
    
    # Run straight line experiment with fewer trials for quick test
    results = runner.run_straight_line_experiment(distance=3.0, trials=3)
    
    print(f"\nResults:")
    print(f"  Mean error: {results['mean_error']:.3f}m")
    print(f"  Success rate: {results['success_rate']:.1f}%")
    print("   Experiments OK")


def run_full_system(duration):
    """Run the full navigation system."""
    from sensors.camera_sensor import CameraSensor
    from sensors.lidar_sensor import LiDARSensor
    from sensors.imu_sensor import IMUSensor
    from fusion.sensor_fusion import SensorFusion
    from fusion.visual_odometry import VisualOdometry
    from fusion.lidar_odometry import LidarOdometry
    from navigation.bionic_navigator import BionicNavigator
    from experiments.data_collector import DataCollector
    import numpy as np
    
    print("\nInitializing components...")
    
    # Initialize sensors
    camera = CameraSensor({
        'type': 'simulation',
        'device_id': 0,
        'resolution': [640, 480],
        'fps': 30,
        'enable_depth': True
    })
    
    lidar = LiDARSensor({
        'type': 'simulation',
        'scan_rate': 10
    })
    
    imu = IMUSensor({
        'type': 'simulation',
        'sample_rate': 100
    })
    
    # Initialize fusion
    fusion = SensorFusion({
        'fusion': {
            'process_noise_position': 0.01,
            'process_noise_orientation': 0.01,
            'process_noise_velocity': 0.1,
            'measurement_noise_camera': 0.05,
            'measurement_noise_lidar': 0.02,
            'measurement_noise_imu': 0.1
        }
    })
    
    # Initialize odometry
    vo = VisualOdometry({'fx': 525.0, 'fy': 525.0, 'cx': 319.5, 'cy': 239.5})
    lo = LidarOdometry({'angle_min': -np.pi, 'angle_max': np.pi, 'range_min': 0.15, 'range_max': 10.0})
    
    # Initialize navigation
    navigator = BionicNavigator({
        'bionic': {
            'ant_colony_optimization': {'enabled': True},
            'place_cells': {'enabled': True},
            'landmark_matching': {'enabled': True}
        }
    })
    
    # Initialize data collection
    collector = DataCollector('/tmp/hbn_full_test')
    
    # Start all components
    print("Starting components...")
    camera.start()
    lidar.start()
    imu.start()
    fusion.start()
    vo.start()
    lo.start()
    navigator.start()
    
    print(f"\nRunning for {duration} seconds...")
    print("Press Ctrl+C to stop early\n")
    
    start_time = time.time()
    frame_count = 0
    
    try:
        while time.time() - start_time < duration:
            # Read sensors
            rgb, depth = camera.read()
            scan = lidar.read()
            imu_data = imu.read()
            
            # Process odometry
            vo_pose, vo_conf = vo.process_frame(rgb, depth) if rgb is not None else (np.zeros(3), 0.0)
            lo_pose, lo_conf = lo.process_scan(scan) if scan is not None else (np.zeros(3), 0.0)
            
            # Update fusion
            fusion.update(
                camera_pose=vo_pose if vo_conf > 0.3 else None,
                lidar_pose=lo_pose if lo_conf > 0.3 else None,
                imu_data=imu_data,
                dt=0.1
            )
            
            # Update navigation
            velocity = np.array([0.3, 0.0])
            navigator.update(velocity=velocity, angular_velocity=0.0, image=rgb, dt=0.1)
            
            # Collect data
            fused_pose = fusion.get_fused_pose()
            collector.collect_frame(
                rgb=rgb,
                depth=depth,
                lidar_scan=scan,
                imu_data=imu_data,
                odometry=np.array(fused_pose)
            )
            
            frame_count += 1
            
            # Print status every 2 seconds
            elapsed = time.time() - start_time
            if frame_count % 20 == 0:
                nav_status = navigator.get_status()
                print(f"[{elapsed:.1f}s] Frame {frame_count}: "
                      f"pos=({nav_status['position'][0]:.2f}, {nav_status['position'][1]:.2f}), "
                      f"conf={nav_status['confidence']:.2f}")
            
            time.sleep(0.1)
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    # Stop all components
    print("\nStopping components...")
    camera.stop()
    lidar.stop()
    imu.stop()
    fusion.stop()
    vo.stop()
    lo.stop()
    navigator.stop()
    
    # Save data
    collector.save_metadata()
    
    print(f"\nFull system test completed!")
    print(f"  Total frames: {frame_count}")
    print(f"  Duration: {time.time() - start_time:.1f}s")
    print(f"  Average FPS: {frame_count / (time.time() - start_time):.1f}")
    print(f"  Data saved to: {collector.session_dir}")


if __name__ == '__main__':
    main()
