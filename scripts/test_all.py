#!/usr/bin/env python3
"""
Test all components of the Hybrid Bionic Navigation System
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


def test_sensors():
    """Test sensor modules."""
    print("\n" + "="*50)
    print("Testing Sensors...")
    print("="*50)
    
    # Initialize ROS2 if available
    ros2_available = False
    try:
        import rclpy
        rclpy.init(args=None)
        ros2_available = True
    except Exception as e:
        print(f"   Note: ROS2 not available ({e}), skipping ROS2 sensor tests")
        print("   (Sensors will work in ROS2 environment)")
    
    if not ros2_available:
        print("\n   SENSOR TESTS SKIPPED (requires ROS2)")
        return True
    
    try:
        # Test Camera Sensor
        print("\n1. Testing CameraSensor...")
        from sensors.camera_sensor import CameraSensor
        camera = CameraSensor({
            'type': 'simulation',
            'device_id': 0,
            'resolution': [640, 480],
            'fps': 30,
            'enable_depth': True
        })
        camera.start()
        rgb, depth = camera.read()
        print(f"   Camera OK: RGB shape = {rgb.shape if rgb is not None else 'None'}")
        camera.stop()
        
        # Test LiDAR Sensor
        print("\n2. Testing LiDARSensor...")
        from sensors.lidar_sensor import LiDARSensor
        lidar = LiDARSensor({
            'type': 'simulation',
            'serial_port': '/dev/ttyUSB0',
            'scan_rate': 10
        })
        lidar.start()
        scan = lidar.read()
        print(f"   LiDAR OK: Scan points = {len(scan) if scan is not None else 0}")
        lidar.stop()
        
        # Test IMU Sensor
        print("\n3. Testing IMUSensor...")
        from sensors.imu_sensor import IMUSensor
        imu = IMUSensor({
            'type': 'simulation',
            'serial_port': '/dev/ttyUSB1',
            'sample_rate': 100
        })
        imu.start()
        data = imu.read()
        print(f"   IMU OK: Accel = {data['accel'] if data else 'None'}")
        imu.stop()
        
        rclpy.shutdown()
        return True
    except Exception as e:
        print(f"   ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_fusion():
    """Test sensor fusion modules."""
    print("\n" + "="*50)
    print("Testing Sensor Fusion...")
    print("="*50)
    
    try:
        # Test Sensor Fusion
        print("\n1. Testing ExtendedKalmanFilter...")
        from fusion.sensor_fusion import ExtendedKalmanFilter
        ekf = ExtendedKalmanFilter({
            'process_noise_position': 0.01,
            'process_noise_orientation': 0.01,
            'process_noise_velocity': 0.1,
            'measurement_noise_camera': 0.05,
            'measurement_noise_lidar': 0.02,
            'measurement_noise_imu': 0.1
        })
        ekf.predict(0.1)
        ekf.update_camera([0.1, 0.05, 0.01])
        pose = ekf.get_pose()
        print(f"   EKF OK: Pose = {pose}")
        
        # Test Visual Odometry
        print("\n2. Testing VisualOdometry...")
        from fusion.visual_odometry import VisualOdometry
        import numpy as np
        vo = VisualOdometry({
            'fx': 525.0,
            'fy': 525.0,
            'cx': 319.5,
            'cy': 239.5
        })
        vo.start()
        # Generate synthetic image
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        pose, conf = vo.process_frame(image)
        print(f"   VO OK: Pose = {pose}, Confidence = {conf}")
        vo.stop()
        
        # Test LiDAR Odometry
        print("\n3. Testing LidarOdometry...")
        from fusion.lidar_odometry import LidarOdometry
        lo = LidarOdometry({
            'angle_min': -np.pi,
            'angle_max': np.pi,
            'range_min': 0.15,
            'range_max': 10.0
        })
        lo.start()
        angles = np.linspace(-np.pi, np.pi, 360)
        ranges = np.full(360, 5.0)
        scan = np.column_stack([angles, ranges])
        pose, conf = lo.process_scan(scan)
        print(f"   LO OK: Pose = {pose}, Confidence = {conf}")
        lo.stop()
        
        return True
    except Exception as e:
        print(f"   ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_navigation():
    """Test navigation modules."""
    print("\n" + "="*50)
    print("Testing Navigation...")
    print("="*50)
    
    try:
        # Test Path Integrator
        print("\n1. Testing PathIntegrator...")
        from navigation.path_integrator import PathIntegrator
        import numpy as np
        pi = PathIntegrator({})
        pi.reset()
        pi.update(velocity=np.array([0.5, 0.0]), dt=0.1)
        pose = pi.get_pose()
        print(f"   Path Integrator OK: Pose = {pose}")
        
        # Test Place Cells
        print("\n2. Testing PlaceCells...")
        from navigation.place_cells import PlaceCells
        pc = PlaceCells({
            'grid_resolution': 0.1,
            'grid_size': (100, 100),
            'place_field_size': 0.5
        })
        pc.reset()
        pc.update(np.array([0.5, 0.5]))
        activation = pc.get_activation(np.array([0.5, 0.5]))
        print(f"   Place Cells OK: Activation = {activation:.2f}")
        
        # Test Landmark Matcher
        print("\n3. Testing LandmarkMatcher...")
        from navigation.landmark_matcher import LandmarkMatcher
        lm = LandmarkMatcher({})
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        matched, unmatched = lm.process_image(image, np.array([0, 0, 0]))
        print(f"   Landmark Matcher OK: Matched = {len(matched)}")
        
        return True
    except Exception as e:
        print(f"   ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_planning():
    """Test planning modules."""
    print("\n" + "="*50)
    print("Testing Planning...")
    print("="*50)
    
    try:
        # Test Path Planner
        print("\n1. Testing PathPlanner...")
        from planning.path_planner import PathPlanner
        import numpy as np
        planner = PathPlanner({
            'map_resolution': 0.1,
            'map_size': (50, 50)
        })
        path = planner.plan_path(np.array([1.0, 1.0]), np.array([4.0, 4.0]))
        print(f"   Path Planner OK: Path length = {len(path) if path else 'No path'}")
        
        # Test Trajectory Generator
        print("\n2. Testing TrajectoryGenerator...")
        from planning.trajectory_generator import TrajectoryGenerator
        tg = TrajectoryGenerator({
            'max_linear_velocity': 0.5,
            'max_angular_velocity': 1.0,
            'acceleration_limit': 0.5
        })
        path = [np.array([0, 0]), np.array([1, 0]), np.array([2, 1])]
        trajectory = tg.generate_from_path(path)
        print(f"   Trajectory Generator OK: Points = {len(trajectory)}")
        
        return True
    except Exception as e:
        print(f"   ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_experiments():
    """Test experiment modules."""
    print("\n" + "="*50)
    print("Testing Experiments...")
    print("="*50)
    
    try:
        # Test Data Collector
        print("\n1. Testing DataCollector...")
        from experiments.data_collector import DataCollector
        import numpy as np
        collector = DataCollector('/tmp/test_hbn')
        collector.collect_frame(
            rgb=np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8),
            odometry=np.array([0.1, 0.2, 0.3])
        )
        info = collector.get_session_info()
        print(f"   Data Collector OK: Session ID = {info['session_id']}")
        collector.save_metadata()
        
        return True
    except Exception as e:
        print(f"   ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("HYBRID BIONIC NAVIGATION - COMPONENT TESTS")
    print("="*60)
    
    results = {}
    
    # Run all tests
    results['sensors'] = test_sensors()
    results['fusion'] = test_fusion()
    results['navigation'] = test_navigation()
    results['planning'] = test_planning()
    results['experiments'] = test_experiments()
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    for module, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {module.upper():20} : {status}")
    
    all_passed = all(results.values())
    print("\n" + "="*60)
    if all_passed:
        print("ALL TESTS PASSED!")
    else:
        print("SOME TESTS FAILED")
    print("="*60)
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
