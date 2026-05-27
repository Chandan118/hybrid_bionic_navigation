#!/usr/bin/env python3
"""
Benchmark script for Hybrid Bionic Navigation
Generates performance metrics and saves to jetson_slam_experiments/results/benchmark/
"""

import sys
import os
import time
import json
import numpy as np
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# Initialize ROS2 if available
try:
    import rclpy
    rclpy.init(args=None)
    ROS2_AVAILABLE = True
except Exception:
    ROS2_AVAILABLE = False
    print("Warning: ROS2 not available, running in simulation mode")


def run_benchmark(duration=30, output_dir="/home/jetson/jetson_slam_experiments/results/benchmark"):
    """Run comprehensive benchmark of hybrid bionic navigation."""
    
    print("=" * 60)
    print("HYBRID BIONIC NAVIGATION BENCHMARK")
    print("=" * 60)
    
    # Import modules
    from sensors.camera_sensor import CameraSensor
    from sensors.lidar_sensor import LiDARSensor
    from sensors.imu_sensor import IMUSensor
    from fusion.sensor_fusion import SensorFusion
    from fusion.visual_odometry import VisualOdometry
    from fusion.lidar_odometry import LidarOdometry
    from navigation.bionic_navigator import BionicNavigator
    from experiments.data_collector import DataCollector
    
    # Initialize components
    print("\nInitializing components...")
    
    # Sensors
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
    
    # Fusion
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
    
    # Odometry
    vo = VisualOdometry({'fx': 525.0, 'fy': 525.0, 'cx': 319.5, 'cy': 239.5})
    lo = LidarOdometry({'angle_min': -np.pi, 'angle_max': np.pi, 'range_min': 0.15, 'range_max': 10.0})
    
    # Navigation
    navigator = BionicNavigator({
        'bionic': {
            'ant_colony_optimization': {'enabled': True},
            'place_cells': {'enabled': True},
            'landmark_matching': {'enabled': True}
        }
    })
    
    # Data collector
    collector = DataCollector(output_dir)
    
    # Start all components
    print("Starting components...")
    camera.start()
    lidar.start()
    imu.start()
    fusion.start()
    vo.start()
    lo.start()
    navigator.start()
    
    # Tracking variables
    frame_times = []
    processing_times = []
    poses = []
    confidences = []
    errors = []
    
    start_time = time.time()
    frame_count = 0
    
    print(f"\nRunning benchmark for {duration} seconds...")
    
    try:
        while time.time() - start_time < duration:
            loop_start = time.time()
            
            # Read sensors
            t0 = time.time()
            rgb, depth = camera.read()
            scan = lidar.read()
            imu_data = imu.read()
            sensor_time = time.time() - t0
            
            # Process odometry
            t1 = time.time()
            vo_pose, vo_conf = vo.process_frame(rgb, depth) if rgb is not None else (np.zeros(3), 0.0)
            lo_pose, lo_conf = lo.process_scan(scan) if scan is not None else (np.zeros(3), 0.0)
            odom_time = time.time() - t1
            
            # Update fusion
            t2 = time.time()
            fusion.update(
                camera_pose=vo_pose if vo_conf > 0.3 else None,
                lidar_pose=lo_pose if lo_conf > 0.3 else None,
                imu_data=imu_data,
                dt=0.1
            )
            fusion_time = time.time() - t2
            
            # Update navigation
            t3 = time.time()
            velocity = np.array([0.3, 0.0])
            angular_velocity = 0.1 * np.sin(frame_count * 0.1)
            navigator.update(velocity=velocity, angular_velocity=angular_velocity, image=rgb, dt=0.1)
            nav_time = time.time() - t3
            
            # Collect data
            fused_pose = fusion.get_fused_pose()
            nav_status = navigator.get_status()
            
            # Track metrics
            total_time = time.time() - loop_start
            frame_times.append(total_time)
            processing_times.append({
                'sensor': sensor_time,
                'odometry': odom_time,
                'fusion': fusion_time,
                'navigation': nav_time,
                'total': total_time
            })
            
            poses.append(fused_pose)
            confidences.append(nav_status['confidence'])
            
            # Calculate tracking error (simulated - distance from expected path)
            expected_x = frame_count * 0.03
            expected_y = 0.0
            ate = np.sqrt((fused_pose[0] - expected_x)**2 + (fused_pose[1] - expected_y)**2)
            errors.append(ate)
            
            frame_count += 1
            
            # Print status every 5 seconds
            elapsed = time.time() - start_time
            if frame_count % 50 == 0:
                avg_fps = frame_count / elapsed
                avg_conf = np.mean(confidences[-50:])
                print(f"  [{elapsed:.1f}s] FPS: {avg_fps:.2f}, Conf: {avg_conf:.3f}, ATE: {np.mean(errors[-50:]):.4f}m")
            
            time.sleep(0.1)
    
    except KeyboardInterrupt:
        print("\nBenchmark interrupted")
    
    # Stop all components
    print("\nStopping components...")
    camera.stop()
    lidar.stop()
    imu.stop()
    fusion.stop()
    vo.stop()
    lo.stop()
    navigator.stop()
    
    # Calculate statistics
    total_duration = time.time() - start_time
    frame_times = np.array(frame_times)
    
    # Compute statistics
    stats = {
        'avg_fps': {
            'mean': frame_count / total_duration,
            'std': 0.0,
            'min': 1.0 / np.max(frame_times) if len(frame_times) > 0 else 0,
            'max': 1.0 / np.min(frame_times) if len(frame_times) > 0 else 0
        },
        'ate_rmse_m': {
            'mean': np.sqrt(np.mean(np.array(errors)**2)),
            'std': np.std(errors),
            'min': np.min(errors),
            'max': np.max(errors)
        },
        'processing_times_ms': {
            'sensor': {'mean': np.mean([p['sensor']*1000 for p in processing_times])},
            'odometry': {'mean': np.mean([p['odometry']*1000 for p in processing_times])},
            'fusion': {'mean': np.mean([p['fusion']*1000 for p in processing_times])},
            'navigation': {'mean': np.mean([p['navigation']*1000 for p in processing_times])},
            'total': {'mean': np.mean([p['total']*1000 for p in processing_times])}
        },
        'confidence': {
            'mean': np.mean(confidences),
            'std': np.std(confidences),
            'min': np.min(confidences),
            'max': np.max(confidences)
        }
    }
    
    # Create results structure matching existing format
    results = {
        'hybrid_bionic': {
            'device': 'hybrid_bionic_navigation',
            'timestamp': datetime.now().isoformat(),
            'duration_seconds': total_duration,
            'total_frames': frame_count,
            'statistics': stats,
            'component_versions': {
                'sensor_fusion': 'extended_kalman_filter',
                'visual_odometry': 'orb_features',
                'lidar_odometry': 'icp_scan_matching',
                'bionic_navigator': 'bio_inspired_navigation'
            }
        }
    }
    
    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = os.path.join(output_dir, f'hybrid_bionic_benchmark_{timestamp}.json')
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"  Duration: {total_duration:.2f}s")
    print(f"  Total Frames: {frame_count}")
    print(f"  Average FPS: {stats['avg_fps']['mean']:.2f}")
    print(f"  ATE RMSE: {stats['ate_rmse_m']['mean']:.4f}m")
    print(f"  Avg Confidence: {stats['confidence']['mean']:.3f}")
    print(f"  Processing Time: {stats['processing_times_ms']['total']['mean']:.2f}ms/frame")
    print("=" * 60)
    
    return results


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Benchmark Hybrid Bionic Navigation')
    parser.add_argument('--duration', type=int, default=30, help='Benchmark duration in seconds')
    parser.add_argument('--output', type=str, 
                       default='/home/jetson/jetson_slam_experiments/results/benchmark',
                       help='Output directory for results')
    args = parser.parse_args()
    
    results = run_benchmark(duration=args.duration, output_dir=args.output)
