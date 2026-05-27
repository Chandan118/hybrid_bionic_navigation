"""
Data Collector for Hybrid Bionic Navigation
======================================
Collects and stores sensor data during experiments.
"""

import numpy as np
import cv2
import json
import time
import os
from typing import Dict, Any, List, Optional
from datetime import datetime
import threading


class DataCollector:
    """
    Collects synchronized sensor data for experiments.
    Stores RGB images, depth maps, LiDAR scans, IMU data, and odometry.
    """
    
    def __init__(self, save_dir: str = "/home/jetson/hybrid_bionic_navigation/data"):
        self.save_dir = save_dir
        
        # Create session folder
        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.session_dir = os.path.join(save_dir, self.session_id)
        os.makedirs(self.session_dir, exist_ok=True)
        
        # Data buffers
        self.frame_count = 0
        self.metadata = []
        
        # Thread safety
        self.lock = threading.Lock()
        
        # Performance tracking
        self.start_time = time.time()
        self.last_save_time = self.start_time
        
        # Storage configuration
        self.save_images = True
        self.save_depth = True
        self.save_lidar = True
        self.save_imu = True
        
        print(f"DataCollector initialized: {self.session_dir}")
    
    def collect_frame(self,
                     rgb: Optional[np.ndarray] = None,
                     depth: Optional[np.ndarray] = None,
                     lidar_scan: Optional[np.ndarray] = None,
                     imu_data: Optional[Dict] = None,
                     odometry: Optional[np.ndarray] = None,
                     camera_pose: Optional[np.ndarray] = None,
                     ground_truth: Optional[np.ndarray] = None,
                     motor_commands: Optional[Dict] = None) -> int:
        """
        Collect one synchronized data sample.
        
        Args:
            rgb: RGB image
            depth: Depth map
            lidar_scan: LiDAR scan data
            imu_data: IMU readings
            odometry: Odometry estimate
            camera_pose: Camera pose estimate
            ground_truth: Ground truth pose (if available)
            motor_commands: Motor command sent
        
        Returns:
            Frame ID
        """
        with self.lock:
            timestamp = time.time()
            frame_id = f"frame_{self.frame_count:06d}"
            
            # Save RGB image
            if rgb is not None and self.save_images:
                rgb_path = os.path.join(self.session_dir, f"{frame_id}_rgb.png")
                cv2.imwrite(rgb_path, rgb)
            
            # Save depth map
            if depth is not None and self.save_depth:
                depth_path = os.path.join(self.session_dir, f"{frame_id}_depth.npy")
                np.save(depth_path, depth)
            
            # Save LiDAR scan
            if lidar_scan is not None and self.save_lidar:
                lidar_path = os.path.join(self.session_dir, f"{frame_id}_lidar.npy")
                np.save(lidar_path, lidar_scan)
            
            # Create metadata entry
            entry = {
                'frame_id': frame_id,
                'timestamp': timestamp,
                'relative_time': timestamp - self.start_time,
                'frame_number': self.frame_count
            }
            
            if lidar_scan is not None and len(lidar_scan) > 0:
                entry['lidar_points'] = len(lidar_scan)
                entry['lidar_range_min'] = float(np.min(lidar_scan[:, 1]))
                entry['lidar_range_max'] = float(np.max(lidar_scan[:, 1]))
            
            if imu_data is not None:
                entry['imu_accel'] = imu_data.get('accel', [0, 0, 0]).tolist()
                entry['imu_gyro'] = imu_data.get('gyro', [0, 0, 0]).tolist()
            
            if odometry is not None:
                entry['odom_pose'] = odometry.tolist()
            
            if camera_pose is not None:
                entry['camera_pose'] = camera_pose.tolist()
            
            if ground_truth is not None:
                entry['ground_truth'] = ground_truth.tolist()
            
            if motor_commands is not None:
                entry['motor_left'] = motor_commands.get('left', 0)
                entry['motor_right'] = motor_commands.get('right', 0)
            
            self.metadata.append(entry)
            self.frame_count += 1
            
            return self.frame_count - 1
    
    def save_metadata(self):
        """Save metadata to JSON file."""
        with self.lock:
            metadata_path = os.path.join(self.session_dir, 'metadata.json')
            
            with open(metadata_path, 'w') as f:
                json.dump({
                    'session_id': self.session_id,
                    'start_time': self.start_time,
                    'total_frames': self.frame_count,
                    'duration': time.time() - self.start_time,
                    'data': self.metadata
                }, f, indent=2)
            
            print(f"Saved metadata with {len(self.metadata)} frames")
    
    def save_configuration(self, config: Dict):
        """Save experiment configuration."""
        config_path = os.path.join(self.session_dir, 'config.json')
        
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
    
    def get_session_info(self) -> Dict[str, Any]:
        """Get information about current session."""
        return {
            'session_id': self.session_id,
            'session_dir': self.session_dir,
            'frame_count': self.frame_count,
            'duration': time.time() - self.start_time,
            'fps': self.frame_count / max(1, time.time() - self.start_time)
        }
    
    def reset(self):
        """Reset data collector for new experiment."""
        self.frame_count = 0
        self.metadata = []
        self.start_time = time.time()


class ExperimentLogger:
    """Logs experiment results and statistics."""
    
    def __init__(self, experiment_name: str, save_dir: str):
        self.experiment_name = experiment_name
        self.save_dir = save_dir
        
        # Create experiment folder
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.exp_dir = os.path.join(save_dir, f"{experiment_name}_{timestamp}")
        os.makedirs(self.exp_dir, exist_ok=True)
        
        # Results storage
        self.trial_results = []
        self.trial_number = 0
        
        # Statistics
        self.errors = []
        
        print(f"ExperimentLogger initialized: {self.exp_dir}")
    
    def start_trial(self, trial_number: int, description: str = ""):
        """Start a new trial."""
        self.trial_number = trial_number
        self.current_trial = {
            'trial_number': trial_number,
            'description': description,
            'start_time': time.time(),
            'data_collector': DataCollector(self.exp_dir)
        }
        
        print(f"Trial {trial_number} started: {description}")
    
    def end_trial(self, success: bool = True, error_message: str = ""):
        """End current trial."""
        if hasattr(self, 'current_trial'):
            self.current_trial['end_time'] = time.time()
            self.current_trial['duration'] = (
                self.current_trial['end_time'] - self.current_trial['start_time']
            )
            self.current_trial['success'] = success
            self.current_trial['error_message'] = error_message
            
            # Save data
            self.current_trial['data_collector'].save_metadata()
            
            self.trial_results.append(self.current_trial)
            
            if not success:
                self.errors.append({
                    'trial': self.trial_number,
                    'message': error_message
                })
            
            print(f"Trial {self.trial_number} completed: {'SUCCESS' if success else 'FAILED'}")
    
    def log_metric(self, name: str, value: float):
        """Log a metric for current trial."""
        if hasattr(self, 'current_trial'):
            if 'metrics' not in self.current_trial:
                self.current_trial['metrics'] = {}
            self.current_trial['metrics'][name] = value
    
    def save_summary(self):
        """Save experiment summary."""
        summary = {
            'experiment_name': self.experiment_name,
            'total_trials': self.trial_number,
            'successful_trials': sum(1 for t in self.trial_results if t.get('success', False)),
            'failed_trials': sum(1 for t in self.trial_results if not t.get('success', True)),
            'total_duration': sum(t.get('duration', 0) for t in self.trial_results),
            'trial_results': self.trial_results,
            'errors': self.errors
        }
        
        summary_path = os.path.join(self.exp_dir, 'experiment_summary.json')
        
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Summary saved: {len(self.trial_results)} trials")
        
        return summary


def main():
    """Test data collector."""
    collector = DataCollector()
    
    # Simulate data collection
    print("Collecting sample data...")
    
    for i in range(10):
        # Simulate sensor data
        rgb = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        depth = np.random.randint(0, 5000, (480, 640), dtype=np.uint16)
        lidar_scan = np.random.rand(360, 2)
        lidar_scan[:, 0] = np.linspace(-np.pi, np.pi, 360)
        lidar_scan[:, 1] = np.random.uniform(0.5, 5.0, 360)
        
        imu_data = {
            'accel': np.random.randn(3),
            'gyro': np.random.randn(3)
        }
        
        odometry = np.array([i * 0.1, 0.0, 0.0])
        
        frame_id = collector.collect_frame(
            rgb=rgb,
            depth=depth,
            lidar_scan=lidar_scan,
            imu_data=imu_data,
            odometry=odometry
        )
        
        print(f"Collected frame {frame_id}")
    
    collector.save_metadata()
    
    info = collector.get_session_info()
    print(f"\nSession info: {info}")


if __name__ == '__main__':
    main()
