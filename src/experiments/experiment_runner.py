"""
Experiment Runner for Hybrid Bionic Navigation
========================================
Runs navigation experiments and collects results.
"""

import numpy as np
import time
import os
from typing import Dict, Any, List, Optional, Callable
import threading
from enum import Enum

from .data_collector import DataCollector, ExperimentLogger


class ExperimentType(Enum):
    """Types of navigation experiments."""
    STRAIGHT_LINE = "straight_line"
    TURN_90 = "turn_90"
    TURN_180 = "turn_180"
    OBSTACLE_AVOIDANCE = "obstacle_avoidance"
    LOOP_CLOSURE = "loop_closure"
    LONG_DURATION = "long_duration"
    LANDMARK_NAVIGATION = "landmark_navigation"
    GPS_DENIED = "gps_denied"


class ExperimentRunner:
    """
    Runs navigation experiments with configurable parameters.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Data collection
        self.data_collector = DataCollector(config.get('data_dir', '/home/jetson/hybrid_bionic_navigation/data'))
        self.logger = ExperimentLogger(
            'navigation_experiment',
            config.get('data_dir', '/home/jetson/hybrid_bionic_navigation/data')
        )
        
        # Experiment state
        self.running = False
        self.current_trial = 0
        self.current_experiment = None
        
        # Callbacks
        self.sensor_callbacks = {}
        
        # Threading
        self.running_lock = threading.Lock()
        
        print("ExperimentRunner initialized")
    
    def register_sensor_callback(self, sensor_name: str, callback: Callable):
        """Register callback for sensor data."""
        self.sensor_callbacks[sensor_name] = callback
    
    def run_straight_line_experiment(self, 
                                    distance: float = 3.0,
                                    trials: int = 20) -> Dict[str, Any]:
        """
        Run straight line navigation experiment.
        
        Args:
            distance: Target distance in meters
            trials: Number of trials
        
        Returns:
            Dictionary of results
        """
        self.logger.start_trial(0, f"Straight line {distance}m")
        
        results = {
            'experiment_type': 'straight_line',
            'target_distance': distance,
            'trials': trials,
            'errors': [],
            'successes': 0
        }
        
        for trial in range(trials):
            self.logger.start_trial(trial, f"Straight line trial {trial+1}/{trials}")
            
            try:
                # Run trial
                error = self._run_straight_trial(distance)
                results['errors'].append(error)
                
                self.logger.log_metric('lateral_error', error)
                
                if error < 0.3:  # 30cm threshold
                    results['successes'] += 1
                
                self.logger.end_trial(success=True)
                
            except Exception as e:
                self.logger.end_trial(success=False, error_message=str(e))
                results['errors'].append(float('inf'))
        
        self.logger.end_trial()
        summary = self.logger.save_summary()
        
        return {
            'mean_error': np.mean(results['errors']),
            'std_error': np.std(results['errors']),
            'success_rate': results['successes'] / trials * 100,
            'min_error': np.min(results['errors']),
            'max_error': np.max(results['errors'])
        }
    
    def _run_straight_trial(self, distance: float) -> float:
        """Run single straight line trial."""
        start_time = time.time()
        
        # Simulate robot moving
        current_distance = 0.0
        
        while current_distance < distance:
            # Get sensor data
            if 'camera' in self.sensor_callbacks:
                camera_data = self.sensor_callbacks['camera']()
            else:
                camera_data = None
            
            if 'lidar' in self.sensor_callbacks:
                lidar_data = self.sensor_callbacks['lidar']()
            else:
                lidar_data = None
            
            if 'imu' in self.sensor_callbacks:
                imu_data = self.sensor_callbacks['imu']()
            else:
                imu_data = None
            
            # Simulate movement (in real system, this would be actual robot)
            step = 0.1  # 10cm steps
            current_distance += step
            
            # Simulate lateral drift
            lateral_drift = np.random.normal(0, 0.02) * step
            
            # Collect data
            self.data_collector.collect_frame(
                odometry=np.array([current_distance, lateral_drift, 0]),
                camera_pose=np.array([current_distance, lateral_drift, 0]),
                imu_data=imu_data
            )
            
            time.sleep(0.1)
        
        # Calculate error
        final_error = abs(lateral_drift)
        
        return final_error
    
    def run_turn_experiment(self,
                           angle: float = 90.0,
                           trials: int = 20) -> Dict[str, Any]:
        """
        Run turning experiment.
        
        Args:
            angle: Target angle in degrees
            trials: Number of trials
        
        Returns:
            Dictionary of results
        """
        results = {
            'experiment_type': 'turn',
            'target_angle': angle,
            'trials': trials,
            'errors': [],
            'successes': 0
        }
        
        for trial in range(trials):
            self.logger.start_trial(trial, f"Turn {angle}° trial {trial+1}/{trials}")
            
            try:
                # Run trial
                error = self._run_turn_trial(angle)
                results['errors'].append(error)
                
                self.logger.log_metric('heading_error', error)
                
                if error < 10:  # 10 degree threshold
                    results['successes'] += 1
                
                self.logger.end_trial(success=True)
                
            except Exception as e:
                self.logger.end_trial(success=False, error_message=str(e))
                results['errors'].append(float('inf'))
        
        summary = self.logger.save_summary()
        
        return {
            'mean_error': np.mean(results['errors']),
            'std_error': np.std(results['errors']),
            'success_rate': results['successes'] / trials * 100
        }
    
    def _run_turn_trial(self, angle: float) -> float:
        """Run single turn trial."""
        target_rad = np.deg2rad(angle)
        current_angle = 0.0
        
        while current_angle < target_rad:
            step = 0.1  # 10 degree steps
            current_angle += step
            
            # Simulate angle error
            angle_error = np.random.normal(0, 1)  # 1 degree std
            
            self.data_collector.collect_frame(
                odometry=np.array([0, 0, current_angle]),
                imu_data={'gyro': np.array([0, 0, step])}
            )
            
            time.sleep(0.1)
        
        # Calculate error
        final_error = abs(target_rad - current_angle)
        return np.rad2deg(final_error)
    
    def run_obstacle_avoidance_experiment(self,
                                         distance: float = 5.0,
                                         obstacle_distance: float = 2.0,
                                         trials: int = 20) -> Dict[str, Any]:
        """Run obstacle avoidance experiment."""
        results = {
            'experiment_type': 'obstacle_avoidance',
            'distance': distance,
            'obstacle_distance': obstacle_distance,
            'trials': trials,
            'collisions': 0,
            'successes': 0
        }
        
        for trial in range(trials):
            self.logger.start_trial(trial, f"Obstacle avoidance trial {trial+1}/{trials}")
            
            try:
                collision = self._run_obstacle_trial(distance, obstacle_distance)
                
                if collision:
                    results['collisions'] += 1
                else:
                    results['successes'] += 1
                
                self.logger.log_metric('collision', int(collision))
                self.logger.end_trial(success=not collision)
                
            except Exception as e:
                self.logger.end_trial(success=False, error_message=str(e))
        
        summary = self.logger.save_summary()
        
        return {
            'collision_rate': results['collisions'] / trials * 100,
            'success_rate': results['successes'] / trials * 100
        }
    
    def _run_obstacle_trial(self, distance: float, obstacle_distance: float) -> bool:
        """Run single obstacle avoidance trial."""
        collision = False
        
        for step in np.arange(0, distance, 0.1):
            # Simulate obstacle detection
            if abs(step - obstacle_distance) < 0.3:
                # Near obstacle
                if np.random.random() < 0.1:  # 10% collision chance
                    collision = True
                    break
            
            self.data_collector.collect_frame(
                odometry=np.array([step, 0, 0])
            )
            
            time.sleep(0.05)
        
        return collision
    
    def run_loop_closure_experiment(self,
                                   loop_distance: float = 10.0,
                                   trials: int = 20) -> Dict[str, Any]:
        """Run loop closure experiment (return to start)."""
        results = {
            'experiment_type': 'loop_closure',
            'loop_distance': loop_distance,
            'trials': trials,
            'return_errors': [],
            'successes': 0
        }
        
        for trial in range(trials):
            self.logger.start_trial(trial, f"Loop closure trial {trial+1}/{trials}")
            
            try:
                error = self._run_loop_trial(loop_distance)
                results['return_errors'].append(error)
                
                self.logger.log_metric('return_error', error)
                
                if error < 1.0:  # 1m threshold
                    results['successes'] += 1
                
                self.logger.end_trial(success=True)
                
            except Exception as e:
                self.logger.end_trial(success=False, error_message=str(e))
                results['return_errors'].append(float('inf'))
        
        summary = self.logger.save_summary()
        
        return {
            'mean_return_error': np.mean(results['return_errors']),
            'std_return_error': np.std(results['return_errors']),
            'success_rate': results['successes'] / trials * 100
        }
    
    def _run_loop_trial(self, distance: float) -> float:
        """Run single loop closure trial."""
        # Go out
        for step in np.arange(0, distance/2, 0.1):
            self.data_collector.collect_frame(
                odometry=np.array([step, 0, 0])
            )
            time.sleep(0.05)
        
        # Turn around
        for step in np.arange(0, np.pi, 0.1):
            self.data_collector.collect_frame(
                odometry=np.array([distance/2, 0, step])
            )
            time.sleep(0.05)
        
        # Come back
        for step in np.arange(distance/2, 0, -0.1):
            self.data_collector.collect_frame(
                odometry=np.array([step, 0, np.pi])
            )
            time.sleep(0.05)
        
        # Simulate return error (accumulated drift)
        return_error = np.random.normal(0.3, 0.1)
        
        return abs(return_error)
    
    def run_all_experiments(self) -> Dict[str, Any]:
        """Run all standard experiments."""
        results = {}
        
        # Straight line
        print("Running straight line experiment...")
        results['straight_line'] = self.run_straight_line_experiment(distance=3.0, trials=20)
        
        # Turn 90 degrees
        print("Running 90-degree turn experiment...")
        results['turn_90'] = self.run_turn_experiment(angle=90, trials=20)
        
        # Obstacle avoidance
        print("Running obstacle avoidance experiment...")
        results['obstacle_avoidance'] = self.run_obstacle_avoidance_experiment(trials=20)
        
        # Loop closure
        print("Running loop closure experiment...")
        results['loop_closure'] = self.run_loop_closure_experiment(trials=20)
        
        return results
    
    def save_results(self, results: Dict, filename: str = "results.json"):
        """Save experiment results."""
        import json
        
        results_path = os.path.join(self.logger.exp_dir, filename)
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Results saved to {results_path}")


def main():
    """Test experiment runner."""
    config = {
        'data_dir': '/home/jetson/hybrid_bionic_navigation/data'
    }
    
    runner = ExperimentRunner(config)
    
    # Run single experiment
    results = runner.run_straight_line_experiment(distance=3.0, trials=5)
    
    print("\nResults:")
    print(f"  Mean error: {results['mean_error']:.3f}m")
    print(f"  Success rate: {results['success_rate']:.1f}%")


if __name__ == '__main__':
    main()
