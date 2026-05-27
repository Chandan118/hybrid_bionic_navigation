"""
Bionic Navigator - Integration of Bio-Inspired Navigation
========================================================
Combines all bionic navigation methods: path integration, place cells, and landmark matching.
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional
import threading
import time
from collections import deque
import rclpy
from rclpy.node import Node

from .path_integrator import PathIntegrator, PheromoneMap
from .place_cells import PlaceCells
from .landmark_matcher import LandmarkMatcher


class BionicNavigator(Node):
    """
    Bio-inspired navigation system combining multiple nature-inspired algorithms.
    
    Integrates:
    - Ant-inspired path integration (dead reckoning)
    - Rat-inspired place cells (cognitive mapping)
    - Bee-inspired landmark matching (visual localization)
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__('bionic_navigator')
        
        self.config = config
        bionic_config = config.get('bionic', {})
        
        # Initialize components
        self.path_integrator = PathIntegrator(bionic_config)
        self.pheromone_map = PheromoneMap()
        self.place_cells = PlaceCells({
            'grid_resolution': 0.1,
            'grid_size': (200, 200),
            'place_field_size': 0.5
        })
        self.landmark_matcher = LandmarkMatcher(bionic_config.get('landmark_matching', {}))
        
        # Navigation state
        self.running = False
        self.state_lock = threading.Lock()
        
        # Pose estimates from different sources
        self.pose_estimates = {
            'path_integration': np.zeros(3),
            'visual': None,
            'landmark': None,
            'fused': np.zeros(3)
        }
        
        # Confidence weights for fusion
        self.weights = {
            'path_integration': 0.3,
            'visual': 0.4,
            'landmark': 0.3
        }
        
        # Trajectory history
        self.trajectory = []
        self.max_trajectory_length = 5000
        
        # Current position
        self.current_position = np.zeros(2)
        self.current_heading = 0.0
        self.current_velocity = np.zeros(2)
        
        # Home position (starting point)
        self.home_position = np.zeros(2)
        
        # Goal (if any)
        self.goal = None
        self.goal_threshold = 0.3  # meters
        
        # Mode
        self.mode = 'exploration'  # exploration, homing, navigation
        
        # ROS2 publishers (commented out - can be enabled when proper ROS2 types are needed)
        # from geometry_msgs.msg import Pose
        # self.pose_publisher = self.create_publisher(Pose, '/hbn/navigator/pose', 10)
        
        self.get_logger().info("BionicNavigator initialized")
    
    def start(self):
        """Start bionic navigation."""
        self.running = True
        self.trajectory = []
        self.path_integrator.reset()
        self.place_cells.reset()
        self.landmark_matcher.reset()
        self.home_position = self.current_position.copy()
        self.get_logger().info("BionicNavigator started")
    
    def update(self,
               velocity: Optional[np.ndarray] = None,
               angular_velocity: float = 0.0,
               image: Optional[np.ndarray] = None,
               dt: float = 0.1):
        """
        Update navigation state with new sensor data.
        
        Args:
            velocity: Linear velocity [vx, vy] in m/s
            angular_velocity: Angular velocity in rad/s
            image: Camera image for landmark matching
            dt: Time step in seconds
        """
        if not self.running:
            return
        
        with self.state_lock:
            # Update path integrator
            if velocity is not None:
                self.pose_estimates['path_integration'][:2] = self.path_integrator.update(
                    velocity=velocity,
                    angular_velocity=angular_velocity,
                    dt=dt
                )
            else:
                self.path_integrator.update(
                    angular_velocity=angular_velocity,
                    dt=dt
                )
            
            # Get path integration pose
            path_pose = self.path_integrator.get_pose()
            self.pose_estimates['path_integration'] = np.array([
                path_pose[0], path_pose[1], path_pose[2]
            ])
            
            # Update place cells
            self.place_cells.update(
                position=self.pose_estimates['path_integration'][:2],
                velocity=velocity
            )
            
            # Update landmarks if image available
            if image is not None:
                matched, unmatched = self.landmark_matcher.process_image(
                    image,
                    self.pose_estimates['path_integration']
                )
                
                if len(matched) >= 3:
                    # Estimate pose from landmarks
                    estimated_pose = self.landmark_matcher.estimate_pose(
                        matched,
                        self.pose_estimates['path_integration']
                    )
                    if estimated_pose is not None:
                        self.pose_estimates['landmark'] = estimated_pose
            
            # Fuse estimates
            self._fuse_estimates()
            
            # Update current state
            self.current_position = self.pose_estimates['fused'][:2]
            self.current_heading = self.pose_estimates['fused'][2]
            if velocity is not None:
                self.current_velocity = velocity.copy()
            else:
                self.current_velocity = np.zeros(2)
            
            # Store trajectory
            self.trajectory.append(self.pose_estimates['fused'].copy())
            if len(self.trajectory) > self.max_trajectory_length:
                self.trajectory.pop(0)
            
            # Update pheromone map
            self.pheromone_map.deposit(self.current_position)
    
    def _fuse_estimates(self):
        """Fuse pose estimates from different sources."""
        estimates = []
        weights = []
        
        # Path integration estimate (always available)
        estimates.append(self.pose_estimates['path_integration'])
        weights.append(self.weights['path_integration'] * self.path_integrator.get_confidence())
        
        # Visual odometry estimate (if available)
        if self.pose_estimates['visual'] is not None:
            estimates.append(self.pose_estimates['visual'])
            weights.append(self.weights['visual'])
        
        # Landmark estimate (if available)
        if self.pose_estimates['landmark'] is not None:
            estimates.append(self.pose_estimates['landmark'])
            landmark_confidence = min(1.0, len(self.landmark_matcher.matched_landmarks) / 5)
            weights.append(self.weights['landmark'] * landmark_confidence)
        
        if len(estimates) == 0:
            return
        
        # Normalize weights
        total_weight = sum(weights)
        if total_weight > 0:
            weights = [w / total_weight for w in weights]
        
        # Weighted average
        fused = np.zeros(3)
        for estimate, weight in zip(estimates, weights):
            fused += weight * estimate
        
        self.pose_estimates['fused'] = fused
    
    def set_goal(self, goal: np.ndarray):
        """
        Set navigation goal.
        
        Args:
            goal: Goal position [x, y]
        """
        self.goal = goal.copy()
        self.mode = 'navigation'
        self.get_logger().info(f"Goal set: {goal}")
    
    def compute_heading_to_goal(self) -> float:
        """
        Compute heading direction to goal.
        
        Returns:
            Heading angle in radians
        """
        if self.goal is None:
            return self.current_heading
        
        direction = self.goal - self.current_position
        return np.arctan2(direction[1], direction[0])
    
    def compute_heading_home(self) -> float:
        """
        Compute heading direction back home.
        
        Returns:
            Heading angle in radians
        """
        home_direction = self.home_position - self.current_position
        return np.arctan2(home_direction[1], home_direction[0])
    
    def is_at_goal(self) -> bool:
        """Check if at goal position."""
        if self.goal is None:
            return False
        
        distance = np.linalg.norm(self.current_position - self.goal)
        return distance < self.goal_threshold
    
    def start_homing(self):
        """Start homing behavior (return to starting position)."""
        self.goal = self.home_position.copy()
        self.mode = 'homing'
        self.get_logger().info("Starting homing behavior")
    
    def get_navigation_vector(self) -> np.ndarray:
        """
        Get navigation vector based on current mode.
        
        Returns:
            Navigation vector [vx, vy] normalized
        """
        if self.mode == 'homing' or (self.goal is not None and self.mode == 'navigation'):
            # Compute direction to goal
            heading = self.compute_heading_to_goal()
            
            # Get home vector from path integrator
            home_vector = self.path_integrator.get_home_vector()
            
            # Combine with place cell gradient
            place_gradient = self.place_cells.get_activation_gradient(self.current_position)
            
            # Weight based on familiarity
            familiarity = self.place_cells.get_familiarity(self.current_position)
            
            if familiarity < 0.5:
                # Far from familiar territory, use path integration
                direction = home_vector / (np.linalg.norm(home_vector) + 1e-10)
            else:
                # In familiar territory, use goal direction
                direction = np.array([np.cos(heading), np.sin(heading)])
            
            return direction
        
        elif self.mode == 'exploration':
            # Explore: follow pheromone gradient or random walk
            gradient = self.pheromone_map.sample_gradient(self.current_position)
            
            if np.linalg.norm(gradient) > 0.1:
                direction = gradient / np.linalg.norm(gradient)
            else:
                # Random walk with current heading bias
                direction = np.array([np.cos(self.current_heading), 
                                     np.sin(self.current_heading)])
            
            return direction
        
        return np.array([0.0, 0.0])
    
    def get_confidence(self) -> float:
        """
        Get overall navigation confidence.
        
        Returns:
            Confidence score 0-1
        """
        path_conf = self.path_integrator.get_confidence()
        landmark_count = len(self.landmark_matcher.matched_landmarks)
        landmark_conf = min(1.0, landmark_count / 5)
        place_familiarity = self.place_cells.get_familiarity(self.current_position)
        
        confidence = (
            0.4 * path_conf + 
            0.3 * landmark_conf + 
            0.3 * place_familiarity
        )
        
        return min(1.0, max(0.0, confidence))
    
    def get_status(self) -> Dict[str, Any]:
        """
        Get current navigation status.
        
        Returns:
            Dictionary with status information
        """
        landmark_stats = self.landmark_matcher.get_landmark_statistics()
        
        return {
            'position': self.current_position.tolist(),
            'heading': float(self.current_heading),
            'mode': self.mode,
            'at_goal': self.is_at_goal(),
            'confidence': self.get_confidence(),
            'distance_to_goal': float(np.linalg.norm(self.current_position - self.goal)) if self.goal is not None else None,
            'home_vector': self.path_integrator.get_home_vector().tolist(),
            'distance_from_home': float(np.linalg.norm(self.current_position - self.home_position)),
            'place_cells_coverage': self.place_cells.get_coverage(),
            'landmarks': landmark_stats['total_landmarks'],
            'trajectory_length': len(self.trajectory)
        }
    
    def get_trajectory(self) -> np.ndarray:
        """Get navigation trajectory."""
        return np.array(self.trajectory)
    
    def get_current_pose(self) -> np.ndarray:
        """Get current fused pose estimate."""
        return self.pose_estimates['fused'].copy()
    
    def reset(self):
        """Reset navigation state."""
        with self.state_lock:
            self.path_integrator.reset()
            self.pheromone_map.reset()
            self.place_cells.reset()
            self.landmark_matcher.reset()
            self.trajectory = []
            self.current_position = np.zeros(2)
            self.current_heading = 0.0
            self.current_velocity = np.zeros(2)
            self.home_position = np.zeros(2)
            self.goal = None
            self.mode = 'exploration'
            
            for key in self.pose_estimates:
                if key != 'fused':
                    self.pose_estimates[key] = np.zeros(3) if key != 'visual' else None
    
    def stop(self):
        """Stop bionic navigation."""
        self.running = False
        self.get_logger().info("BionicNavigator stopped")
    
    def publish_status(self):
        """Publish navigation status."""
        status = self.get_status()
        # Could publish to ROS2 topic here


def main(args=None):
    """Test bionic navigator."""
    rclpy.init(args=args)
    
    config = {
        'bionic': {
            'ant_colony_optimization': {
                'enabled': True
            },
            'place_cells': {
                'enabled': True
            },
            'landmark_matching': {
                'enabled': True,
                'min_landmarks': 5
            }
        }
    }
    
    navigator = BionicNavigator(config)
    navigator.start()
    
    print("Testing BionicNavigator...")
    
    try:
        # Simulate navigation
        for i in range(100):
            # Simulate movement
            velocity = np.array([0.5, 0.0])
            angular_velocity = 0.1 * np.sin(i * 0.1)
            
            navigator.update(
                velocity=velocity,
                angular_velocity=angular_velocity,
                dt=0.1
            )
            
            if i % 10 == 0:
                status = navigator.get_status()
                print(f"Step {i}: pos=({status['position'][0]:.2f}, {status['position'][1]:.2f}), "
                      f"confidence={status['confidence']:.2f}, "
                      f"landmarks={status['landmarks']}")
        
        # Test homing
        print("\nStarting homing...")
        navigator.start_homing()
        
        for i in range(50):
            velocity = navigator.get_navigation_vector() * 0.5
            angular_velocity = 0.0
            
            navigator.update(
                velocity=velocity,
                angular_velocity=angular_velocity,
                dt=0.1
            )
            
            if i % 10 == 0:
                status = navigator.get_status()
                print(f"Homing {i}: distance_home={status['distance_from_home']:.2f}")
        
        # Save trajectory
        import matplotlib.pyplot as plt
        
        trajectory = navigator.get_trajectory()
        plt.figure(figsize=(10, 10))
        plt.plot(trajectory[:, 0], trajectory[:, 1], 'b-', label='Trajectory')
        plt.plot(0, 0, 'go', markersize=10, label='Home')
        plt.plot(trajectory[-1, 0], trajectory[-1, 1], 'r*', markersize=15, label='Current')
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        plt.title('Bionic Navigation Trajectory')
        plt.legend()
        plt.grid(True)
        plt.axis('equal')
        plt.savefig('/home/jetson/bionic_trajectory.png')
        print("\nTrajectory saved to bionic_trajectory.png")
    
    except KeyboardInterrupt:
        pass
    
    finally:
        navigator.stop()
        navigator.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
