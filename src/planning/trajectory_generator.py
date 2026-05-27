"""
Trajectory Generator for Hybrid Bionic Navigation
===============================================
Generates smooth trajectories from path waypoints.
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import matplotlib.pyplot as plt


class TrajectoryGenerator:
    """
    Generates smooth trajectories for robot navigation.
    Supports various interpolation methods and velocity profiles.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Motion constraints
        self.max_velocity = config.get('max_linear_velocity', 0.5)  # m/s
        self.max_angular_velocity = config.get('max_angular_velocity', 1.0)  # rad/s
        self.max_acceleration = config.get('acceleration_limit', 0.5)  # m/s^2
        
        # Time parameters
        self.dt = config.get('dt', 0.1)  # seconds
        self.lookahead_time = config.get('lookahead_time', 1.0)  # seconds
        
        # Current trajectory
        self.trajectory = []
        self.trajectory_index = 0
        
        print("TrajectoryGenerator initialized")
    
    def generate_from_path(self, path: List[np.ndarray]) -> List[Dict[str, float]]:
        """
        Generate smooth trajectory from waypoints.
        
        Args:
            path: List of waypoint positions [x, y]
        
        Returns:
            List of trajectory points with position, velocity, acceleration, heading
        """
        if len(path) < 2:
            return []
        
        # Convert to numpy array
        waypoints = np.array(path)
        
        # Smooth the path
        smoothed = self._smooth_path(waypoints)
        
        # Generate trajectory with velocity profile
        trajectory = self._generate_trajectory(smoothed)
        
        self.trajectory = trajectory
        self.trajectory_index = 0
        
        return trajectory
    
    def _smooth_path(self, waypoints: np.ndarray) -> np.ndarray:
        """
        Apply smoothing to waypoints.
        
        Args:
            waypoints: Array of waypoint positions
        
        Returns:
            Smoothed path
        """
        if len(waypoints) < 3:
            return waypoints
        
        smoothed = waypoints.copy()
        
        # Moving average smoothing
        window_size = 3
        
        for _ in range(5):  # Iterations
            for i in range(1, len(smoothed) - 1):
                start_idx = max(0, i - window_size)
                end_idx = min(len(smoothed), i + window_size + 1)
                
                smoothed[i] = np.mean(smoothed[start_idx:end_idx], axis=0)
        
        return smoothed
    
    def _generate_trajectory(self, waypoints: np.ndarray) -> List[Dict[str, float]]:
        """
        Generate trajectory with velocity profile.
        
        Args:
            waypoints: Smoothed waypoints
        
        Returns:
            List of trajectory points
        """
        trajectory = []
        
        # Calculate distances between waypoints
        distances = []
        for i in range(len(waypoints) - 1):
            dist = np.linalg.norm(waypoints[i+1] - waypoints[i])
            distances.append(dist)
        
        total_distance = sum(distances)
        
        if total_distance == 0:
            return []
        
        # Generate velocity profile (trapezoidal)
        velocity_profile = self._trapezoidal_profile(distances)
        
        # Generate trajectory points
        current_pos = waypoints[0]
        current_heading = 0.0
        t = 0.0
        
        for i in range(len(waypoints) - 1):
            start = waypoints[i]
            end = waypoints[i + 1]
            segment_distance = distances[i]
            segment_velocity = velocity_profile[i]
            
            if segment_distance < 1e-6:
                continue
            
            # Direction
            direction = (end - start) / segment_distance
            
            # Number of points in this segment
            num_points = max(1, int(segment_distance / (segment_velocity * self.dt)))
            
            for j in range(num_points):
                alpha = j / num_points
                
                # Interpolate position
                pos = start + alpha * (end - start)
                
                # Heading (tangent to path)
                if i < len(waypoints) - 2:
                    next_direction = waypoints[i+2] - waypoints[i+1]
                    if np.linalg.norm(next_direction) > 1e-6:
                        next_direction = next_direction / np.linalg.norm(next_direction)
                        heading = np.arctan2(
                            (direction[1] + next_direction[1]) / 2,
                            (direction[0] + next_direction[0]) / 2
                        )
                    else:
                        heading = np.arctan2(direction[1], direction[0])
                else:
                    heading = np.arctan2(direction[1], direction[0])
                
                # Velocity (tangent to path)
                velocity = direction * segment_velocity
                
                # Acceleration
                if j > 0:
                    prev_vel = trajectory[-1]['velocity']
                    accel = (velocity - prev_vel) / self.dt
                else:
                    accel = np.zeros(2)
                
                trajectory.append({
                    'time': t,
                    'position': pos,
                    'velocity': velocity,
                    'acceleration': accel,
                    'heading': heading,
                    'speed': segment_velocity
                })
                
                t += self.dt
        
        # Add final point
        if len(waypoints) > 0:
            final_pos = waypoints[-1]
            trajectory.append({
                'time': t,
                'position': final_pos,
                'velocity': np.zeros(2),
                'acceleration': np.zeros(2),
                'heading': current_heading,
                'speed': 0.0
            })
        
        return trajectory
    
    def _trapezoidal_profile(self, distances: List[float]) -> List[float]:
        """
        Generate trapezoidal velocity profile.
        
        Args:
            distances: Distances between waypoints
        
        Returns:
            Velocity at each segment
        """
        velocities = []
        
        # Calculate time to accelerate and decelerate
        t_accel = self.max_velocity / self.max_acceleration
        d_accel = 0.5 * self.max_acceleration * t_accel * t_accel
        
        # Calculate minimum distance for trapezoidal profile
        d_total = sum(distances)
        
        for dist in distances:
            if dist < 2 * d_accel:
                # Triangle profile
                v_max = np.sqrt(dist * self.max_acceleration)
                velocities.append(max(0.1, v_max))
            else:
                # Trapezoidal profile
                velocities.append(self.max_velocity)
        
        return velocities
    
    def get_next_point(self) -> Optional[Dict[str, float]]:
        """
        Get next point in trajectory.
        
        Returns:
            Trajectory point, or None if trajectory complete
        """
        if self.trajectory_index >= len(self.trajectory):
            return None
        
        point = self.trajectory[self.trajectory_index]
        self.trajectory_index += 1
        
        return point
    
    def look_ahead(self, distance: float) -> Optional[Dict[str, float]]:
        """
        Get trajectory point at specified distance ahead.
        
        Args:
            distance: Distance ahead
        
        Returns:
            Trajectory point at lookahead distance
        """
        if not self.trajectory:
            return None
        
        # Calculate current position
        if self.trajectory_index > 0:
            current_pos = self.trajectory[self.trajectory_index - 1]['position']
        else:
            current_pos = self.trajectory[0]['position']
        
        accumulated_dist = 0.0
        
        for i in range(self.trajectory_index, len(self.trajectory)):
            if i == self.trajectory_index:
                point_pos = current_pos
            else:
                point_pos = self.trajectory[i]['position']
            
            # Distance from current position
            dist = np.linalg.norm(point_pos - current_pos)
            
            if dist >= distance:
                return self.trajectory[i]
            
            accumulated_dist = dist
        
        # Return last point
        return self.trajectory[-1] if self.trajectory else None
    
    def compute_control(self, 
                       current_pos: np.ndarray, 
                       current_heading: float) -> Tuple[np.ndarray, float]:
        """
        Compute velocity commands to follow trajectory.
        
        Args:
            current_pos: Current robot position [x, y]
            current_heading: Current robot heading in radians
        
        Returns:
            Tuple of (velocity command, angular velocity command)
        """
        if not self.trajectory or self.trajectory_index >= len(self.trajectory):
            return np.zeros(2), 0.0
        
        # Get lookahead point
        lookahead_dist = self.max_velocity * self.lookahead_time
        lookahead = self.look_ahead(lookahead_dist)
        
        if lookahead is None:
            return np.zeros(2), 0.0
        
        # Calculate errors
        dx = lookahead['position'][0] - current_pos[0]
        dy = lookahead['position'][1] - current_pos[1]
        
        # Cross-track error
        target_heading = np.arctan2(dy, dx)
        heading_error = target_heading - current_heading
        
        # Normalize
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))
        
        # Lookahead angle
        lookahead_angle = np.arctan2(dy, dx) - current_heading
        lookahead_angle = np.arctan2(np.sin(lookahead_angle), np.cos(lookahead_angle))
        
        # Pure pursuit control law
        # angular_velocity = 2 * sin(heading_error) / lookahead_dist
        angular_velocity = 2.0 * np.sin(heading_error) / (lookahead_dist + 0.1)
        
        # Clip angular velocity
        angular_velocity = np.clip(
            angular_velocity, 
            -self.max_angular_velocity, 
            self.max_angular_velocity
        )
        
        # Linear velocity (reduce when turning)
        curvature = abs(heading_error) / (lookahead_dist + 0.1)
        speed_factor = max(0.3, 1.0 - curvature * 2.0)
        linear_velocity = self.max_velocity * speed_factor
        
        # Velocity command (in robot frame)
        velocity = np.array([linear_velocity, 0.0])
        
        return velocity, angular_velocity
    
    def is_complete(self) -> bool:
        """Check if trajectory is complete."""
        return self.trajectory_index >= len(self.trajectory)
    
    def reset(self):
        """Reset trajectory generator."""
        self.trajectory = []
        self.trajectory_index = 0
    
    def get_remaining_distance(self) -> float:
        """Get remaining distance to goal."""
        if self.trajectory_index >= len(self.trajectory):
            return 0.0
        
        remaining = 0.0
        for i in range(self.trajectory_index, len(self.trajectory) - 1):
            dist = np.linalg.norm(
                self.trajectory[i+1]['position'] - self.trajectory[i]['position']
            )
            remaining += dist
        
        return remaining


def main():
    """Test trajectory generator."""
    generator = TrajectoryGenerator({
        'max_linear_velocity': 0.5,
        'max_angular_velocity': 1.0,
        'acceleration_limit': 0.5,
        'dt': 0.1
    })
    
    # Create simple path
    path = [
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([2.0, 1.0]),
        np.array([3.0, 1.0]),
        np.array([4.0, 0.0])
    ]
    
    trajectory = generator.generate_from_path(path)
    
    print(f"Generated trajectory with {len(trajectory)} points")
    
    # Plot
    if trajectory:
        times = [p['time'] for p in trajectory]
        speeds = [p['speed'] for p in trajectory]
        headings = [p['heading'] for p in trajectory]
        
        positions = np.array([p['position'] for p in trajectory])
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Trajectory
        axes[0, 0].plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2)
        axes[0, 0].plot(np.array(path)[:, 0], np.array(path)[:, 1], 'r--o', label='Waypoints')
        axes[0, 0].set_xlabel('X (m)')
        axes[0, 0].set_ylabel('Y (m)')
        axes[0, 0].set_title('Trajectory')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        axes[0, 0].axis('equal')
        
        # Speed profile
        axes[0, 1].plot(times, speeds, 'g-')
        axes[0, 1].set_xlabel('Time (s)')
        axes[0, 1].set_ylabel('Speed (m/s)')
        axes[0, 1].set_title('Speed Profile')
        axes[0, 1].grid(True)
        
        # Heading
        axes[1, 0].plot(times, np.rad2deg(headings), 'm-')
        axes[1, 0].set_xlabel('Time (s)')
        axes[1, 0].set_ylabel('Heading (deg)')
        axes[1, 0].set_title('Heading')
        axes[1, 0].grid(True)
        
        # Position components
        axes[1, 1].plot(times, positions[:, 0], 'r-', label='X')
        axes[1, 1].plot(times, positions[:, 1], 'b-', label='Y')
        axes[1, 1].set_xlabel('Time (s)')
        axes[1, 1].set_ylabel('Position (m)')
        axes[1, 1].set_title('Position Components')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('/home/jetson/trajectory.png')
        print("Trajectory saved to trajectory.png")


if __name__ == '__main__':
    main()
