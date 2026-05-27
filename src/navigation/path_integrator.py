"""
Path Integrator - Ant-Inspired Navigation
=========================================
Implements dead reckoning navigation inspired by ant navigation.
Ants use path integration to track their position relative to the nest.
"""

import numpy as np
from typing import Tuple, Dict, Any, List, Optional
from collections import deque


class PathIntegrator:
    """
    Ant-inspired path integrator for dead reckoning navigation.
    
    Ants maintain a "home vector" that points from their current position
    back to the nest. This is updated using optic flow and step counting.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # State
        self.position = np.zeros(2)  # x, y in meters
        self.heading = 0.0  # angle in radians
        self.home_vector = np.zeros(2)  # vector to starting point
        
        # Accumulated path
        self.path = [self.position.copy()]
        self.total_distance = 0.0
        self.max_path_length = config.get('max_path_length', 1000)
        
        # Movement parameters
        self.step_length = config.get('step_length', 0.7)  # meters per step
        self.step_variance = config.get('step_variance', 0.02)  # variance in step length
        
        # Error accumulation
        self.position_drift = np.zeros(2)
        self.heading_drift = 0.0
        self.drift_rate = config.get('drift_rate', 0.02)  # % drift per meter
        
        # History for smoothing
        self.velocity_history = deque(maxlen=10)
        
        print("PathIntegrator initialized (ant-inspired)")
    
    def update(self, 
               velocity: Optional[np.ndarray] = None,
               angular_velocity: float = 0.0,
               dt: float = 0.1) -> np.ndarray:
        """
        Update path integrator with movement data.
        
        Args:
            velocity: Linear velocity [vx, vy] in m/s (optional)
            angular_velocity: Angular velocity in rad/s
            dt: Time step in seconds
        
        Returns:
            Current position estimate
        """
        if velocity is not None:
            # Use velocity for integration
            speed = np.linalg.norm(velocity)
            
            # Add some smoothing
            self.velocity_history.append(velocity.copy())
            smoothed_velocity = np.mean(self.velocity_history, axis=0)
            
            # Integrate position
            self.position += smoothed_velocity * dt
            
            # Update heading from velocity direction
            if speed > 0.01:
                velocity_heading = np.arctan2(smoothed_velocity[1], smoothed_velocity[0])
                # Use weighted average with EMA-like smoothing
                self.heading = 0.95 * self.heading + 0.05 * velocity_heading
            
        else:
            # Use step-based integration (more like ants)
            if abs(angular_velocity) > 0.01:
                # Turning
                self.heading += angular_velocity * dt
            else:
                # Walking straight
                step = self.step_length * (1 + np.random.normal(0, self.step_variance))
                dx = step * np.cos(self.heading)
                dy = step * np.sin(self.heading)
                self.position += np.array([dx, dy])
                self.total_distance += step
        
        # Normalize heading
        self.heading = np.arctan2(np.sin(self.heading), np.cos(self.heading))
        
        # Update home vector
        self.home_vector = -self.position.copy()
        
        # Accumulate drift
        self._accumulate_drift(dt)
        
        # Store path
        self.path.append(self.position.copy())
        if len(self.path) > self.max_path_length:
            self.path.pop(0)
        
        return self.position.copy()
    
    def _accumulate_drift(self, dt: float):
        """Simulate accumulated error during navigation."""
        # Random walk in heading
        self.heading_drift += np.random.normal(0, self.drift_rate * dt)
        
        # Random walk in position
        self.position_drift += np.random.normal(0, self.drift_rate * dt * 0.1, 2)
        
        # Apply drift
        self.position += self.position_drift * dt
        self.heading += self.heading_drift * dt
    
    def reset(self, position: Optional[np.ndarray] = None, heading: float = 0.0):
        """
        Reset path integrator.
        
        Args:
            position: New position (default: [0, 0])
            heading: New heading in radians (default: 0)
        """
        self.position = np.zeros(2) if position is None else position.copy()
        self.heading = heading
        self.home_vector = -self.position.copy()
        self.path = [self.position.copy()]
        self.total_distance = 0.0
        self.position_drift = np.zeros(2)
        self.heading_drift = 0.0
        self.velocity_history.clear()
    
    def get_pose(self) -> Tuple[float, float, float]:
        """Get current pose (x, y, heading)."""
        return (self.position[0], self.position[1], self.heading)
    
    def get_home_vector(self) -> np.ndarray:
        """Get vector pointing home."""
        return self.home_vector.copy()
    
    def get_distance_from_start(self) -> float:
        """Get straight-line distance from starting point."""
        return np.linalg.norm(self.position)
    
    def get_path_length(self) -> float:
        """Get total path length traveled."""
        return self.total_distance
    
    def get_trajectory(self) -> np.ndarray:
        """Get full path trajectory."""
        return np.array(self.path)
    
    def get_confidence(self) -> float:
        """
        Calculate confidence in current estimate based on accumulated error.
        
        Returns:
            Confidence score 0-1 (1 = high confidence)
        """
        # Confidence decreases with distance traveled
        distance = self.get_distance_from_start()
        
        # Confidence decreases with accumulated drift over time
        drift_factor = distance * self.drift_rate
        
        # Clamp confidence to [0, 1]
        confidence = max(0.0, 1.0 - drift_factor)
        
        return min(1.0, confidence)
    
    def get_error_ellipse(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get error ellipse representing uncertainty in position estimate.
        
        Returns:
            Tuple of (major_axis, minor_axis) of error ellipse
        """
        # Error grows with distance
        distance = self.get_distance_from_start()
        
        # Isotropic error
        sigma = distance * self.drift_rate * 2
        
        return (sigma * 2, sigma)  # Major and minor axes


class PheromoneMap:
    """
    Ant colony pheromone map for path finding.
    
    Simulates how ants deposit and follow pheromone trails.
    """
    
    def __init__(self, resolution: float = 0.1, size: Tuple[int, int] = (100, 100)):
        self.resolution = resolution  # meters per cell
        self.size = size
        
        # Pheromone levels
        self.pheromone = np.zeros(size)
        
        # Configuration
        self.decay_rate = 0.98  # Pheromone decay per update
        self.deposit_amount = 1.0  # Amount deposited by passing
        self.evaporation_rate = 0.1
        
        print(f"PheromoneMap initialized: {size[0]}x{size[1]} cells, {resolution}m/cell")
    
    def deposit(self, position: np.ndarray, amount: float = 1.0):
        """
        Deposit pheromone at position.
        
        Args:
            position: [x, y] position in meters
            amount: Amount of pheromone to deposit
        """
        cell = self._world_to_cell(position)
        
        if 0 <= cell[0] < self.size[0] and 0 <= cell[1] < self.size[1]:
            self.pheromone[cell[0], cell[1]] += amount
    
    def deposit_path(self, path: List[np.ndarray], amount: float = 1.0):
        """Deposit pheromone along a path."""
        for position in path:
            self.deposit(position, amount)
    
    def sample(self, position: np.ndarray) -> float:
        """Sample pheromone level at position."""
        cell = self._world_to_cell(position)
        
        if 0 <= cell[0] < self.size[0] and 0 <= cell[1] < self.size[1]:
            return self.pheromone[cell[0], cell[1]]
        
        return 0.0
    
    def sample_gradient(self, position: np.ndarray) -> np.ndarray:
        """
        Sample pheromone gradient at position.
        
        Returns:
            Gradient vector pointing toward higher pheromone
        """
        x, y = self._world_to_cell(position)
        
        dx = 0.0
        dy = 0.0
        
        if x > 0:
            dx += self.pheromone[x-1, y]
        if x < self.size[0] - 1:
            dx -= self.pheromone[x+1, y]
        if y > 0:
            dy += self.pheromone[x, y-1]
        if y < self.size[1] - 1:
            dy -= self.pheromone[x, y+1]
        
        return np.array([dx, dy])
    
    def evaporate(self):
        """Evaporate pheromone across the map."""
        self.pheromone *= self.decay_rate
        self.pheromone = np.clip(self.pheromone, 0, 100)
    
    def decay(self, factor: float = 0.99):
        """Apply additional decay."""
        self.pheromone *= factor
    
    def _world_to_cell(self, position: np.ndarray) -> Tuple[int, int]:
        """Convert world coordinates to cell indices."""
        cx = int(position[0] / self.resolution + self.size[0] / 2)
        cy = int(position[1] / self.resolution + self.size[1] / 2)
        return (cx, cy)
    
    def _cell_to_world(self, cell: Tuple[int, int]) -> np.ndarray:
        """Convert cell indices to world coordinates."""
        x = (cell[0] - self.size[0] / 2) * self.resolution
        y = (cell[1] - self.size[1] / 2) * self.resolution
        return np.array([x, y])
    
    def get_map(self) -> np.ndarray:
        """Get the pheromone map."""
        return self.pheromone.copy()
    
    def reset(self):
        """Clear pheromone map."""
        self.pheromone.fill(0)


def main():
    """Test path integrator."""
    pi = PathIntegrator({})
    pi.reset()
    
    # Simulate walking in a square
    print("Simulating square path...")
    
    steps = 50
    for i in range(steps):
        pi.update(angular_velocity=0.0)
        if i == steps // 4:
            pi.heading = np.pi / 2
        elif i == steps // 2:
            pi.heading = np.pi
        elif i == 3 * steps // 4:
            pi.heading = -np.pi / 2
    
    pose = pi.get_pose()
    print(f"Final pose: x={pose[0]:.2f}, y={pose[1]:.2f}, heading={np.rad2deg(pose[2]):.1f}°")
    print(f"Distance from start: {pi.get_distance_from_start():.2f}m")
    print(f"Confidence: {pi.get_confidence():.2f}")
    
    # Test pheromone map
    pm = PheromoneMap()
    pm.reset()
    
    path = [np.array([0, 0]), np.array([1, 0]), np.array([1, 1]), np.array([0, 1])]
    pm.deposit_path(path)
    
    print(f"\nPheromone at (1, 0): {pm.sample(np.array([1, 0]))}")
    print(f"Pheromone at (0, 0): {pm.sample(np.array([0, 0]))}")


if __name__ == '__main__':
    main()
