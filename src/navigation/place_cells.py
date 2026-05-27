"""
Place Cells - Rat-Inspired Spatial Representation
===============================================
Implements place cells for cognitive mapping inspired by rat hippocampus.
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from collections import defaultdict
import scipy.ndimage as ndimage


class PlaceCells:
    """
    Place cell network for spatial representation.
    
    Place cells are neurons that become active when the animal is in 
    specific locations. They form a cognitive map of the environment.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Grid parameters
        self.grid_resolution = config.get('grid_resolution', 0.1)  # meters
        self.grid_size = config.get('grid_size', (200, 200))  # cells
        
        # Place cell parameters
        self.place_field_size = config.get('place_field_size', 0.5)  # meters
        self.place_field_std = self.place_field_size / 2.5
        self.activation_threshold = config.get('activation_threshold', 0.3)
        self.learning_rate = config.get('learning_rate', 0.01)
        
        # Place fields (weights for each cell)
        self.place_fields = np.random.randn(*self.grid_size) * 0.1
        
        # Activity map
        self.activity_map = np.zeros(self.grid_size)
        
        # Current position
        self.current_position = np.zeros(2)
        
        # Visited cells
        self.visited = np.zeros(self.grid_size)
        self.visit_counts = np.zeros(self.grid_size)
        
        # Cell activity history
        self.activity_history = []
        self.max_history = 1000
        
        # Configuration
        self.inhibition_radius = config.get('inhibition_radius', 3)  # cells
        self.smoothing_factor = config.get('smoothing_factor', 0.8)
        
        print(f"PlaceCells initialized: {self.grid_size[0]}x{self.grid_size[1]} cells")
    
    def update(self, position: np.ndarray, velocity: Optional[np.ndarray] = None):
        """
        Update place cell activity based on current position.
        
        Args:
            position: Current position [x, y] in meters
            velocity: Current velocity [vx, vy] in m/s (optional)
        """
        self.current_position = position.copy()
        
        # Get cell index
        cell = self._world_to_cell(position)
        
        if 0 <= cell[0] < self.grid_size[0] and 0 <= cell[1] < self.grid_size[1]:
            # Mark as visited
            self.visited[cell[0], cell[1]] = 1.0
            self.visit_counts[cell[0], cell[1]] += 1
            
            # Calculate place field activation
            activation = self._calculate_activation(position)
            
            # Update activity map
            self.activity_map *= self.smoothing_factor
            self.activity_map[cell[0], cell[1]] += activation * (1 - self.smoothing_factor)
            
            # Learn: strengthen recently activated cells
            if velocity is not None and np.linalg.norm(velocity) > 0.01:
                self._learn(position, velocity)
            
            # Apply lateral inhibition
            self._apply_inhibition()
            
            # Store history
            self.activity_history.append(activation)
            if len(self.activity_history) > self.max_history:
                self.activity_history.pop(0)
    
    def _calculate_activation(self, position: np.ndarray) -> float:
        """
        Calculate activation level for a position.
        
        Uses Gaussian place field centered at each cell.
        """
        # Create Gaussian place field
        x = np.arange(self.grid_size[0])
        y = np.arange(self.grid_size[1])
        xx, yy = np.meshgrid(x, y, indexing='ij')
        
        center = self._world_to_cell(position)
        
        # Distance from current position
        distances = np.sqrt((xx - center[0])**2 + (yy - center[1])**2)
        
        # Gaussian activation
        activation = np.exp(-distances**2 / (2 * self.place_field_std**2))
        
        return np.max(activation)
    
    def _learn(self, position: np.ndarray, velocity: np.ndarray):
        """
        Update place field weights based on movement.
        
        Cells along the trajectory are strengthened.
        """
        # Direction of movement
        direction = velocity / (np.linalg.norm(velocity) + 1e-10)
        
        # Cells ahead should be activated
        future_position = position + direction * self.grid_resolution * 5
        
        # Update weights
        for offset in np.linspace(0, 5, 10):
            target_pos = position + direction * offset * self.grid_resolution
            
            # Find cell
            future_cell = self._world_to_cell(target_pos)
            
            if (0 <= future_cell[0] < self.grid_size[0] and 
                0 <= future_cell[1] < self.grid_size[1]):
                # Strengthen connection
                self.place_fields[future_cell[0], future_cell[1]] += self.learning_rate
    
    def _apply_inhibition(self):
        """Apply lateral inhibition to sharpen place fields."""
        # Simple Gaussian smoothing with negative center
        kernel_size = self.inhibition_radius * 2 + 1
        kernel = np.zeros((kernel_size, kernel_size))
        center = kernel_size // 2
        
        for i in range(kernel_size):
            for j in range(kernel_size):
                dist = np.sqrt((i - center)**2 + (j - center)**2)
                if dist == 0:
                    kernel[i, j] = -1.0
                else:
                    kernel[i, j] = 0.5 / dist
        
        # Apply convolution
        self.activity_map = ndimage.convolve(self.activity_map, kernel, mode='constant')
        self.activity_map = np.clip(self.activity_map, 0, 1)
    
    def get_activation(self, position: np.ndarray) -> float:
        """
        Get activation level at a position.
        
        Args:
            position: Query position [x, y] in meters
        
        Returns:
            Activation level 0-1
        """
        cell = self._world_to_cell(position)
        
        if (0 <= cell[0] < self.grid_size[0] and 
            0 <= cell[1] < self.grid_size[1]):
            return float(self.activity_map[cell[0], cell[1]])
        
        return 0.0
    
    def get_activation_gradient(self, position: np.ndarray) -> np.ndarray:
        """
        Get gradient of activation at a position.
        
        Useful for gradient descent navigation.
        
        Args:
            position: Query position [x, y] in meters
        
        Returns:
            Gradient vector [dx, dy]
        """
        cell = self._world_to_cell(position)
        
        dx = 0.0
        dy = 0.0
        
        if cell[0] > 0 and cell[0] < self.grid_size[0] - 1:
            dx = (self.activity_map[cell[0]+1, cell[1]] - 
                  self.activity_map[cell[0]-1, cell[1]])
        
        if cell[1] > 0 and cell[1] < self.grid_size[1] - 1:
            dy = (self.activity_map[cell[0], cell[1]+1] - 
                  self.activity_map[cell[0], cell[1]-1])
        
        return np.array([dx, dy])
    
    def get_currently_active_cells(self) -> List[Tuple[int, int]]:
        """Get list of currently active place cells."""
        threshold = self.activation_threshold
        active = np.where(self.activity_map > threshold)
        
        return list(zip(active[0], active[1]))
    
    def get_familiarity(self, position: np.ndarray) -> float:
        """
        Get familiarity score for a position.
        
        Based on how often the robot has visited this location.
        
        Returns:
            Familiarity 0-1 (1 = very familiar)
        """
        cell = self._world_to_cell(position)
        
        if (0 <= cell[0] < self.grid_size[0] and 
            0 <= cell[1] < self.grid_size[1]):
            visits = self.visit_counts[cell[0], cell[1]]
            return min(1.0, visits / 10.0)  # Fully familiar after 10 visits
        
        return 0.0
    
    def get_place_field_weights(self, cell: Tuple[int, int]) -> float:
        """Get learned weight for a specific cell."""
        if (0 <= cell[0] < self.grid_size[0] and 
            0 <= cell[1] < self.grid_size[1]):
            return float(self.place_fields[cell[0], cell[1]])
        return 0.0
    
    def recognize_location(self, 
                          current_position: np.ndarray,
                          reference_position: np.ndarray,
                          threshold: float = 0.8) -> bool:
        """
        Check if current location matches a reference location.
        
        Args:
            current_position: Current position [x, y]
            reference_position: Known location to match [x, y]
            threshold: Similarity threshold
        
        Returns:
            True if locations match
        """
        distance = np.linalg.norm(current_position - reference_position)
        
        # Match if within place field size
        return distance < self.place_field_size * threshold
    
    def find_similar_location(self, 
                              position: np.ndarray,
                              min_similarity: float = 0.8) -> Optional[np.ndarray]:
        """
        Find a previously visited location similar to the current one.
        
        Args:
            position: Current position
            min_similarity: Minimum activation similarity
        
        Returns:
            Similar location or None
        """
        # Find cells with similar activation patterns
        current_activation = self._calculate_activation(position)
        
        # Find high-activation cells
        similar_cells = np.where(
            (self.activity_map > min_similarity * current_activation) &
            (self.visited > 0)
        )
        
        if len(similar_cells[0]) > 0:
            # Return the closest similar cell
            for idx in range(len(similar_cells[0])):
                cell = (similar_cells[0][idx], similar_cells[1][idx])
                cell_pos = self._cell_to_world(cell)
                if np.linalg.norm(position - cell_pos) > 0.5:  # Not too close
                    return cell_pos
        
        return None
    
    def get_coverage(self) -> float:
        """
        Get map coverage percentage.
        
        Returns:
            Percentage of grid cells visited
        """
        return float(np.sum(self.visited > 0) / self.visited.size * 100)
    
    def _world_to_cell(self, position: np.ndarray) -> Tuple[int, int]:
        """Convert world coordinates to cell indices."""
        cx = int(position[0] / self.grid_resolution + self.grid_size[0] / 2)
        cy = int(position[1] / self.grid_resolution + self.grid_size[1] / 2)
        return (cx, cy)
    
    def _cell_to_world(self, cell: Tuple[int, int]) -> np.ndarray:
        """Convert cell indices to world coordinates."""
        x = (cell[0] - self.grid_size[0] / 2) * self.grid_resolution
        y = (cell[1] - self.grid_size[1] / 2) * self.grid_resolution
        return np.array([x, y])
    
    def get_activity_map(self) -> np.ndarray:
        """Get the current activity map."""
        return self.activity_map.copy()
    
    def get_visit_map(self) -> np.ndarray:
        """Get the visit frequency map."""
        return self.visit_counts.copy()
    
    def reset(self):
        """Reset place cells."""
        self.activity_map.fill(0)
        self.visited.fill(0)
        self.visit_counts.fill(0)
        self.place_fields = np.random.randn(*self.grid_size) * 0.1
        self.activity_history.clear()


def main():
    """Test place cells."""
    pc = PlaceCells({
        'grid_resolution': 0.1,
        'grid_size': (100, 100),
        'place_field_size': 0.5
    })
    pc.reset()
    
    print("Testing place cells...")
    
    # Simulate exploring a square area
    positions = [
        (0, 0), (1, 0), (2, 0), (2, 1), (2, 2),
        (1, 2), (0, 2), (0, 1)
    ]
    
    for x, y in positions:
        position = np.array([x, y])
        velocity = np.array([0.5, 0.5])
        pc.update(position, velocity)
    
    # Check activation at different positions
    test_positions = [
        np.array([0.0, 0.0]),
        np.array([1.0, 1.0]),
        np.array([5.0, 5.0])
    ]
    
    print("\nActivation levels:")
    for pos in test_positions:
        activation = pc.get_activation(pos)
        familiarity = pc.get_familiarity(pos)
        print(f"  Position {pos}: activation={activation:.2f}, familiarity={familiarity:.2f}")
    
    print(f"\nMap coverage: {pc.get_coverage():.1f}%")
    
    # Save activity map
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].imshow(pc.activity_map, origin='lower', cmap='hot')
    axes[0].set_title('Place Cell Activity')
    
    axes[1].imshow(pc.visit_counts, origin='lower', cmap='Blues')
    axes[1].set_title('Visit Frequency')
    
    plt.tight_layout()
    plt.savefig('/home/jetson/place_cells_map.png')
    print("Map saved to place_cells_map.png")


if __name__ == '__main__':
    main()
