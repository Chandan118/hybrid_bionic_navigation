"""
Path Planner for Hybrid Bionic Navigation
======================================
Implements A*, D* Lite, and RRT path planning algorithms.
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from collections import deque
import heapq


class OccupancyGrid:
    """2D occupancy grid map."""
    
    def __init__(self, resolution: float = 0.05, size: Tuple[int, int] = (100, 100)):
        self.resolution = resolution  # meters per cell
        self.size = size  # cells
        self.grid = np.zeros(size, dtype=np.uint8)  # 0=free, 1=obstacle
        self.origin = np.array([-size[0] * resolution / 2, -size[1] * resolution / 2])
    
    def world_to_grid(self, position: np.ndarray) -> Tuple[int, int]:
        """Convert world coordinates to grid indices."""
        gx = int((position[0] - self.origin[0]) / self.resolution)
        gy = int((position[1] - self.origin[1]) / self.resolution)
        return (gx, gy)
    
    def grid_to_world(self, cell: Tuple[int, int]) -> np.ndarray:
        """Convert grid indices to world coordinates."""
        wx = cell[0] * self.resolution + self.origin[0]
        wy = cell[1] * self.resolution + self.origin[1]
        return np.array([wx, wy])
    
    def is_free(self, cell: Tuple[int, int]) -> bool:
        """Check if cell is free."""
        if 0 <= cell[0] < self.size[0] and 0 <= cell[1] < self.size[1]:
            return self.grid[cell[0], cell[1]] == 0
        return False
    
    def set_obstacle(self, cell: Tuple[int, int]):
        """Mark cell as obstacle."""
        if 0 <= cell[0] < self.size[0] and 0 <= cell[1] < self.size[1]:
            self.grid[cell[0], cell[1]] = 1
    
    def inflate_obstacles(self, radius: float):
        """Inflate obstacles by radius (for robot clearance)."""
        radius_cells = int(radius / self.resolution)
        new_grid = self.grid.copy()
        
        for x in range(self.size[0]):
            for y in range(self.size[1]):
                if self.grid[x, y] == 1:
                    for dx in range(-radius_cells, radius_cells + 1):
                        for dy in range(-radius_cells, radius_cells + 1):
                            nx, ny = x + dx, y + dy
                            if 0 <= nx < self.size[0] and 0 <= ny < self.size[1]:
                                if np.sqrt(dx**2 + dy**2) <= radius_cells:
                                    new_grid[nx, ny] = 1
        
        self.grid = new_grid
    
    def get_neighbors(self, cell: Tuple[int, int], diagonal: bool = True) -> List[Tuple[int, int]]:
        """Get neighboring cells."""
        neighbors = []
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        
        if diagonal:
            directions += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
        
        for dx, dy in directions:
            nx, ny = cell[0] + dx, cell[1] + dy
            if self.is_free((nx, ny)):
                neighbors.append((nx, ny))
        
        return neighbors
    
    def distance(self, cell1: Tuple[int, int], cell2: Tuple[int, int]) -> float:
        """Distance between cells (Euclidean or Manhattan)."""
        dx = cell2[0] - cell1[0]
        dy = cell2[1] - cell1[1]
        return np.sqrt(dx**2 + dy**2)


class AStarPlanner:
    """A* path planning algorithm."""
    
    def __init__(self, grid: OccupancyGrid):
        self.grid = grid
    
    def heuristic(self, cell: Tuple[int, int], goal: Tuple[int, int]) -> float:
        """Heuristic function (Euclidean distance)."""
        return self.grid.distance(cell, goal)
    
    def plan(self, 
             start: np.ndarray, 
             goal: np.ndarray) -> Optional[List[np.ndarray]]:
        """
        Plan path from start to goal.
        
        Args:
            start: Start position in world coordinates
            goal: Goal position in world coordinates
        
        Returns:
            List of positions along planned path, or None if no path found
        """
        start_cell = self.grid.world_to_grid(start)
        goal_cell = self.grid.world_to_grid(goal)
        
        if not self.grid.is_free(start_cell) or not self.grid.is_free(goal_cell):
            return None
        
        # Priority queue: (f_score, cell)
        open_set = [(0, start_cell)]
        came_from = {}
        g_score = {start_cell: 0}
        f_score = {start_cell: self.heuristic(start_cell, goal_cell)}
        
        closed_set = set()
        
        while open_set:
            _, current = heapq.heappop(open_set)
            
            if current == goal_cell:
                # Reconstruct path
                path = [self.grid.grid_to_world(goal_cell)]
                while current in came_from:
                    path.append(self.grid.grid_to_world(current))
                    current = came_from[current]
                path.append(self.grid.grid_to_world(start_cell))
                return path[::-1]
            
            if current in closed_set:
                continue
            
            closed_set.add(current)
            
            for neighbor in self.grid.get_neighbors(current):
                if neighbor in closed_set:
                    continue
                
                # Calculate tentative g_score
                movement_cost = self.grid.distance(current, neighbor)
                tentative_g = g_score[current] + movement_cost
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + self.heuristic(neighbor, goal_cell)
                    f_score[neighbor] = f
                    heapq.heappush(open_set, (f, neighbor))
        
        return None  # No path found


class RRTPlanner:
    """Rapidly-exploring Random Tree planner."""
    
    def __init__(self, grid: OccupancyGrid, max_iterations: int = 1000, step_size: float = 0.1):
        self.grid = grid
        self.max_iterations = max_iterations
        self.step_size = step_size
    
    def plan(self, 
             start: np.ndarray, 
             goal: np.ndarray,
             goal_tolerance: float = 0.3) -> Optional[List[np.ndarray]]:
        """
        Plan path using RRT.
        
        Args:
            start: Start position in world coordinates
            goal: Goal position in world coordinates
            goal_tolerance: Distance to goal to consider reached
        
        Returns:
            List of positions along planned path
        """
        start_cell = self.grid.world_to_grid(start)
        goal_cell = self.grid.world_to_grid(goal)
        
        if not self.grid.is_free(start_cell) or not self.grid.is_free(goal_cell):
            return None
        
        # Tree nodes: list of (position, parent_index)
        tree = [(start, -1)]
        
        for _ in range(self.max_iterations):
            # Random sample
            if np.random.random() < 0.1:
                # Goal bias
                sample = goal.copy()
            else:
                # Random sample in world bounds
                x = np.random.uniform(
                    self.grid.origin[0], 
                    self.grid.origin[0] + self.grid.size[0] * self.grid.resolution
                )
                y = np.random.uniform(
                    self.grid.origin[1],
                    self.grid.origin[1] + self.grid.size[1] * self.grid.resolution
                )
                sample = np.array([x, y])
            
            # Find nearest node
            nearest_dist = float('inf')
            nearest_idx = 0
            for i, (node_pos, _) in enumerate(tree):
                dist = np.linalg.norm(node_pos - sample)
                if dist < nearest_dist:
                    nearest_dist = dist
                    nearest_idx = i
            
            # Steer toward sample
            nearest_pos = tree[nearest_idx][0]
            direction = sample - nearest_pos
            dist = np.linalg.norm(direction)
            
            if dist > self.step_size:
                direction = direction / dist
                new_pos = nearest_pos + direction * self.step_size
            else:
                new_pos = sample
            
            # Check if new position is valid
            new_cell = self.grid.world_to_grid(new_pos)
            if not self.grid.is_free(new_cell):
                continue
            
            # Add to tree
            new_idx = len(tree)
            tree.append((new_pos, nearest_idx))
            
            # Check if goal reached
            if np.linalg.norm(new_pos - goal) < goal_tolerance:
                # Reconstruct path
                path = [goal]
                current = new_idx
                while current != -1:
                    path.append(tree[current][0])
                    current = tree[current][1]
                return path[::-1]
        
        return None


class PathPlanner:
    """
    Unified path planning interface.
    Supports A*, RRT, and hybrid approaches.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Grid map
        self.grid = OccupancyGrid(
            resolution=config.get('map_resolution', 0.05),
            size=config.get('map_size', (200, 200))
        )
        
        # Inflation for clearance
        inflation_radius = config.get('inflation_radius', 0.2)
        self.grid.inflate_obstacles(inflation_radius)
        
        # Planners
        self.astar = AStarPlanner(self.grid)
        self.rrt = RRTPlanner(self.grid)
        
        # Current plan
        self.current_plan = None
        self.plan_index = 0
        
        print(f"PathPlanner initialized with grid size {self.grid.size}")
    
    def update_map(self, obstacle_points: List[np.ndarray]):
        """
        Update occupancy grid with obstacle points.
        
        Args:
            obstacle_points: List of obstacle positions
        """
        for point in obstacle_points:
            cell = self.grid.world_to_grid(point)
            self.grid.set_obstacle(cell)
        
        # Re-inflate
        self.grid.inflate_obstacles(self.config.get('inflation_radius', 0.2))
    
    def plan_path(self, 
                  start: np.ndarray, 
                  goal: np.ndarray,
                  algorithm: str = 'astar') -> Optional[List[np.ndarray]]:
        """
        Plan a path from start to goal.
        
        Args:
            start: Start position [x, y]
            goal: Goal position [x, y]
            algorithm: 'astar' or 'rrt'
        
        Returns:
            Planned path as list of positions
        """
        if algorithm == 'astar':
            path = self.astar.plan(start, goal)
        elif algorithm == 'rrt':
            path = self.rrt.plan(start, goal)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        
        if path:
            self.current_plan = path
            self.plan_index = 0
        
        return path
    
    def get_next_waypoint(self) -> Optional[np.ndarray]:
        """
        Get next waypoint in current plan.
        
        Returns:
            Next waypoint position, or None if plan complete
        """
        if self.current_plan is None or self.plan_index >= len(self.current_plan):
            return None
        
        waypoint = self.current_plan[self.plan_index]
        self.plan_index += 1
        
        return waypoint
    
    def smooth_path(self, path: List[np.ndarray]) -> List[np.ndarray]:
        """
        Smooth a path using gradient descent.
        
        Args:
            path: Original path
        
        Returns:
            Smoothed path
        """
        if len(path) < 3:
            return path
        
        smoothed = path.copy()
        
        for _ in range(50):  # Iterations
            for i in range(1, len(smoothed) - 1):
                # Gradient descent step
                original = smoothed[i].copy()
                
                # Move toward average of neighbors
                avg = (smoothed[i-1] + smoothed[i+1]) / 2
                
                smoothed[i] = original + 0.5 * (avg - original)
                
                # Check collisions
                cell = self.grid.world_to_grid(smoothed[i])
                if not self.grid.is_free(cell):
                    smoothed[i] = original
        
        return smoothed
    
    def get_distance_to_obstacle(self, position: np.ndarray) -> float:
        """Get distance to nearest obstacle."""
        cell = self.grid.world_to_grid(position)
        
        for r in range(20):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if dx*dx + dy*dy <= r*r:
                        check_cell = (cell[0] + dx, cell[1] + dy)
                        if not self.grid.is_free(check_cell):
                            return r * self.grid.resolution
        
        return 20 * self.grid.resolution


def main():
    """Test path planner."""
    # Create grid
    grid = OccupancyGrid(resolution=0.1, size=(50, 50))
    
    # Add some obstacles
    for x in range(15, 25):
        for y in range(20, 35):
            grid.set_obstacle((x, y))
    
    for x in range(30, 45):
        for y in range(10, 25):
            grid.set_obstacle((x, y))
    
    grid.inflate_obstacles(0.3)
    
    # Test A*
    astar = AStarPlanner(grid)
    start = np.array([2.0, 2.0])
    goal = np.array([4.0, 4.0])
    
    path = astar.plan(start, goal)
    
    if path:
        print(f"A* path found with {len(path)} waypoints")
        
        # Visualize
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(10, 10))
        
        # Draw grid
        plt.imshow(grid.grid.T, origin='lower', cmap='gray_r', alpha=0.5)
        
        # Draw path
        path_array = np.array(path)
        plt.plot(path_array[:, 0] / grid.resolution + grid.size[0]/2,
                 path_array[:, 1] / grid.resolution + grid.size[1]/2, 
                 'b-', linewidth=2, label='Path')
        
        plt.plot(start[0] / grid.resolution + grid.size[0]/2,
                 start[1] / grid.resolution + grid.size[1]/2,
                 'go', markersize=10, label='Start')
        
        plt.plot(goal[0] / grid.resolution + grid.size[0]/2,
                 goal[1] / grid.resolution + grid.size[1]/2,
                 'r*', markersize=15, label='Goal')
        
        plt.legend()
        plt.grid(True)
        plt.savefig('/home/jetson/path_plan.png')
        print("Path saved to path_plan.png")
    else:
        print("No path found")


if __name__ == '__main__':
    main()
