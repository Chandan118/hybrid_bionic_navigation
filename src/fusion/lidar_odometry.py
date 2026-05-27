"""
LiDAR Odometry Module for Hybrid Bionic Navigation
==================================================
Implements LiDAR-based odometry using ICP and scan matching.
"""

import numpy as np
from typing import Optional, Tuple, Dict, Any, List
import threading
from collections import deque
import time


class ICPAlign:
    """Iterative Closest Point algorithm for LiDAR scan alignment."""
    
    def __init__(self, max_iterations: int = 50, tolerance: float = 1e-5):
        self.max_iterations = max_iterations
        self.tolerance = tolerance
    
    def align(self, 
              source: np.ndarray, 
              target: np.ndarray,
              initial_transform: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
        """
        Align source point cloud to target.
        
        Args:
            source: Source points (N x 2)
            target: Target points (M x 2)
            initial_transform: Initial guess for transformation [dx, dy, dtheta]
        
        Returns:
            Tuple of (transformation, fitness_score)
        """
        if initial_transform is not None:
            T = self._transformation_matrix(initial_transform)
            source = self._apply_transform(source, T)
        else:
            T = np.eye(3)
        
        prev_error = float('inf')
        
        for iteration in range(self.max_iterations):
            # Find correspondences
            indices = self._find_nearest_neighbors(source, target)
            
            # Estimate transformation
            T_new = self._estimate_rigid_transform(source, target[indices])
            
            # Apply transformation
            source = self._apply_transform(source, T_new)
            T = T_new @ T
            
            # Calculate error
            errors = np.linalg.norm(source - target[indices], axis=1)
            mean_error = np.mean(errors)
            
            if abs(prev_error - mean_error) < self.tolerance:
                break
            
            prev_error = mean_error
        
        # Convert transformation matrix back to [dx, dy, dtheta]
        dx = T[0, 2]
        dy = T[1, 2]
        dtheta = np.arctan2(T[1, 0], T[0, 0])
        
        return np.array([dx, dy, dtheta]), 1.0 / (1.0 + prev_error)
    
    def _find_nearest_neighbors(self, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Find nearest neighbor in target for each source point."""
        distances = np.sqrt(((target[:, None, :] - source[None, :, :]) ** 2).sum(axis=2))
        indices = np.argmin(distances, axis=1)
        return indices
    
    def _estimate_rigid_transform(self, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Estimate rigid transformation using SVD."""
        centroid_source = np.mean(source, axis=0)
        centroid_target = np.mean(target, axis=0)
        
        source_centered = source - centroid_source
        target_centered = target - centroid_target
        
        H = source_centered.T @ target_centered
        
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        
        t = centroid_target - R @ centroid_source
        
        T = np.eye(3)
        T[:2, :2] = R
        T[:2, 2] = t
        
        return T
    
    def _apply_transform(self, points: np.ndarray, T: np.ndarray) -> np.ndarray:
        """Apply transformation matrix to points."""
        ones = np.ones((points.shape[0], 1))
        points_h = np.hstack([points, ones])
        transformed = (T @ points_h.T).T
        return transformed[:, :2]
    
    def _transformation_matrix(self, params: np.ndarray) -> np.ndarray:
        """Create transformation matrix from [dx, dy, dtheta]."""
        dx, dy, dtheta = params
        cos_t = np.cos(dtheta)
        sin_t = np.sin(dtheta)
        
        T = np.array([
            [cos_t, -sin_t, dx],
            [sin_t, cos_t, dy],
            [0, 0, 1]
        ])
        
        return T


class ScanMatcher:
    """LiDAR scan matching using feature-based approach."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Scan parameters
        self.angle_min = config.get('angle_min', -np.pi)
        self.angle_max = config.get('angle_max', np.pi)
        self.range_min = config.get('range_min', 0.1)
        self.range_max = config.get('range_max', 10.0)
        
        # Feature extraction parameters
        self.edge_threshold = config.get('edge_threshold', 0.1)
        self.curvature_threshold = config.get('curvature_threshold', 0.1)
        
        # ICP
        self.icp = ICPAlign()
        
        print("ScanMatcher initialized")
    
    def extract_features(self, scan: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract features from LiDAR scan.
        
        Args:
            scan: Array of (angle, range) measurements
        
        Returns:
            Dictionary with 'edge_points', 'plane_points', 'corners'
        """
        angles = scan[:, 0]
        ranges = scan[:, 1]
        
        # Filter valid ranges
        valid = (ranges > self.range_min) & (ranges < self.range_max)
        angles = angles[valid]
        ranges = ranges[valid]
        
        # Convert to Cartesian
        x = ranges * np.cos(angles)
        y = ranges * np.sin(angles)
        points = np.column_stack([x, y])
        
        # Calculate curvature for each point
        curvatures = self._calculate_curvature(points)
        
        # Extract edge points (high curvature)
        edge_mask = curvatures > self.curvature_threshold
        
        # Extract plane points (low curvature)
        plane_mask = ~edge_mask
        
        # Find corners (intersection of edges)
        corners = self._find_corners(points, edge_mask)
        
        return {
            'points': points,
            'edge_points': points[edge_mask],
            'plane_points': points[plane_mask],
            'corners': corners
        }
    
    def _calculate_curvature(self, points: np.ndarray, k: int = 5) -> np.ndarray:
        """Calculate curvature at each point using local fitting."""
        n = len(points)
        curvatures = np.zeros(n)
        
        for i in range(k, n - k):
            # Fit line to local neighborhood
            pts = points[i-k:i+k+1]
            
            # Calculate principal direction
            centered = pts - pts.mean(axis=0)
            cov = centered.T @ centered
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            
            # Curvature = ratio of eigenvalues
            if eigenvalues[1] > 1e-10:
                curvatures[i] = eigenvalues[0] / eigenvalues[1]
        
        return curvatures
    
    def _find_corners(self, points: np.ndarray, edge_mask: np.ndarray, 
                      min_distance: float = 0.3) -> np.ndarray:
        """Find corner points from edge points."""
        edge_points = points[edge_mask]
        
        if len(edge_points) < 3:
            return np.array([])
        
        corners = []
        distances = np.linalg.norm(edge_points[:, None, :] - edge_points[None, :, :], axis=2)
        
        for i in range(len(edge_points)):
            nearby = np.where(distances[i] < min_distance)[0]
            if len(nearby) >= 2:
                # Check if point is local maximum in angle space
                p1 = edge_points[nearby[0]]
                p2 = edge_points[nearby[1]]
                p = edge_points[i]
                
                angle = self._calculate_angle(p1, p, p2)
                if angle > np.pi / 4:  # Significant corner
                    corners.append(p)
        
        return np.array(corners) if corners else np.array([])
    
    def _calculate_angle(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """Calculate angle at p2 formed by p1-p2-p3."""
        v1 = p1 - p2
        v2 = p3 - p2
        
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)
        cos_angle = np.clip(cos_angle, -1, 1)
        
        return np.arccos(cos_angle)
    
    def match_scans(self, 
                    current_scan: np.ndarray,
                    reference_scan: np.ndarray,
                    initial_transform: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
        """
        Match current scan to reference scan.
        
        Args:
            current_scan: Current scan data
            reference_scan: Reference scan data
            initial_transform: Initial guess [dx, dy, dtheta]
        
        Returns:
            Tuple of (transformation, confidence)
        """
        # Extract features
        current_features = self.extract_features(current_scan)
        reference_features = self.extract_features(reference_scan)
        
        # Use corners for matching (more distinctive)
        if len(current_features['corners']) > 3 and len(reference_features['corners']) > 3:
            transform, confidence = self.icp.align(
                current_features['corners'],
                reference_features['corners'],
                initial_transform
            )
        elif len(current_features['points']) > 10:
            # Fall back to ICP with all points
            transform, confidence = self.icp.align(
                current_features['points'],
                reference_features['points'],
                initial_transform
            )
        else:
            transform = np.zeros(3)
            confidence = 0.0
        
        return transform, confidence


class LidarOdometry:
    """
    LiDAR odometry system using scan matching.
    Provides accurate relative pose estimation for robot localization.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Initialize scan matcher
        self.scan_matcher = ScanMatcher(config)
        
        # State
        self.running = False
        self.frame_lock = threading.Lock()
        
        # Trajectory
        self.trajectory = []
        self.poses = []
        self.current_pose = np.zeros(3)
        
        # Scan buffer
        self.scan_buffer = deque(maxlen=5)
        self.reference_scan = None
        
        # Motion estimation
        self.velocity = np.zeros(3)
        self.last_timestamp = None
        
        # Statistics
        self.scan_count = 0
        self.match_count = 0
        
        print("LidarOdometry initialized")
    
    def start(self):
        """Start LiDAR odometry."""
        self.running = True
        self.trajectory = []
        self.poses = []
        self.current_pose = np.zeros(3)
        self.scan_count = 0
        self.match_count = 0
        print("LidarOdometry started")
    
    def process_scan(self, scan: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Process a new LiDAR scan.
        
        Args:
            scan: Array of (angle, range) measurements
        
        Returns:
            Tuple of (pose_delta, confidence)
        """
        if not self.running:
            return np.zeros(3), 0.0
        
        with self.frame_lock:
            # Extract features from current scan
            current_features = self.scan_matcher.extract_features(scan)
            
            pose_delta = np.zeros(3)
            confidence = 0.0
            
            if self.reference_scan is not None:
                # Match to reference scan
                try:
                    pose_delta, confidence = self.scan_matcher.match_scans(
                        scan,
                        self.reference_scan,
                        initial_transform=None
                    )
                    
                    if confidence > 0.1:
                        self.match_count += 1
                        
                except Exception as e:
                    print(f"LiDAR odometry error: {e}")
            
            # Update pose
            self.current_pose += pose_delta
            # Normalize heading component (index 2)
            self.current_pose[2] = np.arctan2(np.sin(self.current_pose[2]), 
                                               np.cos(self.current_pose[2]))
            
            self.trajectory.append(self.current_pose.copy())
            
            # Update reference every few scans
            if self.scan_count % 3 == 0:
                self.reference_scan = scan.copy()
            
            # Store scan
            self.scan_buffer.append(scan)
            
            self.scan_count += 1
            
            return pose_delta, confidence
    
    def get_trajectory(self) -> np.ndarray:
        """Get full trajectory."""
        return np.array(self.trajectory)
    
    def get_pose(self) -> np.ndarray:
        """Get current pose."""
        return self.current_pose.copy()
    
    def get_velocity(self) -> np.ndarray:
        """Get estimated velocity."""
        if len(self.trajectory) < 2:
            return np.zeros(3)
        
        recent = np.array(self.trajectory[-10:])
        if len(recent) > 1:
            self.velocity = np.mean(np.diff(recent, axis=0), axis=0)
        
        return self.velocity.copy()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get odometry statistics."""
        return {
            'scans_processed': self.scan_count,
            'successful_matches': self.match_count,
            'success_rate': self.match_count / max(1, self.scan_count),
            'trajectory_length': len(self.trajectory)
        }
    
    def reset(self):
        """Reset LiDAR odometry."""
        self.trajectory = []
        self.poses = []
        self.current_pose = np.zeros(3)
        self.velocity = np.zeros(3)
        self.scan_buffer.clear()
        self.reference_scan = None
        self.scan_count = 0
        self.match_count = 0
    
    def stop(self):
        """Stop LiDAR odometry."""
        self.running = False
        print("LidarOdometry stopped")


def main():
    """Test LiDAR odometry."""
    import matplotlib.pyplot as plt
    
    # Configuration
    config = {
        'angle_min': -np.pi,
        'angle_max': np.pi,
        'range_min': 0.15,
        'range_max': 10.0
    }
    
    lo = LidarOdometry(config)
    lo.start()
    
    # Generate simulated scans
    print("Generating simulated scans...")
    
    for i in range(50):
        # Simulate robot moving forward
        true_x = i * 0.1
        true_y = 0.0
        true_theta = 0.0
        
        # Generate scan with noise
        angles = np.linspace(-np.pi, np.pi, 360)
        ranges = np.full(360, 5.0)  # 5m range
        
        # Add wall at 2m
        wall_mask = (angles > -0.5) & (angles < 0.5)
        ranges[wall_mask] = 2.0 + np.random.normal(0, 0.05, np.sum(wall_mask))
        
        # Add wall on right
        right_mask = (angles > 1.0) & (angles < 1.5)
        ranges[right_mask] = 3.0 + np.random.normal(0, 0.05, np.sum(right_mask))
        
        # Add noise
        ranges += np.random.normal(0, 0.02, 360)
        ranges = np.clip(ranges, 0.15, 10.0)
        
        scan = np.column_stack([angles, ranges])
        pose, conf = lo.process_scan(scan)
        
        if i % 10 == 0:
            print(f"Scan {i}: pose=({pose[0]:.3f}, {pose[1]:.3f}, {np.rad2deg(pose[2]):.2f}°), conf={conf:.2f}")
    
    # Plot trajectory
    trajectory = lo.get_trajectory()
    plt.figure(figsize=(10, 10))
    plt.plot(trajectory[:, 0], trajectory[:, 1], 'b-', label='Estimated')
    plt.plot([0, 5], [0, 0], 'r--', label='True')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.title('LiDAR Odometry Trajectory')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.savefig('/home/jetson/lidar_odometry_trajectory.png')
    print("Trajectory saved to lidar_odometry_trajectory.png")
    
    stats = lo.get_stats()
    print(f"\nStatistics: {stats}")
    
    lo.stop()


if __name__ == '__main__':
    main()
