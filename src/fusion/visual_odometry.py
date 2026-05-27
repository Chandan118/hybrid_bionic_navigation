"""
Visual Odometry Module for Hybrid Bionic Navigation
==================================================
Implements visual odometry using optical flow and feature matching.
"""

import cv2
import numpy as np
from typing import Optional, Tuple, Dict, Any, List
import threading
import time


class FeatureDetector:
    """Feature detector for visual odometry."""
    
    def __init__(self, method: str = 'orb'):
        self.method = method
        
        if method == 'orb':
            self.detector = cv2.ORB_create(nfeatures=500)
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        elif method == 'sift':
            self.detector = cv2.SIFT_create(nfeatures=500)
            self.matcher = cv2.BFMatcher()
        elif method == 'akaze':
            self.detector = cv2.AKAZE_create()
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def detect(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Detect features in image."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        
        return keypoints, descriptors
    
    def match(self, 
              desc1: np.ndarray, 
              desc2: np.ndarray, 
              ratio_threshold: float = 0.75) -> List:
        """Match features between two images."""
        if self.method == 'orb' or self.method == 'akaze':
            matches = self.matcher.match(desc1, desc2)
            return sorted(matches, key=lambda x: x.distance)
        else:
            matches = self.matcher.knnMatch(desc1, desc2, k=2)
            good = []
            for m, n in matches:
                if m.distance < ratio_threshold * n.distance:
                    good.append(m)
            return good


class VisualOdometry:
    """
    Visual odometry system using feature tracking.
    Implements both monocular and stereo visual odometry.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Camera parameters
        self.fx = config.get('fx', 525.0)
        self.fy = config.get('fy', 525.0)
        self.cx = config.get('cx', 319.5)
        self.cy = config.get('cy', 239.5)
        self.baseline = config.get('baseline', 0.1)  # For stereo
        
        # Feature detector
        feature_method = config.get('feature_method', 'orb')
        self.feature_detector = FeatureDetector(method=feature_method)
        
        # State
        self.running = False
        self.frame_lock = threading.Lock()
        
        # Trajectory
        self.trajectory = []
        self.poses = []
        
        # Previous frame data
        self.prev_keypoints = None
        self.prev_descriptors = None
        self.prev_image = None
        self.prev_pose = np.zeros(3)
        
        # Motion history
        self.motion_history = []
        self.max_history = 100
        
        # Statistics
        self.frame_count = 0
        self.feature_count = 0
        self.error_count = 0
        
        # Configuration
        self.min_features = config.get('min_features', 100)
        self.max_features = config.get('max_features', 500)
        self.feature_error_threshold = config.get('feature_error_threshold', 2.0)
        
        # Scale estimation
        self.scale = 1.0
        self.velocity_scale = 1.0
        
        print(f"VisualOdometry initialized with {feature_method} features")
    
    def start(self):
        """Start visual odometry."""
        self.running = True
        self.trajectory = []
        self.poses = []
        self.prev_pose = np.zeros(3)
        self.frame_count = 0
    
    def process_frame(self, 
                      image: np.ndarray, 
                      depth: Optional[np.ndarray] = None,
                      use_stereo: bool = False) -> Tuple[np.ndarray, float]:
        """
        Process a new frame and compute odometry.
        
        Args:
            image: RGB image
            depth: Optional depth map (for scale estimation)
            use_stereo: Use stereo depth for scale
        
        Returns:
            Tuple of (pose_delta, confidence)
            pose_delta: [dx, dy, dtheta] relative motion
            confidence: 0-1 confidence score
        """
        if not self.running:
            return np.zeros(3), 0.0
        
        with self.frame_lock:
            start_time = time.time()
            
            # Convert to grayscale
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Detect features
            keypoints, descriptors = self.feature_detector.detector.detectAndCompute(gray, None)
            self.feature_count = len(keypoints)
            
            pose_delta = np.zeros(3)
            confidence = 0.0
            
            if self.prev_keypoints is not None and len(keypoints) > 10:
                # Match features
                matches = self.feature_detector.match(
                    self.prev_descriptors, 
                    descriptors
                )
                
                if len(matches) > 10:
                    # Extract matched points
                    prev_pts = np.float32([
                        self.prev_keypoints[m.queryIdx].pt 
                        for m in matches
                    ]).reshape(-1, 1, 2)
                    
                    curr_pts = np.float32([
                        keypoints[m.trainIdx].pt 
                        for m in matches
                    ]).reshape(-1, 1, 2)
                    
                    # Calculate optical flow
                    try:
                        if use_stereo and depth is not None:
                            # Stereo visual odometry
                            pose_delta, confidence = self._stereo_odometry(
                                prev_pts, curr_pts, depth, matches
                            )
                        else:
                            # Monocular visual odometry
                            pose_delta, confidence = self._monocular_odometry(
                                prev_pts, curr_pts, matches
                            )
                    except Exception as e:
                        self.error_count += 1
                        print(f"VO error: {e}")
            
            # Update pose
            self.prev_pose += pose_delta
            self.trajectory.append(self.prev_pose.copy())
            
            # Update state
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            self.prev_image = gray.copy()
            
            self.frame_count += 1
            
            # Keep motion history
            self.motion_history.append(pose_delta.copy())
            if len(self.motion_history) > self.max_history:
                self.motion_history.pop(0)
            
            return pose_delta, confidence
    
    def _monocular_odometry(self, 
                            prev_pts: np.ndarray, 
                            curr_pts: np.ndarray,
                            matches: List) -> Tuple[np.ndarray, float]:
        """
        Compute monocular visual odometry using Essential Matrix.
        
        Returns:
            Tuple of (pose_delta, confidence)
        """
        # Essential matrix estimation
        E, mask = cv2.findEssentialMat(
            prev_pts, curr_pts,
            focal=(self.fx + self.fy) / 2,
            pp=(self.cx, self.cy),
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0
        )
        
        if E is None or mask is None:
            return np.zeros(3), 0.0
        
        # Recover pose
        _, R, t, mask = cv2.recoverPose(
            E, prev_pts, curr_pts,
            focal=(self.fx + self.fy) / 2,
            pp=(self.cx, self.cy),
            mask=mask
        )
        
        # t has scale ambiguity - estimate from motion magnitude
        translation_norm = np.linalg.norm(t)
        
        # Apply velocity scale if available
        if hasattr(self, 'velocity_scale'):
            scale = self.velocity_scale
        else:
            scale = 1.0
        
        # Convert rotation matrix to Euler angles
        # Extract yaw (rotation around Z-axis) from rotation matrix
        yaw = np.arctan2(R[1, 0], R[0, 0])
        
        pose_delta = np.array([
            t[0] * scale,
            t[1] * scale,
            yaw
        ])
        
        # Confidence based on inliers
        inliers = mask.sum() if mask is not None else 0
        confidence = min(1.0, inliers / len(matches))
        
        # Update scale from translation magnitude
        if translation_norm > 0.01:
            self.velocity_scale = 0.9 * self.velocity_scale + 0.1 * translation_norm
        
        return pose_delta, confidence
    
    def _stereo_odometry(self, 
                         prev_pts: np.ndarray, 
                         curr_pts: np.ndarray,
                         depth: np.ndarray,
                         matches: List) -> Tuple[np.ndarray, float]:
        """
        Compute stereo visual odometry with known depth.
        
        Returns:
            Tuple of (pose_delta, confidence)
        """
        # Get depth for matched points
        prev_pts_3d = []
        curr_pts_3d = []
        
        for m in matches[:50]:  # Limit to 50 points
            u, v = int(prev_pts[m.queryIdx][0][0]), int(prev_pts[m.queryIdx][0][1])
            u2, v2 = int(curr_pts[m.trainIdx][0][0]), int(curr_pts[m.trainIdx][0][1])
            
            if 0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]:
                z = depth[v, u] / 1000.0  # mm to m
                if z > 0.1 and z < 10.0:
                    x = (u - self.cx) * z / self.fx
                    y = (v - self.cy) * z / self.fy
                    prev_pts_3d.append([x, y, z])
            
            if 0 <= v2 < depth.shape[0] and 0 <= u2 < depth.shape[1]:
                z2 = depth[v2, u2] / 1000.0
                if z2 > 0.1 and z2 < 10.0:
                    x2 = (u2 - self.cx) * z2 / self.fx
                    y2 = (v2 - self.cy) * z2 / self.fy
                    curr_pts_3d.append([x2, y2, z2])
        
        if len(prev_pts_3d) < 10:
            return np.zeros(3), 0.0
        
        prev_pts_3d = np.float32(prev_pts_3d).reshape(-1, 1, 3)
        curr_pts_3d = np.float32(curr_pts_3d).reshape(-1, 1, 3)
        
        # Estimate rigid transformation (RANSAC)
        try:
            retval, rvec, tvec, inliers = cv2.solvePnPRansac(
                prev_pts_3d, curr_pts_3d,
                cameraMatrix=np.array([[self.fx, 0, self.cx],
                                       [0, self.fy, self.cy],
                                       [0, 0, 1]]),
                distCoeffs=None,
                iterationsCount=100,
                reprojectionError=2.0
            )
            
            if retval:
                # Convert rotation vector to matrix
                R, _ = cv2.Rodrigues(rvec)
                
                # Extract yaw angle from rotation matrix
                yaw = np.arctan2(R[1, 0], R[0, 0])
                
                pose_delta = np.array([
                    float(tvec[0]),
                    float(tvec[1]),
                    yaw
                ])
                
                confidence = len(inliers) / len(matches) if inliers is not None else 0.5
                return pose_delta, min(1.0, confidence)
                
        except Exception as e:
            print(f"Stereo VO error: {e}")
        
        return np.zeros(3), 0.0
    
    def compute_absolute_scale(self, depth: np.ndarray) -> float:
        """
        Compute absolute scale from depth image.
        
        Args:
            depth: Depth image in mm
        
        Returns:
            Scale factor
        """
        valid_depth = depth[(depth > 100) & (depth < 5000)]
        if len(valid_depth) > 0:
            mean_depth = np.median(valid_depth) / 1000.0
            return max(0.1, min(10.0, 1.0 / mean_depth))
        return 1.0
    
    def get_trajectory(self) -> np.ndarray:
        """Get full trajectory."""
        return np.array(self.trajectory)
    
    def get_pose(self) -> np.ndarray:
        """Get current pose."""
        return self.prev_pose.copy()
    
    def get_motion_stats(self) -> Dict[str, float]:
        """Get motion statistics."""
        if len(self.motion_history) < 2:
            return {'mean_motion': 0.0, 'var_motion': 0.0, 'drift': 0.0}
        
        motions = np.array(self.motion_history)
        mean_motion = np.mean(np.linalg.norm(motions, axis=1))
        var_motion = np.var(np.linalg.norm(motions, axis=1))
        
        # Estimate drift from last N frames
        drift = 0.0
        if len(motions) > 10:
            total_drift = np.linalg.norm(motions[-1] - motions[0])
            drift = total_drift / len(motions)
        
        return {
            'mean_motion': mean_motion,
            'var_motion': var_motion,
            'drift': drift,
            'features': self.feature_count,
            'frames': self.frame_count
        }
    
    def reset(self):
        """Reset visual odometry."""
        self.trajectory = []
        self.poses = []
        self.prev_pose = np.zeros(3)
        self.prev_keypoints = None
        self.prev_descriptors = None
        self.prev_image = None
        self.motion_history = []
        self.frame_count = 0
        self.velocity_scale = 1.0
    
    def stop(self):
        """Stop visual odometry."""
        self.running = False


def main():
    """Test visual odometry with video."""
    import glob
    
    # Configuration
    config = {
        'fx': 525.0,
        'fy': 525.0,
        'cx': 319.5,
        'cy': 239.5,
        'feature_method': 'orb',
        'min_features': 100
    }
    
    vo = VisualOdometry(config)
    vo.start()
    
    # Try to load test images
    test_pattern = '/home/jetson/*.jpg'
    image_files = sorted(glob.glob(test_pattern))
    
    if image_files:
        print(f"Processing {len(image_files)} test images...")
        
        for i, img_path in enumerate(image_files[:50]):
            image = cv2.imread(img_path)
            if image is not None:
                pose, conf = vo.process_frame(image)
                print(f"Frame {i}: pose={pose}, confidence={conf:.2f}")
    else:
        print("No test images found, generating simulated data...")
        
        # Generate simulated frames
        t = 0
        while t < 10:
            # Create synthetic image
            image = np.zeros((480, 640, 3), dtype=np.uint8)
            
            # Add some random features
            for _ in range(100):
                x, y = np.random.randint(50, 590, 2)
                cv2.circle(image, (x, y), 3, (255, 255, 255), -1)
            
            # Simulate forward motion
            if t % 2 == 0:
                pose, conf = vo.process_frame(image)
                print(f"Frame {t}: pose={pose}, confidence={conf:.2f}")
            
            t += 1
    
    # Show trajectory
    trajectory = vo.get_trajectory()
    print(f"\nTotal frames: {vo.frame_count}")
    print(f"Trajectory length: {len(trajectory)}")
    
    vo.stop()


if __name__ == '__main__':
    main()
