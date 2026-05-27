"""
Landmark Matcher - Bee-Inspired Navigation
==========================================
Implements landmark-based localization inspired by bee navigation.
"""

import numpy as np
import cv2
from typing import Dict, Any, List, Tuple, Optional, Set
from collections import defaultdict
import math


class Landmark:
    """Represents a visual landmark."""
    
    def __init__(self, 
                 descriptor: np.ndarray,
                 position: np.ndarray,
                 features: List[cv2.KeyPoint],
                 image: Optional[np.ndarray] = None):
        self.descriptor = descriptor
        self.position = position  # 3D position in world
        self.features = features
        self.image = image
        self.observations = 0
        self.last_observation = 0
        self.avg_distance = 0.0
        self.distance_variance = 0.0
    
    def update(self, position: np.ndarray, distance: float):
        """Update landmark with new observation."""
        self.observations += 1
        self.last_observation = self.observations
        
        # Update average distance
        old_avg = self.avg_distance
        self.avg_distance = old_avg + (distance - old_avg) / self.observations
        
        # Update variance
        self.distance_variance = (
            ((self.observations - 1) * self.distance_variance + 
             (distance - old_avg) * (distance - self.avg_distance)) / 
            self.observations
        )


class LandmarkMatcher:
    """
    Bee-inspired landmark matching for navigation.
    
    Bees use distinctive visual features (landmarks) to navigate.
    When they see a familiar landmark, they can estimate their position
    relative to it.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Feature detector
        self.feature_method = config.get('feature_method', 'orb')
        if self.feature_method == 'orb':
            self.detector = cv2.ORB_create(nfeatures=500)
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        else:
            self.detector = cv2.SIFT_create(nfeatures=500)
            self.matcher = cv2.BFMatcher()
        
        # Landmark parameters
        self.min_landmarks = config.get('min_landmarks', 5)
        self.max_distance = config.get('max_distance', 5.0)  # meters
        self.match_threshold = config.get('match_threshold', 0.8)
        self.descriptor_distance_threshold = config.get('descriptor_threshold', 64)
        
        # Stored landmarks
        self.landmarks: List[Landmark] = []
        self.landmark_id_counter = 0
        
        # Current frame features
        self.current_keypoints = None
        self.current_descriptors = None
        self.current_image = None
        
        # Matching results
        self.matched_landmarks = []
        self.unmatched_features = []
        
        # Statistics
        self.total_observations = 0
        self.successful_localizations = 0
        
        print(f"LandmarkMatcher initialized with {self.feature_method} features")
    
    def process_image(self, 
                      image: np.ndarray,
                      camera_pose: Optional[np.ndarray] = None) -> Tuple[List, List]:
        """
        Process an image and extract features.
        
        Args:
            image: RGB image
            camera_pose: Camera pose [x, y, theta] (optional)
        
        Returns:
            Tuple of (matched_landmarks, unmatched_features)
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Detect features
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        
        self.current_keypoints = keypoints
        self.current_descriptors = descriptors
        self.current_image = gray
        
        # Match with stored landmarks
        self.matched_landmarks, self.unmatched_features = self._match_features(
            keypoints, descriptors
        )
        
        # Add new landmarks if we have unmatched features
        if camera_pose is not None and len(self.unmatched_features) > self.min_landmarks:
            self._add_new_landmarks(
                self.unmatched_features,
                camera_pose
            )
        
        self.total_observations += 1
        
        return self.matched_landmarks, self.unmatched_features
    
    def _match_features(self, 
                       keypoints: List[cv2.KeyPoint],
                       descriptors: np.ndarray) -> Tuple[List[Landmark], List[cv2.KeyPoint]]:
        """
        Match current features with stored landmarks.
        
        Returns:
            Tuple of (matched_landmarks, unmatched_keypoints)
        """
        if descriptors is None or len(self.landmarks) == 0:
            return [], keypoints
        
        matched = []
        unmatched = []
        
        # Match descriptors with landmarks
        if self.feature_method == 'orb':
            matches = self.matcher.match(descriptors, 
                                         np.array([lm.descriptor for lm in self.landmarks]))
            
            # Sort by distance
            matches = sorted(matches, key=lambda x: x.distance)
            
            used_landmarks: Set[int] = set()
            used_keypoints: Set[int] = set()
            
            for match in matches:
                if match.distance < self.descriptor_distance_threshold:
                    kp_idx = match.queryIdx
                    lm_idx = match.trainIdx
                    
                    if kp_idx not in used_keypoints and lm_idx not in used_landmarks:
                        matched.append(self.landmarks[lm_idx])
                        used_keypoints.add(kp_idx)
                        used_landmarks.add(lm_idx)
                else:
                    if match.queryIdx not in used_keypoints:
                        unmatched.append(keypoints[match.queryIdx])
        else:
            # SIFT/FLANN matching
            matches = self.matcher.knnMatch(descriptors, 
                                            np.array([lm.descriptor for lm in self.landmarks]), 
                                            k=2)
            
            used_landmarks: Set[int] = set()
            used_keypoints: Set[int] = set()
            
            for match_pair in matches:
                if len(match_pair) >= 2:
                    m, n = match_pair
                    if m.distance < self.match_threshold * n.distance:
                        if (m.queryIdx not in used_keypoints and 
                            m.trainIdx not in used_landmarks):
                            matched.append(self.landmarks[m.trainIdx])
                            used_keypoints.add(m.queryIdx)
                            used_landmarks.add(m.trainIdx)
                
                for match in match_pair:
                    if match.queryIdx not in used_keypoints:
                        # Only add to unmatched if keypoint exists
                        if match.queryIdx < len(keypoints):
                            unmatched.append(keypoints[match.queryIdx])
        
        # Update matched landmarks
        for landmark in matched:
            if hasattr(landmark, 'last_observation'):
                landmark.observations += 1
        
        return matched, unmatched
    
    def _add_new_landmarks(self, 
                           keypoints: List[cv2.KeyPoint],
                           camera_pose: np.ndarray):
        """
        Add new landmarks from unmatched features.
        
        Args:
            keypoints: Unmatched keypoints
            camera_pose: Current camera pose [x, y, theta]
        """
        # Add up to max_landmarks - current
        max_new = min(20, self.config.get('max_new_landmarks', 10))
        
        # Select diverse features (spatially distributed)
        if len(keypoints) > max_new:
            selected = self._select_diverse_features(keypoints, max_new)
        else:
            selected = keypoints
        
        for kp in selected:
            # Estimate 3D position (simplified: assume features at same height)
            # In reality, would use depth information
            x_offset = (kp.pt[0] - 320) * 0.001  # Approximate scale
            y_offset = (kp.pt[1] - 240) * 0.001
            
            # Rotate by camera heading
            heading = camera_pose[2] if len(camera_pose) > 2 else 0
            world_x = camera_pose[0] + x_offset * np.cos(heading) - y_offset * np.sin(heading)
            world_y = camera_pose[1] + x_offset * np.sin(heading) + y_offset * np.cos(heading)
            
            # Find descriptor index by matching keypoints
            descriptor = None
            for idx, kp in enumerate(self.current_keypoints):
                if hasattr(kp, 'pt') and hasattr(self.current_descriptors[idx], '__len__'):
                    if np.allclose(kp.pt, kp.pt, atol=0.1) if hasattr(kp, 'pt') else False:
                        descriptor = self.current_descriptors[idx]
                        break
            if descriptor is None and self.current_descriptors is not None:
                # Try to get descriptor for first unmatched keypoint
                for kp in keypoints:
                    if hasattr(kp, 'queryIdx'):
                        descriptor = self.current_descriptors[kp.queryIdx]
                        break
            
            landmark = Landmark(
                descriptor=descriptor,
                position=np.array([world_x, world_y, 0]),
                features=[kp],
                image=self.current_image
            )
            
            self.landmarks.append(landmark)
        
        # Limit total landmarks
        if len(self.landmarks) > self.config.get('max_total_landmarks', 100):
            self._prune_landmarks()
    
    def _select_diverse_features(self, 
                                  keypoints: List[cv2.KeyPoint],
                                  count: int) -> List[cv2.KeyPoint]:
        """Select spatially diverse keypoints."""
        if len(keypoints) <= count:
            return keypoints
        
        selected = []
        remaining = list(range(len(keypoints)))
        
        # Always include first point
        selected.append(keypoints[0])
        remaining.pop(0)
        
        while len(selected) < count and remaining:
            # Find point farthest from all selected points
            best_idx = None
            best_min_dist = -1
            
            for idx in remaining:
                kp = keypoints[idx]
                min_dist = min(
                    np.linalg.norm(np.array(kp.pt) - np.array(skp.pt)) 
                    for skp in selected
                )
                
                if min_dist > best_min_dist:
                    best_min_dist = min_dist
                    best_idx = idx
            
            if best_idx is not None:
                selected.append(keypoints[best_idx])
                remaining.remove(best_idx)
        
        return selected
    
    def _prune_landmarks(self):
        """Remove least useful landmarks."""
        # Sort by number of observations (keep most observed)
        self.landmarks.sort(key=lambda x: x.observations, reverse=True)
        
        # Keep top half
        self.landmarks = self.landmarks[:len(self.landmarks)//2]
    
    def estimate_pose(self, 
                     matched_landmarks: List[Landmark],
                     camera_pose: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """
        Estimate camera pose using matched landmarks.
        
        Args:
            matched_landmarks: Landmarks matched in current view
            camera_pose: Prior estimate of camera pose (optional)
        
        Returns:
            Estimated pose [x, y, theta] or None
        """
        if len(matched_landmarks) < 3:
            return camera_pose
        
        # Simple triangulation
        # For each landmark, estimate its bearing from camera
        
        # Use PnP if we have enough matches
        if len(matched_landmarks) >= 4:
            try:
                # 3D points
                obj_points = np.array([lm.position[:2] for lm in matched_landmarks], dtype=np.float32)
                
                # 2D image points (approximate from keypoint positions)
                img_points = np.zeros((len(matched_landmarks), 2), dtype=np.float32)
                
                # Match keypoints to landmarks
                if self.current_keypoints is not None:
                    for i, lm in enumerate(matched_landmarks):
                        if lm.features and len(lm.features) > 0:
                            kp = lm.features[0]
                            img_points[i] = kp.pt
                
                # Solve PnP
                success, rvec, tvec = cv2.solvePnP(
                    obj_points, img_points,
                    cameraMatrix=np.array([[525, 0, 320],
                                          [0, 525, 240],
                                          [0, 0, 1]]),
                    distCoeffs=None,
                    rvec=None,
                    tvec=None,
                    useExtrinsicGuess=False,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )
                
                if success:
                    # Convert rotation vector to angle
                    theta = np.linalg.norm(rvec)
                    if theta > 0:
                        axis = rvec / theta
                        # Simplified: use only yaw
                        estimated_theta = camera_pose[2] + axis[2] * theta if camera_pose is not None else axis[2] * theta
                    else:
                        estimated_theta = camera_pose[2] if camera_pose is not None else 0
                    
                    # Safely extract translation values
                    if isinstance(tvec[0], np.ndarray):
                        tx, ty = float(tvec[0][0]), float(tvec[1][0])
                    else:
                        tx, ty = float(tvec[0]), float(tvec[1])
                    
                    estimated_pose = np.array([
                        tx,
                        ty,
                        estimated_theta
                    ])
                    
                    self.successful_localizations += 1
                    return estimated_pose
                    
            except Exception as e:
                print(f"PnP error: {e}")
        
        return camera_pose
    
    def get_landmark_statistics(self) -> Dict[str, Any]:
        """Get landmark statistics."""
        if not self.landmarks:
            return {
                'total_landmarks': 0,
                'total_observations': self.total_observations,
                'success_rate': 0.0
            }
        
        observations = [lm.observations for lm in self.landmarks]
        
        return {
            'total_landmarks': len(self.landmarks),
            'total_observations': self.total_observations,
            'successful_localizations': self.successful_localizations,
            'success_rate': self.successful_localizations / max(1, self.total_observations),
            'avg_observations_per_landmark': np.mean(observations),
            'max_observations': max(observations) if observations else 0
        }
    
    def get_landmarks(self) -> List[Landmark]:
        """Get all stored landmarks."""
        return self.landmarks.copy()
    
    def get_landmarks_in_view(self, camera_pose: np.ndarray, fov: float = 1.0) -> List[Landmark]:
        """
        Get landmarks currently visible in camera view.
        
        Args:
            camera_pose: Camera pose [x, y, theta]
            fov: Field of view angle in radians
        
        Returns:
            List of visible landmarks
        """
        visible = []
        camera_x, camera_y, camera_theta = camera_pose
        
        for landmark in self.landmarks:
            dx = landmark.position[0] - camera_x
            dy = landmark.position[1] - camera_y
            distance = np.sqrt(dx**2 + dy**2)
            
            if distance > self.max_distance:
                continue
            
            # Check if in field of view
            angle_to_landmark = np.arctan2(dy, dx)
            relative_angle = angle_to_landmark - camera_theta
            
            # Normalize to [-pi, pi]
            relative_angle = np.arctan2(np.sin(relative_angle), np.cos(relative_angle))
            
            if abs(relative_angle) < fov / 2:
                visible.append(landmark)
        
        return visible
    
    def clear_old_landmarks(self, max_age: int = 100):
        """Remove landmarks not observed recently."""
        self.landmarks = [
            lm for lm in self.landmarks 
            if lm.last_observation > self.total_observations - max_age
        ]
    
    def reset(self):
        """Reset landmark matcher."""
        self.landmarks.clear()
        self.matched_landmarks.clear()
        self.unmatched_features.clear()
        self.current_keypoints = None
        self.current_descriptors = None
        self.current_image = None
        self.total_observations = 0
        self.successful_localizations = 0


def main():
    """Test landmark matcher."""
    import glob
    
    matcher = LandmarkMatcher({})
    
    print("Testing landmark matcher...")
    
    # Try to load test images
    test_files = glob.glob('/home/jetson/*.jpg')
    
    if test_files:
        print(f"Processing {len(test_files)} images...")
        
        for i, img_path in enumerate(test_files[:5]):
            image = cv2.imread(img_path)
            if image is not None:
                pose = np.array([i * 0.5, 0, 0])  # Simulated pose
                matched, unmatched = matcher.process_image(image, pose)
                print(f"Image {i}: {len(matched)} matched, {len(unmatched)} new")
    else:
        print("No test images, using simulated data...")
    
    # Simulate simple matching
    stats = matcher.get_landmark_statistics()
    print(f"\nStatistics: {stats}")


if __name__ == '__main__':
    main()
