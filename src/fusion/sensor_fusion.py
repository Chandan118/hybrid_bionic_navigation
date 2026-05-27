"""
Sensor Fusion for Hybrid Bionic Navigation
========================================
Fuses data from camera, LiDAR, and IMU using Extended Kalman Filter.
"""

import numpy as np
from typing import Dict, Any, Tuple, Optional
import threading
from collections import deque
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovariance, TwistWithCovariance


class ExtendedKalmanFilter:
    """
    Extended Kalman Filter for sensor fusion.
    Fuses visual odometry, LiDAR odometry, and IMU data.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # State vector: [x, y, theta, vx, vy, vomega]
        self.state_dim = 6
        self.observation_dim = 3  # Position observation
        
        # State estimate
        self.state = np.zeros(self.state_dim)
        self.covariance = np.eye(self.state_dim) * 0.1
        
        # Process noise
        self.Q = np.eye(self.state_dim)
        self.Q[0, 0] = config.get('process_noise_position', 0.01)
        self.Q[1, 1] = config.get('process_noise_position', 0.01)
        self.Q[2, 2] = config.get('process_noise_orientation', 0.01)
        self.Q[3, 3] = config.get('process_noise_velocity', 0.1)
        self.Q[4, 4] = config.get('process_noise_velocity', 0.1)
        self.Q[5, 5] = config.get('process_noise_velocity', 0.1)
        
        # Measurement noise
        self.R_camera = np.eye(3) * config.get('measurement_noise_camera', 0.05)
        self.R_lidar = np.eye(3) * config.get('measurement_noise_lidar', 0.02)
        self.R_imu = np.eye(3) * config.get('measurement_noise_imu', 0.1)
        
        self.state_history = deque(maxlen=1000)
    
    def predict(self, dt: float, control: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Predict step of EKF.
        
        Args:
            dt: Time step in seconds
            control: Control input [vx, vy, vomega]
        
        Returns:
            Predicted state
        """
        x, y, theta, vx, vy, vomega = self.state
        
        # State transition (nonlinear)
        # Using bicycle model approximation
        if control is not None:
            vx_cmd, vy_cmd, vomega_cmd = control
        else:
            vx_cmd, vy_cmd, vomega_cmd = vx, vy, vomega
        
        # Integrate position
        x_new = x + vx_cmd * np.cos(theta) * dt - vy_cmd * np.sin(theta) * dt
        y_new = y + vx_cmd * np.sin(theta) * dt + vy_cmd * np.cos(theta) * dt
        theta_new = theta + vomega_cmd * dt
        
        # Normalize angle
        theta_new = np.arctan2(np.sin(theta_new), np.cos(theta_new))
        
        # Jacobian of state transition
        F = np.eye(self.state_dim)
        F[0, 2] = -vx_cmd * np.sin(theta) * dt - vy_cmd * np.cos(theta) * dt
        F[1, 2] = vx_cmd * np.cos(theta) * dt - vy_cmd * np.sin(theta) * dt
        
        # Update state
        self.state = np.array([x_new, y_new, theta_new, vx_cmd, vy_cmd, vomega_cmd])
        
        # Update covariance
        self.covariance = F @ self.covariance @ F.T + self.Q * dt
        
        return self.state.copy()
    
    def update_camera(self, measurement: np.ndarray) -> np.ndarray:
        """
        Update with camera (visual odometry) measurement.
        
        Args:
            measurement: [x, y, theta] observed position
        
        Returns:
            Updated state
        """
        z = measurement  # Observation
        
        # Observation model
        H = np.zeros((3, self.state_dim))
        H[0, 0] = 1  # x
        H[1, 1] = 1  # y
        H[2, 2] = 1  # theta
        
        # Innovation
        y_innov = z - H @ self.state
        
        # Normalize angle
        y_innov[2] = np.arctan2(np.sin(y_innov[2]), np.cos(y_innov[2]))
        
        # Kalman gain
        S = H @ self.covariance @ H.T + self.R_camera
        K = self.covariance @ H.T @ np.linalg.inv(S)
        
        # Update
        self.state = self.state + K @ y_innov
        self.covariance = (np.eye(self.state_dim) - K @ H) @ self.covariance
        
        # Normalize angle
        self.state[2] = np.arctan2(np.sin(self.state[2]), np.cos(self.state[2]))
        
        return self.state.copy()
    
    def update_lidar(self, measurement: np.ndarray) -> np.ndarray:
        """Update with LiDAR measurement (scan matching)."""
        return self.update_camera(measurement)  # Same observation model
    
    def update_imu(self, measurement: np.ndarray) -> np.ndarray:
        """
        Update with IMU measurement (accel + gyro).
        
        Args:
            measurement: [vx, vy, vomega] velocity changes
        """
        # IMU provides velocity measurements
        z = measurement
        
        H = np.zeros((3, self.state_dim))
        H[0, 3] = 1  # vx
        H[1, 4] = 1  # vy
        H[2, 5] = 1  # vomega
        
        # Innovation
        y_innov = z - H @ self.state
        
        # Kalman gain
        S = H @ self.covariance @ H.T + self.R_imu
        K = self.covariance @ H.T @ np.linalg.inv(S)
        
        # Update
        self.state = self.state + K @ y_innov
        self.covariance = (np.eye(self.state_dim) - K @ H) @ self.covariance
        
        return self.state.copy()
    
    def get_pose(self) -> Tuple[float, float, float]:
        """Get current pose estimate."""
        return (self.state[0], self.state[1], self.state[2])
    
    def get_velocity(self) -> Tuple[float, float, float]:
        """Get current velocity estimate."""
        return (self.state[3], self.state[4], self.state[5])
    
    def get_covariance(self) -> np.ndarray:
        """Get state covariance matrix."""
        return self.covariance.copy()
    
    def reset(self, state: Optional[np.ndarray] = None):
        """Reset filter state."""
        if state is not None:
            self.state = state.copy()
        else:
            self.state = np.zeros(self.state_dim)
        self.covariance = np.eye(self.state_dim) * 0.1


class ComplementaryFilter:
    """
    Complementary filter for sensor fusion.
    Combines high-frequency IMU data with low-frequency position data.
    """
    
    def __init__(self, alpha: float = 0.98):
        """
        Args:
            alpha: Weight for IMU (0.98 = 98% IMU, 2% position)
        """
        self.alpha = alpha
        
        # Orientation (roll, pitch, yaw)
        self.orientation = np.zeros(3)
        
        # Position
        self.position = np.zeros(2)
        self.velocity = np.zeros(2)
        
        self.last_timestamp = None
    
    def update(self, 
               accel: np.ndarray, 
               gyro: np.ndarray, 
               position: Optional[np.ndarray] = None,
               dt: float = 0.01) -> np.ndarray:
        """
        Update filter with sensor data.
        
        Args:
            accel: Accelerometer reading [ax, ay, az]
            gyro: Gyroscope reading [gx, gy, gz]
            position: Optional position measurement [x, y]
            dt: Time step
        
        Returns:
            Updated orientation [roll, pitch, yaw]
        """
        prev_position = self.position.copy()
        
        # Calculate orientation from accelerometer
        roll_acc = np.arctan2(accel[1], np.sqrt(accel[0]**2 + accel[2]**2))
        pitch_acc = np.arctan2(-accel[0], np.sqrt(accel[1]**2 + accel[2]**2))
        
        # Integrate gyroscope for orientation
        self.orientation[0] += gyro[0] * dt  # roll
        self.orientation[1] += gyro[1] * dt  # pitch
        self.orientation[2] += gyro[2] * dt  # yaw
        
        # Complementary filter: combine accelerometer and gyro
        self.orientation[0] = self.alpha * self.orientation[0] + (1 - self.alpha) * roll_acc
        self.orientation[1] = self.alpha * self.orientation[1] + (1 - self.alpha) * pitch_acc
        
        # Normalize yaw
        self.orientation[2] = np.arctan2(np.sin(self.orientation[2]), np.cos(self.orientation[2]))
        
        # Update position if available
        if position is not None:
            # Fuse with position measurement
            self.position = self.alpha * (prev_position + self.velocity * dt) + (1 - self.alpha) * position
            dt_safe = max(dt, 0.001)
            self.velocity = (self.position - prev_position) / dt_safe
        
        return self.orientation.copy()
    
    def get_pose(self) -> Tuple[float, float, float]:
        """Get current pose estimate."""
        return (self.position[0], self.position[1], self.orientation[2])


class SensorFusion(Node):
    """
    ROS2 Node for multi-sensor fusion.
    Combines camera, LiDAR, and IMU data for robust pose estimation.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__('sensor_fusion')
        
        self.config = config
        
        # Initialize filters
        self.ekf = ExtendedKalmanFilter(config.get('fusion', {}))
        self.complementary = ComplementaryFilter(alpha=0.98)
        
        # ROS2 publishers
        self.odom_publisher = self.create_publisher(Odometry, '/hbn/fusion/odometry', 10)
        
        # State
        self.state_lock = threading.Lock()
        self.running = False
        self.last_timestamp = None
        
        # Subscriptions
        self.camera_subscription = None
        self.lidar_subscription = None
        self.imu_subscription = None
        
        self.get_logger().info("Sensor fusion node initialized")
    
    def start(self):
        """Start sensor fusion."""
        self.running = True
        self.get_logger().info("Sensor fusion started")
    
    def update(self, 
               camera_pose: Optional[np.ndarray] = None,
               lidar_pose: Optional[np.ndarray] = None,
               imu_data: Optional[Dict[str, np.ndarray]] = None,
               dt: float = 0.01):
        """
        Update fusion with new sensor data.
        
        Args:
            camera_pose: Camera pose [x, y, theta]
            lidar_pose: LiDAR pose [x, y, theta]
            imu_data: IMU data dictionary
            dt: Time step
        """
        with self.state_lock:
            # Predict step
            self.ekf.predict(dt)
            
            # Update with measurements
            if camera_pose is not None:
                self.ekf.update_camera(camera_pose)
            
            if lidar_pose is not None:
                self.ekf.update_lidar(lidar_pose)
            
            if imu_data is not None:
                velocity = np.array([
                    imu_data.get('vx', 0),
                    imu_data.get('vy', 0),
                    imu_data.get('omega', 0)
                ])
                self.ekf.update_imu(velocity)
    
    def get_fused_pose(self) -> Tuple[float, float, float]:
        """Get fused pose estimate."""
        with self.state_lock:
            return self.ekf.get_pose()
    
    def get_fused_velocity(self) -> Tuple[float, float, float]:
        """Get fused velocity estimate."""
        with self.state_lock:
            return self.ekf.get_velocity()
    
    def publish_odometry(self):
        """Publish fused odometry."""
        pose = self.get_fused_pose()
        velocity = self.get_fused_velocity()
        
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'odom'
        msg.child_frame_id = 'base_link'
        
        msg.pose.pose.position.x = pose[0]
        msg.pose.pose.position.y = pose[1]
        msg.pose.pose.position.z = 0.0
        
        # Convert Euler to quaternion
        quat = self._euler_to_quaternion(pose[2], 0, 0)
        msg.pose.pose.orientation.x = quat[0]
        msg.pose.pose.orientation.y = quat[1]
        msg.pose.pose.orientation.z = quat[2]
        msg.pose.pose.orientation.w = quat[3]
        
        # Covariance
        cov = self.ekf.get_covariance()
        for i in range(6):
            for j in range(6):
                msg.pose.covariance[i*6 + j] = float(cov[i, j])
        
        # Twist
        msg.twist.twist.linear.x = velocity[0]
        msg.twist.twist.linear.y = velocity[1]
        msg.twist.twist.angular.z = velocity[2]
        
        self.odom_publisher.publish(msg)
    
    def _euler_to_quaternion(self, roll: float, pitch: float, yaw: float) -> np.ndarray:
        """Convert Euler angles to quaternion."""
        cy = np.cos(yaw * 0.5)
        sy = np.sin(yaw * 0.5)
        cp = np.cos(pitch * 0.5)
        sp = np.sin(pitch * 0.5)
        cr = np.cos(roll * 0.5)
        sr = np.sin(roll * 0.5)
        
        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy
        
        return np.array([x, y, z, w])
    
    def stop(self):
        """Stop sensor fusion."""
        self.running = False
        self.get_logger().info("Sensor fusion stopped")


def main(args=None):
    rclpy.init(args=args)
    
    config = {
        'fusion': {
            'process_noise_position': 0.01,
            'process_noise_orientation': 0.01,
            'process_noise_velocity': 0.1,
            'measurement_noise_camera': 0.05,
            'measurement_noise_lidar': 0.02,
            'measurement_noise_imu': 0.1
        }
    }
    
    fusion = SensorFusion(config)
    
    try:
        fusion.start()
        
        while rclpy.ok():
            # Simulate sensor updates
            camera_pose = np.array([0.1, 0.05, 0.01])  # Simulated
            lidar_pose = np.array([0.12, 0.04, 0.008])  # Simulated
            imu_data = {'vx': 0.1, 'vy': 0.0, 'omega': 0.01}
            
            fusion.update(camera_pose, lidar_pose, imu_data, dt=0.01)
            fusion.publish_odometry()
            
            pose = fusion.get_fused_pose()
            print(f"Pose: x={pose[0]:.3f}, y={pose[1]:.3f}, theta={np.rad2deg(pose[2]):.2f}°")
            
            rclpy.spin_once(fusion, timeout_sec=0.01)
    
    except KeyboardInterrupt:
        pass
    
    finally:
        fusion.stop()
        fusion.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
