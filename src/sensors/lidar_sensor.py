"""
LiDAR Sensor Interface for Hybrid Bionic Navigation
===================================================
Supports RPLiDAR, Hokuyo, and simulation modes.
"""

import numpy as np
import threading
import time
from typing import List, Tuple, Optional, Dict, Any
from collections import deque
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Point32
from nav_msgs.msg import Odometry


class LiDARSensor(Node):
    """
    LiDAR sensor interface for obstacle detection and mapping.
    Supports RPLiDAR A1/A2, Hokuyo, and simulation modes.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__('lidar_sensor')
        
        self.config = config
        self.lidar_type = config.get('type', 'simulation')
        self.serial_port = config.get('serial_port', '/dev/ttyUSB0')
        self.baudrate = config.get('baudrate', 115200)
        self.scan_rate = config.get('scan_rate', 10)
        self.angle_min = config.get('angle_min', -np.pi)
        self.angle_max = config.get('angle_max', np.pi)
        self.range_min = config.get('range_min', 0.15)
        self.range_max = config.get('range_max', 12.0)
        self.samples = config.get('samples', 360)
        
        # ROS2 publisher
        self.scan_publisher = self.create_publisher(LaserScan, '/hbn/lidar/scan', 10)
        
        # LiDAR handle
        self.lidar = None
        self.running = False
        self.latest_scan = None
        self.scan_lock = threading.Lock()
        
        # Scan buffer for averaging
        self.scan_buffer = deque(maxlen=5)
        
        # Statistics
        self.scan_count = 0
        self.error_count = 0
        
        self.get_logger().info(f"LiDAR sensor initialized: {self.lidar_type}")
    
    def start(self) -> bool:
        """Start the LiDAR sensor."""
        if self.lidar_type == 'rplidar':
            return self._start_rplidar()
        elif self.lidar_type == 'hokuyo':
            return self._start_hokuyo()
        elif self.lidar_type == 'simulation':
            self.get_logger().info("LiDAR simulation mode enabled")
            return True
        else:
            self.get_logger().error(f"Unknown LiDAR type: {self.lidar_type}")
            return False
    
    def _start_rplidar(self) -> bool:
        """Start RPLiDAR A1/A2."""
        try:
            from rplidar import RPLidar
            self.lidar = RPLidar(self.serial_port, self.baudrate)
            
            # Get device info
            info = self.lidar.get_info()
            self.get_logger().info(f"RPLiDAR connected: {info}")
            
            # Start scanning
            self.lidar.start_motor()
            self.running = True
            self.get_logger().info("RPLiDAR started successfully")
            return True
            
        except ImportError:
            self.get_logger().error("rplidar_ros not installed. Using simulation.")
            self.lidar_type = 'simulation'
            return True
        except Exception as e:
            self.get_logger().error(f"Failed to start RPLiDAR: {e}")
            self.lidar_type = 'simulation'
            return True
    
    def _start_hokuyo(self) -> bool:
        """Start Hokuyo LiDAR."""
        try:
            import hokuyoa3
            self.lidar = hokuyoa3.Laser(
                port=self.serial_port,
                bauds=self.baudrate
            )
            self.lidar.open()
            self.running = True
            self.get_logger().info("Hokuyo LiDAR started successfully")
            return True
        except Exception as e:
            self.get_logger().error(f"Failed to start Hokuyo: {e}")
            self.lidar_type = 'simulation'
            return True
    
    def read(self) -> Optional[np.ndarray]:
        """
        Read a scan from the LiDAR.
        
        Returns:
            Array of (angle, distance) measurements, or None if no scan available
        """
        if self.lidar_type == 'simulation':
            return self._generate_simulation_scan()
        
        scan_data = []
        
        if self.lidar_type == 'rplidar':
            try:
                for scan in self.lidar.iter_scans(max_buf_meas=500, max_consecutive=0):
                    for measurement in scan:
                        angle_rad = np.deg2rad(measurement[1])
                        distance_m = measurement[2] / 1000.0
                        if self.range_min <= distance_m <= self.range_max:
                            scan_data.append((angle_rad, distance_m))
                    break  # Process one scan at a time
            except Exception as e:
                self.error_count += 1
                self.get_logger().warn(f"Scan error: {e}")
                return self.latest_scan
        
        elif self.lidar_type == 'hokuyo':
            try:
                scan = self.lidar.get_ranges()
                for i, distance in enumerate(scan['ranges']):
                    angle = scan['angle_min'] + i * scan['angle_increment']
                    if self.range_min <= distance <= self.range_max:
                        scan_data.append((angle, distance))
            except Exception as e:
                self.error_count += 1
                return self.latest_scan
        
        if scan_data:
            scan_array = np.array(scan_data)
            with self.scan_lock:
                self.latest_scan = scan_array
            self.scan_count += 1
            
            # Add to buffer for averaging
            self.scan_buffer.append(scan_array)
            
            return scan_array
        
        return self.latest_scan
    
    def _generate_simulation_scan(self) -> np.ndarray:
        """Generate simulated LiDAR scan with obstacles."""
        # Create scan with 360 samples
        angles = np.linspace(self.angle_min, self.angle_max, self.samples)
        
        # Base range (no obstacle)
        ranges = np.full(self.samples, self.range_max * 0.8)
        
        # Add simulated obstacles
        # Wall at 2m in front
        front_mask = np.abs(angles) < 0.3
        ranges[front_mask] = np.random.uniform(1.8, 2.2, np.sum(front_mask))
        
        # Wall at 3m on the right
        right_mask = (angles > 1.0) & (angles < 1.5)
        ranges[right_mask] = np.random.uniform(2.8, 3.2, np.sum(right_mask))
        
        # Open space on the left
        left_mask = (angles < -1.0) & (angles > -1.5)
        ranges[left_mask] = np.random.uniform(3.5, 4.5, np.sum(left_mask))
        
        # Random noise
        ranges += np.random.normal(0, 0.02, self.samples)
        ranges = np.clip(ranges, self.range_min, self.range_max)
        
        scan_data = np.column_stack((angles, ranges))
        
        with self.scan_lock:
            self.latest_scan = scan_data
        
        self.scan_count += 1
        return scan_data
    
    def get_averaged_scan(self) -> Optional[np.ndarray]:
        """Get averaged scan from buffer."""
        if len(self.scan_buffer) == 0:
            return self.latest_scan
        
        angles = self.scan_buffer[0][:, 0]
        ranges_stack = np.stack([scan[:, 1] for scan in self.scan_buffer])
        averaged_ranges = np.mean(ranges_stack, axis=0)
        
        return np.column_stack((angles, averaged_ranges))
    
    def get_point_cloud(self) -> np.ndarray:
        """
        Convert scan to point cloud in robot frame.
        
        Returns:
            Array of (x, y, z) points
        """
        scan = self.latest_scan
        if scan is None:
            return np.array([])
        
        angles = scan[:, 0]
        distances = scan[:, 1]
        
        x = distances * np.cos(angles)
        y = distances * np.sin(angles)
        z = np.zeros_like(x)
        
        return np.column_stack((x, y, z))
    
    def detect_obstacles(self, threshold: float = 0.5) -> List[Tuple[float, float, float]]:
        """
        Detect obstacles within threshold distance.
        
        Args:
            threshold: Distance threshold in meters
        
        Returns:
            List of (x, y, distance) for obstacles
        """
        scan = self.latest_scan
        if scan is None:
            return []
        
        obstacles = []
        for angle, distance in scan:
            if distance < threshold:
                x = distance * np.cos(angle)
                y = distance * np.sin(angle)
                obstacles.append((x, y, distance))
        
        return obstacles
    
    def get_nearest_obstacle(self) -> Tuple[float, float, float]:
        """
        Find the nearest obstacle.
        
        Returns:
            Tuple of (angle, distance, sector)
            sector: 'front', 'left', 'right', or 'back'
        """
        scan = self.latest_scan
        if scan is None or len(scan) == 0:
            return (0.0, self.range_max, 'none')
        
        min_idx = np.argmin(scan[:, 1])
        angle = scan[min_idx, 0]
        distance = scan[min_idx, 1]
        
        if -0.5 < angle < 0.5:
            sector = 'front'
        elif angle <= -0.5:
            sector = 'left'
        elif angle >= 0.5:
            sector = 'right'
        else:
            sector = 'back'
        
        return (angle, distance, sector)
    
    def publish_scan(self):
        """Publish scan to ROS2 topic."""
        scan = self.latest_scan
        if scan is None:
            return
        
        msg = LaserScan()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'lidar_link'
        msg.angle_min = self.angle_min
        msg.angle_max = self.angle_max
        msg.angle_increment = (self.angle_max - self.angle_min) / len(scan)
        msg.time_increment = 1.0 / self.scan_rate / len(scan)
        msg.scan_time = 1.0 / self.scan_rate
        msg.range_min = self.range_min
        msg.range_max = self.range_max
        
        # Fill ranges
        ranges = np.full(int((self.angle_max - self.angle_min) / msg.angle_increment) + 1, float('inf'))
        for angle, distance in scan:
            idx = int((angle - self.angle_min) / msg.angle_increment)
            if 0 <= idx < len(ranges):
                ranges[idx] = distance
        msg.ranges = ranges.tolist()
        
        self.scan_publisher.publish(msg)
    
    def stop(self):
        """Stop the LiDAR sensor."""
        self.running = False
        if self.lidar_type == 'rplidar' and self.lidar is not None:
            self.lidar.stop()
            self.lidar.disconnect()
        elif self.lidar_type == 'hokuyo' and self.lidar is not None:
            self.lidar.close()
        self.get_logger().info("LiDAR sensor stopped")
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get LiDAR health status."""
        return {
            'type': self.lidar_type,
            'scans_received': self.scan_count,
            'errors': self.error_count,
            'health_percentage': (1 - self.error_count / max(1, self.scan_count)) * 100,
            'running': self.running
        }


def main(args=None):
    rclpy.init(args=args)
    
    config = {
        'type': 'simulation',
        'serial_port': '/dev/ttyUSB0',
        'baudrate': 115200,
        'scan_rate': 10,
        'angle_min': -np.pi,
        'angle_max': np.pi,
        'range_min': 0.15,
        'range_max': 12.0,
        'samples': 360
    }
    
    lidar = LiDARSensor(config)
    
    try:
        lidar.start()
        
        import matplotlib.pyplot as plt
        
        while rclpy.ok():
            scan = lidar.read()
            
            if scan is not None:
                angles = scan[:, 0]
                distances = scan[:, 1]
                
                # Plot
                ax = plt.subplot(111, projection='polar')
                ax.plot(angles, distances, 'b.')
                ax.set_rmax(10)
                ax.set_title(f"LiDAR Scan {lidar.scan_count}")
                plt.pause(0.1)
                plt.cla()
            
            rclpy.spin_once(lidar, timeout_sec=0.01)
    
    except KeyboardInterrupt:
        pass
    
    finally:
        lidar.stop()
        lidar.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
