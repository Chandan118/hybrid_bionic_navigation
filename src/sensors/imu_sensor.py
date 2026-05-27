"""
IMU Sensor Interface for Hybrid Bionic Navigation
=================================================
Supports MPU6050, BNO055, and simulation modes.
"""

import numpy as np
import threading
import time
import serial
import struct
from typing import Dict, Any, Optional, List, Tuple
from collections import deque
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from geometry_msgs.msg import Vector3
from std_msgs.msg import Float64


class IMUSensor(Node):
    """
    IMU sensor interface for inertial navigation.
    Supports MPU6050 (6-DOF), BNO055 (9-DOF), and simulation modes.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__('imu_sensor')
        
        self.config = config
        self.imu_type = config.get('type', 'simulation')
        self.serial_port = config.get('serial_port', '/dev/ttyUSB1')
        self.baudrate = config.get('baudrate', 115200)
        self.sample_rate = config.get('sample_rate', 100)
        
        # Sensor ranges
        self.accel_range = config.get('accel_range', 2)  # +/- 2g
        self.gyro_range = config.get('gyro_range', 250)  # +/- 250 deg/s
        
        # Calibration offsets
        self.accel_bias = np.array(config.get('accel_bias', [0.0, 0.0, 0.0]))
        self.gyro_bias = np.array(config.get('gyro_bias', [0.0, 0.0, 0.0]))
        
        # ROS2 publisher
        self.imu_publisher = self.create_publisher(Imu, '/hbn/imu/data', 10)
        self.mag_publisher = self.create_publisher(Vector3, '/hbn/imu/magnetometer', 10)
        self.temp_publisher = self.create_publisher(Float64, '/hbn/imu/temperature', 10)
        
        # Serial connection
        self.serial_conn = None
        self.running = False
        self.latest_data = None
        self.data_lock = threading.Lock()
        
        # Data buffers for filtering
        self.accel_buffer = deque(maxlen=10)
        self.gyro_buffer = deque(maxlen=10)
        
        # Integration for orientation
        self.orientation = np.array([0.0, 0.0, 0.0])  # roll, pitch, yaw
        self.velocity = np.array([0.0, 0.0, 0.0])
        self.position = np.array([0.0, 0.0, 0.0])
        self.last_timestamp = None
        
        # Statistics
        self.sample_count = 0
        self.error_count = 0
        
        self.get_logger().info(f"IMU sensor initialized: {self.imu_type}")
    
    def start(self) -> bool:
        """Start the IMU sensor."""
        if self.imu_type == 'mpu6050':
            return self._start_mpu6050()
        elif self.imu_type == 'bno055':
            return self._start_bno055()
        elif self.imu_type == 'simulation':
            self.get_logger().info("IMU simulation mode enabled")
            return True
        else:
            self.get_logger().error(f"Unknown IMU type: {self.imu_type}")
            return False
    
    def _start_mpu6050(self) -> bool:
        """Start MPU6050 via Arduino/ESP32 bridge."""
        try:
            self.serial_conn = serial.Serial(
                self.serial_port,
                self.baudrate,
                timeout=1.0
            )
            time.sleep(2)  # Wait for Arduino to initialize
            
            # Flush buffer
            self.serial_conn.flushInput()
            
            self.running = True
            self.get_logger().info("MPU6050 started successfully")
            return True
            
        except serial.SerialException as e:
            self.get_logger().error(f"Failed to open serial port: {e}")
            self.imu_type = 'simulation'
            return True
        except Exception as e:
            self.get_logger().error(f"Failed to start MPU6050: {e}")
            self.imu_type = 'simulation'
            return True
    
    def _start_bno055(self) -> bool:
        """Start BNO055 IMU."""
        try:
            import smbus2
            
            self.bus = smbus2.SMBus(1)
            self.bus.write_byte_data(0x28, 0x3D, 0x00)  # Set to config mode
            time.sleep(0.5)
            self.bus.write_byte_data(0x28, 0x3D, 0x1C)  # Set to NDOF mode
            
            self.running = True
            self.get_logger().info("BNO055 started successfully")
            return True
            
        except Exception as e:
            self.get_logger().error(f"Failed to start BNO055: {e}")
            self.imu_type = 'simulation'
            return True
    
    def read(self) -> Optional[Dict[str, np.ndarray]]:
        """
        Read IMU data.
        
        Returns:
            Dictionary with keys: accel, gyro, mag (optional), temp, timestamp
        """
        if self.imu_type == 'simulation':
            return self._generate_simulation_data()
        
        data = None
        
        if self.imu_type == 'mpu6050':
            data = self._read_mpu6050()
        elif self.imu_type == 'bno055':
            data = self._read_bno055()
        
        if data is not None:
            with self.data_lock:
                self.latest_data = data
            self.sample_count += 1
            
            # Update buffers
            self.accel_buffer.append(data['accel'])
            self.gyro_buffer.append(data['gyro'])
            
            return data
        
        return self.latest_data
    
    def _read_mpu6050(self) -> Optional[Dict[str, np.ndarray]]:
        """Read from MPU6050 via serial bridge."""
        try:
            if self.serial_conn is None or not self.serial_conn.is_open:
                return None
            
            # Read line from serial
            line = self.serial_conn.readline().decode('utf-8').strip()
            
            if not line:
                return None
            
            parts = line.split(',')
            if len(parts) < 7:
                return None
            
            timestamp = int(parts[0])
            ax = float(parts[1])
            ay = float(parts[2])
            az = float(parts[3])
            gx = float(parts[4])
            gy = float(parts[5])
            gz = float(parts[6])
            
            # Convert raw values to physical units
            # MPU6050: 16384 LSB/g for accelerometer (default)
            #          131 LSB/deg/s for gyroscope (default)
            accel = np.array([ax, ay, az]) / 16384.0 * 9.81
            gyro = np.deg2rad(np.array([gx, gy, gz]) / 131.0)
            
            # Apply calibration
            accel = accel - self.accel_bias
            gyro = gyro - self.gyro_bias
            
            return {
                'accel': accel,
                'gyro': gyro,
                'temp': 25.0,  # No temperature from Arduino
                'timestamp': timestamp
            }
            
        except Exception as e:
            self.error_count += 1
            return None
    
    def _read_bno055(self) -> Optional[Dict[str, np.ndarray]]:
        """Read from BNO055 IMU."""
        try:
            # Read accelerometer
            accel_data = self.bus.read_i2c_block_data(0x28, 0x08, 6)
            ax = int.from_bytes(accel_data[0:2], 'little', signed=True)
            ay = int.from_bytes(accel_data[2:4], 'little', signed=True)
            az = int.from_bytes(accel_data[4:6], 'little', signed=True)
            
            # Read gyroscope
            gyro_data = self.bus.read_i2c_block_data(0x28, 0x14, 6)
            gx = int.from_bytes(gyro_data[0:2], 'little', signed=True)
            gy = int.from_bytes(gyro_data[2:4], 'little', signed=True)
            gz = int.from_bytes(gyro_data[4:6], 'little', signed=True)
            
            # Read magnetometer
            mag_data = self.bus.read_i2c_block_data(0x28, 0x0E, 6)
            mx = int.from_bytes(mag_data[0:2], 'little', signed=True)
            my = int.from_bytes(mag_data[2:4], 'little', signed=True)
            mz = int.from_bytes(mag_data[4:6], 'little', signed=True)
            
            # Convert to physical units
            accel = np.array([ax, ay, az]) / 100.0
            gyro = np.deg2rad(np.array([gx, gy, gz]) / 900.0)
            mag = np.array([mx, my, mz]) / 16.0
            
            return {
                'accel': accel,
                'gyro': gyro,
                'mag': mag,
                'temp': 25.0,
                'timestamp': time.time()
            }
            
        except Exception as e:
            self.error_count += 1
            return None
    
    def _generate_simulation_data(self) -> Dict[str, np.ndarray]:
        """Generate simulated IMU data."""
        t = time.time()
        
        # Simulate walking motion
        freq = 0.5  # Hz
        amplitude = 0.5
        
        accel = np.array([
            amplitude * np.sin(2 * np.pi * freq * t),
            amplitude * np.cos(2 * np.pi * freq * t),
            9.81 + 0.1 * np.sin(2 * np.pi * 2 * freq * t)
        ])
        
        gyro = np.array([
            0.1 * np.sin(2 * np.pi * freq * t),
            0.1 * np.cos(2 * np.pi * freq * t),
            0.05 * np.sin(2 * np.pi * 2 * freq * t)
        ])
        
        # Add noise
        accel += np.random.normal(0, 0.05, 3)
        gyro += np.random.normal(0, 0.01, 3)
        
        return {
            'accel': accel,
            'gyro': gyro,
            'temp': 25.0,
            'timestamp': t
        }
    
    def get_filtered_data(self) -> Optional[Dict[str, np.ndarray]]:
        """Get filtered IMU data using moving average."""
        if len(self.accel_buffer) == 0:
            return self.latest_data
        
        return {
            'accel': np.mean(self.accel_buffer, axis=0),
            'gyro': np.mean(self.gyro_buffer, axis=0),
            'temp': self.latest_data.get('temp', 25.0),
            'timestamp': time.time()
        }
    
    def calibrate(self, samples: int = 1000, stationary: bool = True):
        """
        Calibrate IMU biases.
        
        Args:
            samples: Number of samples to collect
            stationary: If True, robot should be stationary
        """
        self.get_logger().info(f"Calibrating IMU ({samples} samples)...")
        
        accel_readings = []
        gyro_readings = []
        
        for i in range(samples):
            data = self.read()
            if data is not None:
                accel_readings.append(data['accel'])
                gyro_readings.append(data['gyro'])
            
            if i % 100 == 0:
                self.get_logger().info(f"Progress: {i}/{samples}")
            
            time.sleep(1.0 / self.sample_rate)
        
        if len(accel_readings) > 0:
            accel_array = np.array(accel_readings)
            gyro_array = np.array(gyro_readings)
            
            # Calculate bias (mean of stationary readings)
            self.accel_bias = np.mean(accel_array, axis=0)
            # Subtract gravity from z-axis bias
            self.accel_bias[2] -= 9.81
            
            self.gyro_bias = np.mean(gyro_array, axis=0)
            
            # Calculate noise levels
            accel_std = np.std(accel_array, axis=0)
            gyro_std = np.std(gyro_array, axis=0)
            
            self.get_logger().info(f"Calibration complete:")
            self.get_logger().info(f"  Accel bias: {self.accel_bias}")
            self.get_logger().info(f"  Gyro bias: {self.gyro_bias}")
            self.get_logger().info(f"  Accel noise: {accel_std}")
            self.get_logger().info(f"  Gyro noise: {gyro_std}")
            
            return {
                'accel_bias': self.accel_bias,
                'gyro_bias': self.gyro_bias,
                'accel_std': accel_std,
                'gyro_std': gyro_std
            }
        
        return None
    
    def integrate(self, dt: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Integrate IMU data to get orientation, velocity, and position.
        
        Args:
            dt: Time step in seconds
        
        Returns:
            Tuple of (orientation, velocity, position)
        """
        data = self.read()
        if data is None:
            return self.orientation, self.velocity, self.position
        
        gyro = data['gyro']
        accel = data['accel']
        
        # Integrate orientation (Euler integration)
        self.orientation += gyro * dt
        
        # Normalize orientation
        self.orientation = np.mod(self.orientation, 2 * np.pi)
        
        # Rotate acceleration to world frame and remove gravity
        R = self._euler_to_rotation(self.orientation)
        accel_world = R @ accel
        accel_world[2] -= 9.81  # Remove gravity
        
        # Integrate velocity
        self.velocity += accel_world * dt
        
        # Integrate position
        self.position += self.velocity * dt
        
        # Apply damping to prevent drift
        self.velocity *= 0.99
        self.velocity = np.clip(self.velocity, -10, 10)
        
        return self.orientation.copy(), self.velocity.copy(), self.position.copy()
    
    def _euler_to_rotation(self, euler: np.ndarray) -> np.ndarray:
        """Convert Euler angles to rotation matrix."""
        roll, pitch, yaw = euler
        
        cr = np.cos(roll)
        sr = np.sin(roll)
        cp = np.cos(pitch)
        sp = np.sin(pitch)
        cy = np.cos(yaw)
        sy = np.sin(yaw)
        
        R = np.array([
            [cp*cy, sr*sp*cy - cr*sy, sr*sy + cr*sp*cy],
            [cp*sy, cr*cy + sr*sp*sy, cr*sp*sy - sr*cy],
            [-sp, sr*cp, cr*cp]
        ])
        
        return R
    
    def reset(self):
        """Reset integration states."""
        self.orientation = np.array([0.0, 0.0, 0.0])
        self.velocity = np.array([0.0, 0.0, 0.0])
        self.position = np.array([0.0, 0.0, 0.0])
        self.last_timestamp = None
    
    def publish_imu(self):
        """Publish IMU data to ROS2 topics."""
        data = self.read()
        if data is None:
            return
        
        # Publish IMU message
        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'imu_link'
        
        # Orientation (not available for MPU6050)
        msg.orientation.w = 1.0
        msg.orientation.x = 0.0
        msg.orientation.y = 0.0
        msg.orientation.z = 0.0
        
        # Angular velocity
        msg.angular_velocity.x = float(data['gyro'][0])
        msg.angular_velocity.y = float(data['gyro'][1])
        msg.angular_velocity.z = float(data['gyro'][2])
        
        # Linear acceleration
        msg.linear_acceleration.x = float(data['accel'][0])
        msg.linear_acceleration.y = float(data['accel'][1])
        msg.linear_acceleration.z = float(data['accel'][2])
        
        # Covariance matrices (placeholder)
        msg.orientation_covariance = [0.0] * 9
        msg.angular_velocity_covariance = [0.01] * 9
        msg.linear_acceleration_covariance = [0.01] * 9
        
        self.imu_publisher.publish(msg)
        
        # Publish temperature
        temp_msg = Float64()
        temp_msg.data = data.get('temp', 25.0)
        self.temp_publisher.publish(temp_msg)
    
    def stop(self):
        """Stop the IMU sensor."""
        self.running = False
        if self.serial_conn is not None and self.serial_conn.is_open:
            self.serial_conn.close()
        self.get_logger().info("IMU sensor stopped")
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get IMU health status."""
        return {
            'type': self.imu_type,
            'samples_received': self.sample_count,
            'errors': self.error_count,
            'health_percentage': (1 - self.error_count / max(1, self.sample_count)) * 100,
            'running': self.running,
            'accel_bias': self.accel_bias.tolist(),
            'gyro_bias': self.gyro_bias.tolist()
        }


def main(args=None):
    rclpy.init(args=args)
    
    config = {
        'type': 'simulation',
        'serial_port': '/dev/ttyUSB1',
        'baudrate': 115200,
        'sample_rate': 100,
        'accel_range': 2,
        'gyro_range': 250,
        'accel_bias': [0.0, 0.0, 0.0],
        'gyro_bias': [0.0, 0.0, 0.0]
    }
    
    imu = IMUSensor(config)
    
    try:
        imu.start()
        
        import matplotlib.pyplot as plt
        
        accel_data = {'x': [], 'y': [], 'z': []}
        gyro_data = {'x': [], 'y': [], 'z': []}
        
        while rclpy.ok():
            data = imu.read()
            
            if data is not None:
                accel_data['x'].append(data['accel'][0])
                accel_data['y'].append(data['accel'][1])
                accel_data['z'].append(data['accel'][2])
                gyro_data['x'].append(data['gyro'][0])
                gyro_data['y'].append(data['gyro'][1])
                gyro_data['z'].append(data['gyro'][2])
                
                # Keep last 200 samples
                for key in accel_data:
                    if len(accel_data[key]) > 200:
                        accel_data[key] = accel_data[key][-200:]
                for key in gyro_data:
                    if len(gyro_data[key]) > 200:
                        gyro_data[key] = gyro_data[key][-200:]
                
                # Plot
                plt.figure(1)
                plt.clf()
                plt.plot(accel_data['x'], label='X')
                plt.plot(accel_data['y'], label='Y')
                plt.plot(accel_data['z'], label='Z')
                plt.title('Accelerometer')
                plt.legend()
                plt.grid(True)
                plt.ylim(-20, 20)
                
                plt.figure(2)
                plt.clf()
                plt.plot(gyro_data['x'], label='X')
                plt.plot(gyro_data['y'], label='Y')
                plt.plot(gyro_data['z'], label='Z')
                plt.title('Gyroscope')
                plt.legend()
                plt.grid(True)
                
                plt.pause(0.1)
            
            rclpy.spin_once(imu, timeout_sec=0.01)
    
    except KeyboardInterrupt:
        pass
    
    finally:
        imu.stop()
        imu.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
