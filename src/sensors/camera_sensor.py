"""
Camera Sensor Interface for Hybrid Bionic Navigation
===================================================
Supports multiple camera types: RealSense, USB Camera, and Video playback.
"""

import cv2
import numpy as np
import threading
import time
from typing import Optional, Tuple, Dict, Any
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge


class CameraSensor(Node):
    """
    Camera sensor interface for vision-based navigation.
    Supports RGB-D cameras (RealSense) and standard USB cameras.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__('camera_sensor')
        
        self.config = config
        self.camera_type = config.get('type', 'usb_cam')
        self.device_id = config.get('device_id', 0)
        self.resolution = tuple(config.get('resolution', [640, 480]))
        self.fps = config.get('fps', 30)
        self.enable_depth = config.get('enable_depth', True)
        
        # ROS2 publisher
        self.bridge = CvBridge()
        self.rgb_publisher = self.create_publisher(Image, '/hbn/camera/rgb', 10)
        self.depth_publisher = self.create_publisher(Image, '/hbn/camera/depth', 10)
        
        # Camera handle
        self.camera = None
        self.running = False
        self.frame_lock = threading.Lock()
        self.latest_frame = None
        self.latest_depth = None
        
        # Statistics
        self.frame_count = 0
        self.last_frame_time = time.time()
        
        self.get_logger().info(f"Camera sensor initialized: {self.camera_type}")
    
    def start(self):
        """Start the camera sensor."""
        if self.camera_type == 'realsense':
            self._start_realsense()
        elif self.camera_type == 'usb_cam':
            self._start_usb_camera()
        elif self.camera_type == 'video':
            self._start_video()
        else:
            self.get_logger().error(f"Unknown camera type: {self.camera_type}")
            return False
        
        self.running = True
        self.get_logger().info("Camera sensor started")
        return True
    
    def _start_realsense(self):
        """Start Intel RealSense camera."""
        try:
            import pyrealsense2 as rs
            self.pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(
                rs.stream.color, 
                self.resolution[0], 
                self.resolution[1], 
                rs.format.bgr8, 
                self.fps
            )
            if self.enable_depth:
                config.enable_stream(
                    rs.stream.depth,
                    self.resolution[0],
                    self.resolution[1],
                    rs.format.z16,
                    self.fps
                )
            self.pipeline.start(config)
            self.get_logger().info("RealSense camera started")
        except ImportError:
            self.get_logger().error("pyrealsense2 not installed. Using simulated camera.")
            self.camera_type = 'simulation'
        except Exception as e:
            self.get_logger().error(f"Failed to start RealSense: {e}")
            self.camera_type = 'simulation'
    
    def _start_usb_camera(self):
        """Start USB camera using OpenCV."""
        self.camera = cv2.VideoCapture(self.device_id)
        if not self.camera.isOpened():
            self.get_logger().error(f"Failed to open USB camera {self.device_id}")
            self.camera_type = 'simulation'
        else:
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
            self.camera.set(cv2.CAP_PROP_FPS, self.fps)
            self.get_logger().info(f"USB camera started: {self.resolution} @ {self.fps}fps")
    
    def _start_video(self):
        """Start video file playback."""
        self.camera = cv2.VideoCapture(self.device_id)
        if not self.camera.isOpened():
            self.get_logger().error(f"Failed to open video: {self.device_id}")
            self.camera_type = 'simulation'
    
    def _generate_simulation_frame(self) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Generate simulated camera frames."""
        rgb = np.zeros((self.resolution[1], self.resolution[0], 3), dtype=np.uint8)
        cv2.putText(
            rgb,
            f"Simulated Camera - Frame {self.frame_count}",
            (50, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )
        depth = None
        return rgb, depth
    
    def read(self) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Read a frame from the camera.
        
        Returns:
            Tuple of (rgb_frame, depth_frame)
            depth_frame is None if depth is disabled or unavailable
        """
        if self.camera_type == 'simulation':
            return self._generate_simulation_frame()
        
        rgb = None
        depth = None
        
        if self.camera_type == 'realsense':
            import pyrealsense2 as rs
            frames = self.pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if color_frame:
                rgb = np.asanyarray(color_frame.get_data())
            
            if self.enable_depth:
                depth_frame = frames.get_depth_frame()
                if depth_frame:
                    depth = np.asanyarray(depth_frame.get_data())
        
        elif self.camera_type in ['usb_cam', 'video']:
            if self.camera is not None and self.camera.isOpened():
                ret, rgb = self.camera.read()
                if not ret:
                    self.camera.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, rgb = self.camera.read()
        
        with self.frame_lock:
            self.latest_frame = rgb
            self.latest_depth = depth
        
        if rgb is not None:
            self.frame_count += 1
        
        return rgb, depth
    
    def get_intrinsics(self) -> Optional[np.ndarray]:
        """Get camera intrinsic matrix (fx, fy, cx, cy)."""
        if self.camera_type == 'realsense':
            profile = self.pipeline.get_active_profile()
            color_profile = rs.video_stream_profile(profile.get_stream(rs.stream.color))
            intrinsics = color_profile.get_intrinsics()
            return np.array([
                intrinsics.fx, 0, intrinsics.ppx,
                0, intrinsics.fy, intrinsics.ppy,
                0, 0, 1
            ]).reshape(3, 3)
        elif self.camera_type == 'usb_cam':
            # Approximate intrinsics based on resolution
            fx = self.resolution[0] * 0.8
            fy = self.resolution[1] * 0.8
            cx = self.resolution[0] / 2
            cy = self.resolution[1] / 2
            return np.array([
                [fx, 0, cx],
                [0, fy, cy],
                [0, 0, 1]
            ])
        return None
    
    def publish_frames(self):
        """Publish current frames to ROS2 topics."""
        rgb, depth = self.read()
        
        if rgb is not None:
            ros_image = self.bridge.cv2_to_imgmsg(rgb, encoding="bgr8")
            ros_image.header.stamp = self.get_clock().now().to_msg()
            self.rgb_publisher.publish(ros_image)
        
        if depth is not None:
            ros_image = self.bridge.cv2_to_imgmsg(depth, encoding="passthrough")
            ros_image.header.stamp = self.get_clock().now().to_msg()
            self.depth_publisher.publish(ros_image)
    
    def stop(self):
        """Stop the camera sensor."""
        self.running = False
        if self.camera_type == 'realsense':
            self.pipeline.stop()
        elif self.camera is not None:
            self.camera.release()
        self.get_logger().info("Camera sensor stopped")
    
    def get_fps(self) -> float:
        """Get actual camera FPS."""
        current_time = time.time()
        elapsed = current_time - self.last_frame_time
        if elapsed > 0:
            fps = 1.0 / elapsed
            self.last_frame_time = current_time
            return fps
        return 0.0
    
    def calibrate(self, chessboard_size=(9, 6), square_size=0.025):
        """
        Calibrate camera using chessboard pattern.
        
        Args:
            chessboard_size: Number of inner corners (columns, rows)
            square_size: Size of chessboard square in meters
        
        Returns:
            Camera calibration matrix and distortion coefficients
        """
        self.get_logger().info("Starting camera calibration...")
        
        object_points = []
        image_points = []
        
        obj = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        obj[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
        obj *= square_size
        
        while len(image_points) < 20:
            rgb, _ = self.read()
            if rgb is None:
                continue
            
            gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, chessboard_size)
            
            if found:
                cv2.cornerSubPix(
                    gray, corners, (11, 11), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                )
                image_points.append(corners)
                object_points.append(obj)
                self.get_logger().info(f"Captured calibration frame {len(image_points)}/20")
            
            cv2.imshow("Calibration", gray)
            if cv2.waitKey(100) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()
        
        if len(image_points) > 0:
            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                object_points, image_points, gray.shape[::-1], None, None
            )
            self.get_logger().info(f"Calibration complete. RMS error: {ret}")
            return mtx, dist
        else:
            self.get_logger().error("Calibration failed")
            return None, None


def main(args=None):
    rclpy.init(args=args)
    
    config = {
        'type': 'simulation',
        'device_id': 0,
        'resolution': [640, 480],
        'fps': 30,
        'enable_depth': True
    }
    
    camera = CameraSensor(config)
    
    try:
        camera.start()
        
        while rclpy.ok():
            rgb, depth = camera.read()
            
            if rgb is not None:
                cv2.imshow("Camera RGB", rgb)
                
                if depth is not None:
                    depth_display = cv2.convertScaleAbs(depth, alpha=0.05)
                    cv2.imshow("Camera Depth", depth_display)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            rclpy.spin_once(camera, timeout_sec=0.01)
    
    except KeyboardInterrupt:
        pass
    
    finally:
        camera.stop()
        camera.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
