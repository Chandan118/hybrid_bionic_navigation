"""
Hybrid Bionic Navigation Launch Files
====================================
ROS2 launch files for starting the navigation system.
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    """Generate launch description for hybrid bionic navigation."""
    
    # Package paths
    pkg_dir = get_package_share_directory('hybrid_bionic_navigation')
    
    # Launch arguments
    camera_type = DeclareLaunchArgument(
        'camera_type',
        default_value='simulation',
        description='Camera type: simulation, realsense, usb_cam'
    )
    
    lidar_type = DeclareLaunchArgument(
        'lidar_type',
        default_value='simulation',
        description='LiDAR type: simulation, rplidar, hokuyo'
    )
    
    imu_type = DeclareLaunchArgument(
        'imu_type',
        default_value='simulation',
        description='IMU type: simulation, mpu6050, bno055'
    )
    
    data_dir = DeclareLaunchArgument(
        'data_dir',
        default_value='/home/jetson/hybrid_bionic_navigation/data',
        description='Data save directory'
    )
    
    # Main navigation node
    navigation_node = Node(
        package='hybrid_bionic_navigation',
        executable='hybrid_bionic_navigation_node',
        name='hybrid_bionic_navigation',
        output='screen',
        parameters=[{
            'sensors.camera.type': LaunchConfiguration('camera_type'),
            'sensors.lidar.type': LaunchConfiguration('lidar_type'),
            'sensors.imu.type': LaunchConfiguration('imu_type'),
            'system.data_dir': LaunchConfiguration('data_dir')
        }]
    )
    
    # Launch description
    return LaunchDescription([
        camera_type,
        lidar_type,
        imu_type,
        data_dir,
        navigation_node
    ])
