from setuptools import setup, find_packages

setup(
    name='hybrid_bionic_navigation',
    version='1.0.0',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    description='Hybrid Bionic Navigation System for GPS-Denied Environments',
    author='Chandan Sheikh',
    author_email='chandan@example.com',
    license='MIT',
    python_requires='>=3.8',
    install_requires=[
        'numpy>=1.20.0',
        'opencv-python>=4.5.0',
        'scipy>=1.7.0',
        'matplotlib>=3.4.0',
        'pyyaml>=5.4.0',
    ],
    extras_require={
        'ros2': [
            'rclpy',
            'sensor_msgs',
            'nav_msgs',
            'geometry_msgs',
            'vision_msgs',
            'cv_bridge',
        ],
    },
    entry_points={
        'console_scripts': [
            'hybrid_bionic_navigation = hybrid_bionic_navigation.hybrid_bionic_navigation_node:main',
        ],
    },
)
