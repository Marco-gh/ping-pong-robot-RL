from setuptools import find_packages, setup
from glob import glob

package_name = 'pp_proj'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('pp_proj/launch/*.py')),
        ('share/' + package_name + '/worlds', glob('pp_proj/worlds/*.sdf')),
        ('share/' + package_name + '/models/manipulator_model', [
            'pp_proj/models/manipulator_model/model.sdf',
            'pp_proj/models/manipulator_model/model.config',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='marco',
    maintainer_email='marcosilveri32@gmail.com',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'ping_pong_pub_fun = pp_proj.ping_pong_pub_fun:main',
            'ball_random_launcher = pp_proj.ball_random_launcher:main',
            'ball_manager = pp_proj.ball_manager:main',
            'ball_pose_subscriber = pp_proj.ball_pose_subscriber:main',
            'racket_target_test_publisher = pp_proj.racket_target_test_publisher:main',
            'ros_interface = pp_proj.ros_interface:main',
            'racket_tracking_monitor = pp_proj.racket_tracking_monitor:main',
        ],
    },
)