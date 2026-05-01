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
            'ping_pong_pub_fun = pp_proj.debug_nodes.ping_pong_pub_fun:main',
            'ball_random_launcher = pp_proj.ros_nodes.ball_launcher:main',
            'ball_manager = pp_proj.ros_nodes.ball_launcher:main',
            'ball_pose_subscriber = pp_proj.debug_nodes.ball_pose_subscriber:main',
            'ros_interface = pp_proj.ros_nodes.ros_interface:main',
        ],
    },
)