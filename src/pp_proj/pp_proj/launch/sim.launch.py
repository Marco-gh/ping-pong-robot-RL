from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import SetEnvironmentVariable, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution

from launch_ros.substitutions import FindPackageShare
from launch_ros.actions import Node


def generate_launch_description():
    ros_gz_sim_pkg_path = get_package_share_directory('ros_gz_sim')
    pp_proj_share = FindPackageShare('pp_proj')

    gz_launch_path = PathJoinSubstitution([
        ros_gz_sim_pkg_path,
        'launch',
        'gz_sim.launch.py'
    ])

    world_path = PathJoinSubstitution([
        pp_proj_share,
        'worlds',
        'ping_pong_world.sdf'
    ])

    models_path = PathJoinSubstitution([
        pp_proj_share,
        'models'
    ])

    return LaunchDescription([

        SetEnvironmentVariable(
            name='GZ_SIM_RESOURCE_PATH',
            value=models_path
        ),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gz_launch_path),
            launch_arguments={
                # -s = headless (no GUI, più veloce). Rimuovi -s per vedere Gazebo.
                # 'gz_args': ['-s ', world_path],
                'gz_args': [world_path],
                'on_exit_shutdown': 'True',
            }.items(),
        ),

        Node(
            package='pp_proj',
            executable='simulation_manager',
            name='simulation_manager',
            output='screen',
        ),

        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='ros_gz_bridge',
            output='screen',
            arguments=[

                # Contact sensor: Gazebo -> ROS (entrambi i possibili topic path)
                '/ball/contacts@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts',
                '/world/ping_pong_world/model/ping_pong_ball/link/ball_link/sensor/ball_contact_sensor/contact@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts',

                # World control services
                '/world/ping_pong_world/control@ros_gz_interfaces/srv/ControlWorld',
                '/world/ping_pong_world/set_pose@ros_gz_interfaces/srv/SetEntityPose',

                # Wrench pallina: ROS -> Gazebo
                '/world/ping_pong_world/wrench@ros_gz_interfaces/msg/EntityWrench]gz.msgs.EntityWrench',

                # Comandi giunti: ROS -> Gazebo
                '/ros_interface/cmd/waist_joint@std_msgs/msg/Float64]gz.msgs.Double',
                '/ros_interface/cmd/shoulder_joint@std_msgs/msg/Float64]gz.msgs.Double',
                '/ros_interface/cmd/elbow_joint@std_msgs/msg/Float64]gz.msgs.Double',
                '/ros_interface/cmd/x_wrist_joint@std_msgs/msg/Float64]gz.msgs.Double',
                '/ros_interface/cmd/y_wrist_joint@std_msgs/msg/Float64]gz.msgs.Double',
                '/ros_interface/cmd/z_wrist_joint@std_msgs/msg/Float64]gz.msgs.Double',

                # Joint state: Gazebo -> ROS
                '/arm/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model',

                # Pose pallina: Gazebo -> ROS
                '/model/ping_pong_ball/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose',

                # Pose racchetta: Gazebo -> ROS (dynamic_pose/info contiene racket_link)
                '/world/ping_pong_world/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',

            ],
        ),
    ])