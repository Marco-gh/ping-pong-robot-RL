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

    gz_launch_path = PathJoinSubstitution(
        [
            ros_gz_sim_pkg_path,
            'launch',
            'gz_sim.launch.py'
        ]
    )

    world_path = PathJoinSubstitution(
        [
            pp_proj_share,
            'worlds',
            'ping_pong_world.sdf'
        ]
    )

    models_path = PathJoinSubstitution(
        [
            pp_proj_share,
            'models'
        ]
    )

    return LaunchDescription([

        # Percorso modelli Gazebo
        SetEnvironmentVariable(
            name='GZ_SIM_RESOURCE_PATH',
            value=models_path
        ),

        # Avvio Gazebo
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gz_launch_path),
            launch_arguments={
                # 'gz_args': ['-r -s ', world_path],
                'gz_args': ['-r ', world_path],
                'on_exit_shutdown': 'True',
            }.items(),
        ),

        # Node(
        #     package='pp_proj',
        #     executable='ros_interface',
        #     name='ros_interface',
        #     output='screen',
        #     # arguments=['--ros-args', '--log-level', 'debug'],
        # ),

        Node(
            package='pp_proj',
            executable='simulation_manager',
            name='simulation_manager',
            output='screen',
            # arguments=['--ros-args', '--log-level', 'debug'],
        ),

        # Bridge ROS 2 <-> Gazebo
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='ros_gz_bridge',
            output='screen',
            arguments=[
                # Contact sensor: Gazebo -> ROS
                '/ball/contacts@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts',

                # Service Gazebo
                '/world/ping_pong_world/control@ros_gz_interfaces/srv/ControlWorld',
                '/world/ping_pong_world/set_pose@ros_gz_interfaces/srv/SetEntityPose',

                # Wrench pallina: ROS -> Gazebo
                '/world/ping_pong_world/wrench@ros_gz_interfaces/msg/EntityWrench]gz.msgs.EntityWrench',

                # Comandi giunti: ROS -> Gazebo
                '/arm/waist_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/shoulder_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/elbow_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/x_wrist_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/y_wrist_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/z_wrist_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',

                # Joint state: Gazebo -> ROS
                '/arm/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model',

                # Pose: Gazebo -> ROS
                '/model/ping_pong_ball/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose',
                '/model/manipulator_model/link/racket_link/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose',
            ]
        ),
    ])