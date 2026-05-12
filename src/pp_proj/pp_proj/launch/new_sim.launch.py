from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import SetEnvironmentVariable, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from launch_ros.actions import Node
from ament_index_python.packages import get_package_prefix

def generate_launch_description():
    ros_gz_sim_pkg_path = get_package_share_directory('ros_gz_sim')
    pp_proj_share = FindPackageShare('pp_proj')
    plugins_path = get_package_prefix('pp_gazebo_plugins') + '/lib'

    gz_launch_path = PathJoinSubstitution([
        ros_gz_sim_pkg_path, 'launch', 'gz_sim.launch.py'
    ])
    world_path = PathJoinSubstitution([
        pp_proj_share, 'worlds', 'ping_pong_world.sdf'
    ])
    models_path = PathJoinSubstitution([
        pp_proj_share, 'models'
    ])

    return LaunchDescription([
        # -------------------------------------------------------
        # CRITICO: tutte le SetEnvironmentVariable PRIMA di
        # IncludeLaunchDescription, altrimenti Gazebo parte
        # senza il plugin path e ignora libball_state_system.so
        # -------------------------------------------------------
        SetEnvironmentVariable(
            name='GZ_SIM_RESOURCE_PATH',
            value=models_path
        ),
        SetEnvironmentVariable(
            name='GZ_SIM_SYSTEM_PLUGIN_PATH',
            value=plugins_path
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gz_launch_path),
            launch_arguments={
                'gz_args': ['-r ', world_path],
                'on_exit_shutdown': 'True',
            }.items(),
        ),
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='ros_gz_bridge',
            output='screen',
            arguments=[
                '/model/ping_pong_ball/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose',
                '/model/manipulator_model/link/racket_link/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose',
                '/world/ping_pong_world/control@ros_gz_interfaces/srv/ControlWorld',
            ]
        ),
    ])