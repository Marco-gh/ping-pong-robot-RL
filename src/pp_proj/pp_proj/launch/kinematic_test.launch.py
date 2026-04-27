from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import SetEnvironmentVariable, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from launch_ros.actions import Node

def generate_launch_description():
    ros_gz_sim_pkg_path = get_package_share_directory('ros_gz_sim')
    example_pkg_path = FindPackageShare('pp_proj')
    gz_launch_path = PathJoinSubstitution(
        [ros_gz_sim_pkg_path, 'launch', 'gz_sim.launch.py']
    )

    return LaunchDescription([
        SetEnvironmentVariable(
            'GZ_SIM_RESOURCE_PATH',
            PathJoinSubstitution([example_pkg_path, 'models'])
        ),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gz_launch_path),
            launch_arguments={
                'gz_args': PathJoinSubstitution(
                    [example_pkg_path, 'worlds', 'empty_test_world.sdf']
                ),
                'on_exit_shutdown': 'True'
            }.items(),
        ),

        Node(
            package='pp_proj',
            executable='ping_pong_pub_fun',
            output='screen',
        ),

        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            output='screen',
            arguments=[
                '/world/manipulator_world/set_pose@ros_gz_interfaces/srv/SetEntityPose',
                '/arm/waist_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/shoulder_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/elbow_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/x_wrist_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/y_wrist_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/z_wrist_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model',
            ]
        ),
    ])