from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from launch_ros.actions import Node

def generate_launch_description():
    ros_gz_sim_pkg_path = get_package_share_directory('ros_gz_sim')
    example_pkg_path = FindPackageShare('pp_proj')
    gz_launch_path = PathJoinSubstitution(
        [ros_gz_sim_pkg_path, 'launch', 'gz_sim.launch.py']
    )

    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gz_launch_path),
            launch_arguments={
                'gz_args': PathJoinSubstitution(
                    [example_pkg_path, 'worlds', 'manipulator_model.sdf']
                ),
                'on_exit_shutdown': 'True'
            }.items(),
        ),
        Node (
            package='pp_proj',
            executable='ping_pong_pub_fun',
        ),
        Node(
            package='ros_gz_bridge',
            # 7 topic bridges: 5 ROS->Gazebo commands, 2 Gazebo->ROS states
            # tutti dentro un solo nodo per evitare problemi di sincronizzazione
            executable='parameter_bridge',
            arguments=[
                '/world/manipulator_model/set_pose@ros_gz_interfaces/srv/SetEntityPose',
                # Specificare il verso del bridge con [,],@
                # Struttura bridge: Topic ROS @ Msg ROS [ Gazebo Msg
                # ROS -> Gazebo
                # /TOPIC@ROS_MSG@GZ_MSG
                '/arm/waist_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/shoulder_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/elbow_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/x_wrist_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/y_wrist_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                '/arm/z_wrist_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
                # Gazebo -> ROS
                '/arm/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model',
                '/model/ping_pong_ball/pose@geometry_msgs/msg/Pose[gz.msgs.Pose'
            ]
        ),
    ])