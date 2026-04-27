from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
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
        SetEnvironmentVariable(
            'GZ_SIM_RESOURCE_PATH',
            PathJoinSubstitution([example_pkg_path, 'models'])
        ),
        
        DeclareLaunchArgument(
            'enable_random_arm',
            default_value='false',
            description='Run random joint arm commander',
        ),
        DeclareLaunchArgument(
            'enable_taskspace_controller',
            default_value='true',
            description='Run task-space to joint-space controller',
        ),
        DeclareLaunchArgument(
            'enable_taskspace_test_target',
            default_value='true',
            description='Run test publisher for /racket/target_pose and /racket/target_twist',
        ),
        DeclareLaunchArgument(
            'enable_tracking_monitor',
            default_value='true',
            description='Run monitor node that reports tracking error and RMSE',
        ),
        DeclareLaunchArgument(
            'enable_ball_pose_monitor',
            default_value='false',
            description='Run ball pose subscriber logger',
        ),
        DeclareLaunchArgument(
            'arm_base_yaw',
            default_value='0.0',
            description='Base yaw used by task-space controller and tracking monitor',
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gz_launch_path),
            launch_arguments={
                'gz_args': PathJoinSubstitution(
                    [example_pkg_path, 'worlds', 'ping_pong_world.sdf']
                ),
                'on_exit_shutdown': 'True'
            }.items(),
        ),
        # Debug nodes, da togliere quando si integra tutto
        # Node(
        #     package='pp_proj',
        #     executable='ping_pong_pub_fun',
        # ),
        # Node(
        #     package='pp_proj',
        #     executable='ball_pose_subscriber',
        # ),
        Node (
            package='pp_proj',
            executable='ping_pong_pub_fun',
            condition=IfCondition(LaunchConfiguration('enable_random_arm')),
        ),
        Node(
            package='pp_proj',
            executable='racket_target_test_publisher',
            condition=IfCondition(LaunchConfiguration('enable_taskspace_test_target')),
        ),
        Node(
            package='pp_proj',
            executable='racket_tracking_monitor',
            condition=IfCondition(LaunchConfiguration('enable_tracking_monitor')),
            parameters=[{
                'base_yaw': LaunchConfiguration('arm_base_yaw'),
            }],
        ),
        Node(
            package='pp_proj',
            executable='ball_random_launcher',
        ),
        Node(
            package='pp_proj',
            executable='ball_pose_subscriber',
            condition=IfCondition(LaunchConfiguration('enable_ball_pose_monitor')),
        ),
        Node(
            package='ros_gz_bridge',
            # 7 topic bridges: 5 ROS->Gazebo commands, 2 Gazebo->ROS states
            # tutti dentro un solo nodo per evitare problemi di sincronizzazione
            executable='parameter_bridge',
            arguments=[
                '/world/ping_pong_world/set_pose@ros_gz_interfaces/srv/SetEntityPose',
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