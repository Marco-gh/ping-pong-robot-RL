import rclpy
from pp_proj.ping_pong_env import PingPongEnv
from pp_proj.ros_interface import RosInterface

def main(args=None):
    rclpy.init(args=args)

    print("Creating ROS interface...")
    ros_interface = RosInterface()

    print("Creating environment...")
    env = PingPongEnv(ros_interface)

    print("Reset env...")
    obs, info = env.reset()
    print("Reset done")
    print("obs =", obs)

    print("Doing one step...")
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    print("Step done")
    print("action =", action)
    print("obs =", obs)
    print("reward =", reward)
    print("terminated =", terminated)
    print("truncated =", truncated)

    ros_interface.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()