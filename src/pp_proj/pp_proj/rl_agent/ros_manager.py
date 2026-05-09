# ============================================================
# ros_manager.py
# ============================================================

import threading

import rclpy
from rclpy.executors import MultiThreadedExecutor

from pp_proj.ros_nodes.ros_interface import RosInterface


class RosManager:
    """
    Gestisce RosInterface in un thread separato.

    Serve perché l'ambiente Gymnasium chiama metodi bloccanti
    come reset_episode(), start_episode() e send_command(),
    mentre ROS deve continuare a ricevere callback.
    """

    def __init__(self):
        if not rclpy.ok():
            rclpy.init()

        self.node = RosInterface()

        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.node)

        self.spin_thread = threading.Thread(
            target=self.executor.spin,
            daemon=True,
        )
        self.spin_thread.start()

    def get_node(self) -> RosInterface:
        return self.node

    def close(self):
        self.executor.shutdown()

        if self.node is not None:
            self.node.destroy_node()
            self.node = None

        if rclpy.ok():
            rclpy.shutdown()

        if self.spin_thread.is_alive():
            self.spin_thread.join(timeout=1.0)