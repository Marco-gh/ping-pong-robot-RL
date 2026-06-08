import threading

import rclpy
from rclpy.executors import MultiThreadedExecutor

from pp_proj.ros_nodes.ros_interface import RosInterface


class RosManager:
    """Runs RosInterface on a background executor for the blocking eval loop."""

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
        if self.executor is not None:
            self.executor.shutdown()

        if self.spin_thread is not None and self.spin_thread.is_alive():
            self.spin_thread.join(timeout=1.0)

        if self.node is not None:
            self.node.destroy_node()
            self.node = None

        if rclpy.ok():
            rclpy.shutdown()

        self.executor = None
        self.spin_thread = None
