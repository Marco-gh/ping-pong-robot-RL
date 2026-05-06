import rclpy
import threading
import time
import subprocess
import atexit
import signal
import os

# Importa il tuo nodo ROS originale (assicurati che sia importabile in Python)
from pp_proj.ros_nodes.ros_interface import RosInterface

class RosManager:
    def __init__(self):

        self.ros_process = None

        print("🚀 Avvio di Gazebo e dell'infrastruttura ROS 2...")
        # Popen esegue il comando in background senza bloccare lo script
        self.ros_process = subprocess.Popen(
            ['ros2', 'launch', 'pp_proj', 'new_sim.launch.py'],
            # Decommenta le due righe sotto se vuoi nascondere i log di Gazebo
            # stdout=subprocess.DEVNULL, 
            # stderr=subprocess.DEVNULL 
        )

        # FONDAMENTALE: Se Python si chiude o crasha, distrugge il processo di Gazebo
        atexit.register(self._cleanup_process)

        # Gazebo e i bridge ROS ci mettono tempo ad avviarsi. 
        # Devi aspettare prima di provare a connetterti ai topic.
        print("⏳ Attesa di 10 secondi per il caricamento del mondo...")
        time.sleep(10.0)
        print("✅ Simulazione pronta.")

        # 1. Inizializza ROS 2
        if not rclpy.ok():
            rclpy.init()

        # 2. Crea il nodo ROS
        self.node = RosInterface()

        # 3. Fai girare il nodo in un Thread separato (così non blocca l'addestramento)
        self.ros_thread = threading.Thread(target=self._spin_ros, daemon=True)
        self.ros_thread.start()

        # Aspetta che il nodo si colleghi a Gazebo
        time.sleep(1.0)

    def get_node(self):
        """Restituisce il nodo ROS per poterlo usare nell'ambiente di addestramento."""
        return self.node

    def _spin_ros(self):
        rclpy.spin(self.node)

    def _cleanup_process(self):
        """Uccide il processo di ROS/Gazebo se è ancora in esecuzione."""
        if self.ros_process is not None and self.ros_process.poll() is None:
            print("🛑 Spegnimento di Gazebo...")
            self.ros_process.terminate()
            try:
                self.ros_process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                print("⚠️ Gazebo non ha risposto a SIGTERM, forzo SIGKILL...")
                self.ros_process.kill()
                self.ros_process.wait()
            self.ros_process = None

    def close(self):
        """Da chiamare alla fine dell'addestramento."""
        # 1. Prima chiudi Gazebo (subito, no timeout)
        self._cleanup_process()
        
        # 2. Poi spegni ROS
        rclpy.shutdown()
        
        # 3. Aspetta il thread di spin (dovrebbe essere veloce ora)
        self.ros_thread.join(timeout=2.0)
        
        # 4. Rimuove l'hook di atexit dato che abbiamo già pulito
        try:
            atexit.unregister(self._cleanup_process)
        except ValueError:
            pass