from abc import ABC, abstractmethod

class BaseSimulatorInterface(ABC):
    @abstractmethod
    def get_state(self):
        """Deve restituire (robot_state, ball_state) in formato numerico."""
        pass

    @abstractmethod
    def send_joint_positions(self, action_array):
        """Deve inviare l'azione ai motori del simulatore."""
        pass

    @abstractmethod
    def step_physics(self, dt):
        """Deve far avanzare il simulatore di un passo dt."""
        pass

    @abstractmethod
    def reset_world(self):
        """Deve riportare il simulatore allo stato iniziale."""
        pass