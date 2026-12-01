from Actuators.actuator import Actuators
from Sensors.sensor import Sensors
class BaselineAgent:
    """Doesn't utilise battery at all."""
    def __init__(self, sensor : Sensors, actuator : Actuators) -> None:
        self.sensor = sensor
        self.actuator = actuator
    def execute(self) -> None:
        while(not self.sensor.isEnd()):
            self.actuator.powerFromGrid()

