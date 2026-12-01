from Actuators.actuator import Actuators
from Sensors.sensor import Sensors
class OverdrawAgent:
    """Agent that constantly overdraws power from battery, used to show harshness of overdraw penalty.
    (Overdraw means trying to draw power from battery, while having an unsufficient battery charge.)"""
    def __init__(self, sensor : Sensors, actuator : Actuators) -> None:
        self.sensor = sensor
        self.actuator = actuator
    def execute(self) -> None:
        while(not self.sensor.isEnd()):
            self.actuator.powerFromBattery()