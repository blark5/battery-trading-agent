from Environment.environment import EnvironmentAPI

class Actuators:
    def __init__(self, env : EnvironmentAPI):
        self.env = env

    def powerFromGrid(self) -> bool | None:
        """Action that advances the time to next hour. 
        Returns true by default.    !!!Returns None if end of sequence is reached."""
        return self.env.act("power_from_grid")
    def powerFromBattery(self) -> bool | None:
        """Action that advances the time to next hour. 
        !!!Returns None if end of sequence is reached.  
        Returns true by default. False only if the power consumption exceeded current battery capacity  
        user in that case is charged for the missing energy at rate: 10 times the normal price"""
        return self.env.act("power_from_battery")
    def chargeBattery(self) -> bool | None:
        """Action that advances the time to next hour. 
        Returns true by default.    !!!Returns None if end of sequence is reached."""
        return self.env.act("charge_battery")
    def genericAction(self, str) -> bool | None:
        return self.env.act(str)