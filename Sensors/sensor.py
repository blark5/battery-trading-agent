from typing import Tuple
from Environment.environment import EnvironmentAPI
import pandas as pd
class Sensors:
    def __init__(self, env : EnvironmentAPI) -> None:
        self.env = env  
    def prevHourConsumption(self) -> float | None:
        """return kW/h consumption for the PREVIOUS hour or None if called too early (before the first action and time update)"""
        return self.env.prevHourConsumption()
    def batteryLevel(self) -> float:
        """Current charge level of battery, returns float in range [0, 1]"""
        return self.env.batteryLevel()
    def time(self) -> pd.Timestamp:
        """Current time in pandas TimeStamp format"""
        return self.env.time()
    def getBatteryStats(self) -> Tuple[float, float, int]:
        """First float is capacity (kW/h), second is charge speed (max battery level percents gained in one hour).  
        Used for agent to know what kind of battery he operates"""
        return self.env.getBatteryStats()
    def getLatestPrices(self) -> list:
        """Retuns a list of lenght 24. Each entry represents price for the i-th hour.   
        If current time is earlier than 1pm, price is valid for this day (the last entry is price for 11pm-0am of current day)  
        If current time is later or equal to 1pm, price is valid for the next day (the first entry is price for 0am-1am of next day)    
        Returns empty series if it's past 1pm of the last valid day.    
        This behaviour is caused by the fact that EPEX spot finalises prices for the next day by 1pm"""
        return self.env.latestPrices()
    def isLastDay(self) -> Tuple[bool, int]:
        """Returns true if end of sequence is in 24 hours or less. Also returns how many steps / hours are left."""
        return self.env.isLastDay()
    def isEnd(self) -> bool:
        """Returns true if end of sequence has been reached."""
        return self.env.isEnd()
    def getPenalty(self) -> int:
        """Returns penalty factor for overdrawing on action Power From Battery"""
        return self.env.getPenalty()