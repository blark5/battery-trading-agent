from Actuators.actuator import Actuators
from Sensors.sensor import Sensors
import math
import numpy as np

class IntelligentAgent:
    def __init__(self, sensor : Sensors, actuator : Actuators) -> None:
        self.sensor = sensor
        self.actuator = actuator
        self.alphaVar, self.alphaLevel = 0.03, 0.05
        self.warmup = 2 # at least 2 samples for each hour before allowing battery usage
        self.level, self.var = [0.0] * 24, [0.0] * 24

        self.batteryCapacity, speed, self.R = sensor.getBatteryStats()
        self.chargeSpeed = math.floor(speed * self.R) 

        self.dp = np.zeros((36, self.R + 1)) #36 is based on max length of viewable price list
        self.Actions = ("power_from_grid", "charge_battery", "power_from_battery")
        
    def execute(self) -> None:
        #Consumptions are predictions, indexed by hour of day (0-23)
        #Prices are indexed from 0 to 34, to calculate corresponding hour of day to each price use: hourOfDay = (hour + 13) % 24
        self._initPrices()
        self.counter = 0
        self.actuator.powerFromGrid()
        self.index += 1 
        while(not self.sensor.isEnd()):
            hour = self.sensor.time().hour
            self._updateConsumption(self.sensor.prevHourConsumption(), (hour - 1) % 24) # type: ignore
            if hour == 13:
                self._updatePrices()

            if self.counter < self.warmup * 24:
                self.actuator.powerFromGrid()
                self.counter += 1
                self.index += 1
                continue

            self.actuator.genericAction(self.dpAction(self._validIndex(), self._batteryLevel()))

            self.index += 1 

    def dpAction(self, hourIndex : int, levelInput : int) -> str:
        self.dp[-1] = 0.0

        for h in range (len(self.dp) - 2, self._validIndex(), -1):
            grid, charge, battery = self._candidates(h)
            self.dp[h] = np.minimum(np.minimum(grid, charge), battery)

        grid, charge, battery = self._candidates(hourIndex) # 
        costs = (grid[levelInput], charge[levelInput], battery[levelInput])

        return self.Actions[int(np.argmin(costs))]
        
    def _candidates(self, hour):
        """Hour is not hour of day, but hour index (self.index, ranged 0-34)"""
        R, cap = self.R, self.batteryCapacity 
        hourOfDay = (hour + 13) % 24
        expected, var = self._consumptionAtHour(hourOfDay)
        consumpt = expected + math.sqrt(var) * 1.2
        price = self._priceAtIndex(hour)
        penalty = self.sensor.getPenalty()

        lvl = np.arange(self.R + 1)
        nxt = self.dp[hour+1]

        grid = price * consumpt + nxt

        chargePercent = np.minimum(self.chargeSpeed, R - lvl)
        chargeWatt = chargePercent * cap / R
        charge = price * (consumpt + chargeWatt) + nxt[lvl + chargePercent]

        currBatteryCapacity = lvl * cap / R
        enough = currBatteryCapacity >= consumpt

        idx = np.floor((currBatteryCapacity - consumpt) / cap * R).astype(int)
        idx = np.maximum(idx, 0)

        penalised = (consumpt - currBatteryCapacity) * max(price, 0) * penalty + nxt[0]
        battery = np.where(enough, nxt[idx], penalised)

        return grid, charge, battery
        
    def _batteryLevel(self) -> int:
        return math.floor(self.sensor.batteryLevel() * self.R)
    def _validIndex(self) -> int:
        return self.index
    #def _priceAtHour(self, hour : int) -> float:
       # return 0.0
    def _priceAtIndex(self, index : int):
        return self.prices[index] 
    def _initPrices(self):
        self.prices: list[float] = [0.0] * 35
        self.prices[11:] = self.sensor.getLatestPrices()
        self.index = 11
    def _consumptionAtHour(self, hour : int):
        return self.level[hour], self.var[hour]
    def _updateConsumption(self, newRead : float, hour : int):
        if self.counter < 24:
            self.level[hour] = newRead
            self.var[hour] = (0.15 * newRead) ** 2 #0.15 is a guess, can adjust
        else:
            d = newRead - self.level[hour]
            temp = math.sqrt(self.var[hour])
            d = max(-3*temp, min(3*temp, d))
            self.var[hour] += self.alphaVar * (d**2 - self.var[hour])
            self.level[hour] += self.alphaLevel * d
    def _updatePrices(self) -> None:
        """Updates index as well. Does nothing if it's the last day"""
        if not self.sensor.isLastDay()[0]:
            self.prices[:11] = self.prices[-11:]
            self.prices[11:] = self.sensor.getLatestPrices()
            self.index = 0