from Environment.environment import Environment
import math
import sys
from typing import Tuple
class PerfectAgent:
    def __init__(self, env : Environment) -> None:
        """Uses environment reference directly to obtain list of future consumptions"""
        self.env = env
        self.prices = env.prices.to_list()
        self.consumptions = env.consumptions.to_list()
        self.period = env.period
        self.batteryCapacity = env.batteryCapacity
        self.chargeSpeed = env.chargeSpeed
        self.R = self.env.R
        self.result = -1.0
        self.actions = []
    def execute(self) -> None:
        """Compute perfect action sequence to minimalize total bill and execute that actions"""
        self.result, self.actions = self._compute()
        for s in self.actions:
            self.env.action(s)
    def getResult(self) -> float:
        """Returns agent's own calculation (estimate) of total bill"""
        return self.result
    def getActions(self) -> list[str]:
        """Returns a list of actions performed by the agent, in order of their execution"""
        return self.actions
    def _compute(self) -> Tuple[float, list[str]]:
        """Computes perfect sequence of actions and calls corresponding method of environment.  
        Also Returns total bill estimate and reconstructed path taken by agent to achieve that total bill value. Uses DP top-down"""
        sys.setrecursionlimit(self.period + 1000)
        self.memo = [[None] * (self.R + 1) for _ in range (self.period)] #rows are hours, columns are battery levels and values are bills "to-go" (from this cell onward)
        result = self._dfs(0, self.env.batteryLevel)
        actions = self._reconstruct(self.period, self.env.batteryLevel)
        return result, actions
    def _reconstruct(self, period, level):
        """Walks memo table and creates a list of actions required to take"""
        actions = []
        t, level = 0, level
        while t < period:
            _, action, nextLevel = self.memo[t][level]
            actions.append(action)
            level = nextLevel
            t += 1
        return actions 

    def _dfs(self, i, level) -> float:
        """Returns min bill, from this hour onwards, if battery charge is level.    
        Uses DP top-down approach + computatations are based on environment action method (to produce accurate result)."""
        if i >= self.period:
            return 0
        if self.memo[i][level] == None:
            costGrid = self.prices[i] * self.consumptions[i]
            levelGrid = level

            chargePercent = min(self.chargeSpeed, self.R - level)
            chargeWatt = chargePercent * self.batteryCapacity / self.R
            costCharge = self.prices[i] * (self.consumptions[i] + chargeWatt)
            levelCharge = level + chargePercent

            currBatteryCapacity = level * self.batteryCapacity / self.R
            if currBatteryCapacity >= self.consumptions[i]:
                costBattery = 0
                levelBattery = math.floor((currBatteryCapacity - self.consumptions[i]) / self.batteryCapacity * self.R)
            else:
                costBattery = (self.consumptions[i] - currBatteryCapacity) * max(self.prices[i], 0) * self.env.missPenalty
                levelBattery = 0

            candidates = [
                (costGrid + self._dfs(i+1, levelGrid), "power_from_grid", levelGrid),
                (costCharge + self._dfs(i+1, levelCharge), "charge_battery", levelCharge),
                (costBattery + self._dfs(i+1, levelBattery), "power_from_battery", levelBattery)
                ]
            tmp = min(candidates, key=lambda c: c[0])
            self.memo[i][level] = tmp

        return self.memo[i][level][0]