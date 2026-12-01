from dataclasses import dataclass
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple
import math
@dataclass(frozen=True)
class dataSample:
    """Chooses what data is selected from the CSV.  
    rowIndex selects starting row (date) of the sample, rowIndex is shared between price and consumption data.  
    columnIndex lets you choose region/country of the price sample. Consumption factors are always taken from region DE/LU"""
    rowIndex: int = 0
    countryIndex: int = 0

    def __post_init__(self):
        if self.rowIndex < 0 or self.countryIndex < 0:
            raise ValueError("Invalid (negative) values for rowIndex or countryIndex.")
@dataclass(frozen=True)
class consumptionGeneration:
    """ Modifies how consumptions are generated.
    Base and peak represent min and max typical consumption (can be exceeded by noise and spikes).
    Spike probability defines probability of larger unpredictable spikes. Spike size defines size of that spike.    
    Seed and hourlyNoiseSTD are used to generate random hourly noise (normal distribution)

    More detailed explaination of how consumption is generated can be found below.
        consumption[t] = base + (peak - base) * shape[t] + spike[t].     
        Spike[t] = spikeHit[t] * spikeSize[t] are supposed to model rare, big, unpredictable spikes in consumption.  
        Spike_hit[t] is 1 if there is a spike on that hour, 0 otherwise, probability is configured by spikeProbability.
        SpikeSize[t] is size of that spike, uniform distribution between consumptGen.spikeMax and consumptGen.spikeMax / 10
        Shape is factors[t] * noise[t], noise is normal distribuiton with std and seed configured by hourlyNoiseSTD and seed.
        factors is grid load max normalized * household factors
    """
    base: float = 0.3
    peak: float = 1.8
    spikeProbability : float = 0.013
    spikeMax : float = 1
    seed: int = 200
    hourlyNoiseSTD: float = 0.15

    def __post_init__(self):
        if self.seed < 0 or self.base < 0 or self.peak < 0 or self.base > self.peak or self.hourlyNoiseSTD < 0 or self.spikeProbability < 0 or self.spikeProbability > 1 or self.spikeMax < 0:
            raise ValueError("Invalid input (negative OR probability > 1 OR peak < base)")
@dataclass(frozen=True)
class batteryParams:
    """Parameters of the battery. 
    Battery capacity is measured in kW/h. Charge speed represents how many percents battery can charge in one hour, must be in range (0, 1].    
    Starting charge is how charged battery is at the beginning. Precision is multiplier used to store battery level using integers (to avoid float loss of precision)"""
    batteryCapacity: float = 3.0
    chargeSpeed: float = 0.5
    startingCharge: float = 0
    precision: int = 1000
    def __post_init__(self):
            if self.batteryCapacity <= 0 or self.chargeSpeed <= 0 or self.chargeSpeed > 1 or self.startingCharge > 1 or self.startingCharge < 0 or self.precision < 100:
                raise ValueError("Invalid input (battery)")
class Environment:
    def __init__(self, period : int  = 8760, missPenalty : int = 10, battery : batteryParams = batteryParams(3.0, 0.5, 0, 1000), sample : dataSample = dataSample(0, 0), consumptGen : consumptionGeneration = consumptionGeneration(0.3, 1.8, 0.013, 1, 200, 0.15)) -> None:
        """Period is number of hours over which environment is simulated. missPenalty is a factor that is applied to actions (see action doc).
        Other params have their own docs."""
        if period < 1:
            raise ValueError("You have to enter valid period")
        self.period = (period + 23) // 24 * 24 # round up to nearest 24h

        self.R = battery.precision # Defines scale for battery level to avoid using floats. 1000 means 100% charged (or 1.0 charged)
        self.missPenalty = missPenalty
        self.dataCoords = sample
        self.consumptGen = consumptGen
        self.chargeSpeed = math.floor(battery.chargeSpeed * self.R) 
        self.batteryCapacity = battery.batteryCapacity
        self.batteryLevel = math.floor(battery.startingCharge * self.R)
        self.totalBill = 0
        self.totalConsumed = 0
        self.stepCounter = 0

        self.prices, self.time = self._createPriceData() #createPrices maps seed integer onto a list of prices of a tuple (country, year)
        self.consumptions = self._createConsumptionData()
        self.actionHistory, self.batteryHistory, self.billHistory = pd.Series(index=self.prices.index, dtype=str), pd.Series(index=self.prices.index, dtype=float), pd.Series(index=self.prices.index, dtype=float)
        self.penalties = []

    def _createPriceData(self) -> Tuple[pd.Series, pd.Timestamp]:
        """Returns : TimeStamped pandas series of float hourly prices, first TimeStamp of the series and normalized period 
        Works by parsing real data from Smard.de next-day spot, taken over the period of 2018-2026 from multiple regions.  
        Region and date is chosen by dataCoords passed in the constructor. """
        data = self._cleanCSV("day-ahead-prices.csv")
        data /= 1000 # data is in MW/h, we need kW/h    
        #get prices as pd.Series, try to find a contiguous block of length : period
        rows, columns = data.shape
        row = self._calculateStartDate(rows)
        res = data.iloc[row:row+self.period, self.dataCoords.countryIndex % columns]
        #get date as well
        return res, res.index[0]

    def _createConsumptionData(self) -> pd.Series:
        """consumption[t] = base + (peak - base) * shape[t] + spike[t].     
        Spike[t] = spikeHit[t] * spikeSize[t] are supposed to model rare, big, unpredictable spikes in consumption.  
        Spike_hit[t] is 1 if there is a spike on that hour, 0 otherwise, probability is configured by consumtGen.
        SpikeSize[t] is size of that spike, uniform distribution between consumptGen.spikeMax and consumptGen.spikeMax / 10
        Shape is factors[t] * noise[t], noise is normal distribuiton with std and seed configured by consumtGen,
        factors is grid load max normalized * household factors"""
        factors = self._createFactors()
        rng = np.random.default_rng(seed=self.consumptGen.seed)
        noise = rng.normal(scale=self.consumptGen.hourlyNoiseSTD, size=self.period)
        shape = [np.clip(factors.iloc[i] * (1 + noise[i]), a_min=0, a_max=None) for i in range(self.period)]
        spikeHit = (rng.random(size=self.period) < self.consumptGen.spikeProbability).astype(int)
        spikeSize = rng.uniform(self.consumptGen.spikeMax / 10, self.consumptGen.spikeMax, size=self.period)
        spike = spikeHit * spikeSize
        consumption = [self.consumptGen.base + (self.consumptGen.peak - self.consumptGen.base) * shape[t] + spike[t] for t in range(self.period)]

        return pd.Series(consumption, index=self.prices.index)

    def _checkLength(self, rows: int) -> None:
        """Checks if CSVs have same lengths (required by contract)"""
        p = min(self.period, rows)
        if hasattr(self, '_checkedPeriod') and p != self._checkedPeriod:
            raise ValueError("CSV length do not equal")
        self._checkedPeriod = p
        self.period = p

    def _cleanCSV(self, path : str, sep : str = ";", thousands : str | None = None, na_values : list[str] | None = None) -> pd.DataFrame:
        """Returns clean DataFrame. 
        Opens CSV (path starts with project root), creates DateTimeIndex, removes duplicate hours, interpolates values for missing hours (caused by DST)."""
        data = pd.read_csv(Path(__file__).parent / path, sep=sep, thousands=thousands, na_values=na_values)
        data['Start date'] = pd.to_datetime(data['Start date'], format='%b %d, %Y %I:%M %p')
        data.drop(columns="End date", inplace=True)
        data = data.set_index('Start date')
        #Fix DST issue: duplicate and missing indices
        data = data[~data.index.duplicated(keep='first')]
        targetIndex = pd.date_range(start=data.index.min(), end=data.index.max(), freq='h')
        data = data.reindex(targetIndex)
        data = data.interpolate(method='time', limit_direction='both') #missing indices
        self._checkLength(len(data))
        return data
    def _createFactors(self) -> pd.Series:
        """Factors = grid load, max normalized * typical household factors"""
        data = self._cleanCSV("consumption.csv", thousands=",", na_values=["-"])
        load = data.iloc[:, 0]
        max = load.max()
        row = self._calculateStartDate(len(load))
        window = load.iloc[row:row+self.period]

        gridShape = window / max
        houseShape = np.array([0.20, 0.18, 0.15, 0.15, 0.18, 0.25, 0.45, 0.70, 0.65, 0.50, 0.40, 0.38, 0.40, 0.38, 0.35, 0.40, 0.55, 0.75, 0.90, 1.00, 0.92, 0.75, 0.50, 0.30])
        hourOfDay = pd.DatetimeIndex(window.index).hour
        hourlyHouse = pd.Series(houseShape[hourOfDay], index=window.index)
        combined = gridShape * hourlyHouse


        return combined / combined.max()
    def _calculateStartDate(self, rows : int) -> int:
        """Finds a contiguos block of rows (row:row+period)"""
        if rows < self.period:
            raise ValueError(f"Period shouldn't be longer than length of data sheets: {rows}")
        row = self.dataCoords.rowIndex % (rows - self.period + 1)
        row = row - row % 24
        return row


    def action(self, action : str) -> bool | None:
        """Action may be : \"power_from_grid\", \"power_from_battery\", \"charge_battery\".
        Also: advances the time to next hour.
            !!!Returns None if end of sequence is reached.
        Returns true by default, false for unexpected tokens or if the power consumption exceeded current battery capacity during power_from_battery
        - user in the latter case is charged for the missing energy at rate: missPenalty * normal price"""
        result = True
        billBefore = self.totalBill
        if self.period <= self.stepCounter:
            return None
        match action:
            case "power_from_grid":
                self.totalBill += self.currPowerConsumption() * self._currPrice()
                self.totalConsumed += self.currPowerConsumption()
            case "charge_battery":
                chargePercent = min(self.chargeSpeed, self.R - self.batteryLevel)
                chargeWatt = chargePercent * self.batteryCapacity / self.R
                self.totalBill += (chargeWatt + self.currPowerConsumption()) * self._currPrice()
                self.totalConsumed += self.currPowerConsumption() + chargeWatt
                self.batteryLevel += chargePercent
            case "power_from_battery":
                consumed = self.currPowerConsumption()
                currBatteryCapacity = self.batteryLevel * self.batteryCapacity / self.R
                if currBatteryCapacity >= consumed:
                    self.batteryLevel = math.floor((currBatteryCapacity - consumed) / self.batteryCapacity * self.R)
                else:
                    missing = consumed - currBatteryCapacity
                    self.totalBill += missing * max(self._currPrice(), 0) * self.missPenalty
                    self.totalConsumed += missing
                    self.batteryLevel = 0
                    result = False  
            case _:
                return False
        self.actionHistory.at[self.time] = action if result else action + "_penalised"
        self.batteryHistory.at[self.time] = self.getBatteryLevel()
        self.billHistory.at[self.time] = self.totalBill - billBefore

        
        self.stepCounter += 1
        self.time += pd.Timedelta(hours=1)
        return result

    def getLatestPrices(self) -> list:
        """Retuns a list of lenght 24. Each entry represents price for the i-th hour.   
        If current time is earlier than 1pm, price is valid for this day (the last entry is price for 11pm-0am of current day)  
        If current time is later or equal to 1pm, price is valid for the next day (the first entry is price for 0am-1am of next day)    
        Returns empty series if it's past 1pm of the last valid day.    
        This behaviour is caused by the fact that EPEX spot finalises prices for the next day by 1pm."""
        ts = self.getTime()
        if (ts.hour >= 13):
            ts = ts.normalize() + pd.Timedelta(days=1)
        else:
            ts = ts.normalize()
        return self.prices.loc[ts:][:24].to_list()
    def currPowerConsumption(self) -> float:
        return float(self.consumptions.loc[self.getTime()])
    def _currPrice(self) -> float:
            return float(self.prices.loc[self.getTime()])
    def lastHourPowerConsumption(self) -> float | None:
        """return kW/h consumption` for the PREVIOUS hour or None if called too early (before the first action and time update)"""
        prevTime = self.getTime() - pd.Timedelta(hours=1)
        if prevTime < self.consumptions.index[0]:
            return None
        return float(self.consumptions[prevTime])
    def getTime(self) -> pd.Timestamp:
        return self.time
    def getBatteryLevel(self) -> float:
        return self.batteryLevel / 1000   
    def getMaxBatteryCapacity(self) -> float:
       return self.batteryCapacity
    def isLastDay(self) -> Tuple[bool, int]:
        """Returns true if end of sequence is in 24 hours or less. Also returns how many steps / hours are left."""
        timeLeft = self.period - self.stepCounter
        if timeLeft <= 24:
            return True, timeLeft
        return False, timeLeft
    def isEnd(self) -> bool:
        """Returns true if end of sequence has been reached."""
        if self.period - self.stepCounter == 0:
            return True
        return False
    def getBatteryStats(self) -> Tuple[float, float, int]:
        """First float is capacity (kW/h), second is charge speed (max battery level percents gained in one hour).  
        Used for agent to know what kind of battery he operates"""
        return (self.batteryCapacity, self.chargeSpeed / 1000, self.R)
    def getPrices(self) -> pd.Series:
        return self.prices
    def getConsumptions(self) -> pd.Series:
        return self.consumptions
    def getHistory(self) -> Tuple[pd.Series,pd.Series,pd.Series]:
        return self.actionHistory, self.batteryHistory, self.billHistory
    def getPeriod(self) -> int:
        return self.period
    def getTotalConsumed(self) -> float:
        return self.totalConsumed
    def getPenalty(self) -> int:
        return self.missPenalty

    
   
class EnvironmentAPI:   
    def __init__(self, env : Environment) -> None:
        self.env = env
    def prevHourConsumption(self) -> float | None:
        """return kW/h consumption for the PREVIOUS hour or None if called too early (before the first action and time update)"""
        return self.env.lastHourPowerConsumption()
    def batteryLevel(self) -> float:
        """Current charge level of battery, returns float in range [0, 1]"""
        return self.env.getBatteryLevel()
    def time(self):
        """Current time in pandas TimeStamp format"""
        return self.env.getTime()
    def getBatteryStats(self) -> Tuple[float, float,int]:
        """First float is capacity (kW/h), second is charge speed (max battery level percents gained in one hour).  
        Used for agent to know what kind of battery he operates"""
        return self.env.getBatteryStats()
    def act(self, action : str = "power_from_grid") -> bool | None:
        """Action may be : \"power_from_grid\", \"power_from_battery\", \"charge_battery\".
        Also: advances the time to next hour.
            !!!Returns None if end of sequence is reached.
        Returns true by default, false for unexpected tokens or if the power consumption exceeded current battery capacity during power_from_battery
        - user in the latter case is charged for the missing energy at rate: missPenalty * normal price"""
        return self.env.action(action)
    def latestPrices(self) -> list:
        """Retuns a list of lenght 24. Each entry represents price for the i-th hour.   
        If current time is earlier than 1pm, price is valid for this day (the last entry is price for 11pm-0am of current day)  
        If current time is later or equal to 1pm, price is valid for the next day (the first entry is price for 0am-1am of next day)    
        Returns empty series if it's past 1pm of the last valid day.    
        This behaviour is caused by the fact that EPEX spot finalises prices for the next day by 1pm."""
        return self.env.getLatestPrices()
    def getTotalBill(self) -> float:
        return self.env.totalBill
    def isLastDay(self) -> Tuple[bool, int]:
        """Returns true if end of sequence is in 24 hours or less. Also returns how many steps / hours are left."""
        return self.env.isLastDay()
    def isEnd(self) -> bool:
        """Returns true if end of sequence has been reached."""
        return self.env.isEnd()
    def getTotalConsumed(self) -> float:
        return self.env.getTotalConsumed()
    def getPenalty(self) -> int:
        """Returns penalty factor for overdrawing on action Power From Battery"""
        return self.env.getPenalty()
    

    #Only for viewing results, these are NOT to be used in sensor
    def getPrices(self) -> pd.Series:
        return self.env.getPrices()
    def getConsumptions(self) -> pd.Series:
        return self.env.getConsumptions()
    def getHistory(self) -> Tuple[pd.Series,pd.Series,pd.Series]:
        """Returns actions, battery and bill history.   Each entry represents action taken during this hour. Battery level and bill are calculated after action took place. """
        return self.env.getHistory()
    def getPeriod(self) -> int:
        return self.env.getPeriod()
