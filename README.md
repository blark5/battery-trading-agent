# Battery Trading Agent

An intelligent agent that runs a household battery against real hourly day-ahead electricity prices. Every hour it
buys from the grid, buys extra to charge the battery, or serves the house from the battery. It has to decide
**before** it knows that hour's demand, and any shortfall from the battery is billed at 10× the price.

- **Cheaper than the grid-only baseline in 60 of 60 simulated years.**
- Reaches **92% / 85% / 53%** of the savings of an oracle that knows the future (easy / medium / hard demand noise).
- Learns the household's demand online (per-hour EWMA of mean and variance) and plans with **dynamic programming**
  over the prices it can see, re-planning every hour. **0.6 ms per decision.**
- Real prices from SMARD.de (Germany/Luxembourg and 13 other bidding zones, 2018–2026), published to the agent the
  way the EPEX day-ahead market publishes them.

Python · NumPy · pandas · Matplotlib. Assignment for the *Artificial Intelligence* course at FIIT STU.
Full write-up (PEAS, design, experiments, failure analysis): [docs/report.pdf](docs/report.pdf).

![30-day demo run: actions, battery level, demand and cumulative bill](docs/demo.png)

*30-day demo (medium noise). The agent charges in price valleys and discharges at peaks, close to the oracle;
bill 32.89 EUR vs 36.58 (baseline) and 31.89 (oracle).*

## The problem

| | |
|---|---|
| Actions | `power_from_grid`, `charge_battery` (demand + up to 1.5 kWh), `power_from_battery` |
| Battery | 3 kWh, charges 50% per hour, starts empty, stored as an integer level 0–1000 |
| Prices | real day-ahead prices; the next day's 24 prices arrive at 13:00, so the agent sees 12–35 hours ahead |
| Demand | unknown when deciding, observed one hour later |
| Penalty | battery shortfall billed at 10× the market price |
| Goal | lowest total yearly bill (8,760 decisions) |

The environment is partially observable, stochastic and sequential: energy stored now decides what is possible
later, and using the battery is a bet against the demand.

## How the agent works

1. **Demand model, learned during the run.** For each hour of the day it keeps an exponentially weighted mean
   (α = 0.05, about the last 20 days) and variance (α = 0.03). Each observation is clipped to ±3σ first, so one spike
   can't wreck the estimate. A 2-day warm-up buys only from the grid.
2. **Safety margin.** It plans with *mean + 1.2σ* of the demand for each hour, which covers about 88% of hours
   if errors were normal.
3. **Planning by dynamic programming.** Backwards over the known price window × all 1001 battery levels, it computes
   the cheapest remaining cost of each action, including the penalised case, vectorised in NumPy.
4. **Receding horizon.** It executes only the first action and plans again next hour with the new forecast, battery
   level and price window.

The agent never touches the environment directly: it only reads `Sensors` and acts through `Actuators`. The oracle
(`perfectAgent.py`) is the only exception: it reads the true future and solves the whole year by DP
(8,760 × 1,001 states) to give the lowest bill that is possible at all.

## Results

3 settings × 20 repetitions; each repetition is one simulated year on a different window of real prices, and all
agents see identical environments (paired comparison, master seed 42).

| Setting | Demand noise / spike probability | Savings vs baseline | Oracle saves | Share of oracle savings | Wins | Penalised hours/yr |
|---|---|---|---|---|---|---|
| easy | 5% / none | 13.5% ± 2.6 | 14.7% | **0.92** ± 0.01 | 20/20 | 44 |
| medium | 15% / 1.3% | 12.4% ± 2.3 | 14.5% | **0.85** ± 0.01 | 20/20 | 57 |
| hard | 30% / 5% | 7.4% ± 2.1 | 13.7% | **0.53** ± 0.07 | 20/20 | 96 |

![Savings relative to the baseline and share of the oracle's savings](results/fig_savings.png)

The oracle's savings barely change with noise, the agent's drop, so the gap is the price of not knowing the
current demand. In the hard setting most of that gap comes from penalised hours, which cluster in the morning and
evening peaks (`results/fig_failures.png`). The report analyses them: 74% happen when demand exceeds the
planning demand, and the battery still held 42% of its charge on average, so they are forecast failures, not an
empty battery.

**Possible improvements:** plan over a distribution of demands instead of one value, adapt the safety factor from
the observed penalty rate, give leftover energy at the end of the window a value, add weekday/seasonal effects
to the demand model.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python test.py test                                                    # 6 unit tests
python test.py demo --scenario medium --seed 7 --row 0 --days 30       # writes results/demo.png
python test.py experiment --reps 20 --master-seed 42                   # full experiment (4 worker processes)
python test.py experiment --period 720 --reps 3                        # quick check
```

`experiment` writes `runs.csv` (one row per run), `summary.csv` and the figures to `results/`, plus the hourly history
of every run unless `--no-histories`. Settings live in `SCENARIOS` in `test.py`.

## Layout

```
Agent/          baselineAgent, overdrawAgent, intelligentAgent, perfectAgent (oracle)
Environment/    environment.py, day-ahead-prices.csv, consumption.csv
Sensors/        percepts available to the agent
Actuators/      actions available to the agent
test.py         tests, demo and experiments
results/        summary.csv, runs.csv and figures from the run in the report
docs/           report (PDF) and the demo figure
```

## Data

Hourly day-ahead prices and grid load: Bundesnetzagentur | [SMARD.de](https://www.smard.de) (CC BY 4.0). The grid load
originates from the ENTSO-E Transparency Platform. Demand is synthetic: the real German grid-load shape × a household
daily profile × seeded Gaussian noise, plus random spikes.
