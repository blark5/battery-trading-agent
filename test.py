"""
    python test.py test
    python test.py demo       --scenario medium --seed 7 --row 0 --days 30
    python test.py experiment --reps 20 --master-seed 42

Environment parameters are changed in SCENARIOS
Results go to --out (default: results/)

this file layout
    Scenarios            - defines test environment setting
    Running one agent    - build env + agent, run, collect metrics of ONE run
    Experiment pipeline  - many runs -> paired comparison -> summary table
    Plots                - figures for the experiment
    Demo                 - one short run with a detailed timeline
    Tests                - unit tests
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NamedTuple

import matplotlib
matplotlib.use("Agg")  # figures are saved to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from Environment.environment import (Environment, EnvironmentAPI, batteryParams,
                                     dataSample, consumptionGeneration)
from Sensors.sensor import Sensors
from Actuators.actuator import Actuators
from Agent.baselineAgent import BaselineAgent
from Agent.overdrawAgent import OverdrawAgent
from Agent.intelligentAgent import IntelligentAgent
from Agent.perfectAgent import PerfectAgent


# SCENARIOS
@dataclass(frozen=True)
class Scenario:
    name: str
    period: int = 8760            # hours (one year), the environment rounds it up to whole days
    missPenalty: int = 10         # price multiplier for the part of demand an empty battery can't cover
    country: int = 0              # price region (column of the CSV)
    battery: batteryParams = field(default_factory=batteryParams)
    gen: consumptionGeneration = field(default_factory=consumptionGeneration)

    def make_env(self, seed: int, row: int) -> Environment:
        """seed -> consumption noise/spikes, row -> which part (year/season) of real prices."""
        return Environment(self.period, self.missPenalty, self.battery,
                           dataSample(row, self.country), replace(self.gen, seed=seed))


SCENARIOS = {
    "easy":   Scenario("easy",   gen=consumptionGeneration(hourlyNoiseSTD=0.05, spikeProbability=0.0)),
    "medium": Scenario("medium"),  # defaults: noise 0.15, spike probability 0.013
    "hard":   Scenario("hard",   gen=consumptionGeneration(hourlyNoiseSTD=0.30, spikeProbability=0.05, spikeMax=2.0)),
}
AGENTS = ["baseline", "overdraw", "intelligent", "perfect"]
LABELS = {"perfect": "perfect (oracle, upper bound)"}   # legend names used in figures
PEN_COLS = [f"pen_h{h}" for h in range(24)]            # penalised hours, per hour of day


# running an agenet
def make_agent(name: str, env: Environment):
    """The oracle gets the environment itself; all others only see it through sensors/actuators."""
    if name == "perfect":
        return PerfectAgent(env)
    api = EnvironmentAPI(env)
    cls = {"baseline": BaselineAgent, "overdraw": OverdrawAgent, "intelligent": IntelligentAgent}[name]
    return cls(Sensors(api), Actuators(api))


def run_agent(name: str, sc: Scenario, seed: int, row: int):
    """Builds a fresh environment, runs one agent on it. Returns (env, wall_seconds)."""
    env = sc.make_env(seed, row)
    agent = make_agent(name, env)
    t0 = time.perf_counter()   # only execute() is timed, loading the CSVs in make_env is not
    agent.execute()
    return env, time.perf_counter() - t0


class Job(NamedTuple):
    """One run of one agent. Picklable, so it can be sent to worker processes."""
    scenario: Scenario
    agent: str
    rep: int
    seed: int
    row: int
    hist_dir: Path | None


def save_history(env: Environment, path: Path) -> None:
    """Full per-hour record of one run."""
    actions, battery, bill = env.getHistory()
    pd.DataFrame({"price": env.getPrices(), "consumption": env.getConsumptions(),
                  "action": actions, "battery": battery, "bill": bill}).to_csv(path)


def collect_metrics(job: Job, env: Environment, wall: float) -> dict:
    """One row of runs.csv."""
    actions, _, bill = env.getHistory()
    # penalised hour = power_from_battery with less energy in the battery than the demand
    # the env then bills the missing part at missPenalty * max(price, 0) and empties the battery
    pen = actions.str.endswith("_penalised")
    pen_by_hour = np.bincount(actions.index[pen].hour, minlength=24)   # penalised hours per hour of day

    # total_bill     = sum of hourly costs. grid: p*c, charge: p*(c + e), battery: 0 or the penalty
    #                  (p = price, c = demand, e = energy charged that hour, limited by charge speed and free capacity)
    # total_consumed = kWh bought from the grid, including charging and the penalised shortfall
    # penalty_cost   = bill summed over the penalised hours only
    # n_battery      = hours with power_from_battery, penalised ones included
    # steps          = hours simulated, wall_s = seconds spent in agent.execute()
    rec = dict(scenario=job.scenario.name, agent=job.agent, rep=job.rep, seed=job.seed, row=job.row,
               total_bill=env.totalBill, total_consumed=env.totalConsumed,
               penalty_cost=float(bill[pen].sum()), n_penalised=int(pen.sum()),
               n_charge=int((actions == "charge_battery").sum()),
               n_battery=int(actions.str.startswith("power_from_battery").sum()),
               steps=env.period, wall_s=wall)
    rec.update({col: int(c) for col, c in zip(PEN_COLS, pen_by_hour)})
    return rec


def run_job(job: Job) -> dict:
    env, wall = run_agent(job.agent, job.scenario, job.seed, job.row)
    if job.hist_dir is not None:
        save_history(env, job.hist_dir / f"{job.scenario.name}_{job.agent}_{job.rep}.csv.gz")
    return collect_metrics(job, env, wall)


# experiment : plan jobs -> run -> compare -> summarise -> plot
def plan_jobs(a, scenarios, hist_dir) -> list[Job]:
    """Every scenario x repetition x agent. Same (seed, row) per repetition for all agents."""
    rng = np.random.default_rng(a.master_seed)
    seeds = rng.integers(0, 10**6, a.reps).tolist()   # consumption seeds
    # start of the price window, the env takes it modulo the data length and snaps it to midnight
    rows = rng.integers(0, 10**6, a.reps).tolist()
    jobs = [Job(sc, ag, i, seeds[i], rows[i], hist_dir)
            for sc in scenarios for i in range(a.reps) for ag in AGENTS]
    return jobs


def run_jobs(jobs: list[Job], workers: int) -> list[dict]:
    """Runs all jobs and prints one progress line per finished run"""
    results = []

    def collect(it):
        for n, r in enumerate(it, 1):
            results.append(r)
            print(f"[{n}/{len(jobs)}] {r['scenario']:<7} {r['agent']:<12} rep={r['rep']:<3} "
                  f"bill={r['total_bill']:9.2f} EUR  penalised={r['n_penalised']:<4} {r['wall_s']:.1f}s", flush=True)

    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            collect(ex.map(run_job, jobs))
    else:
        collect(map(run_job, jobs))
    return results


def add_relative(df: pd.DataFrame) -> pd.DataFrame:
    """Adds paired comparison (adds collumns that compare each agent to the baseline and the oracle, run by run)"""
    key = ["scenario", "rep"]
    base = df[df.agent == "baseline"].set_index(key).total_bill.rename("bill_base")
    perf = df[df.agent == "perfect"].set_index(key).total_bill.rename("bill_perfect")
    df = df.join(base, on=key).join(perf, on=key)
    # the .where(...) parts turn near-zero denominators into NaN instead of huge or infinite ratios
    df["savings"] = df.bill_base - df.total_bill         # EUR saved vs. baseline (>0 = cheaper than baseline)
    df["savings_pct"] = 100 * df.savings / df.bill_base.where(df.bill_base.abs() > 1e-6)
    df["win"] = df.savings > 0                           # cheaper than baseline in this run?
    # oracle_captured = savings / (bill_base - bill_perfect), the part of the best possible saving the agent gets
    gap = (df.bill_base - df.bill_perfect).where(lambda g: g.abs() > 1e-6)
    df["oracle_captured"] = df.savings / gap             # 1.0 = as good as the oracle, 0 = as bad as baseline
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over the reps of every metric per (scenario, agent). The _std columns use n-1 (sample std).
    wins_vs_baseline is the mean of the boolean `win` -- the fraction of reps cheaper than baseline.
    Baseline rows have savings 0 (and wins 0), the perfect agent's oracle_captured is 1 by definition."""
    return df.groupby(["scenario", "agent"], sort=False).agg(
        n_runs=("rep", "count"),
        bill_mean=("total_bill", "mean"), bill_std=("total_bill", "std"),
        savings_mean=("savings", "mean"), savings_std=("savings", "std"),
        savings_pct=("savings_pct", "mean"), savings_pct_std=("savings_pct", "std"),
        wins_vs_baseline=("win", "mean"),
        oracle_captured=("oracle_captured", "mean"), oracle_captured_std=("oracle_captured", "std"),
        penalty_cost=("penalty_cost", "mean"), n_penalised=("n_penalised", "mean"),
        n_charge=("n_charge", "mean"), steps=("steps", "first"), wall_s=("wall_s", "mean")).round(3)


def experiment(a) -> None:
    # --period overrides every scenario, the environment rounds it up to whole days
    scenarios = [replace(s, period=a.period) if a.period else s for s in SCENARIOS.values()]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hist_dir = None
    if not a.no_histories:
        hist_dir = out / "histories"
        hist_dir.mkdir(exist_ok=True)

    jobs = plan_jobs(a, scenarios, hist_dir)


    df = add_relative(pd.DataFrame(run_jobs(jobs, a.workers)))
    df.to_csv(out / "runs.csv", index=False)

    summary = summarize(df)
    summary.to_csv(out / "summary.csv")
    print("\n" + summary.to_string())

    make_plots(df, out)
    print(f"\nSaved to {out.resolve()}")


# plots below
def savefig(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


def grouped_box(ax, df, col, agents, scenarios, title, ylabel) -> None:
    """helper, one group of boxes per scenario, one box per agent. Each box is the distribution of `col` over the reps."""
    w = 0.8 / len(agents)
    for j, ag in enumerate(agents):
        data = [df[(df.scenario == s) & (df.agent == ag)][col].dropna() for s in scenarios]
        pos = np.arange(len(scenarios)) + (j - (len(agents) - 1) / 2) * w
        bp = ax.boxplot(data, positions=pos, widths=w * 0.9, patch_artist=True,
                        medianprops=dict(color="black", lw=1.5))
        # box = Q1..Q3, line = median, whiskers reach at most 1.5x the box height, circles beyond are outliers
        for b in bp["boxes"]:
            b.set_facecolor(f"C{j}")
        ax.plot([], [], color=f"C{j}", lw=8, label=LABELS.get(ag, ag))  # legend proxy
    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels(scenarios)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)


def plot_bills(df, scen, out) -> None:
    """Yearly total_bill per run, boxes over the reps"""
    fig, ax = plt.subplots(figsize=(8, 5))
    grouped_box(ax, df, "total_bill", ["baseline", "intelligent", "perfect"], scen,
                "Total bill per scenario", "bill [EUR]")
    savefig(fig, out, "fig_bills.png")


def plot_savings(df, scen, out) -> None:
    """Left: savings = bill_base - bill_agent (for perfect and intelligent agents).Middle: the same as left, but % of bill_base
    Right: oracle_captured = savings / (bill_base - bill_perfect), same environment per rep"""
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    grouped_box(axs[0], df, "savings", ["intelligent", "perfect"], scen,
                "Yearly savings vs. baseline\n(baseline bill - agent bill)", "EUR saved per year")
    grouped_box(axs[1], df, "savings_pct", ["intelligent", "perfect"], scen,
                "Savings relative to the baseline bill", "% of baseline bill saved")
    grouped_box(axs[2], df, "oracle_captured", ["intelligent"], scen,
                "Intelligent agent: share of the oracle's savings achieved\n(1 = as good as perfect, 0 = same as baseline)",
                "(base - intelligent) / (base - perfect)")
    for ax in axs:
        ax.axhline(0, color="k", lw=0.8)
    axs[2].axhline(1, color="gray", ls="--", lw=0.8)
    savefig(fig, out, "fig_savings.png")


def plot_baseline_vs_intelligent(df, scen, out) -> None:
    """Left: one point per run, x = baseline bill, y = intelligent bill (below y = x means intelligent won)
    Right: mean +- std over reps of savings, next to penalty_cost (bill paid in penalised hours)"""
    b = df[df.agent == "baseline"].set_index(["scenario", "rep"]).sort_index()
    i = df[df.agent == "intelligent"].set_index(["scenario", "rep"]).sort_index()
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))

    for s in scen:
        axs[0].scatter(b.loc[s].total_bill, i.loc[s].total_bill, label=s)
    top = max(b.total_bill.max(), i.total_bill.max())
    axs[0].plot([0, top], [0, top], "k--", lw=0.8, label="equal bills (y = x)")
    axs[0].set_xlabel("baseline bill [EUR]")
    axs[0].set_ylabel("intelligent bill [EUR]")
    axs[0].set_title("One point = one run (same environment)\nbelow the line = intelligent is cheaper")
    axs[0].legend()
    axs[0].grid(alpha=0.3)

    g = i.reset_index().groupby("scenario", sort=False)
    x, w = np.arange(len(scen)), 0.38
    axs[1].bar(x - w / 2, g.savings.mean().reindex(scen), w, yerr=g.savings.std().reindex(scen),
               capsize=4, label="net savings vs. baseline")
    axs[1].bar(x + w / 2, g.penalty_cost.mean().reindex(scen), w, yerr=g.penalty_cost.std().reindex(scen),
               capsize=4, label="bill paid in penalised (overdraw) hours")
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(scen)
    axs[1].set_ylabel("EUR per year (mean +- std)")
    axs[1].set_title("Intelligent agent: savings vs. cost of overdraw hours")
    axs[1].legend()
    axs[1].grid(axis="y", alpha=0.3)
    savefig(fig, out, "fig_baseline_vs_intelligent.png")


def plot_failures(df, out) -> None:
    """Mean (over reps) of the number of penalised hours at each hour of day (pen_h0..pen_h23)."""
    pen = df[df.agent == "intelligent"].groupby("scenario", sort=False)[PEN_COLS].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    for s, r in pen.iterrows():
        ax.plot(range(24), r.values, marker="o", label=s)
    ax.set_xlabel("hour of day")
    ax.set_ylabel("penalised hours per run")
    ax.set_title("Intelligent agent: battery overdraw by hour of day")
    ax.legend()
    ax.grid(alpha=0.3)
    savefig(fig, out, "fig_failures.png")


def make_plots(df: pd.DataFrame, out: Path) -> None:
    scen = list(dict.fromkeys(df.scenario))
    plot_bills(df, scen, out)
    plot_savings(df, scen, out)
    plot_baseline_vs_intelligent(df, scen, out)
    plot_failures(df, out)


# 5. DEMO   one short run, detailed timeline
def plot_demo(envs: dict, out: Path) -> None:
    """Panels: 1) price with the intelligent agent's actions, 2) battery level (0-1) of intelligent vs perfect,
    3) consumption, 4) cumulative sum of the hourly bill for every agent. Panels 1-3 show only the last 7 days."""
    e = envs["intelligent"]
    acts, _, _ = e.getHistory()
    price, cons = e.getPrices(), e.getConsumptions()
    end = price.index[-1]
    start = max(price.index[0], end - pd.Timedelta(days=7))

    fig, ax = plt.subplots(4, 1, figsize=(12, 12))

    # price + what the intelligent agent did
    ax[0].step(price.index, price.values, where="post", color="gray", lw=1)
    for label, color, mk in [("charge_battery", "green", "^"), ("power_from_battery", "blue", "v"),
                             ("power_from_battery_penalised", "red", "x")]:
        m = acts == label
        ax[0].scatter(price.index[m], price[m], c=color, marker=mk, s=40, zorder=3, label=label)
    ax[0].set_ylabel("price [EUR/kWh]")
    ax[0].set_title("Intelligent agent: actions over the last 7 days")
    ax[0].legend(loc="upper right")

    # battery level: intelligent vs oracle
    for n in ["intelligent", "perfect"]:
        b = envs[n].getHistory()[1]
        ax[1].step(b.index, b.values, where="post", label=n)
    ax[1].set_ylabel("battery level [0-1]")
    ax[1].legend()

    # consumption
    ax[2].plot(cons.index, cons.values, color="C3")
    ax[2].set_ylabel("consumption [kWh]")
    for x in ax[:3]:
        x.set_xlim(start, end)
        x.grid(alpha=0.3)

    # cumulative bill of all agents
    for n, env in envs.items():
        env.getHistory()[2].cumsum().plot(ax=ax[3], label=n)
    ax[3].set_ylabel("cumulative bill [EUR]")
    ax[3].set_title("Whole demo period")
    ax[3].legend()
    ax[3].grid(alpha=0.3)

    savefig(fig, out, "demo.png")


def demo(a) -> None:
    sc = replace(SCENARIOS[a.scenario], period=a.days * 24)
    envs = {n: run_agent(n, sc, a.seed, a.row)[0] for n in ["baseline", "intelligent", "perfect"]}
    for n, e in envs.items():
        print(f"{n:<12} bill = {e.totalBill:.2f} EUR")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plot_demo(envs, out)
    print(f"Saved {out / 'demo.png'}")


#unit tests
T = Scenario("test", period=24 * 7)   # short scenario for fast tests


def test_reproducible_with_seed():
    a, b, c = T.make_env(1, 0), T.make_env(1, 0), T.make_env(2, 0)
    assert a.consumptions.equals(b.consumptions) and a.prices.equals(b.prices)
    assert not a.consumptions.equals(c.consumptions)      # other seed -> other demand
    assert a.prices.equals(c.prices)                       # prices depend only on row/country
    assert run_agent("intelligent", T, 1, 0)[0].totalBill == run_agent("intelligent", T, 1, 0)[0].totalBill


def test_environment_actions():
    env = T.make_env(1, 0)
    api = EnvironmentAPI(env)
    p, c = env.prices.iloc[0], env.consumptions.iloc[0]
    assert api.act("not_an_action") is False
    assert api.act("power_from_battery") is False          # empty battery -> penalised
    # battery is empty, so the whole demand is the shortfall (and a negative price is clipped to 0)
    assert np.isclose(env.totalBill, c * max(p, 0) * T.missPenalty)

    env = T.make_env(1, 0)
    api = EnvironmentAPI(env)
    p, c = env.prices.iloc[0], env.consumptions.iloc[0]
    assert api.act("charge_battery") is True
    assert np.isclose(env.getBatteryLevel(), T.battery.chargeSpeed)
    assert np.isclose(env.totalBill, p * (c + T.battery.chargeSpeed * T.battery.batteryCapacity))


def test_perfect_agent_matches_environment():
    env = T.make_env(3, 0)
    agent = PerfectAgent(env)
    agent.execute()
    assert np.isclose(agent.getResult(), env.totalBill, rtol=1e-6, atol=1e-6)


def test_perfect_is_never_worse():
    for seed in (1, 2):
        bills = {n: run_agent(n, T, seed, 0)[0].totalBill for n in AGENTS}
        assert bills["perfect"] <= min(bills.values()) + 1e-9, bills


def test_intelligent_agent_valid():
    env, _ = run_agent("intelligent", T, 1, 0)
    acts, _, _ = env.getHistory()
    assert env.isEnd()
    assert set(acts.str.replace("_penalised", "")) <= {"power_from_grid", "charge_battery", "power_from_battery"}
    assert (acts.iloc[:48] == "power_from_grid").all()   # warmup = 2 days in IntelligentAgent, grid only


def test_intelligent_beats_baseline_on_average():
    # statistical, not per-run: a single run may legitimately lose
    sc = Scenario("test60", period=24 * 60)
    cases = [(1, 0), (2, 20000), (3, 40000)]
    base = np.mean([run_agent("baseline", sc, s, r)[0].totalBill for s, r in cases])
    smart = np.mean([run_agent("intelligent", sc, s, r)[0].totalBill for s, r in cases])
    assert smart < base, (smart, base)


def run_tests() -> None:
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
    print("All tests passed.")



def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["test", "demo", "experiment"])
    p.add_argument("--out", default="results")
    p.add_argument("--period", type=int, help="hours to simulate (default: scenario period, 8760)")
    # experiment
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--master-seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-histories", action="store_true", help="don't save the full hourly history of every run")
    # demo
    p.add_argument("--scenario", default="medium", choices=list(SCENARIOS))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--row", type=int, default=0)
    p.add_argument("--days", type=int, default=30)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    commands = {"test": lambda: run_tests(), "demo": lambda: demo(a), "experiment": lambda: experiment(a)}
    commands[a.command]()


if __name__ == "__main__":
    main()