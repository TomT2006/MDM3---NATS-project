import argparse
import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

import simpy


POLICIES = (
    "fcfs",
    "lowest_soc",
    "shortest_time",
    "lowest_soc_aged",
    "shortest_time_aged"
)


@dataclass
class Settings:
    # Four independent queues with two chargers in each
    ports: tuple = ("A", "B", "C", "D")
    chargers_per_port: int = 2
    policy: str = "fcfs"
    age_threshold_min: float = 20
    battery_kwh: float = 100
    charger_power_kw: float = 120
    charge_efficiency: float = 1.0
    target_soc: float = 0.90


def avg(values):
    values = [x for x in values if x is not None]
    return statistics.mean(values) if values else 0.0


def pct(values, percentile):
    data = sorted(values)

    if not data:
        return 0.0

    position = (len(data) - 1) * percentile / 100
    low = int(position)
    high = min(low + 1, len(data) - 1)

    return data[low] + (data[high] - data[low]) * (position - low)


def save_csv(filename, rows):
    if not rows:
        return

    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)

    with filename.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


# Battery charging

def charge_power(soc, maximum_kw):
    # Power starts dropping after 80% SoC
    if soc <= 0.80:
        return maximum_kw

    if soc <= 0.90:
        return maximum_kw * (1 - 0.5 * (soc - 0.80) / 0.10)

    return 0.5 * maximum_kw


def charge_steps(soc, settings):
    # Work out the charging time in 1% SoC steps
    while soc < settings.target_soc - 1e-10:
        next_soc = min(settings.target_soc, soc + 0.01)

        delta_kwh = (next_soc - soc) * settings.battery_kwh

        kw = charge_power(
            (next_soc + soc) / 2,
            settings.charger_power_kw
        )

        duration = 60 * delta_kwh / (
            kw * settings.charge_efficiency
        )

        yield next_soc, delta_kwh, duration

        soc = next_soc


def predicted_minutes(soc, settings):
    return sum(
        duration
        for _, _, duration in charge_steps(soc, settings)
    )


@dataclass
class Aircraft:
    name: str
    port: str
    soc: float


# Charging queue

class ChargerQueue:

    def __init__(self, env, settings):
        self.env = env
        self.s = settings
        self.capacity = settings.chargers_per_port

        self.busy = 0
        self.queue = []
        self.jobs = []
        self.sequence = 0

    def sort_key(self, job):
        policy = self.s.policy
        tie = (job["queued_min"], job["order"])

        # Give older jobs priority if the safeguard is on
        if (
            policy.endswith("_aged")
            and self.env.now - job["queued_min"]
            >= self.s.age_threshold_min
        ):
            return (0, *tie)

        # First come, first served
        if policy == "fcfs":
            return (1, *tie)

        # Lowest battery charge first
        if policy.startswith("lowest_soc"):
            return (1, job["start_soc"], *tie)

        # Shortest charging time first
        return (1, job["estimated_charge_min"], *tie)

    def submit(self, aircraft):
        self.sequence += 1

        job = dict(
            aircraft=aircraft.name,
            port=aircraft.port,
            order=self.sequence,
            queued_min=self.env.now,
            start_soc=aircraft.soc,
            estimated_charge_min=predicted_minutes(
                aircraft.soc, self.s
            ),
            started_min=None,
            ended_min=None,
            wait_min=None,
            energy_added_kwh=0.0,
            status="queued"
        )

        job["_aircraft"] = aircraft

        self.queue.append(job)
        self.jobs.append(job)

        self._pump()

    def _pump(self):
        # Start the next job whenever a charger is free
        while self.busy < self.capacity and self.queue:

            job = min(self.queue, key=self.sort_key)
            self.queue.remove(job)

            job["status"] = "charging"
            job["started_min"] = self.env.now
            job["wait_min"] = self.env.now - job["queued_min"]

            self.busy += 1

            self.env.process(self._serve(job))

    def _serve(self, job):
        aircraft = job["_aircraft"]

        # Let charging finish before freeing the charger
        for _, energy, duration in charge_steps(
            aircraft.soc, self.s
        ):
            yield self.env.timeout(duration)

            aircraft.soc += energy / self.s.battery_kwh
            job["energy_added_kwh"] += energy

        job["ended_min"] = self.env.now

        if aircraft.soc >= self.s.target_soc - 1e-8:
            job["status"] = "completed"
        else:
            job["status"] = "incomplete"

        self.busy -= 1

        self._pump()


# Generate charging requests

def isolated_workload(seed, load, settings, arrival_end=960):

    # Use the same arrivals and starting SoCs for each policy
    rng = random.Random(seed * 104729 + int(load * 1000))

    # Estimate the mean service time to set the arrival rate
    pilot_rng = random.Random(20261112)

    mean_service = avg([
        predicted_minutes(
            pilot_rng.uniform(0.25, 0.60),
            settings
        )
        for _ in range(500)
    ])

    arrival_rate_per_port = (
        load * settings.chargers_per_port / mean_service
    )

    jobs = []

    for port in settings.ports:
        t = 0.0
        index = 0

        while True:
            t += rng.expovariate(arrival_rate_per_port)

            if t >= arrival_end:
                break

            soc = rng.uniform(0.25, 0.60)

            jobs.append(
                (t, port, f"Q{port}{index:04d}", soc)
            )

            index += 1

    return sorted(jobs)


# Run the simulation

def run_isolated(seed, load, policy, settings, arrival_end=960):

    workload = isolated_workload(
        seed, load, settings, arrival_end
    )

    env = simpy.Environment()

    settings = Settings(
        **{**vars(settings), "policy": policy}
    )

    qs = {
        name: ChargerQueue(env, settings)
        for name in settings.ports
    }

    def arrivals():
        for t, name, aircraft_id, soc in workload:

            yield env.timeout(max(0.0, t - env.now))

            qs[name].submit(
                Aircraft(aircraft_id, name, soc)
            )

    env.process(arrivals())

    # Allow enough time for all remaining jobs to finish
    guaranteed_drain = arrival_end + sum(
        predicted_minutes(soc, settings)
        for _, _, _, soc in workload
    ) + 10

    env.run(until=guaranteed_drain)

    all_jobs = [
        j for q in qs.values()
        for j in q.jobs
    ]

    # Check that all charging jobs have finished
    if len(all_jobs) != len(workload) or any(
        j["status"] != "completed" for j in all_jobs
    ):
        raise RuntimeError("Not all charging jobs finished")

    if any(q.busy or q.queue for q in qs.values()):
        raise RuntimeError("Queue did not clear")

    # Check the charging energy balances
    expected_energy = sum(
        (settings.target_soc - soc) * settings.battery_kwh
        for _, _, _, soc in workload
    )

    actual_energy = sum(
        j["energy_added_kwh"] for j in all_jobs
    )

    if abs(expected_energy - actual_energy) > 1e-5:
        raise RuntimeError("Charging energy does not balance")

    waits = [j["wait_min"] for j in all_jobs]

    return dict(
        policy=policy,
        offered_load=load,
        seed=seed,
        jobs=len(all_jobs),
        mean_wait_all_min=avg(waits),
        p95_wait_all_min=pct(waits, 95),
        wait_over_30_pct=(
            100 * sum(w > 30 for w in waits) / len(waits)
            if waits else 0
        )
    )


# Combine the results from each run

def summary_by_scenario(rows, key):
    groups = {}

    for row in rows:
        scenario = (row[key], row["policy"])
        groups.setdefault(scenario, []).append(row)

    result = []

    for (scenario, policy), replicates in sorted(
        groups.items(),
        key=lambda item: (item[0][0], item[0][1]),
        reverse=True
    ):

        aggregated = {
            key: scenario,
            "policy": policy,
            "repeats": len(replicates)
        }

        # Average each metric across all replications
        for name in replicates[0]:
            if (
                name not in (key, "policy", "seed")
                and name not in aggregated
            ):
                aggregated[name] = avg([
                    r[name] for r in replicates
                ])

        result.append(aggregated)

    return result


# Statistical comparisons

def ci95_paired(differences):
    n = len(differences)
    mean = avg(differences)

    if n < 2:
        return mean, None, None, "insufficient_repeats"

    try:
        from scipy.stats import t

        critical = float(t.ppf(0.975, n - 1))
        method = "paired_student_t"

    except ImportError:
        return mean, None, None, "scipy_not_installed"

    delta = (
        critical * statistics.stdev(differences)
        / math.sqrt(n)
    )

    return mean, mean - delta, mean + delta, method


def paired_p_value(differences):

    # Two-sided paired t-test
    if len(differences) < 2:
        return None

    deviation = statistics.stdev(differences)

    if deviation < 1e-12:
        return 1.0 if abs(avg(differences)) < 1e-12 else 0.0

    try:
        from scipy.stats import t

    except ImportError:
        return None

    t_value = (
        abs(avg(differences))
        * math.sqrt(len(differences))
        / deviation
    )

    return float(
        2 * t.sf(t_value, len(differences) - 1)
    )


def paired_results(rows, key, metrics):

    by_case = {
        (r[key], r["seed"], r["policy"]): r
        for r in rows
    }

    comparison = []

    cases = sorted(
        set(r[key] for r in rows),
        reverse=True
    )

    seeds = sorted(set(r["seed"] for r in rows))

    # Compare each policy against FCFS
    for case in cases:
        for policy in POLICIES[1:]:
            for metric in metrics:

                differences = []

                for seed in seeds:
                    a = by_case.get((case, seed, policy))
                    b = by_case.get((case, seed, "fcfs"))

                    if a is not None and b is not None:
                        differences.append(a[metric] - b[metric])

                if differences:

                    delta, low, high, method = ci95_paired(
                        differences
                    )

                    comparison.append(dict(
                        **{key: case},
                        policy=policy,
                        baseline="fcfs",
                        metric=metric,
                        paired_mean_difference=delta,
                        CI95_lower=low,
                        CI95_upper=high,
                        CI_method=method,
                        repeats=len(differences),
                        p_value_unadjusted=paired_p_value(
                            differences
                        ),
                        p_value_holm_per_metric=None
                    ))

    # Holm correction across the tested loads and policies
    for metric in metrics:

        ranked = sorted(
            (
                r for r in comparison
                if r["metric"] == metric
                and r["p_value_unadjusted"] is not None
            ),
            key=lambda r: r["p_value_unadjusted"]
        )

        previous = 0.0
        count = len(ranked)

        for position, row in enumerate(ranked):

            adjusted = min(
                1.0,
                (count - position) * row["p_value_unadjusted"]
            )

            previous = max(previous, adjusted)

            row["p_value_holm_per_metric"] = previous

    return comparison


# Plot the results

def plot_results(rows, filename):
    import matplotlib.pyplot as plt

    labels = {
        "fcfs": "FCFS",
        "lowest_soc": "Lowest SoC",
        "shortest_time": "Shortest time",
        "lowest_soc_aged": "Lowest SoC + safeguard",
        "shortest_time_aged": "Shortest time + safeguard"
    }

    offsets = {
        "fcfs": (24, 14),
        "lowest_soc": (-110, -15),
        "shortest_time": (12, 15),
        "lowest_soc_aged": (34, -22),
        "shortest_time_aged": (-115, -24)
    }

    # Compare the policies at 85% offered load
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for row in rows:

        if not math.isclose(row["offered_load"], 0.85):
            continue

        policy = row["policy"]

        x = row["mean_wait_all_min"]
        y = row["p95_wait_all_min"]

        ax.scatter(x, y)

        ax.annotate(
            f"{labels[policy]}\n({x:.2f}, {y:.2f})",
            (x, y),
            xytext=offsets[policy],
            textcoords="offset points",
            fontsize=8,
            arrowprops=dict(arrowstyle="-", alpha=0.6)
        )

    ax.set_xlabel("Mean aircraft charging wait (min)")
    ax.set_ylabel("Mean within-run 95th percentile (min)")

    ax.margins(x=0.14, y=0.18)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(filename, dpi=200)

    plt.close(fig)


# Run the experiments

def main():

    parser = argparse.ArgumentParser(
        description="eVTOL charging priority comparison"
    )

    parser.add_argument(
        "--loads",
        nargs="+",
        type=float,
        default=[0.65, 0.85, 1.05]
    )

    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="charging_results")
    parser.add_argument("--no-charts", action="store_true")

    args = parser.parse_args()

    if args.repeats < 1 or any(
        load <= 0 for load in args.loads
    ):
        parser.error("Repeats and loads must be positive")

    settings = Settings()
    rows = []

    # Run each policy with the same random seed
    for load in args.loads:

        for index in range(args.repeats):

            seed = args.seed + index

            for policy in POLICIES:

                rows.append(
                    run_isolated(
                        seed,
                        load,
                        policy,
                        settings
                    )
                )

        print(
            f"Offered load {load:.0%}: "
            f"{len(POLICIES) * args.repeats} runs complete"
        )

    output = Path(args.output)

    results = summary_by_scenario(
        rows, "offered_load"
    )

    save_csv(
        output / "isolated_queue_individual_runs.csv",
        rows
    )

    save_csv(
        output / "isolated_queue_comparison_summary.csv",
        results
    )

    # Save the paired statistical comparisons
    save_csv(
        output / "isolated_queue_paired_vs_fcfs.csv",
        paired_results(
            rows,
            "offered_load",
            (
                "mean_wait_all_min",
                "p95_wait_all_min",
                "wait_over_30_pct"
            )
        )
    )

    if not args.no_charts and any(
        math.isclose(load, 0.85) for load in args.loads
    ):
        plot_results(
            results,
            output / "figure_7.png"
        )

    print(f"Results saved to {output.resolve()}")


if __name__ == "__main__":
    main()