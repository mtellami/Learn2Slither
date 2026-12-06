"""Reproduce the submission checkpoints and the model comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections.abc import Iterable
from multiprocessing import get_context
from pathlib import Path
from statistics import median

from .agent import Agent
from .session import Session

TRAIN_SEEDS = (101, 202, 303)
TURN_IN = (1, 10, 100)
CHECKPOINTS = (10_000, 50_000, 200_000)
RANK_SEEDS = range(10_000, 10_200)
HOLDOUT_SEEDS = range(20_000, 20_200)


def evaluate(agent: Agent,
             seeds: Iterable[int]) -> tuple[int, float, float, float, int]:
    """Evaluate an agent and summarize success, length, duration, and caps."""
    results = [Session(agent, seed, learning=False).run() for seed in seeds]
    qualifying = [s.duration for s in results if s.final_length >= 10]
    return (
        len(qualifying),
        median(qualifying) if qualifying else 0,
        median(s.final_length for s in results),
        median(s.duration for s in results),
        sum(s.capped for s in results),
    )


def train(seed: int, models: Path, checkpoints: tuple[int, ...]) -> None:
    """Train one seeded run and save each requested checkpoint."""
    agent = Agent()
    milestones = checkpoints
    if seed == TRAIN_SEEDS[0]:
        milestones = (*TURN_IN, *checkpoints)
    for checkpoint in milestones:
        for index in range(agent.sessions, checkpoint):
            Session(agent, seed, index).run()
        if checkpoint in TURN_IN:
            agent.save(models / f"{checkpoint}sess.json")
        else:
            agent.save(models / f"seed-{seed}-{checkpoint}.json")
        print(f"Seed {seed}: completed {checkpoint:,} sessions", flush=True)


def run(models: Path, jobs: int, training: bool = True) -> None:
    """Train candidates, rank them, and write held-out results."""
    if training:
        with ProcessPoolExecutor(max_workers=jobs,
                                 mp_context=get_context("spawn")) as pool:
            pending = [pool.submit(train, seed, models, CHECKPOINTS)
                       for seed in TRAIN_SEEDS]
            for future in pending:
                future.result()

    candidates = []
    for seed in TRAIN_SEEDS:
        for checkpoint in CHECKPOINTS:
            path = models / f"seed-{seed}-{checkpoint}.json"
            score = evaluate(Agent.load(path), RANK_SEEDS)
            candidates.append((score, seed, checkpoint, path))
    candidates.sort(key=lambda candidate: candidate[0][:4], reverse=True)

    _, seed, checkpoint, path = candidates[0]
    winner = Agent.load(path)
    winner.save(models / "best.json")
    held_out = evaluate(winner, HOLDOUT_SEEDS)
    tables = [
        "# Training results",
        "",
        "All models used α = 0.15, γ = 0.9 and ε = 1.0, decayed by a factor "
        "of 0.995 after each training session to a floor of 0.05.",
        "The 1-, 10-, and 100-session checkpoints came from the run with "
        "seed 101.",
        "",
        "## Selection",
        "",
        "Each candidate played once on each seed from 10000 through 10199 "
        "with learning disabled. A qualifying session finished at length "
        "10 or more. Ranking uses the columns from qualifying sessions "
        "through median duration, in order. An exact tie keeps the first "
        "candidate in seed and checkpoint order.",
        "",
        "| Seed | Training sessions | Qualifying sessions | Median qualifying "
        "duration | Median final length | Median duration | Capped sessions |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for score, run_seed, sessions, _ in candidates:
        count, qualifying, length, duration, capped = score
        qualified_duration = f"{qualifying:g}" if count else "—"
        tables.append(
            f"| {run_seed} | {sessions:,} | {count}/{len(RANK_SEEDS)} "
            f"({count / len(RANK_SEEDS):.1%}) | {qualified_duration} | "
            f"{length:g} | {duration:g} | {capped} |"
        )

    count, qualifying, length, duration, capped = held_out
    qualified_duration = f"{qualifying:g} moves" if count else "unavailable"
    tables.extend([
        "",
        "## Held-out evaluation",
        "",
        f"`best.json` is the {checkpoint:,}-session model from seed {seed}. "
        "It played once on each seed from 20000 through 20199.",
        "",
        f"- Finished at length 10 or more in {count}/{len(HOLDOUT_SEEDS)} "
        f"sessions ({count / len(HOLDOUT_SEEDS):.1%}).",
        f"- Median duration among qualifying sessions was "
        f"{qualified_duration}.",
        f"- Median final length was {length:g}. Median duration across all "
        f"sessions was {duration:g} moves.",
        f"- {capped} sessions reached the 1,000-move cap.",
        "",
    ])
    (models / "RESULTS.md").write_text("\n".join(tables), encoding="utf-8")


def main() -> None:
    """Parse training options and start candidate evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--jobs", type=int, default=len(TRAIN_SEEDS))
    parser.add_argument("--evaluate-only", action="store_true",
                        help="rank checkpoints that have already been trained")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    run(args.models, args.jobs, training=not args.evaluate_only)


if __name__ == "__main__":
    main()
