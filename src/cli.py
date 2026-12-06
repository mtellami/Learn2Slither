"""Command line entry point for training and play."""

import argparse
import math
import random
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from .agent import Agent
from .session import Session

if TYPE_CHECKING:
    from .display import Display


def parser() -> argparse.ArgumentParser:
    """Build the parser for training and evaluation options."""
    result = argparse.ArgumentParser(description="Train or play Learn2Slither")
    result.add_argument("-sessions", type=int, default=1)
    result.add_argument("-save")
    result.add_argument("-load")
    result.add_argument("-visual", choices=("on", "off"), default="on")
    result.add_argument("-dontlearn", action="store_true")
    result.add_argument("-step-by-step", action="store_true")
    result.add_argument(
        "-speed", type=float, default=4.0, help="moves per second"
    )
    result.add_argument("-seed", type=int)
    return result


def graphical_display(speed: float, step_by_step: bool) -> Display:
    """Create the Tk display or raise an actionable display error."""
    try:
        import tkinter as tk
        from .display import Display
    except ImportError as exc:
        raise RuntimeError(
            "Tkinter is unavailable. Install it or use " "-visual off."
        ) from exc
    try:
        return Display(speed, step_by_step)
    except tk.TclError as exc:
        raise RuntimeError(
            f"Could not open graphical display: {exc}. " "Use -visual off."
        ) from exc


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested training or evaluation sessions."""
    arguments = parser()
    args = arguments.parse_args(argv)
    if args.sessions < 1:
        arguments.error("-sessions must be positive")
    if not math.isfinite(args.speed) or args.speed <= 0:
        arguments.error("-speed must be finite and positive")
    if args.step_by_step and args.visual == "off":
        arguments.error("-step-by-step requires -visual on")

    try:
        agent = Agent.load(args.load) if args.load else Agent()
    except (OSError, ValueError, RecursionError) as exc:
        print(f"Could not load model {args.load!r}: {exc}", file=sys.stderr)
        return 2

    seed = args.seed
    if seed is None:
        seed = random.SystemRandom().getrandbits(64)
    learning = not args.dontlearn
    start = agent.sessions if learning else 0
    sessions = (
        Session(agent, seed, index, learning)
        for index in range(start, start + args.sessions)
    )
    completed = 0
    capped = 0

    def report_summary(summary: Any) -> None:
        """Print one session's statistics and update run totals."""
        nonlocal completed, capped
        completed += 1
        capped += summary.capped
        status = (
            "Move cap reached"
            if summary.capped
            else f"Game over ({summary.event})"
        )
        print(
            f"Session {completed}: {status}, "
            f"duration = {summary.duration} moves, "
            f"final length = {summary.final_length}, "
            f"peak length = {summary.peak_length}",
            flush=True,
        )

    interrupted = False
    try:
        if args.visual == "on":
            display = graphical_display(args.speed, args.step_by_step)
            display.run(sessions, report_summary)
        else:
            for session in sessions:
                report_summary(session.run())
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupted by user.", file=sys.stderr)
    print(
        f"Completed {completed} sessions. Game overs: {completed - capped}. "
        f"Capped sessions: {capped}."
    )

    if args.save:
        try:
            agent.save(args.save)
        except (OSError, ValueError) as exc:
            print(
                f"Could not save model {args.save!r}: {exc}",
                file=sys.stderr,
            )
            return 2
        print(f"Save learning state in {args.save}")
    return 130 if interrupted else 0
