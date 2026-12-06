"""Shared session loop for the CLI, training, and evaluation."""

from dataclasses import dataclass
import random
from collections.abc import Callable
from typing import TYPE_CHECKING

from .game import ACTIONS, Action, Board
from .vision import encode, observe

if TYPE_CHECKING:
    from .agent import Agent

VisionReporter = Callable[[tuple[str, str, str, str], Action], None]

MOVE_CAP = 1000


@dataclass(frozen=True, slots=True)
class Summary:
    """Store duration, lengths, and the reason a session ended."""

    duration: int
    final_length: int
    peak_length: int
    event: str

    @property
    def capped(self) -> bool:
        return self.event == "cap"


class Session:
    """Connect board observations, agent actions, and Q updates."""

    def __init__(
        self, agent: Agent, seed: int, index: int = 0, learning: bool = True
    ) -> None:
        """Initialize a reproducible board and action stream."""
        self.agent = agent
        self.learning = learning
        self.board = Board(random.Random(f"{seed}:{index}:board"))
        self.action_rng = random.Random(f"{seed}:{index}:actions")
        self.vision = observe(self.board)
        self.state = encode(self.vision)
        self.summary: Summary | None = None

    def advance(self, report_action: VisionReporter | None = None) -> None:
        """Apply one action and update the agent or finish the session."""
        index = self.agent.choose(self.state, self.action_rng, self.learning)
        action = ACTIONS[index]
        if report_action is not None:
            report_action(self.vision, action)
        outcome = self.board.step(action)
        capped = self.board.steps >= MOVE_CAP and not outcome.done
        reward = -20 if capped else outcome.reward
        done = outcome.done or capped
        next_state = None
        if not outcome.done and (not capped or self.learning):
            self.vision = observe(self.board)
            next_state = encode(self.vision)
        if self.learning:
            self.agent.update(self.state, index, reward, next_state, done)
        if outcome.done or capped:
            if self.learning:
                self.agent.finish_session()
            self.summary = Summary(
                self.board.steps,
                len(self.board.snake),
                self.board.max_length,
                "cap" if capped else outcome.event,
            )
        else:
            assert next_state is not None
            self.state = next_state

    def run(self) -> Summary:
        """Run until game over or the move limit is reached."""
        while self.summary is None:
            self.advance()
        return self.summary
