"""Snake environment and reward rules."""

from dataclasses import dataclass
from random import Random
from typing import Literal, TypeAlias

WIDTH = 10
HEIGHT = 10
Cell: TypeAlias = tuple[int, int]
Action: TypeAlias = Literal["UP", "LEFT", "DOWN", "RIGHT"]
ACTIONS: tuple[Action, ...] = ("UP", "LEFT", "DOWN", "RIGHT")
DELTA: dict[Action, Cell] = dict(
    zip(ACTIONS, ((0, -1), (-1, 0), (0, 1), (1, 0)))
)
CELLS: tuple[Cell, ...] = tuple(
    (x, y) for y in range(HEIGHT) for x in range(WIDTH)
)


@dataclass(frozen=True, slots=True)
class Result:
    reward: float
    done: bool
    event: str


RESULTS = {
    "wall": Result(-20, True, "wall"),
    "body": Result(-20, True, "body"),
    "empty": Result(-20, True, "empty"),
    "move": Result(-0.05, False, "move"),
    "green": Result(10, False, "green"),
    "red": Result(-5, False, "red"),
}


class Board:
    """Represent the grid, snake, apples, and game transitions."""

    def __init__(self, rng: Random) -> None:
        """Create a seeded board and contiguous length-three snake."""
        self.rng = rng
        self.snake: list[Cell]
        if rng.randrange(2):
            x, y = rng.randrange(WIDTH - 2), rng.randrange(HEIGHT)
            self.snake = [(x + i, y) for i in range(3)]
        else:
            x, y = rng.randrange(WIDTH), rng.randrange(HEIGHT - 2)
            self.snake = [(x, y + i) for i in range(3)]
        if rng.randrange(2):
            self.snake.reverse()
        self.greens: set[Cell] = set()
        self.reds: set[Cell] = set()
        self._fill_apples()
        self.steps = 0
        self.max_length = len(self.snake)

    def _fill_apples(self) -> None:
        """Place missing apples in available unoccupied cells."""
        occupied = set(self.snake) | self.greens | self.reds
        for apples, count in ((self.greens, 2), (self.reds, 1)):
            while len(apples) < count:
                free_cells = [cell for cell in CELLS if cell not in occupied]
                if not free_cells:
                    break
                cell = self.rng.choice(free_cells)
                apples.add(cell)
                occupied.add(cell)

    def step(self, action: Action) -> Result:
        """Apply an action and return its reward and terminal status."""
        dx, dy = DELTA[action]
        hx, hy = self.snake[0]
        target = hx + dx, hy + dy
        self.steps += 1
        if not (0 <= target[0] < WIDTH and 0 <= target[1] < HEIGHT):
            return RESULTS["wall"]
        if target in self.snake:
            return RESULTS["body"]

        self.snake.insert(0, target)
        if target in self.greens:
            self.greens.remove(target)
            self.max_length = max(self.max_length, len(self.snake))
            event = "green"
        else:
            self.snake.pop()
            event = "move"
            if target in self.reds:
                self.reds.remove(target)
                self.snake.pop()
                event = "red" if self.snake else "empty"
        if len(self.greens) < 2 or not self.reds:
            self._fill_apples()
        return RESULTS[event]
