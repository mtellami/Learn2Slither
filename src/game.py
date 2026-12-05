"""Snake environment and reward rules."""

from dataclasses import dataclass

WIDTH = 10
HEIGHT = 10
ACTIONS = ("UP", "LEFT", "DOWN", "RIGHT")
DELTA = dict(zip(ACTIONS, ((0, -1), (-1, 0), (0, 1), (1, 0))))
CELLS = tuple((x, y) for y in range(HEIGHT) for x in range(WIDTH))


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
    def __init__(self, rng):
        self.rng = rng
        if rng.randrange(2):
            x, y = rng.randrange(WIDTH - 2), rng.randrange(HEIGHT)
            self.snake = [(x + i, y) for i in range(3)]
        else:
            x, y = rng.randrange(WIDTH), rng.randrange(HEIGHT - 2)
            self.snake = [(x, y + i) for i in range(3)]
        if rng.randrange(2):
            self.snake.reverse()
        self.greens = set()
        self.reds = set()
        self._fill_apples()
        self.steps = 0
        self.max_length = len(self.snake)

    def _fill_apples(self):
        occupied = set(self.snake) | self.greens | self.reds
        for apples, count in ((self.greens, 2), (self.reds, 1)):
            while len(apples) < count and len(occupied) < len(CELLS):
                if len(occupied) * 2 < len(CELLS):
                    cell = self.rng.choice(CELLS)
                    while cell in occupied:
                        cell = self.rng.choice(CELLS)
                else:
                    cell = self.rng.choice([c for c in CELLS
                                            if c not in occupied])
                apples.add(cell)
                occupied.add(cell)

    def step(self, action):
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
