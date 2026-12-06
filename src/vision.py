"""Interpret the board as four rays and encode a Q-table state."""

from typing import TypeAlias
from typing import cast

from .game import CELLS, DELTA, HEIGHT, WIDTH, Board, Cell

Vision: TypeAlias = tuple[str, str, str, str]


def _ray(head: Cell, delta: Cell) -> list[Cell]:
    """List the visible cells from a head position toward a wall."""
    x, y = head
    dx, dy = delta
    cells = []
    x, y = x + dx, y + dy
    while 0 <= x < WIDTH and 0 <= y < HEIGHT:
        cells.append((x, y))
        x, y = x + dx, y + dy
    return cells


RAYS = {
    head: tuple(_ray(head, delta) for delta in DELTA.values())
    for head in CELLS
}


def observe(board: Board) -> Vision:
    """Return the UP, LEFT, DOWN, RIGHT rays from the head to each wall."""
    visible = dict.fromkeys(board.snake[1:], "S")
    visible.update(dict.fromkeys(board.greens, "G"))
    visible.update(dict.fromkeys(board.reds, "R"))
    cell_at = visible.get
    return cast(
        Vision,
        tuple("".join(cell_at(cell, "0") for cell in ray) + "W"
              for ray in RAYS[board.snake[0]]),
    )


def encode(vision: Vision) -> str:
    """Encode adjacent hazards, adjacent red, and nearest green bearings."""
    adjacent = "".join(ray[0] for ray in vision)
    danger = "".join("1" if cell in "WS" else "0" for cell in adjacent)
    red = "".join("1" if cell == "R" else "0" for cell in adjacent)
    distances = [ray.find("G") for ray in vision]
    nearest = min((distance for distance in distances if distance >= 0),
                  default=len(CELLS))
    bearing = "".join("1" if distance == nearest else "0"
                      for distance in distances)
    return f"{danger}{red}:{bearing}"


def format_cross(vision: Vision) -> str:
    """Format four rays as the terminal vision cross."""
    up, left, down, right = vision
    indent = " " * len(left)
    return "\n".join([
        *(indent + cell for cell in reversed(up)),
        left[::-1] + "H" + right,
        *(indent + cell for cell in down),
    ])
