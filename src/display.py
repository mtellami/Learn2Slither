"""Tkinter board and terminal vision display."""

import tkinter as tk
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from .game import HEIGHT, WIDTH, Action, Board
from .session import Session, Summary
from .vision import Vision, format_cross

CELL_SIZE = 128


def show_vision(vision: Vision, action: Action) -> None:
    """Print the four-ray vision cross and selected action."""
    print(f"State:\n{format_cross(vision)}\nAction: {action}", flush=True)


class Display:
    """Draw the board and schedule timed or manually stepped moves."""

    def __init__(self, speed: float, step_by_step: bool) -> None:
        """Create the board window and configure its move controls."""
        self.root = tk.Tk()
        self.root.title("Learn2Slither")
        self.canvas = tk.Canvas(self.root, width=WIDTH * CELL_SIZE,
                                height=HEIGHT * CELL_SIZE,
                                highlightthickness=0)
        self.canvas.pack()
        self.step_by_step = step_by_step
        self.delay = max(1, int(min(1000 / speed, 2**31 - 1)))
        self.ready = False
        self.space_down = False
        self.space_release_id: str | None = None
        self.session: Session | None = None
        self.sessions: Iterator[Session] = iter(())
        self.report_summary: Callable[[Summary], None] = lambda _summary: None
        if step_by_step:
            self.button = tk.Button(self.root, text="Next move (Space)",
                                    command=self.advance)
            self.button.pack(pady=6)
            for widget in (self.root, self.button):
                widget.bind("<KeyPress-space>", self.space_press)
                widget.bind("<KeyRelease-space>", self.space_release)
            self.root.bind("<FocusOut>", self.space_release)
        self.root.protocol("WM_DELETE_WINDOW", self.root.quit)

    def render(self, board: Board) -> None:
        """Redraw all board cells from the current game state."""
        self.canvas.delete("all")
        for y in range(HEIGHT):
            for x in range(WIDTH):
                cell = x, y
                color = "#f2f3f5"
                if cell in board.greens:
                    color = "#18b84b"
                elif cell in board.reds:
                    color = "#e33b45"
                elif board.snake and cell == board.snake[0]:
                    color = "#184b89"
                elif cell in board.snake:
                    color = "#2878d0"
                left, top = x * CELL_SIZE, y * CELL_SIZE
                self.canvas.create_rectangle(
                    left, top, left + CELL_SIZE, top + CELL_SIZE,
                    fill=color, outline="#9ba3ad"
                )

    def space_press(self, _event: Any) -> str:
        """Advance once for a fresh Space key press."""
        if self.space_release_id is not None:
            self.root.after_cancel(self.space_release_id)
            self.space_release_id = None
        if not self.space_down:
            self.space_down = True
            self.advance()
        return "break"

    def space_release(self, _event: Any) -> str:
        """Schedule resetting the Space key state after release."""
        if self.space_release_id is None:
            self.space_release_id = self.root.after_idle(self.reset_space)
        return "break"

    def reset_space(self) -> None:
        """Allow the next Space press to advance another move."""
        self.space_down = False
        self.space_release_id = None

    def start_session(self) -> None:
        """Display the next session or end the Tk event loop."""
        session = next(self.sessions, None)
        if session is None:
            self.root.quit()
            return
        self.session = session
        self.render(session.board)
        self.ready = True
        if self.step_by_step:
            self.button.config(state="normal")
        else:
            self.root.after(self.delay, self.advance)

    def advance(self) -> None:
        """Apply one move, redraw the board, and schedule follow-up."""
        session = self.session
        if not self.ready or session is None:
            return
        session.advance(show_vision)
        self.render(session.board)
        if session.summary is not None:
            self.ready = False
            self.report_summary(session.summary)
            if self.step_by_step:
                self.button.config(state="disabled")
            delay = 250 if self.step_by_step else self.delay
            self.root.after(delay, self.start_session)
        elif not self.step_by_step:
            self.root.after(self.delay, self.advance)

    def run(self, sessions: Iterable[Session],
            report_summary: Callable[[Summary], None]) -> None:
        """Run the Tk event loop for the supplied sessions."""
        self.sessions = iter(sessions)
        self.report_summary = report_summary
        try:
            self.start_session()
            self.root.mainloop()
        finally:
            self.root.destroy()
