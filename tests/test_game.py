import random
import unittest

from src.game import Board, CELLS
from src.vision import encode, format_cross, observe


class BoardTests(unittest.TestCase):
    def setUp(self):
        self.board = Board(random.Random(17))
        self.board.snake = [(2, 2), (2, 3), (2, 4)]
        self.board.greens = {(1, 2), (8, 8)}
        self.board.reds = {(0, 2)}

    def test_seeded_placement(self):
        for seed in range(100):
            with self.subTest(seed=seed):
                first = Board(random.Random(seed))
                second = Board(random.Random(seed))
                self.assertEqual(first.snake, second.snake)
                self.assertEqual(first.greens, second.greens)
                self.assertEqual(first.reds, second.reds)
                self.assertEqual(len(first.snake), 3)
                self.assertEqual(len(first.greens), 2)
                self.assertEqual(len(first.reds), 1)
                occupied = set(first.snake) | first.greens | first.reds
                self.assertEqual(len(occupied), 6)
                self.assertTrue(occupied <= set(CELLS))
                for (x1, y1), (x2, y2) in zip(first.snake, first.snake[1:]):
                    self.assertEqual(abs(x1 - x2) + abs(y1 - y2), 1)

    def test_green_and_red_change_length_and_respawn(self):
        green = self.board.step("LEFT")
        self.assertEqual((green.event, green.reward), ("green", 10))
        self.assertEqual(len(self.board.snake), 4)
        self.assertEqual(len(self.board.greens), 2)
        self.assertTrue(self.board.greens.isdisjoint(self.board.snake))
        self.assertTrue(self.board.greens.isdisjoint(self.board.reds))
        red = self.board.step("LEFT")
        self.assertEqual((red.event, red.reward), ("red", -5))
        self.assertEqual(len(self.board.snake), 3)
        self.assertEqual(self.board.max_length, 4)
        self.assertEqual(len(self.board.reds), 1)
        self.assertTrue(self.board.reds.isdisjoint(self.board.snake))
        self.assertTrue(self.board.reds.isdisjoint(self.board.greens))

    def test_crowded_board_retries_placement_on_later_moves(self):
        # Follow a serpentine path over all 100 cells.
        path = [(x if y % 2 == 0 else 9 - x, y)
                for y in range(10) for x in range(10)]
        self.board.snake = path[2:99]
        self.board.greens = {path[1], path[99]}
        self.board.reds = {path[0]}
        self.board.max_length = len(self.board.snake)
        self.assertEqual(self.board.step("LEFT").event, "green")
        self.assertEqual(len(self.board.greens), 1)
        self.assertEqual(self.board.step("LEFT").event, "red")
        self.assertEqual(len(self.board.greens), 2)
        self.assertEqual(len(self.board.reds), 1)
        self.assertEqual(self.board.step("DOWN").event, "body")
        # Opening a second cell lets the pending red spawn on an empty move.
        self.board.snake = [(5, 5), (5, 6), (5, 7)]
        self.board.greens = {path[10], path[20]}
        self.board.reds.clear()
        self.assertEqual(self.board.step("UP").event, "move")
        self.assertEqual(len(self.board.reds), 1)

    def test_game_over_conditions_including_current_tail(self):
        cases = [
            ([(0, 0), (1, 0), (2, 0)], "UP", "wall"),
            ([(2, 2), (3, 2), (3, 3), (2, 3)], "DOWN", "body"),
            ([(1, 2)], "LEFT", "empty"),
        ]
        self.board.greens = {(7, 7), (8, 8)}
        for snake, action, event in cases:
            with self.subTest(event=event):
                self.board.snake = snake
                result = self.board.step(action)
                self.assertEqual((result.done, result.reward, result.event),
                                 (True, -20, event))


class VisionTests(unittest.TestCase):
    def test_pdf_example_and_off_axis_invariance(self):
        board = Board(random.Random(1))
        board.snake = [(9, 7), (9, 8), (8, 8)]
        board.greens = {(9, 2), (4, 3)}
        board.reds = {(9, 3)}
        vision = observe(board)
        self.assertEqual(vision, ("000RG00W", "000000000W", "S0W", "W"))
        self.assertEqual(format_cross(vision), "\n".join([
            *(" " * 10 + cell for cell in "W00GR000"),
            "W000000000HW", *(" " * 10 + cell for cell in "S0W"),
        ]))
        self.assertEqual(encode(vision), "00110000:1000")
        board.greens = {(9, 2), (1, 8)}
        self.assertEqual(observe(board), vision)

    def test_nearest_green_ties_and_adjacent_red(self):
        self.assertEqual(encode(("0GW", "RW", "SW", "0G0W")),
                         "00100100:1001")
        self.assertEqual(encode(("W", "RW", "SW", "0W")), "10100100:0000")
