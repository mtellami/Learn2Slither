from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.agent import Agent
from src.cli import main
from src.session import Session

STATE = "01000000:0001"
FUTURE = "00010000:0010"


class AgentTests(unittest.TestCase):
    def test_q_updates_and_terminal_zero_bootstrap(self):
        agent = Agent(alpha=0.5, gamma=0.5)
        agent.q[FUTURE] = [2, 4, 6, 8]
        agent.update(STATE, 2, 10, FUTURE, False)
        self.assertEqual(agent.q[STATE][2], 7)
        agent.update(STATE, 2, -20, FUTURE, True)
        self.assertEqual(agent.q[STATE][2], -6.5)

    def test_round_trip_and_resume_match_uninterrupted_training(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            expected = Agent()
            for index in range(20):
                Session(expected, 101, index).run()
            agent = Agent()
            for index in range(10):
                Session(agent, 101, index).run()
            agent.save(path)
            self.assertNotIn("version", json.loads(path.read_text()))
            resumed = Agent.load(path)
            self.assertEqual(resumed.sessions, agent.sessions)
            self.assertEqual(resumed.epsilon, agent.epsilon)
            self.assertEqual(resumed.q, agent.q)
            with redirect_stdout(StringIO()):
                self.assertEqual(main([
                    "-visual", "off", "-sessions", "10", "-seed", "101",
                    "-load", str(path), "-save", str(path),
                ]), 0)
            actual = Agent.load(path)
            self.assertEqual(actual.sessions, expected.sessions)
            self.assertEqual(actual.epsilon, expected.epsilon)
            self.assertEqual(actual.q, expected.q)

    def test_invalid_models_return_actionable_error(self):
        good = {"alpha": 0.15, "gamma": 0.9, "epsilon": 0.05,
                "sessions": 5, "q": {STATE: [0, 1, 2, 3]}}
        invalid = [
            [],
            {**good, "epsilon": 1.1},
            {**good, "alpha": "0.15"},
            {**good, "sessions": 1.5},
            {**good, "q": {STATE: [0, 1]}},
            {**good, "q": {STATE: [0, 1, 2, float("nan")]}},
            {**good, "q": {"garbage": [0, 1, 2, 3]}},
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.json"
            for data in [None, "{", *(json.dumps(item) for item in invalid)]:
                with self.subTest(data=data):
                    if data is not None:
                        path.write_text(data, encoding="utf-8")
                    with redirect_stderr(StringIO()) as error:
                        status = main(["-visual", "off", "-load", str(path)])
                    self.assertEqual(status, 2)
                    self.assertIn(f"Could not load model {str(path)!r}",
                                  error.getvalue())

    def test_ctrl_c_is_handled_and_requested_progress_is_saved(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "interrupted.json"
            with patch("src.cli.Session.run", side_effect=KeyboardInterrupt):
                with redirect_stdout(StringIO()), redirect_stderr(
                    StringIO()
                ) as error:
                    status = main([
                        "-visual", "off", "-sessions", "2", "-seed", "101",
                        "-save", str(path),
                    ])
            self.assertEqual(status, 130)
            self.assertIn("Interrupted by user.", error.getvalue())
            self.assertEqual(Agent.load(path).sessions, 0)

    def test_ctrl_c_from_gui_is_handled_without_traceback(self):
        display = unittest.mock.Mock()
        display.run.side_effect = KeyboardInterrupt
        with patch("src.cli.graphical_display", return_value=display):
            with redirect_stdout(StringIO()), redirect_stderr(
                StringIO()
            ) as error:
                status = main([
                    "-visual", "on", "-sessions", "1", "-seed", "101"
                ])
        self.assertEqual(status, 130)
        self.assertIn("Interrupted by user.", error.getvalue())
        self.assertNotIn("Traceback", error.getvalue())

    def test_dontlearn_greedy_ties_and_model_immutability(self):
        agent = Agent()
        agent.q[STATE] = [3, 0, -1, 3]
        first, second = random.Random(7), random.Random(7)
        choices = [agent.choose(STATE, first, False) for _ in range(20)]
        self.assertEqual(
            choices,
            [agent.choose(STATE, second, False) for _ in range(20)],
        )
        self.assertEqual(set(choices), {0, 3})
        with TemporaryDirectory() as folder:
            original = Path(folder) / "original.json"
            evaluated = Path(folder) / "evaluated.json"
            agent.save(original)
            with redirect_stdout(StringIO()) as output:
                status = main([
                    "-visual", "off", "-sessions", "10", "-dontlearn",
                    "-seed", "101", "-load", str(original),
                    "-save", str(evaluated),
                ])
            self.assertEqual(status, 0)
            self.assertNotIn("Action:", output.getvalue())
            self.assertEqual(json.loads(original.read_text()),
                             json.loads(evaluated.read_text()))


class SessionTests(unittest.TestCase):
    def test_peak_and_final_lengths_at_cap(self):
        agent = Agent()
        session = Session(agent, 101, learning=False)
        session.board.snake = [(2, 2), (3, 2), (4, 2)]
        session.board.reds = {(1, 2)}
        session.board.greens = {(7, 7), (8, 8)}
        with patch.object(agent, "choose", return_value=1):
            with patch("src.session.MOVE_CAP", 1):
                summary = session.run()
        self.assertTrue(summary.capped)
        self.assertEqual((summary.duration, summary.final_length,
                          summary.peak_length), (1, 2, 3))

    def test_cap_is_reported_separately_from_terminal_move_on_limit(self):
        with patch("src.session.MOVE_CAP", 1):
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(main([
                    "-visual", "off", "-seed", "101", "-sessions", "10",
                ]), 0)
        report = output.getvalue()
        self.assertIn("Move cap reached", report)
        self.assertIn("Game over", report)
        self.assertIn("Game overs: 3. Capped sessions: 7.", report)
