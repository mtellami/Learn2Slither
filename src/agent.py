"""Tabular Q-learning and model persistence."""

import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

ZERO_VALUES = (0.0,) * 4
STATE_KEY = re.compile(r"[01]{8}:[01]{4}")


def _number(value):
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("expected a finite number")
    return float(value)


class Agent:
    def __init__(self, alpha=0.15, gamma=0.9, epsilon=1.0):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q = {}
        self.sessions = 0

    def choose(self, state, rng, learn=True):
        if learn and rng.random() < self.epsilon:
            return rng.randrange(4)
        values = self.q.get(state, ZERO_VALUES)
        best = max(values)
        choices = [i for i, value in enumerate(values) if value == best]
        return rng.choice(choices)

    def update(self, state, action, reward, next_state, done):
        values = self.q.get(state)
        if values is None:
            values = self.q[state] = list(ZERO_VALUES)
        future = 0.0 if done else max(self.q.get(next_state, ZERO_VALUES))
        values[action] += self.alpha * (
            reward + self.gamma * future - values[action]
        )

    def finish_session(self):
        self.sessions += 1
        self.epsilon = max(0.05, self.epsilon * 0.995)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": 1,
            "alpha": self.alpha, "gamma": self.gamma, "epsilon": self.epsilon,
            "sessions": self.sessions, "q": self.q,
        }
        temporary_path = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8",
                                    dir=path.parent, delete=False) as output:
                temporary_path = Path(output.name)
                json.dump(data, output, separators=(",", ":"), allow_nan=False)
                output.write("\n")
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or type(data.get("version")) is not int
                or data["version"] != 1):
            raise ValueError("expected a version 1 model")
        alpha, gamma, epsilon = (_number(data.get(key)) for key in
                                 ("alpha", "gamma", "epsilon"))
        if not (0 < alpha <= 1 and 0 <= gamma <= 1 and 0 <= epsilon <= 1):
            raise ValueError("alpha, gamma, and epsilon are out of range")
        sessions, table = data.get("sessions", 0), data.get("q")
        if type(sessions) is not int or sessions < 0:
            raise ValueError("sessions must be a non-negative integer")
        if not isinstance(table, dict):
            raise ValueError("expected a Q-table object")
        agent = cls(alpha, gamma, epsilon)
        for state, values in table.items():
            if (not STATE_KEY.fullmatch(state)
                    or not isinstance(values, list) or len(values) != 4):
                raise ValueError(f"malformed Q-table entry for {state!r}")
            agent.q[state] = [_number(value) for value in values]
        agent.sessions = sessions
        return agent
