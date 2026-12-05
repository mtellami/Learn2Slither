# Learn2Slither

Learn2Slither is a 10×10 Snake game controlled by a tabular Q-learning agent. It uses only the four visible rays from the snake head as the agent state. Python 3 and Tkinter are required for the graphical board. No third-party Python packages are needed to run the game.

## Run

```sh
./snake -sessions 10 -save models/10sess.json -visual off -seed 101
./snake -visual on -load models/100sess.json -sessions 10 -dontlearn -step-by-step
```

Use `-speed 4` to set timed display speed in moves per second, `-seed N` to reproduce a run, and `-save PATH` to export a model. `-load PATH` resumes training. `-dontlearn` evaluates without changing the model. Headless mode skips per-move vision output. Every session ends at game over or after 1,000 moves.

## Models and results

The required 1, 10, and 100 session checkpoints were saved from the same reproducible run. Three independent runs with seeds 101, 202, and 303 trained to 10,000, 50,000, and 200,000 sessions. Their candidates were ranked on seeds 10000–10199. The winner was evaluated on the separate held-out seeds 20000–20199. Results and the exact selection rule are in [models/RESULTS.md](models/RESULTS.md).

To reproduce all training and evaluation:

```sh
python3 -m src.train
```

To re-rank the existing checkpoints:

```sh
python3 -m src.train --evaluate-only
```

For a graphical defense with a chosen model, run the second command above. The button and Space advance one move at a time. Close the window to finish the command.

## Checks

Run `python3 -m unittest discover -s tests -v` and `flake8 src tests snake`.
