# Training results

All models used α = 0.15, γ = 0.9 and ε = 1.0, decayed by a factor of 0.995 after each training session to a floor of 0.05.
The 1-, 10-, and 100-session checkpoints came from the run with seed 101.

## Selection

Each candidate played once on each seed from 10000 through 10199 with learning disabled. A qualifying session finished at length 10 or more. Ranking uses the columns from qualifying sessions through median duration, in order. An exact tie keeps the first candidate in seed and checkpoint order.

| Seed | Training sessions | Qualifying sessions | Median qualifying duration | Median final length | Median duration | Capped sessions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 202 | 200,000 | 185/200 (92.5%) | 133 | 17 | 133 | 16 |
| 303 | 50,000 | 179/200 (89.5%) | 189 | 22 | 193 | 18 |
| 303 | 10,000 | 176/200 (88.0%) | 140.5 | 19 | 149.5 | 28 |
| 101 | 50,000 | 172/200 (86.0%) | 155.5 | 18.5 | 161 | 33 |
| 101 | 200,000 | 170/200 (85.0%) | 164.5 | 17 | 166 | 30 |
| 202 | 10,000 | 169/200 (84.5%) | 123 | 15 | 125.5 | 22 |
| 303 | 200,000 | 161/200 (80.5%) | 134 | 16 | 144 | 36 |
| 101 | 10,000 | 129/200 (64.5%) | 147 | 13 | 179.5 | 75 |
| 202 | 50,000 | 90/200 (45.0%) | 149.5 | 8 | 1000 | 130 |

## Held-out evaluation

`best.json` is the 200,000-session model from seed 202. It played once on each seed from 20000 through 20199.

- Finished at length 10 or more in 187/200 sessions (93.5%).
- Median duration among qualifying sessions was 135 moves.
- Median final length was 19. Median duration across all sessions was 135.5 moves.
- 11 sessions reached the 1,000-move cap.
