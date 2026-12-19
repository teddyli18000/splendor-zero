# M7B inference search

Use a frozen checkpoint in a paired Arena match or time complete turns with ONNX.

```sh
python scripts/arena_match.py --agent-a neural --checkpoint-a model.pt --search-a bifv \
  --sims-a 512 --endgame-solver-a --agent-b l1 --pairs 32 --output match.json
python scripts/bench_inference.py model.onnx --onnx --search bifv --seconds 5 --summary-only
```

Deployment uses independent trees and aggregates completed visits and value sums.
BIFV anneals root exploration by completed simulations divided by the per-tree cap.
The network value is the FPU baseline. Final selection uses visits plus 0.1
times mean outcome share. A sampled terminal result only updates search statistics.
The deployment clock reserves time for follow-up decisions and estimates the next
batch cost. A running model call cannot be preempted. Check `overruns` on target hardware.

BIFV considers all legal root actions by default. Gumbel retains the inference
default of 16. Set `--candidate-cap-a` or `--candidate-cap-b` in Arena,
`--candidate-cap` in the benchmark or `candidate_cap` on SplendorAgent.
BIFV caps select the highest prior actions. Gumbel caps apply after adding noise.

## Certificates

Deployment enables the solver by default. In Arena use `--endgame-solver`
for both neural agents, or override each side with `--[no-]endgame-solver-a`
and `--[no-]endgame-solver-b`. The existing endgame-cert flags remain aliases.

Only the last seat can close a game on the third turn from a fresh decision.
The solver first checks immediate wins, including the first seat's worst possible
reply. For a three-turn line it requires a known setup and a guaranteed finisher
that survives any single reply. It allows the opponent every affordable hidden
purchase or refill and discounts all potentially contested nobles. This can
miss wins, for example when the worst scoring reply and a blocking move are
mutually exclusive. An inconclusive search or expired 5 ms budget yields Unknown.

## Profiling

`cargo test --release --manifest-path engine/Cargo.toml dag_profile -- --ignored --nocapture`
measures PUCT over 128 two-player opening seeds with uniform logits and fixed
values, excluding neural inference. Arena JSON reports `dag_telemetry` per side.
The ratio sums non-root hits and divides by total non-root probes across trees.
The neural evaluation cache has separate counters.
