# M5A — tactical v2 and continuous self-play

RFC-004 (#15). M1 rules, 494-byte observation, 149 actions and 966-byte replay
storage remain unchanged. New training defaults to architecture v2;
`--arch-version 1` selects v1. Legacy checkpoints without arch_version load
strictly as v1; resume uses the checkpoint architecture.

The v2 shared card encoder receives five colored deficits before gold,
total deficit after gold, affordability and (board only) minimum opponent
deficit / any opponent affordability. Visible reserve features use only
the owner; hidden and empty slots have no tactical features. Noble
deficits use discounts only. Affordability is economic, not action legality.
The global encoder adds 18 proportions from public unknown card candidates,
including unknown opponent reserves; these are not true hidden deck
composition. Each tier uses five bonus proportions and points >= 3
proportion, zero when deck count or candidate count is zero.

## Training and throughput

```sh
RAYON_NUM_THREADS=12 python scripts/train.py --device cuda --bf16 \
  --arch-version 2 --games 1024 --pool-slots 256 --c-scale 0.3 \
  --batch-size 256 --value-weight 0.5 --value-smoothing 0.02 \
  --replay-ratio 1.0 --capacity 200000 --min-lr-ratio 0.1 \
  --iterations 50 --output runs/m5a-v2
```

50 x 1024 attempts is illustrative, not a guaranteed strength target.
Choose optimizer-step LR schedule lengths and Arena interval for the
actual games/iteration. A finite iteration starts G games, with at most
W active slots; as games finish or truncate, refill until G started,
then drain all before optimizer updates. Independent per-game RNG is
seeded by the preallocated game seed; W does not affect individual
game RNG. The new RNG scheme is not the old synchronous wave scheme.
Full-search Bernoulli flags are drawn per decision, including microsteps.
Terminal wins/ties alone supervise value, and cap-truncated games are
discarded. Rust emits compact packed records at completion; transport
policy is float32, vectorized conversion to the original fp16 ring
happens in Python. No new dependency or per-row Python object needed.

Use `--pool-slots 0 --no-double-buffer` for the old synchronous reference;
double buffering is opt-in only with pool-slots=0. Compare same total
games and budget on the 5060, including 128/256/512 slots, first with v1
and then v2. Smaller caps may reduce tail cost; do not drop slow games
to inflate throughput. `mean_player_turns` is sum of completed-game
complete turns / (completed games * players), also reported in Arena.
`mean_leaf_batch` is real evaluated rows / forward calls, `eval_rows`
excludes padding; `padded_rows` is additional artificial work.
`games_per_minute` counts only completed games / selfplay wall time.

Optional `--compile` uses a fixed-size inference-only wrapper with
reduce-overhead; off by default. Padding copies a valid real input,
returns only real rows, and never enters search/replay. Staging buffers
are reusable, writable, pinned on CUDA and use one combined blocking
D2H. Compile errors propagate; no silent fallback. Original model and
optimizer remain checkpoint owners. No CUDA compile or timing claims
from CPU CI; profile compile cold start, steady throughput, memory,
and updated-weight consistency on real GPU before enabling by default.

M4 v1 checkpoint remains evaluable using --eval-only --resume ...,
with the same independent Arena seeds/budgets as v2. L3, 5s and ONNX
are M5B. No strength or speedup guarantee before local validation.
