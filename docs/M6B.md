# M6B — v3 relational network and ownership supervision

New training defaults to v3, with 192 dimensions, 4 pre-LN GELU layers,
6 heads. CLI --d-model/--layers/--heads allow scaling; checkpoint config
always determines the architecture when resuming. v1/v2 state dictionaries
and inference paths are unchanged.

The 39 tokens comprise the original 34 plus five colors. Color inputs
include bank, per-relative-seat gems/discounts, T2/T3 summed color demand,
maximum single-card cost and board discount supply. Gold is a shared
resource, not another discount color. Native gem_action_counts defines
113 take/discard rows. The structured head combines color scores,
same-color repeats, unordered pair interactions, global action stats and
separate gold projection; blind reserve and pass have separate outputs.
The original card-slot buy/reserve and noble heads remain equivariant.

The shared 39x39 per-head additive relation bias uses directional cost,
bonus and shortfall relations, card bonus -> other card deficit, and
card bonus -> own/opponent noble deficit. Unknown/empty card identities
do not enter relations; nonexistent seats are masked. No Bx39x39xd pair
state. Explicit pre-LN attention with FP32 softmax is exportable;
arbitrary bias can cost more than fused v2 attention. Actual CUDA compile
and throughput must be measured, not presumed zero overhead.

## Ownership
For every completed trajectory, Rust walks actual actions backward
and assigns each board card's first buy/reserve event by ID within
[current complete-turn counter, counter+4), including current action
and subsequent microsteps. Fixed 9 classes: relative buy 0..3, relative
reserve 4..7, still present 8. Noble classes 0..3 (relative claimant)
and 4 unclaimed. Empty slots are 255 ignored labels, inactive seats
masked in logits. Terminal without event means still present/unclaimed;
truncated games are discarded. A reserved card later bought does not
replace the original reserve event. Native pool and sync reference
use the same Rust label function. Labels are supervision only.

v3 replay appends 17 bytes to the original 966-byte row (983 bytes,
schema m6b-replay-983-v2). Existing v1/v2 replay retains its old schema.
M6A two-generation transaction, cursor and warmup semantics are retained.
Ownership loss is CE averaged over valid entities, weight .075.
The two heads run only when explicitly requested by train_step;
normal inference and ONNX never execute them.

## Training
```sh
python scripts/train.py --device cuda --bf16 --auto-resume \
  --target-iterations 100 --output runs/m6b-v3 --games 1024 --pool-slots 256 \
  --d-model 192 --layers 4 --heads 6 --c-scale 0.3 --ema-decay 0.999
```
EMA updates after optimizer steps, defaults .999 for v3, 0 for new legacy
runs. Raw model remains optimizer/self-play owner; Arena, checkpoint
deployment and ONNX use EMA when present. Both states are persisted;
--ema-decay 0 disables it. This costs one additional model's weights in
training, not extra inference passes. It is not a guaranteed Elo gain.

Optional on a **new** v3 run, add
`--teacher-checkpoint runs/m5a-v2/best.pt --teacher-games 1024`.
The first K attempted games (complete waves of at most --games) use
frozen teacher weights, 32/256 simulation caps (configurable
--teacher-fast/--teacher-full), existing full-prob and CRN on.
Only terminal trajectories enter student replay; raw student optimizes
the same losses/read-budget/warmup during these waves, then generates
its own self-play. No endgame one-hot override. K counts attempted games,
not guaranteed completions. Set teacher-games >= warmup-games to train
before switching. Teacher waves count toward target iterations. Teacher
spec/path and progress are checkpointed; keep the teacher file unchanged
until those waves finish. No v1/v2 tensor transplant.
Resume uses the same command and original output; use a new directory
for a new architecture. Missing/incompatible replay rewarms as in M6A.

## Validation
CPU CI tests v1/v2/v3 dynamic-batch FP32 ONNX, invariance, ownership,
new replay schema, EMA and teacher warmup. Full-size RTX 5060 memory,
torch.compile/CUDA graph, strength and latency require local A/B;
use same paired seeds and wall-time as v2. Scale only after profiling
against the 6.5 GiB VRAM guardrail. No 17–21 turn or SOTA guarantee.
