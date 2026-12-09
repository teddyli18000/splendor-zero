# M6A: paired chance, proven endgames, cache, persistent training

## Resume / pause

```sh
python scripts/train.py --device cuda --bf16 --auto-resume --target-iterations 100 \
  --output runs/m5a-v2 --games 1024 --pool-slots 256 --c-scale 0.3
```

Keep the original experiment's flags. In auto mode, the same command always
targets the absolute iteration number. Existing latest.pt is authoritative;
--resume is only the initial seed checkpoint if latest.pt does not exist.
Without either, the newest numbered checkpoint is used for legacy migration.
A legacy checkpoint cannot restore replay that was not saved. Changing
capacity/schema or deleting the referenced file rebuilds replay and warmup.
Use a new output directory for a new experiment. --replay-path remains a
manual-mode option, not compatible with auto-resume.

Ctrl+C (or SIGTERM) requests a graceful pause after the current **complete
iteration**, including optimizer, Arena and checkpoint. It can take the rest
of that iteration; a second interrupt aborts immediately. The latter or a
hard kill loses the uncommitted iteration, not previous committed work.
No partial tree/optimizer-step serialization is attempted. This is deliberately
an iteration-level transaction, not a promise of instantaneous zero-loss kill.

Two alternating mmap snapshots replay.bin/replay-alt.bin are committed via
temporary file + fsync + atomic replacement, then latest.pt is published.
The previous committed generation is mapped copy-on-write so an interrupted
wave cannot corrupt it. Checkpoint includes cursor, size, capacity, schema,
filename, replay read budget/credit, optimizer/scheduler, NumPy and CPU/CUDA
Torch RNG, total updates and best Arena metadata. At capacity 200k each
generation is 193.2 MB (386.4 MB for two, temporarily one extra during save);
one full sequential replay write per iteration and up to 193.2 MB dirty RAM.
Only one process may write an output directory. Numbered/best checkpoints
are still kept, but only latest.pt refers to a guaranteed current replay
generation. No promises for disk failure or power-loss beyond atomic file
replacement. Existing same-directory best metadata remains authoritative
on legacy migration. If interrupted after latest but before best, startup
reconciles it. Same-command CPU smoke compares resumed and uninterrupted
weights/optimizer/LR/RNG/replay exactly.

## Search and inference

--crn (training/arena/bench_inference) enables per-root-edge visit-indexed
world seeds; default off. Each j-th visit to every candidate shares the
same sampled chance world from the actor observation, with a separate
SplitMix64 stream and no stored fixed pool. Independent roots use independent
seeds. Halving budgets, policy target and Gumbel RNG remain unchanged.
Correlation is not a guarantee of lower variance or higher strength.

Deployment defaults to strict 2P final-round solver, observation NN cache
(16k entries), and strict visit-cap early stop. No search N/Q reuse.
Disable independently with --no-endgame, --cache-size 0, --no-early-stop.
Cache key includes exact canonical 494 bytes and 149-byte mask; reset at
new game. Same model only; BF16 batch-shape rounding may differ from eager
uncached inference. Cache counters count deduplicated leaf rows.

The solver returns only a proven unique winner or Unknown. It computes
the actor's deterministic score and purchased-card tie-break after the
complete turn, including at most one noble. Last seat compares exact
terminal rank. First seat uses a superset of possible opponent purchases
(public cards, visible reserves, possible unknown reserves/refills), exact
payment and possible +3 noble. Overapproximation can miss wins, never
certify an action from sampling alone. It never supplies training targets.
--arena-endgame enables in training script evaluation only, --endgame in
arena_l3.py. Other player counts return Unknown. Solver time is included in
deployment's existing soft deadline. Early stopping uses strictly greater
visits than runner-up + all remaining capped simulations, never guessed NPS.
It proves the visit winner cannot change, not that the move is optimal.

```sh
python scripts/bench_inference.py runs/m5a-v2/best.pt --device cuda --bf16 --crn
```

Measure fixed checkpoint, seed pairs, actual wall time and strength locally;
no GPU speedup or Elo claims from CPU CI.
