# M7P — continuous A/B collection and frozen-wave learner

Scope: #31, M7P only. No rule, model architecture, search budget, Gumbel
halving, CRN or checkpoint/replay row ABI changes. M7A/B/C are separate.

## Collection

`--pool-slots N` is the **total** slot count. Without --double-buffer,
there is one continuous pool. With --double-buffer, there are two
continuous pools of ceil(N/2), floor(N/2) (bounded by wave size).
One GPU owner evaluates requests, a single CPU worker accepts the
other pool's response and advances its Rust search using the shared
Rayon pool. No per-root WaveSearch in the training path. --pool-slots 0
still selects the old synchronous reference and its original split.
Default training settings are unchanged; explicitly request 2048 slots.

Each game receives the same predetermined seed regardless of slot count
or partition; global ID = local_id * number_of_pools + pool_index.
Completed records are admitted in increasing game ID in both continuous
paths. This changes replay arrival order versus pre-M7P versions, not
individual game semantics. A wave-bounded reorder buffer handles faster
games; peak held games/bytes are reported. Slow first games may delay
admission, so choose wave size with RAM budget in mind. Replay layout
and previous checkpoint loading are unchanged.

CUDA static buffers hold independent per-pool pinned input and FP32
response storage plus device input storage. Only valid input rows cross
PCIe, tails are padded on device. The GPU owner records CUDA events
around H2D/forward/D2H; D2H event synchronization precedes response byte
copy and host buffer reuse. Python/Rust transport still has bounded copies:
this is **not** zero-copy. --compile uses static compiled forward and an
explicit CUDA Graph per buffer in the A/B path; autocast weight caching
is disabled during capture so in-place weight refresh reaches the graph.
The single-pool training path retains the original LeafEvaluator and its
compiled reduce-overhead mode. The frozen benchmark uses the same static
buffers for both single- and double-pool arms to isolate scheduling. Capture setup is
separate from steady-state timing. Without --compile, A/B uses fixed
CUDA shapes without capture; CPU evaluation is variable batch. No
second GPU inference caller. CPU CI verifies deterministic evaluator
row-by-row trajectories, packed bytes, replay eviction, metrics and
RNG across slot counts, including truncation. GPU arithmetic can vary
with batch shape; no GPU bitwise equivalence claim.

## Optional async learner

`--async-learner` (off by default) requires continuous pools. The actor
has independent frozen weights for the entire wave. The collector
alone owns the replay and its sampling RNG; it copies samples into at
most two outstanding learner batches. Learner owns raw model, EMA,
optimizer, scheduler and its own CUDA stream. It never reads mutable
ring views. Once the ordered wave prefix crosses warmup, its accumulated
rows earn the same replay credit as a completed synchronous wave;
the ReplayBudget is advanced once at the barrier and issued updates
must equal its result. Sampling from the admitted prefix intentionally
differs from sampling the final wave ring in synchronous mode. Credit,
total optimizer steps, scheduler and EMA remain consistent. Training
can block on backpressure; two CUDA streams do not guarantee overlap.
Fresh CE uses the frozen student before that wave's updates, even during
teacher collection. After all CPU/Rust/GPU work joins, copy learner
weights in place into actor storage; save the original raw/EMA/optimizer,
RNG, replay generations and budget as before. No mid-wave checkpoint.
CPU deterministic mode remains exact; async recovery is wave-transaction
consistent, not a promise of bitwise equivalence across GPU schedules.
Same-command resume; do not change async mode mid-run for a controlled
experiment. CUDA graph weight-refresh test is skipped on CPU and must
run locally before marathon training.

## Benchmark / local handoff

First run local CUDA graph regression:
```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=12 python -m pytest -q tests/test_pipeline.py
```
Then frozen v3 matrix (each side warmup + 3 measured waves, same wave
seeds, same per-pool capacity). Monitor real device stats separately:
```sh
mkdir -p reports
nvidia-smi dmon -s pucm -d 1 > reports/m7p-device.log &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
RAYON_NUM_THREADS=12 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/bench_pipeline.py runs/m6b/best.pt --device cuda --bf16 --compile --crn \
  --games 4096 --slots 256 512 1024 --waves 3 --output reports/m7p-frozen.json
```
Use an available fixed v3 checkpoint. dmon support varies under WSL;
report unavailable telemetry rather than inventing readings. Sample
host RAM separately (e.g. /usr/bin/time -v for process peak RSS).
The matrix reports effective rows/s, sims/s (including truncated
games' completed searches), positions/s, padding, Rust and evaluator
wall time, CUDA event H2D/forward/D2H times and allocator high-water
marks; the device memory reading is only at a barrier, not peak.
Overlapped segment times cannot be summed into elapsed time.
Warmup includes compilation, so compare measured waves.

Training comparison with separate outputs, equal total wave games,
architecture/search/ratio/batch/seed; vary only collection and learner:
```sh
python scripts/train.py --device cuda --bf16 --compile --crn --games 2048 \
  --pool-slots 2048 --double-buffer --async-learner --batch-size 512 \
  --auto-resume --target-iterations 4 --arena-every 99 --output runs/m7p-ab-async
```
Repeat without --async-learner and without --double-buffer; compare
training_games_per_minute (collection+updates+weight copy), optimizer
tail, actual wave totals and device/RAM measurements. A/B slots and
learner batch are independent. Adjust LR/EMA in optimizer-step units
when changing learner batch or read ratio; no automatic retuning.
training_seconds/cumulative_training_seconds exclude Arena and
checkpoint writes; those are separate costs. Do not infer chess
strength or a 4x speedup from the CPU tests. Local 5060 performance and
full-card 6.5 GiB guardrail remain to be validated.
