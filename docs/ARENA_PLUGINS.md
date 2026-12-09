# Paired duplicate Arena plugins

The native M1 engine is the authoritative referee. One board seed per
pair, swapped seats, independent per-game/per-seat policy RNG streams.
No true hidden reserve identities, deck order or board seed is sent to
external agents. The local process boundary is dependency isolation,
not a sandbox: run only trusted code and weights.

## Match

```bash
python scripts/arena_match.py \
  --agent-a neural --checkpoint-a runs/m6b/best.pt --device-a cuda --bf16-a \
  --sims-a 128 --crn-a --c-scale-a 0.3 \
  --agent-b plugin \
  --plugin-cmd-b '/home/user/arkenstone-env/bin/python scripts/plugins/arkenstone_worker.py --arkenstone-repo /home/user/Arkenstone --checkpoint /home/user/Arkenstone/runs/wave-0050.pt --device cuda --simulations 128 --determinization-pool 4' \
  --pairs 32 --seed 950000000 --rng-seed 7 --warmup-pairs 1 \
  --output reports/arkenstone.json --summary-md reports/arkenstone.md
```

Use absolute paths where necessary. Both CUDA processes share available
VRAM: select CPU for one side if needed. The example matches nominal
simulations, not equal wall-clock or equal search work. Upstream API
inspected at CreoEnMi-p/Arkenstone commit
bc290435f1520b21b940b5b56610fc5977ea20f5; actual upstream checkpoint
execution remains a local validation. No external code or weights are
bundled or downloaded by CI.

All agent-specific arguments end in -a/-b:
- neural: checkpoint, sims (128), device (cpu), bf16, crn, c-scale (.5),
  q-norm (none), gumbel-scale (0), endgame-cert (off).
- deploy: checkpoint or onnx, seconds (5), trees (8), sims (2048 per-tree
  maximum), device, bf16 (PyTorch CUDA only), crn, c-scale, q-norm,
  endgame-cert (on). PUCT uses 2*c_scale as Q multiplier (default 1
  preserves legacy behavior); minmax normalizes Q by max(range,.05).
  Gumbel c-scale is different. Soft deadlines, not hard real-time.
  Backend warmup and per-game cache/RNG reset; actual per-turn timing.
- l1: native heuristic; l2: native search with sims (128).
  l0 is the solo diagnostic using L1, so paired l0 uses L1 policy
  and is explicitly identified as such in the report.
- plugin: plugin-cmd via shlex.split, no shell; or repeat
  --plugin-arg-b=VALUE for each argument (including the executable).
  --plugin-timeout bounds each request including startup and shutdown.

A per-pair JSON checkpoint includes provenance, actual games, and
running stats. On interruption, rerun the same command with --resume.
Only fully recorded pairs are reused. Config, checkpoint digests,
plugin handshake, seeds and referee git HEAD must match. A partially
played pair is rerun from its first game. Warmup pairs are repeated for
newly loaded processes on resume, with distinct board seeds and policy
RNG stream; they are never counted. Use a fresh output path for a new
experiment. Use only one writer per output path. Markdown summary
prints at completion and optionally saves to --summary-md.

## Protocol (v1)

UTF-8 JSON lines, stdout exclusively protocol, stderr diagnostics.
Each request except close has exactly one response.

```json
{"op":"init","protocol":1,"obs_size":494,"action_count":149,"cards":[],"nobles":[]}
{"ok":true,"name":"my engine","config":{}}
{"op":"game_start","game_index":0,"seed":123,"seat":1}
{"ok":true}
{"op":"act","obs_b64":"...","mask_b64":"...","rng_seed":456}
{"action":42,"meta":{}}
{"op":"game_end","outcome":[1.0,0.0],"scores":[16,12]}
{"ok":true}
{"op":"close"}
```

Actual init sends full 90-card/10-noble catalog. Card rows are
[tier, bonus, points, costs], noble rows [points, requirements];
colors W/B/G/R/K, costs in that order. game_start.seed is the **policy**
seed, not board seed (which would reveal the deck). Warmup indices
are negative. Reset all game-dependent state at game_start; a stateless
plugin just acknowledges. game_end uses absolute seat order, null
outcome for truncated games. act gets canonical bytes base64-encoded;
return integer legal action, never float/bool. Optional meta must be
an object; last reply available on client, referee statistics do not
depend on plugin telemetry. close ends input and expects zero exit.
Crash, illegal action, invalid JSON or timeout terminates subprocess
and aborts match; no silent fallback or fabricated loss.

Arkenstone worker builds the catalog from init, or optional --cards
and --nobles (both); upstream adapter checks exact signature equality.
Positive simulations use upstream gumbel_search, --endgame-solver
uses upstream HybridAgent mode always with the requested search config;
0 uses raw neural policy. All listed search flags including default
determinization pool 4 are passed through. No modification to upstream
inference. Handshake includes actual git SHA and checkpoint digest.

## Statistics

W/D/L and score rate from A perspective. Seed-pair cluster bootstrap
95% CI; exact sign-permutation p-values from integer A-minus-B pair
score differences, two-sided and both one-sided tails. Elo delta is
400 log10(p/(1-p)) with score probabilities clipped to [1e-6,1-1e-6]
for finite extremes, transformed CI (not a calibrated rating).
Histogram uses the five possible pair scores. If any game is unfinished,
primary score/CI/p-value/Elo are null, not silently computed on selected
finished games; histogram counts only completed pairs. Seat scores,
points, tempo, tie-break wins and action profiles use completed games.
Latency mean/p50/p95/max for each decision and each completed player
turn includes referee step and subprocess communication; unfinished
turns are not counted as completed-turn latency. All microsteps within
a turn are summed. Buy tier from actual card ID; nobles from before/after
claimed membership (includes automatic claims); take_2 includes double
and two distinct, discards count microsteps, not tokens. No extra
inference required for these measurements. Actual GPU performance and
Arkenstone strength are not inferred from the CPU mock tests.
