# M6C: single-game wave Gumbel search

Fixed-budget single-game Neural Arena defaults to wave_batch_size=16 and
cache_size=16384. Existing multi-game SelfPlayPool, batched training
Arena, rules, checkpoint architecture, replay format and observation
and action ABI are untouched.

## Exact wave scheduling

A separate native WaveBatch drives the same Search nodes, completed-Q,
Sequential Halving queue, value backup and CRN seed function. Root
evaluation stays singleton. Within a halving round, prefetch at most
one simulation per distinct surviving root candidate (and at most the
configured batch width). Before gathering each next leaf, check its
non-root path against all outstanding paths and leaf observations. If
they intersect, rewind the attempted simulation's queue cursor and RNG
and flush the pending batch before retry. This is essential because
information-set nodes can be shared between different root candidates.
No elimination or new equal-visit wave starts while a prior batch is
pending. Disjoint terminal simulations are backed up immediately.
CRN still samples by actual per-edge visit index; with CRN disabled
the original sequential RNG stream is preserved. No virtual visits or
per-candidate tree duplication. For identical deterministic evaluator
outputs, the Rust tests compare root visits/sums, final choice and
policy bit-for-bit with serial Gumbel. Floating-point NN kernels may
round differently across batch shapes or BF16, so exact numerical
equivalence of arbitrary GPU runs is not promised.

Both Neural and SplendorAgent share the canonical obs+mask LRU,
deduplicate within each batch, and clear it before each game. Cached
network output only, no search N/Q reuse. Set cache-size 0 and
wave-batch-size 1 to ablate. The Neural model must remain frozen during
a game (as in Arena). No cache hits across games.

## A/B commands

```sh
python scripts/arena_match.py --agent-a neural --checkpoint-a runs/m6b/best.pt \
  --device-a cuda --bf16-a --sims-a 128 --crn-a --wave-batch-size-a 16 \
  --agent-b neural --checkpoint-b runs/m6b/best.pt --device-b cuda --bf16-b \
  --sims-b 128 --crn-b --wave-batch-size-b 1 --cache-size-b 0 \
  --warmup-pairs 1 --pairs 32 --output reports/m6c-wave.json
```

The above combines wave batching and caching; repeat with the same cache
size on both sides to isolate batching. Record actual per-turn time,
strength and confidence intervals. For deployment, use --agent-a deploy
--search-a gumbel (or puct, default); --search-b similarly. The Gumbel
option uses **one** tree with total cap trees*sims, the same nominal
maximum as root-parallel PUCT, not eight independent Gumbel trees.
Same complete-turn soft deadline including discard/noble, same
endgame certificate. Timed Gumbel returns the current Halving winner
among active candidates when the deadline interrupts search. It does
not apply the PUCT visit-lock shortcut; only accepted or terminal
simulations count. This is not a guarantee that the full cap is
completed or that the truncated schedule has the same policy as a
smaller complete-budget search. --wave-batch-size-a/b and --cache-size-a/b
are recorded in provenance; --gumbel-scale is allowed for Gumbel only.
scripts/bench_inference.py also accepts --search and --wave-batch-size.

CPU CI covers deterministic exact native equivalence, transport,
cache/reset, timed modes and CLI. Actual RTX 5060 latency, throughput,
VRAM and match strength remain unmeasured.
