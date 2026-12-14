# M7A — SplendorFormer and dense supervision

M7A uses the existing 494/149 ABI. `--arch-version 4` selects the new
network; legacy defaults and checkpoint loading remain unchanged.
39 tokens, masked tier/group pooling before and inside each layer,
16 scalar domain relations, contextual gates and rank-4 bias, RMSNorm,
Q/K RMS normalization with bounded per-head scale, bias-free QKV and
1.5d FFN (GELU or --activation relu2). Public unseen counts distinguish
candidate pool from actual deck count; no true hidden identities.
Exact shared-gold payment feasibility for visible accessible cards,
fixed-discount take lower bound, conditional two-card payment/discount
synergy, and noble deficits are relaxed static relations, not a
competitive shortest-path solver. Race lower bound uses maximum visible
printed score plus optimistic noble gain per turn, ignoring bank/opponent
constraints. M7C oracle is separate.

Main 15-way winner-subset CE masks unavailable seats and folds expected
winner shares to the unchanged four-way search value. No smoothing or Q
mix for v4. HL-Gauss uses CDF integration, margin -24..24, actor remaining
turns ceil(global_remaining / players), bins 0..32 plus >=33 tail with
representative 48 for diagnostics. Ownership stays four global turns.
Optional dense auxiliary Q uses at most 16 visited roots, sorted by
visits, sqrt-visit weighted soft BCE per row; no feedback into search.
Cert path (default on for v4, --no-endgame-cert to ablate) uses existing
strict observation-only 2P solver, one-hot policy with --cert-weight
.25, actual outcomes, no simulated Q/KL. Fast and cert never supply Q.
Short-value is separate, optional 2P future chosen-action Q shares
(decay .8 across the next six global turns, terminal residual); no
same-turn duplication, no target on missing future estimates. Opponent
head optional: future next clockwise player's main action mapped to
current visible board/reserve pointer or semantic action; class149
unknown/new card, 255 no next turn. No future mask or hidden identity
input. Defaults short/opponent weight 0; Q .1, HL .03, ownership .075.

Native dense transport extends existing ownership wire by 150 bytes;
ring stores fp16 Q with u32 visits, actual action, cert flag, KL,
short and opponent labels, versioned reserved M7C interval fields.
m7-v4 uses replay-m7.bin / replay-m7-alt.bin, no overwriting legacy
generations. Extension version 0 means absent. Optional --surprise
uses .3 uniform + .7 generation-time KL weights (clip(.5+.5KL,.5,2),
fast/cert weight 1); touched-block CDF updates, bounded indexed
sampling, no loss reweighting. --optimizer muon applies five-step
Newton-Schulz to attention/FFN matrices (QKV split), AdamW elsewhere;
default adamw. LR/EMA tuning remains explicit. v4 dense collection
requires native continuous pool (--pool-slots >0), including M7P A/B.
No M7B/M7C algorithms included.

Example (local GPU after CPU CI and review):
```sh
python scripts/train.py --arch-version 4 --d-model 192 --layers 4 --heads 6 \
  --device cuda --bf16 --compile --games 2048 --pool-slots 2048 \
  --double-buffer --async-learner --batch-size 512 --replay-ratio 2 --crn \
  --auto-resume --target-iterations 5 --output runs/m7a-v4
```
Keep same flags for resume. Compare frozen v3/v4 and matched complete
games and wall time; no performance or strength claim from CPU smoke.
Local BF16 capture, 8GB memory guardrail and actual 5060 throughput
are separate gates. Optional switches should be isolated in A/B.
