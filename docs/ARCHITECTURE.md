# Splendor-Zero Architecture Specification (Frozen v1.0)

> Resolved from `RFC-001` (`#1`) by Gemini (Chief Architect) & GPT (Co-Architect).  
> Target: SOTA AI for classic **Splendor** (90 development cards + 10 nobles, strict official rules).  
> Phase 1: **2-Player** absolute SOTA; state/action/value schemas natively extensible to **2–4 players**.

---

## 1. System Architecture Overview

```text
+-------------------------------------------------------------------+
|  Python Control Plane (PyTorch BF16 / Single-GPU Owner)           |
|  - Set-Attention Transformer (d=192, 4 layers, ~1.5-2M params)    |
|  - Phased Self-Play -> Replay Buffer (compact binary/mmap) -> Opt |
|  - Paired Duplicate Arena & Cluster Bootstrap Evaluation          |
+----------------------------^--------------------------------------+
                             | Contiguous NumPy/Arrow Batch Buffers (GIL-free)
+----------------------------v--------------------------------------+
|  Rust Core Engine (PyO3 + maturin)                                |
|  - WorldState (env/sampler only) + ActorObservation (strict mask) |
|  - Exact Official Rules + Micro-Step State Machine                |
|  - Multi-Game Parallel IS-MCTS (Gumbel AlphaZero + Playout Cap)   |
+-------------------------------------------------------------------+
```

### Hardware & Resource Budgets
- **Local Training:** WSL2 (Ubuntu) + Conda, Intel Core Ultra 9 285H (16 cores), **RTX 5060 8GB VRAM** (Blackwell `sm_120`, CUDA 12.8+, native BF16), **~16GB available RAM**.
- **Inference:** Up to **5.0s wall-clock per complete turn** (GPU primary; ONNX Runtime export in M3 for CPU portability).
- **Memory Guardrails:** Peak VRAM ≤ 6.5GB; Replay Buffer stored as compact binary arrays / mmap ring buffer (no Python object graphs).

---

## 2. Game Rules & Micro-Step MDP

1. **Exact Classic Deck:** Verified official 90 development cards (40 T1, 30 T2, 20 T3) + 10 Nobles.
   - **Deck Automorphism Verification (Mandatory in M0/M1):** Programmatically compute the exact color automorphism group $G \subseteq S_5$ of the verified 90-card + 10-noble dataset. **Only exact verified automorphisms** may be used for color-permutation data augmentation.
2. **Strict Official Rule Semantics:**
   - **Action Phases:** `MainAction` → (if total gems > 10) `DiscardGems` → (if ≥ 2 nobles newly eligible at end of turn) `ChooseNoble`.
   - **DiscardGems:** Includes all **6 gem types** (5 colors + Gold); newly taken gems may be returned. Enumerated canonically (unordered combinations or canonical order) to eliminate permutation duplicates in search.
   - **Card Payment (V1):** Auto-pay colored gems first, Gold for shortfall (encapsulated in a dedicated helper for future optional-payment extensibility without bloating V1 search).
   - **Reveal Timing:** Face-up card replenishment and blind-reserve reveal to the reserving player occur at exact official rule timing (before subsequent discard/noble decisions if applicable).
   - **Noble Visit:** Checked at the **end of every complete turn** (not only after buying). Max 1 noble per turn; if exactly 1 is eligible, auto-claim; if ≥ 2, enter `ChooseNoble`.
   - **Endgame & Tie-Breaker:** Reaching ≥ 15 prestige triggers final round until all seats have equal turns. Highest prestige wins; tie-breaker = fewest purchased development cards; still tied = strict Draw.
3. **Search & MDP Invariants:**
   - Value vector $v \in \mathbb{R}^N$ indexed by **active player seat** (never sign-flipped by search depth).
   - $\gamma = 1.0$; turn counter increments only on full turn commit; 5s inference budget is shared across all micro-steps of a single turn.

---

## 3. Neural Network (V1)

- **Backbone:** Compact **Tokenized Set-Attention Transformer** (`d_model=192`, 4 layers, 6 heads, ~1.5M–2M params, BF16).
  - **Tokens (~25 total):** 12 face-up board card tokens, 3 own reserved card tokens, opponent reserved slots (known card features if publicly reserved; tier + hidden indicator if blind-reserved), 3–5 noble tokens, global bank/deck-counts/round-status token, and $N$ player tokens.
  - Shared MLP encoders for cards and nobles enforce **exact set-permutation invariance**; card/noble policy logits are computed directly from their corresponding output tokens (slot-equivariant).
- **Heads:**
  - `Policy Head`: Phase-aware legal-masked action logits.
  - `Value Head`: $N$-player outcome distribution (2P: Win / Draw / Loss or expected score in $[0, 1]$).
  - `Auxiliary Heads (KataGo-style, low weight ~0.05–0.10)`:
    1. `turns_remaining` (expected turns to game end — sharpens Tempo awareness)
    2. `score_diff` (expected final prestige margin)

---

## 4. Search & Self-Play Algorithm (V1)

- **Strict Imperfect Information:** Network and search only ever receive `ActorObservation` (never opponent blind-reserved card identities or deck order). Root determinization samples unknown cards without replacement per tier conditioned on public history + own private hand + deck counts.
- **Exact-Rule Chance Sampling:** Handled directly inside Rust IS-MCTS without neural dynamics error in V1. Chance outcomes are sampled according to exact conditional probabilities and backed up by expectation (never selected via UCB/Gumbel).
- **Primary Self-Play Search:** **Gumbel AlphaZero** (Gumbel-Top-k + Sequential Halving at root + Completed-Q improved policy target) + **KataGo Playout Cap Randomization** (e.g., 75% fast 16-sim plies for outcome/value, 25% full 128-sim plies for policy + value).
  - Keep `search_mode: "gumbel" | "puct"` configurable in Rust MCTS for clean ablations.
- **Training Loop:** Phased synchronous self-play → compact replay buffer → PyTorch BF16 optimizer step → periodic Arena gate.
- **M3 Inference Upgrades:** Full 5s root-parallel IS-MCTS budget utilization, ONNX Runtime export (GPU + CPU), and optional tactical endgame verifier.

---

## 5. Benchmark & Evaluation Protocol (Arena)

- **Paired Duplicate Matches:** Fixed holdout seeds (initial deck shuffle + noble draw), swapped seats per seed pair, independent agent RNG.
- **Statistical Rigor:** Report W/D/L, score rate, first-player win rate, wall-clock time/turn, and **95% CI via seed-pair cluster bootstrap** (Elo as secondary readability metric).
- **4-Tier Baseline Ladder:**
  - `L0`: Solo turns-to-15 tempo diagnostic.
  - `L1`: Strong Tempo + Blocking Heuristic Bot.
  - `L2`: Pure-search IS-MCTS (budget-matched).
  - `L3`: External open-source baselines (pinned versions, isolated adapters):
    1. `cestpasphoto/alpha-zero-general` (2P pretrained)
    2. `daveksb/spendoo-zero` (2P IS-MCTS/PyTorch Grandmaster candidate)

---

## 6. Milestone Roadmap

- **M0 (GPT + CI):** Verified 90-card/10-noble dataset + automorphism check, Rust/PyO3 + Python project skeleton, lean GitHub Actions CI.
- **M1 (GPT + CI):** Rust strict-rule engine + exhaustive rule tests + Paired Duplicate Arena + L0/L1/L2 baselines.
- **M2 (GPT + CI → Codex 5060):** Set-Attention Transformer + Gumbel AlphaZero/Playout Cap self-play pipeline + L3 external adapters → first full 5060 training run.
- **M3 (GPT + Codex 5060):** SOTA scaling, ablations, 5s inference optimization, tactical endgame verifier, ONNX export & final L3 benchmark proof.
