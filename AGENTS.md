# AGENTS.md — Multi-Agent Engineering Protocol

This file defines the strict roles, collaboration rules, and quality gates for **Gemini**, **GPT**, and **Codex** working on `splendor-zero`.

---

## 1. Roles & Ownership

- **Gemini (Chief Architect / Manager / Reviewer)**
  - Owns system architecture (`docs/ARCHITECTURE.md`), Milestone planning, Issue specifications, and final PR merge approval.
  - Does **not** write production source code.
  - Reviews every PR for first-principles soundness, rule correctness, performance, and benchmark discipline.

- **GPT (Cloud Thinking Partner / Co-Architect / Primary Code Author)**
  - Co-designs algorithms and **writes production code, tests, and GitHub Actions CI** via feature branches and Pull Requests.
  - Validates builds, unit tests, and lightweight smoke checks using GitHub Actions CI (keep CI lean and respectful of public repo Actions quotas).

- **Codex (Local GPU Runner — Summoned Only When Ready)**
  - **Do NOT summon Codex for routine coding, refactoring, or unit testing.**
  - Reserved strictly for local WSL2 + RTX 5060 8GB execution once code is reviewed, merged, and green in CI (heavy self-play training runs, GPU throughput profiling, and full Arena benchmarks).

---

## 2. Workflow & Git Hygiene

1. **Frozen Architecture:** Implementation follows [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md). Any major deviation requires a brief RFC comment and Gemini sign-off.
2. **Branch Naming:** `feat/<issue-num>-<short-slug>`, `fix/<issue-num>-<short-slug>`, `exp/<short-slug>`. Never push production code directly to `main`.
3. **One PR per Issue:** Every PR must link its target Issue (`Closes #<id>`), pass CI, and include:
   - Summary of changes
   - Verification commands & test output
   - Performance / benchmark numbers (if applicable)
4. **CI Discipline:** Keep GitHub Actions workflows fast and lean (cache Cargo/pip, run only unit tests + lint + tiny smoke tests; never run long training loops in CI).
5. **Hard Rule Integrity:** Any change touching game rules must pass 100% of the official Splendor rule unit test suite (including >10 gem discard with Gold, blind deck reserve, end-of-every-turn noble check & multi-noble selection, equal-turn endgame, and fewest-cards tie-breaker).

---

## 3. Hardware & Resource Guardrails

- **GPU:** RTX 5060 **8GB VRAM** (Blackwell `sm_120`, CUDA 12.8+, BF16). Keep peak training VRAM ≤ 6.5GB with headroom.
- **RAM:** ~16GB available to this project. Keep replay buffers compact (binary structs / mmap / ring buffers); never hold millions of Python objects in memory.
- **Environment:** WSL2 (Ubuntu) + dedicated Conda environment.

---

## 4. Benchmark & SOTA Discipline

- **No Unverified Strength Claims:** Every model improvement must be proven via **Paired Duplicate Matches** (identical deck shuffle & nobles, swapped seats) with **seed-pair cluster bootstrap 95% CI** (Elo as secondary readability metric).
- **No Cheating Hidden Info:** Inference and training agents must strictly receive `ActorObservation` (never opponent blind-reserved cards or deck order).
- **Required Baseline Ladder:**
  - `L0`: Solo turns-to-15 tempo diagnostic
  - `L1`: Strong Tempo + Blocking Heuristic Bot
  - `L2`: Pure-search IS-MCTS (budget-matched)
  - `L3`: External open-source baselines (`cestpasphoto/alpha-zero-general` and `daveksb/spendoo-zero`, pinned versions via strict-rule adapters)
