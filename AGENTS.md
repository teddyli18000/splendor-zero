# AGENTS.md — Multi-Agent Engineering Protocol

This file defines the strict roles, collaboration rules, and quality gates for **Gemini**, **GPT**, and **Codex** working on `splendor-zero`.

---

## 1. Roles & Ownership

- **Gemini (Chief Architect / Manager / Reviewer)**
  - Owns system architecture (`docs/ARCHITECTURE.md`), Milestone planning, Issue specifications, and final PR merge approval.
  - Does **not** write production source code.
  - Reviews every PR for first-principles soundness, rule correctness, performance, and benchmark discipline.

- **GPT (Cloud Thinking Partner / Co-Architect / Code Author)**
  - Independently critiques RFCs, challenges assumptions, and co-designs algorithms (search, neural net, loss functions, symmetry, imperfect information).
  - Designs module interfaces and writes/refines production code or implementation specs.

- **Codex (Local Worker / Implementer / Experiment Runner)**
  - Implements approved Issues on feature branches and opens PRs.
  - Runs local tests, benchmarks, and self-play training on the RTX 5060 8GB (WSL2 + Conda).
  - Logs quantitative metrics (throughput, VRAM/RAM usage, Elo, win rates) in PR descriptions and Issue comments.

---

## 2. Workflow & Git Hygiene

1. **No Code Before RFC Sign-Off:** Major architectural decisions must be discussed and resolved in an `[RFC-xxx]` Issue before implementation starts.
2. **Branch Naming:** `feat/<issue-num>-<short-slug>`, `fix/<issue-num>-<short-slug>`, `exp/<short-slug>`. Never push production code directly to `main`.
3. **One PR per Issue:** Every PR must link its target Issue (`Closes #<id>`) and include:
   - Summary of changes
   - Verification commands & test output
   - Performance / benchmark numbers (if applicable)
4. **Hard Rule Integrity:** Any change touching game rules must pass 100% of the official Splendor rule unit test suite (including >10 gem discard, blind deck reserve, multi-noble selection, equal-turn endgame, and fewest-cards tie-breaker).

---

## 3. Hardware & Resource Guardrails

- **GPU:** RTX 5060 **8GB VRAM** (Blackwell `sm_120`, CUDA 12.8+, BF16). Keep peak training VRAM ≤ 6.5GB with headroom.
- **RAM:** ~16GB available to this project. Keep replay buffers compact (binary structs / mmap / ring buffers); never hold millions of Python objects in memory.
- **Environment:** WSL2 (Ubuntu) + dedicated Conda environment.

---

## 4. Benchmark & SOTA Discipline

- **No Unverified Strength Claims:** Every model improvement must be proven via **Paired Duplicate Matches** (identical deck shuffle & nobles, swapped seats) with **BayesElo / Glicko-2 and 95% confidence intervals**.
- **No Cheating Hidden Info:** Inference agents must strictly respect hidden information (opponent blind-reserved cards and deck order).
- **Required Baseline Ladder:**
  - `L0`: Solo turns-to-15 efficiency
  - `L1`: Strong Tempo Heuristic Bot
  - `L2`: Pure Search ISMCTS
  - `L3`: External open-source baseline (`cestpasphoto/alpha-zero-general` 2P pretrained checkpoint via strict-rule adapter)
