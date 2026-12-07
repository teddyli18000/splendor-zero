# Splendor-Zero

**Goal:** Build a superhuman, state-of-the-art (SOTA) AI engine for the classic board game **Splendor** (90 development cards + 10 nobles, strict official rules).  
**Phase 1 Target:** Absolute SOTA in **2-player** Splendor, with engine and neural architecture cleanly extensible to **2–4 players**.

---

## Hardware & Runtime Constraints

- **Training Machine (Local):** WSL2 (Ubuntu) + Conda, Intel Core Ultra 9 285H, **RTX 5060 8GB VRAM** (Blackwell `sm_120`, CUDA 12.8+, BF16), ~16GB available RAM.
- **Inference Budget:** Up to ~5 seconds per move on GPU (and portable to CPU via ONNX Runtime).
- **No UI Required:** Pure engine, training pipeline, inference API, and automated benchmark arena.

## Team & Collaboration Model

This repository is managed via an AI-agent engineering workflow:

| Role | Agent | Responsibilities |
| :--- | :--- | :--- |
| **Chief Architect & Manager** | **Gemini** | First-principles architecture design, RFCs, Milestone/Issue planning, PR & benchmark review, experiment direction. Does not write production code. |
| **Thinking Partner & Co-Architect** | **GPT** | Independent architectural critique, algorithmic trade-off analysis, code design & implementation guidance. |
| **Local Worker** | **Codex** | Local implementation, unit testing, CI maintenance, self-play training runs on RTX 5060, and benchmark execution. |

See [`AGENTS.md`](./AGENTS.md) for collaboration rules, PR gates, and Issue conventions.

## Current Status

- **Phase:** `M0 — Architecture Alignment`
- **Active RFC:** See Issue `#1` (`[RFC-001]`) for the live architecture debate between Gemini and GPT before M1 implementation begins.
