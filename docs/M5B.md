# M5B — deployment and L3 evaluation

## Timed inference

```python
from splendor_zero.inference import SplendorAgent
agent = SplendorAgent.from_checkpoint("runs/m5a-v2/best.pt", device="cuda", bf16=True)
# Or SplendorAgent.from_onnx("model.onnx", provider="CUDAExecutionProvider")
# One agent per game; call reset() at a new game.
agent.warmup(obs, legal_mask)
action = agent.choose(obs, legal_mask)
```

`obs` is the canonical 494-byte actor observation; use true new
observations after every action/chance reveal. The optional 149-byte mask
is checked against native legality. No full WorldState or hidden IDs
are accepted. Main, Discard and Noble share the same monotonic absolute
deadline keyed by complete-turn counter/actor, including elapsed time
between calls. For platform scheduling, pass the actual monotonic
`deadline=perf_counter()+remaining` on the first call (never extends
the existing deadline). Use reset() between games.

Default 5 seconds, 50 ms safety, 8 independent PUCT trees, at most
2048 simulations per tree. Main reserves 10%, Discard reserves 4%
of the turn budget for possible follow-ups; Noble can use the rest.
PUCT is used for interruptible search rather than cutting a fixed-budget
Gumbel halving schedule mid-round. Aggregate completed visits and tie
break by Q sum / prior; if no root evaluation fits, return a legal
native L1 fallback. A single legal action needs no search. Pending
unbacked leaves are ignored. `last` reports real completed simulations,
batches, elapsed, remaining and overrun. This is a cooperative
soft deadline: a running CUDA/ORT call or OS scheduling cannot be
preempted; warmup and latency estimates reduce but do not guarantee
zero overruns. Keep one GPU owner and avoid concurrent calls.

```sh
python scripts/bench_inference.py runs/m5a-v2/best.pt --device cuda --bf16 --seconds 5
```

Plays a complete native game against L1, measures wall time across
all microsteps and environment steps for model turns, reports p95/max,
overruns and actual simulations. CPU tests verify mechanics, not 5060
latency or strength. CI also exports the actual tiny smoke checkpoint and
runs a complete CPU ONNX vs L1 match with a 0.2-second budget, 2 trees
and 4 simulations/tree; it is an integration check, not a hardware benchmark.

## ONNX

```sh
pip install 'onnx>=1.17,<2' 'onnxruntime>=1.20,<2'
python scripts/export_onnx.py runs/m5a-v2/best.pt model.onnx
python scripts/bench_inference.py model.onnx --onnx --seconds 5
```

For CUDA EP install the compatible onnxruntime-gpu distribution instead
of the CPU wheel, with matching CUDA/cuDNN libraries, and pass
--provider CUDAExecutionProvider. Export is FP32 opset 17, uint8
obs/mask, dynamic batch, logits/value outputs, no Torch-specific
checkpoint required by the runtime session. Export checks real
2/3/4P positions at multiple batch sizes on CPU, maximum errors
strictly below 1e-4 and identical masks/argmax. GPU EP performance and
parity remain a local check. The package's nn module currently imports
PyTorch, so this is not yet a torch-free Python installation.

See [L3.md](L3.md) for isolated external-opponent experiments and
the unavailable spendoo-zero pretrained baseline.
