"""Portable FP32 ONNX inference for the canonical observation/mask ABI."""
from pathlib import Path

import numpy as np

from splendor_zero.engine import GameBatch, OBS_SIZE, ACTION_COUNT


def load_checkpoint(path, device="cpu"):
    import torch
    from splendor_zero.nn import ModelConfig, SetAttention

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = SetAttention(ModelConfig.from_checkpoint(checkpoint["config"]))
    model.load_state_dict(checkpoint.get("ema_model") or checkpoint["model"], strict=True)
    return model.to(device).eval()


def export_onnx(model, path):
    """Export logits/value only, with dynamic batch size and FP32 weights."""
    import torch
    from torch import nn

    class Output(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, obs, mask):
            logits, value, _, _ = self.net(obs, mask)
            return logits, value

    obs, mask = GameBatch(2, [42, 43]).observations()
    wrapper = Output(model.cpu().float().eval()).eval()
    # Legacy exporter cannot lower the fused Transformer fast path.
    fast = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        with torch.no_grad():
            torch.onnx.export(wrapper, (torch.tensor(obs), torch.tensor(mask)), str(path),
                              input_names=["obs", "mask"], output_names=["logits", "value"],
                              dynamic_axes={name: {0: "batch"} for name in
                                            ("obs", "mask", "logits", "value")},
                              opset_version=17, dynamo=False)
    finally:
        torch.backends.mha.set_fastpath_enabled(fast)
    import onnx
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    return Path(path)


class OnnxRuntime:
    def __init__(self, path, provider="CPUExecutionProvider", threads=1):
        import onnxruntime as ort

        if provider not in ort.get_available_providers():
            raise RuntimeError(f"ONNX provider unavailable: {provider}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=[provider])
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"ONNX provider initialization failed: {provider}")

    def __call__(self, obs, mask):
        obs = np.ascontiguousarray(obs, dtype=np.uint8).reshape(-1, OBS_SIZE)
        mask = np.ascontiguousarray(mask, dtype=np.uint8).reshape(-1, ACTION_COUNT)
        logits, value = self.session.run(["logits", "value"], {"obs": obs, "mask": mask})
        return logits, value


def check_parity(model, runtime, positions):
    """Check finite FP32 values, legal masks and exact legal argmax."""
    import torch

    maximum = {"logits": 0.0, "value": 0.0}
    model = model.cpu().eval()
    with torch.inference_mode():
        for obs, mask in positions:
            logits, value, _, _ = model(torch.tensor(obs), torch.tensor(mask))
            actual = runtime(obs, mask)
            expected = (logits.numpy(), value.numpy())
            for name, a, b in zip(maximum, actual, expected):
                if a.shape != b.shape or not np.isfinite(a).all():
                    raise AssertionError(f"invalid ONNX {name}")
                error = float(np.max(np.abs(a-b)))
                maximum[name] = max(maximum[name], error)
                if error >= 1e-4:
                    raise AssertionError(f"ONNX {name} error {error} >= 1e-4")
            np.testing.assert_array_equal(actual[0] == -1e9, ~mask.astype(bool))
            np.testing.assert_array_equal(actual[0].argmax(-1), expected[0].argmax(-1))
    return maximum


def parity_positions():
    """Real reachable mixed-player observations, with distinct dynamic batch sizes."""
    for players in (2, 3, 4):
        game = GameBatch(players, list(range(42, 42 + players)))
        for step in range(5):
            obs, mask = game.observations()
            active = mask.any(-1)
            if active.any():
                yield obs[active], mask[active]
            actions = [game._native.baseline(i, step + 1, 0) if active[i] else 255
                       for i in range(players)]
            game.step(actions)
        obs, mask = game.observations()
        if mask[0].any():
            yield obs[:1], mask[:1]
