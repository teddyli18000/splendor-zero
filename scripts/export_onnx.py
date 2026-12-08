"""Export a trusted v1/v2 checkpoint and verify CPU ONNX parity."""
import argparse
import json

from splendor_zero.nn.onnx_runtime import load_checkpoint, export_onnx, OnnxRuntime, check_parity, parity_positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    model = load_checkpoint(args.checkpoint)
    export_onnx(model, args.output)
    result = check_parity(model, OnnxRuntime(args.output), parity_positions())
    print(json.dumps(dict(output=args.output, arch_version=model.config.arch_version, max_error=result)))


if __name__ == "__main__":
    main()
