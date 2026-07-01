import argparse
import json
import sys
from pathlib import Path

from .compiler import LPUCompiler
from .frontend.importer import InputModel


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compile a model for a GROQ-like LPU target")
    parser.add_argument("--framework", choices=["pytorch", "tensorflow", "onnx", "graph"], required=True)
    parser.add_argument("--model-path", type=Path, help="Path to model file (optional)")
    parser.add_argument("--input-shapes", type=str, help='JSON list of shapes, e.g. "[[1,784]]"')
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--model-name", default="model")
    parser.add_argument("--hw-profile", type=Path, help="JSON hardware profile")
    args = parser.parse_args(argv)

    hw_profile = {}
    if args.hw_profile:
        hw_profile = json.loads(args.hw_profile.read_text())

    input_shapes = json.loads(args.input_shapes) if args.input_shapes else None

    model = None
    if args.framework == "pytorch":
        if not args.model_path:
            raise SystemExit("--model-path is required for PyTorch")
        import torch

        model = torch.load(args.model_path, map_location="cpu")
    elif args.framework == "graph":
        if not args.model_path:
            raise SystemExit("--model-path is required for graph")
        model = json.loads(args.model_path.read_text())

    compiler = LPUCompiler(hw_profile)
    result = compiler.compile(
        InputModel(
            framework=args.framework,
            model=model,
            input_shapes=input_shapes,
            dynamic_shapes=False,
        ),
        model_name=args.model_name,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in result["artifacts"].items():
        path = args.output_dir / name
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content)
        print(f"Wrote {path}")

    print(f"Total cycles: {result['schedule']['total_cycles']}")
    print(f"SRAM used: {result['schedule']['sram_used']} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
