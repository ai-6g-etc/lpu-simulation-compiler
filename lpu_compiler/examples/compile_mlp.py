import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn

from lpu_compiler.compiler import LPUCompiler
from lpu_compiler.frontend.importer import InputModel


class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 320)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(320, 10)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        return self.fc2(x)


def main():
    model = TinyMLP()
    example_inputs = (torch.randn(1, 784),)
    compiler = LPUCompiler()
    result = compiler.compile(
        InputModel(
            framework="pytorch",
            model=model,
            example_inputs=example_inputs,
            input_shapes=[(1, 784)],
            dynamic_shapes=False,
        ),
        model_name="tiny_mlp",
        simulate=True,
        sample_inputs={"x": np.ones((1, 784), dtype=np.float32)},
    )

    print("=== Frontend MLIR stub ===")
    print(result["frontend"]["mlir"])
    print("=== Schedule summary ===")
    print(f"Total cycles: {result['schedule']['total_cycles']}")
    print(f"SRAM used: {result['schedule']['sram_used']} bytes")
    print("=== Generated artifacts ===")
    for name, content in result["artifacts"].items():
        print(f"{name}: {len(content)} bytes")
    print("=== Simulation result ===")
    sim = result["simulation"]
    print(f"Simulated total cycles: {sim.total_cycles}")
    print(f"Simulated SRAM bytes used: {sim.sram_bytes_used}")
    print(f"Deterministic: {sim.deterministic}")
    print(f"Output keys: {list(sim.outputs.keys())}")


if __name__ == "__main__":
    main()
