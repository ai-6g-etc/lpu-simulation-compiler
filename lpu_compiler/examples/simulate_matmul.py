import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from lpu_compiler.compiler import LPUCompiler
from lpu_compiler.frontend.importer import InputModel


def main():
    graph = {
        "ops": [
            {"name": "aten::linear", "inputs": ["x", "w", "b"], "outputs": ["y"], "attrs": {}},
        ],
        "inputs": ["x"],
        "outputs": ["y"],
        "shapes": {
            "x": [1, 5],
            "w": [5, 10],
            "b": [1, 10],
            "y": [1, 10],
        },
    }
    compiler = LPUCompiler(hw_profile={"mxm_compute_units": 320, "vxe_pe_count": 5120})
    result = compiler.compile(
        InputModel(framework="graph", model=graph),
        model_name="matmul",
        simulate=True,
        sample_inputs={
            "x": np.array([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=np.float32),
            "w": np.ones((5, 10), dtype=np.float32),
            "b": np.zeros((1, 10), dtype=np.float32),
        },
    )

    print("Schedule cycles:", result["schedule"]["total_cycles"])
    print("Simulated cycles:", result["simulation"].total_cycles)
    print("Simulated SRAM bytes:", result["simulation"].sram_bytes_used)
    print("Output y:", result["simulation"].outputs.get("y"))


if __name__ == "__main__":
    main()
