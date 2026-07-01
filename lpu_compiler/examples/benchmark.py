import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from lpu_compiler.compiler import LPUCompiler
from lpu_compiler.frontend.importer import InputModel


def benchmark_graph(name: str, graph: dict, inputs: dict) -> dict:
    compiler = LPUCompiler()
    t0 = time.perf_counter()
    result = compiler.compile(
        InputModel(framework="graph", model=graph),
        model_name=name,
        simulate=True,
        sample_inputs=inputs,
    )
    compile_time = time.perf_counter() - t0
    return {
        "name": name,
        "compile_time_s": compile_time,
        "schedule_cycles": result["schedule"]["total_cycles"],
        "sim_cycles": result["simulation"].total_cycles,
        "sram_used": result["simulation"].sram_bytes_used,
        "op_count": len(result["schedule"]["ops"]),
    }


def main():
    models = [
        (
            "mlp_784_320_10",
            {
                "ops": [
                    {"name": "aten::linear", "inputs": ["x", "w1", "b1"], "outputs": ["a"], "attrs": {}},
                    {"name": "aten::relu", "inputs": ["a"], "outputs": ["b"], "attrs": {}},
                    {"name": "aten::linear", "inputs": ["b", "w2", "b2"], "outputs": ["y"], "attrs": {}},
                ],
                "inputs": ["x"],
                "outputs": ["y"],
                "shapes": {
                    "x": [1, 784], "w1": [784, 320], "b1": [1, 320],
                    "a": [1, 320], "b": [1, 320],
                    "w2": [320, 10], "b2": [1, 10], "y": [1, 10],
                },
            },
            {
                "x": np.ones((1, 784), dtype=np.float32),
                "w1": np.zeros((784, 320), dtype=np.float32),
                "b1": np.zeros((1, 320), dtype=np.float32),
                "w2": np.zeros((320, 10), dtype=np.float32),
                "b2": np.zeros((1, 10), dtype=np.float32),
            },
        ),
        (
            "tiny_matmul",
            {
                "ops": [
                    {"name": "aten::linear", "inputs": ["x", "w", "b"], "outputs": ["y"], "attrs": {}},
                ],
                "inputs": ["x"],
                "outputs": ["y"],
                "shapes": {"x": [1, 5], "w": [5, 10], "b": [1, 10], "y": [1, 10]},
            },
            {
                "x": np.array([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=np.float32),
                "w": np.ones((5, 10), dtype=np.float32),
                "b": np.zeros((1, 10), dtype=np.float32),
            },
        ),
    ]

    print(f"{'model':20} {'ops':>6} {'sched_cycles':>13} {'sim_cycles':>11} {'sram_B':>10} {'compile_s':>12}")
    for name, graph, inputs in models:
        r = benchmark_graph(name, graph, inputs)
        print(
            f"{r['name']:20} {r['op_count']:6d} {r['schedule_cycles']:13d} "
            f"{r['sim_cycles']:11d} {r['sram_used']:10d} {r['compile_time_s']:12.4f}"
        )


if __name__ == "__main__":
    main()
