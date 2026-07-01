import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from lpu_compiler.compiler import LPUCompiler
from lpu_compiler.frontend.importer import InputModel
from lpu_compiler.simulator.lpu_simulator import LPUSimulator


def test_simulator_runs_scheduled_program():
    graph = {
        "ops": [
            {"name": "aten::linear", "inputs": ["x", "w1", "b1"], "outputs": ["a"], "attrs": {"shape": [1, 320]}},
            {"name": "aten::relu", "inputs": ["a"], "outputs": ["b"], "attrs": {"shape": [1, 320]}},
            {"name": "aten::linear", "inputs": ["b", "w2", "b2"], "outputs": ["y"], "attrs": {"shape": [1, 10]}},
        ],
        "outputs": ["y"],
    }
    compiler = LPUCompiler()
    result = compiler.compile(
        InputModel(framework="graph", model=graph),
        model_name="sim_graph",
        simulate=True,
        sample_inputs={
            "x": np.ones((1, 320), dtype=np.float32),
            "w1": np.zeros((320, 320), dtype=np.float32),
            "b1": np.zeros((1, 320), dtype=np.float32),
            "w2": np.zeros((320, 10), dtype=np.float32),
            "b2": np.zeros((1, 10), dtype=np.float32),
        },
    )
    sim = result["simulation"]
    assert sim.total_cycles > 0
    assert sim.deterministic
    assert "y" in sim.outputs


def test_simulator_executes_vxm_relu():
    sim = LPUSimulator({})
    schedule = {
        "ops": [
            {
                "op": "lpu.stream.read",
                "inputs": ["x"],
                "outputs": ["x.buf"],
                "attrs": {"channel": "ch_x", "index": 0},
                "start_cycle": 0,
                "latency": 1,
            },
            {
                "op": "lpu.vxm.compute",
                "inputs": ["x.buf"],
                "outputs": ["y"],
                "attrs": {"op": "relu", "shape": [10]},
                "start_cycle": 1,
                "latency": 1,
            },
            {
                "op": "lpu.stream.write",
                "inputs": ["y"],
                "outputs": [],
                "attrs": {"channel": "ch_y", "index": 0},
                "start_cycle": 2,
                "latency": 1,
            },
        ]
    }
    result = sim.run(schedule, {"x": np.array([-1.0, 2.0, -3.0, 4.0])})
    assert result.total_cycles == 3
    np.testing.assert_array_equal(result.outputs["y"], np.array([0.0, 2.0, 0.0, 4.0]))


def test_simulator_auto_allocates_missing_parameters():
    sim = LPUSimulator({})
    schedule = {
        "ops": [
            {
                "op": "lpu.stream.read",
                "inputs": ["x"],
                "outputs": ["x.buf"],
                "attrs": {"channel": "ch_x", "index": 0, "shape": [4]},
                "start_cycle": 0,
                "latency": 1,
            }
        ]
    }
    result = sim.run(schedule, {})
    assert "x.buf" in sim.sram
    np.testing.assert_array_equal(sim.sram["x.buf"], np.zeros(4, dtype=np.float32))


if __name__ == "__main__":
    test_simulator_runs_scheduled_program()
    print("PASS: test_simulator_runs_scheduled_program")
    test_simulator_executes_vxm_relu()
    print("PASS: test_simulator_executes_vxm_relu")
    test_simulator_auto_allocates_missing_parameters()
    print("PASS: test_simulator_auto_allocates_missing_parameters")
    print("All simulator tests passed.")
