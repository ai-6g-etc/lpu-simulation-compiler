import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from lpu_compiler.compiler import LPUCompiler
from lpu_compiler.frontend.importer import InputModel


def test_end_to_end_with_manual_graph():
    graph = {
        "ops": [
            {"name": "aten::linear", "inputs": ["x", "w1"], "outputs": ["a"], "attrs": {}},
            {"name": "aten::relu", "inputs": ["a"], "outputs": ["b"], "attrs": {}},
            {"name": "aten::linear", "inputs": ["b", "w2"], "outputs": ["y"], "attrs": {}},
        ],
        "outputs": ["y"],
    }
    compiler = LPUCompiler()
    result = compiler.compile(
        InputModel(framework="graph", model=graph),
        model_name="test_graph",
    )
    assert result["schedule"]["total_cycles"] >= 0
    assert "test_graph.groqbin" in result["artifacts"]
    assert "test_graph.manifest.json" in result["artifacts"]


def test_static_scheduler_orders_ops():
    from lpu_compiler.scheduler.static_scheduler import StaticScheduler
    from lpu_compiler.scheduler.cost_model import LPUCostModel

    cost = LPUCostModel({})
    sched = StaticScheduler(cost, {})
    program = {
        "ops": [
            {"op": "lpu.mxm.compute", "inputs": [], "outputs": ["a"], "attrs": {"shape": [320, 320]}},
            {"op": "lpu.vxm.compute", "inputs": ["a"], "outputs": ["b"], "attrs": {"shape": [320]}},
        ]
    }
    schedule = sched.schedule(program)
    a = next(o for o in schedule["ops"] if "a" in o.get("outputs", []))
    b = next(o for o in schedule["ops"] if "b" in o.get("outputs", []))
    assert b["start_cycle"] >= a["end_cycle"]


def test_cost_model_estimates_positive():
    from lpu_compiler.scheduler.cost_model import LPUCostModel

    cm = LPUCostModel({})
    cycles = cm.estimate_cycles({"op": "lpu.mxm.compute", "attrs": {"shape": [320, 320]}}, {})
    assert cycles > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
