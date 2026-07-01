from typing import Any, Dict, List, Set, Tuple
import networkx as nx

from .cost_model import LPUCostModel


class StaticScheduler:
    """Cycle-accurate static scheduler for deterministic LPU execution."""

    def __init__(self, cost_model: LPUCostModel, hw_profile: Dict[str, Any]):
        self.cost_model = cost_model
        self.hw_profile = hw_profile
        self.resource_limits = {
            "mxm_units": hw_profile.get("mxm_compute_units", 320),
            "vxm_units": hw_profile.get("vxe_pe_count", 5120),
        }

    def schedule(self, lpu_program: Dict[str, Any]) -> Dict[str, Any]:
        ops = lpu_program["ops"]
        graph = self._build_dependency_graph(ops)
        topo = list(nx.topological_sort(graph))

        schedule = {
            "ops": [],
            "sram_used": 0,
            "total_cycles": 0,
            "unit_usage": {"mxm": {}, "vxm": {}},
        }

        op_by_id = {op.get("id", i): op for i, op in enumerate(ops)}
        for i, op_id in enumerate(topo):
            op = op_by_id[op_id]
            ready = self._ready_time(op, graph, schedule)
            start = self._allocate_resource(op, ready, schedule)
            latency = self.cost_model.estimate_cycles(op, schedule)
            op["start_cycle"] = start
            op["end_cycle"] = start + latency
            op["latency"] = latency
            schedule["ops"].append(op)
            schedule["sram_used"] += self._sram_footprint(op)

        schedule["total_cycles"] = self.cost_model.estimate_program_cycles(
            schedule["ops"], schedule
        )
        return schedule

    def _build_dependency_graph(self, ops: List[Dict[str, Any]]) -> nx.DiGraph:
        g = nx.DiGraph()
        producer: Dict[str, int] = {}
        for i, op in enumerate(ops):
            op["id"] = op.get("id", i)
            g.add_node(op["id"])
            for inp in op.get("inputs", []):
                if inp in producer:
                    g.add_edge(producer[inp], op["id"])
            for out in op.get("outputs", []):
                producer[out] = op["id"]
        return g

    def _ready_time(self, op: Dict[str, Any], graph: nx.DiGraph, schedule: Dict[str, Any]) -> int:
        preds = list(graph.predecessors(op["id"]))
        if not preds:
            return 0
        scheduled = {o["id"]: o for o in schedule["ops"]}
        return max(scheduled[p]["end_cycle"] for p in preds if p in scheduled)

    def _allocate_resource(self, op: Dict[str, Any], ready: int, schedule: Dict[str, Any]) -> int:
        unit = "mxm" if "mxm" in op.get("op", "") else "vxm"
        usage = schedule["unit_usage"].get(unit, {})
        start = ready
        while any(
            start < end and start + op.get("latency", 1) > s
            for s, end in usage.items()
        ):
            start += 1
        usage[start] = start + op.get("latency", 1)
        schedule["unit_usage"][unit] = usage
        return start

    def _sram_footprint(self, op: Dict[str, Any]) -> int:
        shape = op.get("attrs", {}).get("shape", [1])
        import math

        return math.prod(shape) * 2 if shape else 2  # fp16

    def insert_sync_barriers(self, schedule: Dict[str, Any]) -> Dict[str, Any]:
        """Insert HAC/SAC barrier/check ops at pipeline stage boundaries."""
        ops = schedule["ops"]
        if not ops:
            return schedule
        boundaries = sorted({op["end_cycle"] for op in ops})
        sync_ops = []
        counter = 0
        for boundary in boundaries:
            sync_ops.append({
                "op": "lpu.sync.barrier",
                "inputs": [],
                "outputs": [],
                "attrs": {"name": f"stage_{counter}", "hac_counter": boundary},
                "start_cycle": boundary,
                "end_cycle": boundary + 1,
            })
            counter += 1
        schedule["ops"] = sorted(ops + sync_ops, key=lambda o: o["start_cycle"])
        return schedule
