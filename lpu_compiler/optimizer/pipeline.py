from typing import Any, Dict, List
import networkx as nx


class OptimizationPipeline:
    """Graph optimization pass pipeline before LPU lowering."""

    def __init__(self):
        self.passes = [
            self._operator_fusion,
            self._dead_code_elimination,
            self._memory_layout_transform,
            self._communication_fusion,
        ]

    def run(self, graph: Dict[str, Any]) -> Dict[str, Any]:
        for opt in self.passes:
            graph = opt(graph)
        return graph

    def _operator_fusion(self, graph: Dict[str, Any]) -> Dict[str, Any]:
        """Fuse consecutive element-wise ops into single-kernel regions."""
        ops = graph.get("ops", [])
        fused = []
        i = 0
        while i < len(ops):
            op = ops[i]
            if self._is_elementwise(op) and i + 1 < len(ops) and self._is_elementwise(ops[i + 1]):
                next_op = ops[i + 1]
                fused_op = {
                    "name": "lpu.fused",
                    "inputs": op["inputs"],
                    "outputs": next_op["outputs"],
                    "attrs": {"fused_ops": [op["name"], next_op["name"]]},
                }
                fused.append(fused_op)
                i += 2
            else:
                fused.append(op)
                i += 1
        graph["ops"] = fused
        graph.setdefault("passes", []).append("operator_fusion")
        return graph

    def _dead_code_elimination(self, graph: Dict[str, Any]) -> Dict[str, Any]:
        """Remove ops whose outputs are not consumed by graph outputs."""
        outputs = set(graph.get("outputs", []))
        ops = graph.get("ops", [])
        live = set(outputs)
        changed = True
        while changed:
            changed = False
            for op in reversed(ops):
                if any(o in live for o in op.get("outputs", [])):
                    for inp in op.get("inputs", []):
                        if inp not in live:
                            live.add(inp)
                            changed = True
        graph["ops"] = [op for op in ops if any(o in live for o in op.get("outputs", []))]
        graph["passes"].append("dead_code_elimination")
        return graph

    def _memory_layout_transform(self, graph: Dict[str, Any]) -> Dict[str, Any]:
        """Mark major operands for SRAM-friendly layout (NHWC -> native)."""
        for op in graph.get("ops", []):
            op.setdefault("layout", "native")
        graph["passes"].append("memory_layout_transform")
        return graph

    def _communication_fusion(self, graph: Dict[str, Any]) -> Dict[str, Any]:
        """Coalesce adjacent network routes with the same destination."""
        ops = graph.get("ops", [])
        coalesced = []
        prev_route = None
        for op in ops:
            if op["name"] == "lpu.net.route":
                if prev_route and prev_route.get("attrs", {}).get("destination") == op.get("attrs", {}).get("destination"):
                    prev_route["attrs"]["length"] = prev_route["attrs"].get("length", 1) + 1
                    continue
                prev_route = op
                coalesced.append(op)
            else:
                prev_route = None
                coalesced.append(op)
        graph["ops"] = coalesced
        graph["passes"].append("communication_fusion")
        return graph

    @staticmethod
    def _is_elementwise(op: Dict[str, Any]) -> bool:
        elementwise = {"aten::relu", "aten::add", "aten::mul", "aten::sub"}
        return op.get("name", "").startswith("aten::") and op["name"] in elementwise


class LoweringPipeline:
    """Lower the optimized high-level graph into LPU dialect operations."""

    def __init__(self, hw_profile: Dict[str, Any]):
        self.hw_profile = hw_profile

    def lower(self, graph: Dict[str, Any]) -> Dict[str, Any]:
        self.shapes = graph.get("shapes", {})
        lpu_ops = []
        for op in graph.get("ops", []):
            lowered = self._lower_op(op)
            # Attach output shapes to lowered ops where known
            for lop in lowered:
                for out in lop.get("outputs", []):
                    if out in self.shapes:
                        lop.setdefault("attrs", {})["shape"] = list(self.shapes[out])
            lpu_ops.extend(lowered)
        # Insert memory allocations and streams, and rewrite compute inputs to .buf names
        lpu_ops = self._insert_memory_and_streams(lpu_ops)
        lpu_ops = self._rewrite_to_buffered_names(lpu_ops)
        return {
            "dialect": "lpu",
            "ops": lpu_ops,
            "memory_spaces": self._memory_spaces(),
        }

    def _lower_op(self, op: Dict[str, Any]) -> List[Dict[str, Any]]:
        name = op["name"]
        if name.startswith("prim::GetAttr") or name.startswith("prim::Param") or name == "prim::Constant":
            return []
        if "matmul" in name or "mm" in name or name == "aten::linear":
            return [{
                "op": "lpu.mxm.compute",
                "inputs": op["inputs"][:2],
                "outputs": op["outputs"],
                "attrs": {"tile": [320, 320]},
            }]
        if "conv" in name:
            return [{
                "op": "lpu.mxm.compute",
                "inputs": op["inputs"][:2],
                "outputs": op["outputs"],
                "attrs": {"tile": [320, 320], "im2col": True},
            }]
        if name in {"aten::relu", "aten::add", "aten::mul"}:
            return [{
                "op": "lpu.vxm.compute",
                "inputs": op["inputs"],
                "outputs": op["outputs"],
                "attrs": {"op": name.replace("aten::", "")},
            }]
        if name == "lpu.fused":
            return [{
                "op": "lpu.vxm.compute",
                "inputs": op["inputs"],
                "outputs": op["outputs"],
                "attrs": {"op": "fused", "fused_ops": op["attrs"]["fused_ops"]},
            }]
        return [{
            "op": "lpu.generic",
            "inputs": op["inputs"],
            "outputs": op["outputs"],
            "attrs": {"origin": name},
        }]

    def _insert_memory_and_streams(self, ops: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        result = []
        for i, op in enumerate(ops):
            for inp in op.get("inputs", []):
                attrs = {"channel": f"ch_{inp}", "index": 0}
                if inp in self.shapes:
                    attrs["shape"] = list(self.shapes[inp])
                result.append({
                    "op": "lpu.stream.read",
                    "inputs": [inp],
                    "outputs": [f"{inp}.buf"],
                    "attrs": attrs,
                })
            result.append(op)
            for out in op.get("outputs", []):
                attrs = {"channel": f"ch_{out}", "index": 0}
                if out in self.shapes:
                    attrs["shape"] = list(self.shapes[out])
                result.append({
                    "op": "lpu.stream.write",
                    "inputs": [out],
                    "outputs": [],
                    "attrs": attrs,
                })
        return result

    def _rewrite_to_buffered_names(self, ops: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        produced = set()
        for op in ops:
            if op["op"] == "lpu.stream.read":
                produced.add(op["inputs"][0])
        for op in ops:
            if "compute" in op["op"] or "net" in op["op"] or "memory" in op["op"]:
                op["inputs"] = [
                    f"{inp}.buf" if inp in produced else inp
                    for inp in op.get("inputs", [])
                ]
        return ops

    def _memory_spaces(self) -> List[Dict[str, Any]]:
        return [
            {"name": "sram_l1", "size": 4 * 1024 * 1024, "latency_cycles": 1, "kind": "fast"},
            {"name": "sram_buffer", "size": 8 * 1024 * 1024, "latency_cycles": 2, "kind": "bulk"},
            {"name": "sram_global", "size": 230 * 1024 * 1024, "latency_cycles": 4, "kind": "global"},
        ]
