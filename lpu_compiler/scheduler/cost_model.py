from typing import Any, Dict, List, Tuple
import math


class LPUCostModel:
    """Cycle-accurate-ish cost model for LPU scheduling decisions."""

    def __init__(self, hw_profile: Dict[str, Any]):
        self.params = {
            "vxe_pe_count": hw_profile.get("vxe_pe_count", 5120),
            "mxm_compute_units": hw_profile.get("mxm_compute_units", 320),
            "sram_total": hw_profile.get("sram_total", 230 * 1024 * 1024),
            "bandwidth_tb_s": hw_profile.get("bandwidth_tb_s", 80),
            "cycle_per_op": hw_profile.get("cycle_per_op", 1),
            "noc_latency_cycles": hw_profile.get("noc_latency_cycles", 10),
            "clock_ghz": hw_profile.get("clock_ghz", 1.0),
        }

    def estimate_cycles(self, op: Dict[str, Any], schedule: Dict[str, Any]) -> int:
        """Return estimated total cycles for a single LPU operation."""
        compute = self._compute_latency(op)
        memory = self._memory_latency(op, schedule)
        network = self._network_latency(op, schedule)
        return compute + memory + network

    def estimate_program_cycles(self, ops: List[Dict[str, Any]], schedule: Dict[str, Any]) -> int:
        """Return the scheduled end cycle of the last op."""
        if not ops:
            return 0
        return max(op.get("end_cycle", 0) for op in ops)

    def _compute_latency(self, op: Dict[str, Any]) -> int:
        op_type = op.get("op", "")
        shape = op.get("attrs", {}).get("shape", [1])
        elems = math.prod(shape) if shape else 1
        if "mxm" in op_type:
            units = self.params["mxm_compute_units"]
            return max(1, math.ceil(elems / units))
        if "vxm" in op_type:
            lanes = self.params["vxe_pe_count"]
            return max(1, math.ceil(elems / lanes))
        return self.params["cycle_per_op"]

    def _memory_latency(self, op: Dict[str, Any], schedule: Dict[str, Any]) -> int:
        shape = op.get("attrs", {}).get("shape", [1])
        bytes_per_elem = 2  # assume fp16
        bytes_total = math.prod(shape) * bytes_per_elem if shape else bytes_per_elem
        # 80 TB/s => 80,000 GB/s => 80,000,000 MB/s => 80,000,000,000 KB/s ... keep it simple
        bw_bytes_per_cycle = (self.params["bandwidth_tb_s"] * 1e12) / (self.params["clock_ghz"] * 1e9)
        return max(0, math.ceil(bytes_total / bw_bytes_per_cycle))

    def _network_latency(self, op: Dict[str, Any], schedule: Dict[str, Any]) -> int:
        if "net" in op.get("op", ""):
            dests = op.get("attrs", {}).get("destination", [])
            return self.params["noc_latency_cycles"] * max(1, len(dests))
        return 0

    def score_schedule(self, ops: List[Dict[str, Any]], schedule: Dict[str, Any]) -> float:
        """Lower score is better. Combines latency and SRAM pressure."""
        latency = self.estimate_program_cycles(ops, schedule)
        sram_used = schedule.get("sram_used", 0)
        overshoot = max(0, sram_used - self.params["sram_total"])
        return float(latency + overshoot * 1e-6)
