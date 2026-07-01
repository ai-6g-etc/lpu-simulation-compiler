import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class SimulationResult:
    total_cycles: int
    sram_bytes_used: int
    outputs: Dict[str, Any]
    per_op_trace: List[Dict[str, Any]]
    deterministic: bool = True


class LPUSimulator:
    """Cycle-approximate simulator for GROQ-like LPU binary programs.

    The simulator interprets the schedule JSON (or binary disassembly) and models:
      - Stream channels as named FIFOs of tensors
      - Hierarchical SRAM as named memory spaces
      - MXM/VXM compute units with throughput limits
      - NoC routing between virtual TSP clusters
      - HAC/SAC barrier/check synchronization

    Simulation assumptions and limits (no real LPU or GPU required):
      - Compute is performed with NumPy; only functional correctness is verified.
      - Missing inputs/weights are auto-allocated as zero tensors when shapes are known.
      - Memory bandwidth and unit contention are modeled via the static schedule,
        not via cycle-by-cycle resource arbitration.
      - Barriers are checked but do not stall; the schedule already enforces order.
    """

    def __init__(self, hw_profile: Optional[Dict[str, Any]] = None):
        self.hw_profile = hw_profile or {
            "vxe_pe_count": 5120,
            "mxm_compute_units": 320,
            "sram_total": 230 * 1024 * 1024,
            "bandwidth_tb_s": 80,
        }
        self.cycle: int = 0
        self.sram: Dict[str, np.ndarray] = {}
        self.channels: Dict[str, List[np.ndarray]] = {}
        self.barriers: Dict[str, int] = {}
        self.outputs: Dict[str, np.ndarray] = {}
        self.op_trace: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self.cycle = 0
        self.sram.clear()
        self.channels.clear()
        self.barriers.clear()
        self.outputs.clear()
        self.op_trace.clear()

    def run(
        self,
        schedule: Dict[str, Any],
        inputs: Optional[Dict[str, np.ndarray]] = None,
    ) -> SimulationResult:
        """Run a scheduled LPU program to completion."""
        self.reset()
        inputs = inputs or {}
        for name, value in inputs.items():
            self.channels.setdefault(f"ch_{name}", []).append(np.asarray(value))

        ops = sorted(schedule.get("ops", []), key=lambda o: o.get("start_cycle", 0))
        for op in ops:
            self._execute(op)

        return SimulationResult(
            total_cycles=self.cycle,
            sram_bytes_used=self._sram_usage(),
            outputs=dict(self.outputs),
            per_op_trace=list(self.op_trace),
        )

    def _execute(self, op: Dict[str, Any]) -> None:
        op_type = op.get("op", "")
        attrs = op.get("attrs", {})

        # Advance global cycle to the op's scheduled start
        self.cycle = max(self.cycle, op.get("start_cycle", self.cycle))
        start_cycle = self.cycle

        if "stream.read" in op_type:
            self._exec_stream_read(op)
        elif "stream.write" in op_type:
            self._exec_stream_write(op)
        elif "mxm.compute" in op_type:
            self._exec_mxm(op)
        elif "vxm.compute" in op_type:
            self._exec_vxm(op)
        elif "memory.alloc" in op_type:
            self._exec_alloc(op)
        elif "memory.load" in op_type:
            self._exec_load(op)
        elif "memory.store" in op_type:
            self._exec_store(op)
        elif "net.route" in op_type or "net.broadcast" in op_type:
            self._exec_network(op)
        elif "sync.barrier" in op_type:
            self._exec_barrier(op)
        elif "sync.check" in op_type:
            self._exec_check(op)
        elif "prefetch" in op_type:
            self._exec_prefetch(op)

        latency = op.get("latency") or 1
        self.cycle = start_cycle + latency

        self.op_trace.append({
            "op": op_type,
            "start": start_cycle,
            "end": self.cycle,
            "attrs": attrs,
        })

    def _exec_stream_read(self, op: Dict[str, Any]) -> None:
        attrs = op.get("attrs", {})
        channel = attrs.get("channel", "")
        index = attrs.get("index", 0)
        out_name = op.get("outputs", [f"{channel}.buf"])[0]
        if channel not in self.channels or len(self.channels[channel]) <= index or self.channels[channel][index] is None:
            # Missing channel: treat as a weight/parameter and allocate zeros.
            shape = attrs.get("shape", [1])
            self.channels.setdefault(channel, [])
            if len(self.channels[channel]) <= index:
                self.channels[channel].extend([None] * (index + 1 - len(self.channels[channel])))
            self.channels[channel][index] = np.zeros(shape, dtype=np.float32)
        self.sram[out_name] = self.channels[channel][index]

    def _exec_stream_write(self, op: Dict[str, Any]) -> None:
        attrs = op.get("attrs", {})
        channel = attrs.get("channel", "")
        index = attrs.get("index", 0)
        in_name = op.get("inputs", [""])[0]
        if in_name not in self.sram:
            raise RuntimeError(f"No data to write to {channel} at cycle {self.cycle}")
        self.channels.setdefault(channel, [])
        if len(self.channels[channel]) <= index:
            self.channels[channel].extend([None] * (index + 1 - len(self.channels[channel])))
        self.channels[channel][index] = self.sram[in_name]
        # Also expose final outputs by channel name without ch_ prefix
        output_key = channel[3:] if channel.startswith("ch_") else channel
        self.outputs[output_key] = self.sram[in_name]

    def _exec_mxm(self, op: Dict[str, Any]) -> None:
        inputs = [self.sram[name] for name in op.get("inputs", []) if name in self.sram]
        if len(inputs) < 2:
            # Create placeholder result if inputs missing (e.g. weight-only graph)
            shape = op.get("attrs", {}).get("shape", [1, 1])
            result = np.zeros(shape, dtype=np.float32)
        else:
            a, b = inputs[0], inputs[1]
            result = self._matmul_like(a, b)
        for out in op.get("outputs", []):
            self.sram[out] = result

    def _exec_vxm(self, op: Dict[str, Any]) -> None:
        in_name = op.get("inputs", [""])[0]
        if in_name not in self.sram:
            return
        x = self.sram[in_name]
        op_name = op.get("attrs", {}).get("op", "relu")
        if op_name == "relu":
            result = np.maximum(x, 0)
        elif op_name == "add":
            rhs = self.sram.get(op.get("inputs", [in_name, in_name])[1], x)
            result = x + rhs
        elif op_name == "mul":
            rhs = self.sram.get(op.get("inputs", [in_name, in_name])[1], x)
            result = x * rhs
        else:
            result = x
        for out in op.get("outputs", []):
            self.sram[out] = result

    def _exec_alloc(self, op: Dict[str, Any]) -> None:
        name = op.get("attrs", {}).get("name", op.get("outputs", ["buf"])[0])
        shape = op.get("attrs", {}).get("shape", [1])
        self.sram[name] = np.zeros(shape, dtype=np.float32)

    def _exec_load(self, op: Dict[str, Any]) -> None:
        # No-op in simulation: SRAM already holds the value
        pass

    def _exec_store(self, op: Dict[str, Any]) -> None:
        # Store is identity in simulation; data already in SRAM
        pass

    def _exec_network(self, op: Dict[str, Any]) -> None:
        # Simulate NoC latency; data remains unchanged
        pass

    def _exec_barrier(self, op: Dict[str, Any]) -> None:
        name = op.get("attrs", {}).get("name", "")
        self.barriers[name] = op.get("attrs", {}).get("hac_counter", self.cycle)

    def _exec_check(self, op: Dict[str, Any]) -> None:
        name = op.get("attrs", {}).get("name", "")
        if name not in self.barriers:
            raise RuntimeError(f"Barrier {name} not set at cycle {self.cycle}")

    def _exec_prefetch(self, op: Dict[str, Any]) -> None:
        # Prefetch is a hint; in simulation it completes instantly
        pass

    def _matmul_like(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # Standard 2D matmul used by LPU linear layers: C = A @ B
        if a.ndim == 2 and b.ndim == 2:
            return a @ b
        if a.ndim == 1 and b.ndim == 2:
            return b.T @ a
        # Fallback elementwise-ish combination
        return a * b[: a.shape[0]] if b.size >= a.size else a

    def _sram_usage(self) -> int:
        return sum(v.nbytes for v in self.sram.values() if isinstance(v, np.ndarray))
