import json
from typing import Any, Dict, List, Optional

from lpu_compiler.simulator.lpu_simulator import LPUSimulator, SimulationResult


class LPURuntime:
    """Runtime that loads a compiled LPU program and executes it on the simulator."""

    def __init__(
        self,
        binary: bytes,
        manifest: Optional[Dict[str, Any]] = None,
        schedule: Optional[Dict[str, Any]] = None,
    ):
        self.binary = binary
        self.manifest = manifest or {}
        self.schedule = schedule or {}
        self._validate()
        self._simulator = LPUSimulator(self.manifest)
        self._last_result: Optional[SimulationResult] = None

    def _validate(self) -> None:
        if not self.binary.startswith(b"GROQ\x00\x01"):
            raise ValueError("Invalid LPU binary header")

    def run(self, inputs: List[Any]) -> List[Any]:
        """Execute the compiled program deterministically on the simulator."""
        if not self.schedule:
            raise RuntimeError("No schedule available for simulation")
        named_inputs = {f"x_{i}": v for i, v in enumerate(inputs)}
        self._last_result = self._simulator.run(self.schedule, named_inputs)
        outputs = list(self._last_result.outputs.values())
        return outputs if outputs else inputs

    def profile(self) -> Dict[str, Any]:
        if self._last_result is None:
            return {
                "total_cycles": self.manifest.get("total_cycles", 0),
                "sram_used": self.manifest.get("sram_bytes_required", 0),
                "deterministic": True,
            }
        return {
            "total_cycles": self._last_result.total_cycles,
            "sram_used": self._last_result.sram_bytes_used,
            "deterministic": self._last_result.deterministic,
        }

    @classmethod
    def load(
        cls,
        binary_path: str,
        manifest_path: str,
        schedule_path: Optional[str] = None,
    ) -> "LPURuntime":
        with open(binary_path, "rb") as f:
            binary = f.read()
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        schedule = None
        if schedule_path:
            with open(schedule_path, "r") as f:
                schedule = json.load(f)
        return cls(binary, manifest, schedule)
