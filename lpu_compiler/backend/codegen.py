import json
from typing import Any, Dict, List


class BackendCodeGenerator:
    """Generate LPU binary image, schedule JSON, and manifest from a schedule."""

    def __init__(self, hw_profile: Dict[str, Any]):
        self.hw_profile = hw_profile

    def generate(self, schedule: Dict[str, Any], model_name: str = "model") -> Dict[str, Any]:
        binary = self._assemble(schedule)
        schedule_json = self._schedule_json(schedule)
        manifest = self._manifest(schedule)
        return {
            f"{model_name}.groqbin": binary,
            f"{model_name}.schedule.json": schedule_json,
            f"{model_name}.manifest.json": manifest,
        }

    def _assemble(self, schedule: Dict[str, Any]) -> bytes:
        """Produce a deterministic binary blob stub."""
        header = b"GROQ\x00\x01"
        body = []
        for op in schedule.get("ops", []):
            body.append(self._encode_instruction(op))
        payload = header + b"\n".join(body)
        return payload + b"\nEND\n"

    def _encode_instruction(self, op: Dict[str, Any]) -> bytes:
        mnemonic = op.get("op", "nop").replace("lpu.", "")
        start = op.get("start_cycle", 0)
        end = op.get("end_cycle", 0)
        attrs = json.dumps(op.get("attrs", {}), sort_keys=True)
        line = f"{mnemonic:20} [{start:8}:{end:8}] {attrs}"
        return line.encode("utf-8")

    def _schedule_json(self, schedule: Dict[str, Any]) -> str:
        return json.dumps(
            {
                "total_cycles": schedule.get("total_cycles", 0),
                "sram_used": schedule.get("sram_used", 0),
                "ops": [
                    {
                        "op": op.get("op"),
                        "inputs": op.get("inputs", []),
                        "outputs": op.get("outputs", []),
                        "start_cycle": op.get("start_cycle"),
                        "end_cycle": op.get("end_cycle"),
                        "latency": op.get("latency") or 1,
                        "attrs": op.get("attrs", {}),
                    }
                    for op in schedule.get("ops", [])
                ],
            },
            indent=2,
        )

    def _manifest(self, schedule: Dict[str, Any]) -> str:
        return json.dumps(
            {
                "target": "groq-like-lpu",
                "total_cycles": schedule.get("total_cycles", 0),
                "sram_bytes_required": schedule.get("sram_used", 0),
                "sram_bytes_available": self.hw_profile.get("sram_total", 230 * 1024 * 1024),
                "mxm_units": self.hw_profile.get("mxm_compute_units", 320),
                "vxm_lanes": self.hw_profile.get("vxe_pe_count", 5120),
                "memory_spaces": ["sram_l1", "sram_buffer", "sram_global"],
            },
            indent=2,
        )


class Assembler:
    """Stub assembler: parse textual assembly into the binary format."""

    def assemble(self, asm_text: str) -> bytes:
        lines = [line.strip() for line in asm_text.splitlines() if line.strip()]
        binary = b"GROQ\x00\x01\n"
        for line in lines:
            binary += (line + "\n").encode("utf-8")
        binary += b"END\n"
        return binary
