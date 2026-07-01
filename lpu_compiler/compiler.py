from typing import Any, Dict, Optional

import numpy as np

from .frontend.importer import FrontendImporter, InputModel
from .optimizer.pipeline import LoweringPipeline, OptimizationPipeline
from .scheduler.cost_model import LPUCostModel
from .scheduler.static_scheduler import StaticScheduler
from .backend.codegen import BackendCodeGenerator
from .simulator.lpu_simulator import LPUSimulator, SimulationResult


DEFAULT_HW_PROFILE = {
    "vxe_pe_count": 5120,
    "mxm_compute_units": 320,
    "sram_total": 230 * 1024 * 1024,
    "bandwidth_tb_s": 80,
    "cycle_per_op": 1,
    "noc_latency_cycles": 10,
    "clock_ghz": 1.0,
}


class LPUCompiler:
    """End-to-end compiler driver for GROQ-like LPU targets."""

    def __init__(self, hw_profile: Dict[str, Any] = None):
        self.hw_profile = {**DEFAULT_HW_PROFILE, **(hw_profile or {})}
        self.importer = FrontendImporter()
        self.optimizer = OptimizationPipeline()
        self.lowerer = LoweringPipeline(self.hw_profile)
        self.cost_model = LPUCostModel(self.hw_profile)
        self.scheduler = StaticScheduler(self.cost_model, self.hw_profile)
        self.codegen = BackendCodeGenerator(self.hw_profile)
        self.simulator = LPUSimulator(self.hw_profile)

    def compile(
        self,
        model: InputModel,
        model_name: str = "model",
        simulate: bool = False,
        sample_inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        frontend_result = self.importer.import_model(model)
        optimized = self.optimizer.run(frontend_result)
        lpu_program = self.lowerer.lower(optimized)
        schedule = self.scheduler.schedule(lpu_program)
        schedule = self.scheduler.insert_sync_barriers(schedule)
        artifacts = self.codegen.generate(schedule, model_name)

        result = {
            "frontend": frontend_result,
            "optimized": optimized,
            "lpu_program": lpu_program,
            "schedule": schedule,
            "artifacts": artifacts,
        }

        if simulate:
            inputs = sample_inputs or {"x_0": np.ones((1, 784), dtype=np.float32)}
            result["simulation"] = self.simulator.run(schedule, inputs)

        return result
