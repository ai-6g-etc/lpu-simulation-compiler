import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_pipeline import (
    test_end_to_end_with_manual_graph,
    test_static_scheduler_orders_ops,
    test_cost_model_estimates_positive,
)
from test_simulator import (
    test_simulator_runs_scheduled_program,
    test_simulator_executes_vxm_relu,
    test_simulator_auto_allocates_missing_parameters,
)


def main():
    tests = [
        test_end_to_end_with_manual_graph,
        test_static_scheduler_orders_ops,
        test_cost_model_estimates_positive,
        test_simulator_runs_scheduled_program,
        test_simulator_executes_vxm_relu,
        test_simulator_auto_allocates_missing_parameters,
    ]
    for test in tests:
        try:
            test()
            print(f"PASS: {test.__name__}")
        except Exception as exc:
            print(f"FAIL: {test.__name__}: {exc}")
            raise
    print("All tests passed.")


if __name__ == "__main__":
    main()
