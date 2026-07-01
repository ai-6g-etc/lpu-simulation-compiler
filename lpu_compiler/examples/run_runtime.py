import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from lpu_compiler.runtime.runtime import LPURuntime


def main():
    binary_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/lpu_out/sample.groqbin"
    manifest_path = sys.argv[2] if len(sys.argv) > 2 else "/tmp/lpu_out/sample.manifest.json"
    schedule_path = sys.argv[3] if len(sys.argv) > 3 else None

    runtime = LPURuntime.load(binary_path, manifest_path, schedule_path)
    # Sample activation matching the default sample graph (1x784)
    outputs = runtime.run([np.ones((1, 784), dtype=np.float32)])
    print("Profile:", runtime.profile())
    print("Outputs:", outputs)


if __name__ == "__main__":
    main()
