"""Shared native CUDA inventory definitions for the test fixtures."""

import importlib.util
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    from pip._vendor import tomli as tomllib

SCRIPT = Path(__file__).resolve().parents[1] / "binary-jolt-cuda-inventory.py"
RUNNER = SCRIPT.with_name("binary-jolt-cuda-native.sh")
WORKFLOW = SCRIPT.parents[1] / ".github/workflows/binary-jolt-cuda.yml"
SPEC = importlib.util.spec_from_file_location("cuda_inventory", SCRIPT)
INVENTORY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INVENTORY)
BINARY = "binary-jolt-prover::proof_golden"
NAMES = (
    "device_composed_goldens",
    "device_composed_reuse_8_9_8",
    "device_composed_goldens_bounded",
)

REQUIRED = {(BINARY, name) for name in NAMES}
