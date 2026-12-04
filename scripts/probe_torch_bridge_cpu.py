"""CPU probe of a built Torch bridge module; never installs the allocator or initializes CUDA.

Run with the interpreter of the target environment and CUDA hidden:
``python -I scripts/probe_torch_bridge_cpu.py path/to/ddo_vmm_torch_bridge<EXT_SUFFIX>``.
It checks the module ABI, that a successful pointer passes through, that capacity
refusals (terminations 2, 3, 4 and 8 for the same request) raise
``torch.OutOfMemoryError`` and that every other null raises ``RuntimeError``
without claiming out-of-memory.
"""

import importlib.util
import sys

import torch

REPORT_FIELDS = 31
REQUEST_BYTES = 360448000  # 343.75 MiB


def report(requested, termination, recorded=1):
    values = [0] * REPORT_FIELDS
    values[0], values[1], values[30] = recorded, requested, termination
    return values


def main(path):
    spec = importlib.util.spec_from_file_location("ddo_vmm_torch_bridge", path)
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    assert bridge.BRIDGE_ABI == 1
    assert bridge.probe_success() is True
    for termination in (2, 3, 4, 8):
        try:
            bridge.probe_refusal(REQUEST_BYTES, 0, 0, report(REQUEST_BYTES, termination))
        except torch.OutOfMemoryError as error:
            assert "343.8 MiB" in str(error) and "No tensor storage was published" in str(error), str(error)
        else:
            raise AssertionError(f"capacity refusal {termination} did not raise OutOfMemoryError")
    others = ((0, report(REQUEST_BYTES, 6)), (0, report(REQUEST_BYTES, 7)), (0, report(1622016000, 3)),
              (0, report(REQUEST_BYTES, 3, recorded=0)), (2, report(REQUEST_BYTES, 3)), (-1, []))
    for status, values in others:
        try:
            bridge.probe_refusal(REQUEST_BYTES, 0, status, values)
        except torch.OutOfMemoryError as error:
            raise AssertionError(f"non-capacity case reported as out-of-memory: {status}") from error
        except RuntimeError as error:
            assert "not a capacity refusal" in str(error), str(error)
        else:
            raise AssertionError(f"non-capacity case {status} did not raise")
    assert not torch.cuda.is_initialized()
    print("Torch bridge CPU probe passed", torch.__version__, torch.version.git_version)


if __name__ == "__main__":
    main(sys.argv[1])
