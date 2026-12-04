"""Wheel verification of the optional Torch bridge pair; no native load or CUDA."""
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest

spec = importlib.util.spec_from_file_location("ddo_verify_delivery",
                                              Path(__file__).parents[1] / "scripts/verify_native_delivery_cpu.py")
delivery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(delivery)

LIBRARY, MODULE = b"library bytes", b"bridge bytes"
MODULE_NAME = "ddo_vmm_torch_bridge.cpython-312-x86_64-linux-gnu.so"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def wheel(tmp_path, bridge=True, identity_overrides=None):
    native = "ddo_vmm_allocator/native/linux/"
    files = {"ddo_vmm_allocator/LICENSE": b"license", native + "libddo_vmm.so": LIBRARY,
             native + "artifact.json": json.dumps({"sha256": digest(LIBRARY), "platform": "linux_x86_64"}).encode(),
             "ddo_vmm_allocator-0.1.0.dist-info/WHEEL": b"Root-Is-Purelib: false\nTag: py3-none-linux_x86_64\n"}
    if bridge:
        identity = {"platform": "linux", "module": MODULE_NAME, "sha256": digest(MODULE), **(identity_overrides or {})}
        files[native + MODULE_NAME] = MODULE
        files[native + "ddo_vmm_torch_bridge.json"] = json.dumps(identity).encode()
    record = "ddo_vmm_allocator-0.1.0.dist-info/RECORD"
    lines = [f"{name},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')},{len(data)}"
             for name, data in files.items()] + [f"{record},,"]
    path = tmp_path / "ddo_vmm_allocator-0.1.0-py3-none-linux_x86_64.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr(record, "\n".join(lines) + "\n")
    return path


def test_library_with_its_selected_bridge_passes(tmp_path):
    result = delivery.verify(wheel(tmp_path), digest(LIBRARY), bridge_sha256=digest(MODULE))
    assert len(result["native_binaries"]) == 2


def test_unselected_bridge_is_refused(tmp_path):
    with pytest.raises(RuntimeError):
        delivery.verify(wheel(tmp_path), digest(LIBRARY))


@pytest.mark.parametrize("overrides", [{"sha256": "0" * 64}, {"platform": "win32"}])
def test_bridge_identity_mismatch_is_refused(tmp_path, overrides):
    with pytest.raises(RuntimeError):
        delivery.verify(wheel(tmp_path, identity_overrides=overrides), digest(LIBRARY), bridge_sha256=digest(MODULE))


def test_selected_bridge_missing_from_the_wheel_is_refused(tmp_path):
    with pytest.raises(RuntimeError):
        delivery.verify(wheel(tmp_path, bridge=False), digest(LIBRARY), bridge_sha256=digest(MODULE))
