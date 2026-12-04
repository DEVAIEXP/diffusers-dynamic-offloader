"""Release staging/admission contracts without builds, native loads or CUDA."""
import importlib.util
import json
from pathlib import Path
import tomllib

import pytest

spec = importlib.util.spec_from_file_location("ddo_release_builder", Path(__file__).parents[1] / "scripts/build_release.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)

METADATA = '''[project]
name = "test-ddo"
version = "0.1.0"
dependencies = ["torch"]
[project.optional-dependencies]
vmm = ["cuda-core"]
'''


def test_stage_versions_and_optional_pair_without_changing_base_dependencies():
    staged = tomllib.loads(builder.staged_metadata(METADATA, "0.1.0rc1", "0.2.0rc2"))
    assert staged["project"]["version"] == "0.1.0rc1"
    assert staged["project"]["dependencies"] == ["torch"]
    assert staged["project"]["optional-dependencies"]["vmm"] == ["ddo-vmm-allocator==0.2.0rc2", "cuda-core"]
    assert tomllib.loads(METADATA)["project"]["version"] == "0.1.0"


def test_windows_profile_does_not_mutate_linux_features():
    tag, features = builder.platform_profile("win32")
    assert tag == "win_amd64"
    assert features["DDO_VMM_NATIVE_JOINED_SPANS"] == "ON"
    assert features["DDO_VMM_ALLOCATION_DIAGNOSTICS"] == "ON"
    assert builder.FEATURES["DDO_VMM_NATIVE_JOINED_SPANS"] == "OFF"
    assert builder.platform_profile("linux")[0] == "linux_x86_64"


@pytest.mark.parametrize("target", ["win32", "linux"])
def test_both_profiles_build_the_segmented_pool_required_by_bootstrap_defaults(target):
    features = builder.platform_profile(target)[1]
    for name in ("DDO_VMM_SEGMENTED_DRIVER", "DDO_VMM_AUTO_SEGMENTED", "DDO_VMM_TIMING_COUNTERS",
                 "DDO_VMM_NATIVE_SOURCE_DISPATCHER"):
        assert features[name] == "ON"
    assert features["DDO_VMM_NATIVE_SPAN_POOL"] == "ON"  # CMake requirement of the segmented pool.
    assert {"ddo_exp_segmented_configure_auto", "ddo_exp_segmented_configure_growable"} <= builder.REQUIRED_EXPORTS


def test_git_identity_keeps_warning_channel_out_of_commit(monkeypatch, tmp_path):
    def output(command, **kwargs):
        assert kwargs["stderr"] == builder.subprocess.PIPE
        return "a" * 40 + "\n" if "rev-parse" in command else " M README.md\n"

    monkeypatch.setattr(builder.subprocess, "check_output", output)
    assert builder.git_identity(tmp_path) == {"commit": "a" * 40, "dirty": True}


@pytest.mark.parametrize("dependency,headers,missing,passes", [
    ("nvcuda.dll", "8664 machine (x64) DLL", False, True),
    ("cudart64_13.dll", "8664 machine (x64) DLL", False, False),
    ("nvcuda.dll", "14C machine (x86) DLL", False, False),
    ("nvcuda.dll", "8664 machine (x64) DLL", True, False),
])
def test_windows_audit_never_loads_native_code(tmp_path, monkeypatch, dependency, headers, missing, passes):
    library = tmp_path / "fixture.dll"
    library.write_bytes(b"never loaded")

    def capture(command, cwd):
        if command[1] == "/headers":
            return headers
        if command[1] == "/dependents":
            return f"    KERNEL32.dll\n    {dependency}\n"
        return "" if missing else "\n".join(
            f"   {i} A 00001000 {name}" for i, name in enumerate(builder.REQUIRED_EXPORTS))

    monkeypatch.setattr(builder, "capture", capture)
    if passes:
        result = builder.audit_windows(library, tmp_path, Path("dumpbin.exe"))
        assert result["sha256"] == builder.sha256(library)
        assert result["platform"] == "win_amd64"
    else:
        with pytest.raises(ValueError):
            builder.audit_windows(library, tmp_path, Path("dumpbin.exe"))


@pytest.mark.parametrize("version", ["0.1.0", "1.0", "not-a-version"])
def test_no_silent_stable_release(version):
    with pytest.raises(ValueError):
        builder.staged_metadata(METADATA, version)


def test_existing_pair_is_not_silently_overwritten():
    with pytest.raises(ValueError, match="allocator-free"):
        builder.staged_metadata(METADATA.replace('"cuda-core"', '"ddo-vmm-allocator==0.1.0"'), "0.1.0rc1", "0.1.0rc1")


def test_snapshot_preserves_source_bytes_and_excludes_generated_files(tmp_path):
    root, output = tmp_path / "repo", tmp_path / "stage"
    (root / "src/__pycache__").mkdir(parents=True)
    (root / "src/module.py").write_bytes(b"# unchanged\r\n")
    (root / "src/library.so").write_bytes(b"not a release input")
    (root / "src/__pycache__/module.pyc").write_bytes(b"cache")
    (root / "src/generated.egg-info").mkdir()
    (root / "src/generated.egg-info/PKG-INFO").write_text("stale metadata")
    (root / "src/object.o").write_bytes(b"not source")
    hashes = builder.snapshot(root, output, ["src"])
    assert set(hashes) == {"src/module.py"}
    assert (output / "src/module.py").read_bytes() == b"# unchanged\r\n"


def test_escaping_source_symlink_is_refused(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    outside = tmp_path / "outside.py"
    outside.write_text("private = True")
    (root / "src/escape.py").symlink_to(outside)
    with pytest.raises(ValueError, match="Escaping"):
        builder.snapshot(root, tmp_path / "stage", ["src"])


def test_elf_audit_records_requirements_without_manylinux_claim(tmp_path, monkeypatch):
    library = tmp_path / "library.so"
    library.write_bytes(b"CPU fixture, never loaded")

    def capture(command, cwd):
        if command[0] == "nm":
            return "\n".join(f"0000 T {name}" for name in builder.REQUIRED_EXPORTS)
        if command[:2] == ["readelf", "-d"]:
            return "(NEEDED) Shared library: [libcuda.so.1]\n(NEEDED) Shared library: [libc.so.6]"
        if command[0] == "readelf":
            return "GLIBC_2.38 GLIBCXX_3.4.31 CXXABI_1.3.13"
        return "libcuda.so.1 => /system/libcuda.so.1"

    monkeypatch.setattr(builder, "capture", capture)
    result = builder.audit_linux(library, tmp_path)
    assert result["manylinux_validated"] is False
    assert "GLIBC_2.38" in result["required_symbol_versions"]
    assert result["sha256"] == builder.sha256(library)
    json.dumps(result)


@pytest.mark.parametrize("dynamic", ["(RUNPATH) Library runpath: [/build/private]",
                                     "(NEEDED) Shared library: [libunexpected.so]"])
def test_path_dependent_or_unreviewed_elf_is_refused(tmp_path, monkeypatch, dynamic):
    monkeypatch.setattr(builder, "capture", lambda *args: dynamic)
    with pytest.raises(ValueError):
        builder.audit_linux(tmp_path / "unused.so", tmp_path)


@pytest.mark.parametrize("missing,stub,versions,passes", [
    ("libcuda.so.1", True, "GLIBC_2.35 GLIBCXX_3.4.29 CXXABI_1.3.13", True),
    ("libcuda.so.1", False, "GLIBC_2.35", False),
    ("libstdc++.so.6", True, "GLIBC_2.35", False),
    ("libcuda.so.1", True, "GLIBC_2.38", False),
    ("libcuda.so.1", True, "GLIBCXX_3.4.31", False),
    ("libcuda.so.1", True, "CXXABI_1.3.15", False),
])
def test_container_audit_keeps_non_driver_dependencies_and_abi_bounds(
        tmp_path, monkeypatch, missing, stub, versions, passes):
    library = tmp_path / "fixture.so"
    library.write_bytes(b"never loaded")

    def capture(command, cwd):
        if command[0] == "nm":
            return "\n".join(f"0000 T {name}" for name in builder.REQUIRED_EXPORTS)
        if command[:2] == ["readelf", "-d"]:
            return "(NEEDED) Shared library: [libcuda.so.1]\n(NEEDED) Shared library: [libc.so.6]"
        if command[0] == "readelf":
            return versions
        return f"{missing} => not found\nlibc.so.6 => /system/libc.so.6"

    monkeypatch.setattr(builder, "capture", capture)
    if not passes:
        with pytest.raises(ValueError):
            builder.audit_linux(library, tmp_path, driver_stub=stub, abi_baseline="ubuntu22.04")
    else:
        result = builder.audit_linux(library, tmp_path, driver_stub=stub, abi_baseline="ubuntu22.04")
        assert result["unresolved_external_driver"] is True
        assert result["manylinux_validated"] is False


TARGET = {"torch_root": "/env/torch", "torch_version": "2.12.1+cu132", "torch_git": "7269437", "python": "cp312",
          "cxx11_abi": 1, "include": "/python/include/python3.12", "base_prefix": "C:/Python312"}


def test_linux_bridge_definitions_record_abi_suffix_and_interpreter_headers():
    target = {**TARGET, "platform": "linux", "ext_suffix": ".cpython-312-x86_64-linux-gnu.so"}
    definitions = builder.bridge_definitions(target, Path("/cu13"), windows=False)
    assert "-DDDO_VMM_BUILD_TORCH_BRIDGE=ON" in definitions
    assert "-DTORCH_CXX11_ABI=1" in definitions
    assert "-DBRIDGE_SUFFIX=.cpython-312-x86_64-linux-gnu.so" in definitions
    assert "-DPYTHON_INCLUDE_DIR=/python/include/python3.12" in definitions
    assert not any(item.startswith("-DPYTHON_LIBRARY=") for item in definitions)


def test_windows_bridge_definitions_link_the_interpreter_import_library():
    target = {**TARGET, "platform": "win32", "ext_suffix": ".cp312-win_amd64.pyd"}
    definitions = builder.bridge_definitions(target, Path("C:/CUDA/v13.2"), windows=True)
    assert f"-DPYTHON_LIBRARY={Path('C:/Python312') / 'libs' / 'python312.lib'}" in definitions
    assert "-DBRIDGE_SUFFIX=.cp312-win_amd64.pyd" in definitions
    assert not any(item.startswith("-DTORCH_CXX11_ABI=") for item in definitions)


def test_torch_target_of_another_platform_or_with_cuda_initialized_is_refused(monkeypatch, tmp_path):
    for overrides in ({"platform": "other"}, {"cuda_initialized": True}, {"torch_git": None}):
        target = {**TARGET, "platform": builder.sys.platform, "ext_suffix": ".so", "cuda_initialized": False,
                  **overrides}
        monkeypatch.setattr(builder.subprocess, "check_output", lambda *a, target=target, **k: json.dumps(target) + "\n")
        with pytest.raises(ValueError):
            builder.torch_bridge_target(tmp_path / "python", {}, tmp_path)
