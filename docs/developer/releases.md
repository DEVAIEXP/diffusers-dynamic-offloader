# Package delivery

This maintainer guide explains how to prepare and publish DDO packages.
It is not a changelog or a list of local test candidates. For installation,
use the [user installation guide](../user/installation.md); for tested scope,
see [Validation](validation.md).

## Artifacts and ownership

### Published RC6

[DDO 0.1.0rc6](https://pypi.org/project/diffusers-dynamic-offloader/0.1.0rc6/)
and [allocator 0.1.0rc6](https://pypi.org/project/ddo-vmm-allocator/0.1.0rc6/)
were published on December 9, 2026. The files on PyPI match the original SHA256
values:

| Wheel | SHA256 |
| --- | --- |
| `diffusers_dynamic_offloader-0.1.0rc6-py3-none-any.whl` | `e0baa4eeb1c0a83e52d6c093cb12aed32201c803c175703d1ba466b5c21d8d13` |
| `ddo_vmm_allocator-0.1.0rc6-py3-none-win_amd64.whl` | `9722195b3810730b1baf1f8776111f017dc56d9eb78d7096286d8958d048e4d5` |
| `ddo_vmm_allocator-0.1.0rc6-py3-none-manylinux_2_35_x86_64.whl` | `ec106e6fbce35cd24a6db9e93f5b5020a7eb68ae3f1bce544cfec5f2dbd36536` |

Package sources are DDO `57729861dc37afc1214a57967248ad67f2eb21df` and
allocator `ca21d8e79f07c54687b85964c99f3f0c8b535a00`. Both allocator wheels
include the checked Torch bridge for PyTorch 2.12.1+cu132 and CPython 3.12. The
Linux wheel was built in the Ubuntu 22.04 Docker image and repaired with
auditwheel 6.8.2 to `manylinux_2_35_x86_64`; `libcuda.so.1` and the PyTorch
libraries the bridge links against stay external, and the native files are
byte-identical to the builder output. No NVIDIA driver is bundled. Validation of
these files is summarized in [Validation](validation.md#rc6-status).

### Previous release: RC5

[DDO 0.1.0rc5](https://pypi.org/project/diffusers-dynamic-offloader/0.1.0rc5/)
and [allocator 0.1.0rc5](https://pypi.org/project/ddo-vmm-allocator/0.1.0rc5/)
were published on November 23, 2026. Downloaded PyPI files were checked against
the original SHA256 values:

| Wheel | SHA256 |
| --- | --- |
| `diffusers_dynamic_offloader-0.1.0rc5-py3-none-any.whl` | `d64e0558944a8630868eab6e4f4a8550c3ff497fe2153b4b84b5fe66cc3c5c77` |
| `ddo_vmm_allocator-0.1.0rc5-py3-none-win_amd64.whl` | `fd35ffbb62c842671b1f5c11d9560745d0af95cef41444e5c80ca85d76d8902e` |
| `ddo_vmm_allocator-0.1.0rc5-py3-none-manylinux_2_35_x86_64.whl` | `e3da8d27017b35bb8c7cb15cb5cd1357208ef5eeef7e6840c6be657cd9726b0f` |

Package sources are DDO `c5a5165b9bdf9c815b1348fcf16f70fef7b31d3e`
and allocator `55e495c00fee90ccde5c927b6555a845ed6afa68`.
The Linux wheel was audited and repaired with auditwheel 6.8.2; it requires
glibc 2.35 or newer and leaves `libcuda.so.1` external. No NVIDIA driver is
bundled. Final Windows model acceptance and the remaining Linux/WSL CUDA
validation limit are described in [Validation](validation.md).

### Package contents

DDO provides the pure Python wheel. The allocator provides platform-specific
wheels containing the native library and, where supported, its matching
Torch-linked bridge. Model runners and benchmarks belong to DDO examples.

Build from reviewed source revisions and a pinned allocator gitlink. Record
package versions, source commits, API/ABI, build features, toolchain, dependencies
and SHA256 in the release manifest. NVIDIA driver libraries remain external.
Installation and inference do not compile or download native code.

## Prepare release tools

Use the locked tools from the DDO checkout and a separate environment for each
platform. The examples below target `0.1.0rc6`; select the reviewed CUDA toolkit
and compiler paths for the build machine.

### Native Linux

With uv, CMake, a C++20 compiler, readelf, nm and the reviewed CUDA toolkit:

```bash
uv run --locked --project tools/release python scripts/build_release.py \
  --version 0.1.0rc6 --cuda-toolkit /path/to/reviewed/cu13 --dry-run
```

Review the plan before removing `--dry-run`. A host build inherits the host's
C/C++ ABI requirements. For an Ubuntu 22.04 baseline, use the Docker route below.

### Windows

Use Python 3.12, MSVC 2022 x64 Build Tools, CMake and CUDA 13.2:

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$PWD/tools/release/.venv-windows"
uv sync --locked --project tools/release --link-mode copy
& "$env:UV_PROJECT_ENVIRONMENT/Scripts/python.exe" -B scripts/build_release.py `
  --version 0.1.0rc6 `
  --cuda-toolkit 'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2' `
  --dumpbin 'C:/path/to/reviewed/MSVC/bin/Hostx64/x64/dumpbin.exe' `
  --dry-run
```

Select the installed dumpbin path and review the plan before removing
`--dry-run`. The allocator wheel targets Windows AMD64; DDO remains pure Python.

### Optional checked Torch bridge

Add `--torch-python PATH`, the interpreter of the environment the wheels are
for, on either platform. The generator reads that environment's PyTorch
version, git revision, C++ ABI and CPython tag with CUDA hidden, builds
`native/torch_bridge` from the same staged allocator source and toolkit,
runs its CPU policy test and `scripts/probe_torch_bridge_cpu.py`, and packages
the module with its identity next to the native library. The module loads
only in an environment with that exact PyTorch/CPython build; others keep the
plain allocator registration. Build both platforms from the same commits so
the native library and bridge come from one source revision.

### Linux packages built through Docker

From Windows with Docker Desktop providing Linux x86-64 containers:

```powershell
python -B scripts/build_release_docker.py --version 0.1.0rc6 --dry-run
```

The wrapper uses a pinned CUDA 13.2.1 Ubuntu 22.04 image and locked tools.
The candidate build runs without GPU or network access, with two CPUs and a
6 GiB memory/swap ceiling; image preparation obtains build dependencies,
including the PyTorch 2.12.1+cu132 environment that builds the checked Torch
bridge. The output must stay within the declared Ubuntu 22.04 ABI baseline.
The initial wheel is tagged `linux_x86_64`, not automatically manylinux. Repair
it with auditwheel and exclude `libcuda.so.1` and the PyTorch libraries the
bridge links against (`libc10.so`, `libc10_cuda.so`, `libtorch_cpu.so`,
`libtorch_cuda.so`, `libtorch_python.so`); check that the native files are
unchanged afterwards. The git checks run inside the container: refresh the
index on the host first if files were rewritten with different line endings.

Validate the resulting Linux package separately on native Linux and WSL.
Do not install a Linux NVIDIA kernel driver inside WSL.

## Validate and publish

1. Use a new candidate directory; never overwrite accepted artifacts. Review
   the native features and compatibility described in [Native builds](builds.md).
2. Verify wheels, `SHA256SUMS` and `release-manifest.json`; retain Docker
   provenance when applicable. Exclude source snapshots, logs, environments
   and model weights from distribution assets.
3. Validate metadata with `python -m twine check --strict <wheel-files>`.
   Published dependencies, including extras, must not contain direct Git/URL
   requirements. Use release tools compatible with the package metadata version.
4. Audit Linux wheels before applying a manylinux tag. Resolve external driver
   linkage without bundling the NVIDIA driver; a filename change is not an audit.
   Record any repair-induced changes and validate the final wheel bytes.
5. Install the exact final pair in clean target environments. Check discovery,
   linkage, compatibility and separately approved GPU/model behavior according
   to [Validation](validation.md). Container CPU success does not certify CUDA.
6. After explicit publication approval, upload the validated bytes and verify
   registry metadata and downloaded hashes. Published files are immutable;
   corrections require a new release.
7. Update release notes, compatibility scope and installation instructions to
   match the actual distributed artifacts.

TestPyPI is separate from PyPI. For TestPyPI checks, install third-party
dependencies from their production indexes, then install the exact DDO/allocator
test packages with `--no-deps`. Keep credentials out of source, logs and docs.
Rebuilding, repairing or changing metadata changes artifact identity; previous
acceptance does not automatically transfer to the changed wheel.

## GitHub workflows

`release-candidates.yml` builds candidates through manual dispatch. It needs
a dedicated trusted self-hosted Windows x64 runner with the `ddo-release` label,
PowerShell 7, Git, uv, Python 3.12, CMake, MSVC, CUDA 13.2 and Docker Desktop.
Configure `DDO_RELEASE_CUDA132` and `DDO_RELEASE_DUMPBIN`. It does not publish,
create tags, run CUDA or download models. Its artifact retention is not a backup.

After a version is published and verified on PyPI, `release-draft.yml` can
prepare a draft prerelease using that version and its original source commit.
Run it separately for DDO and the allocator. It downloads existing wheels and
checks metadata/hashes; it does not build or upload packages to PyPI. Review
assets, source identities and notes before separately authorizing publication
of the draft and its tag.

Earlier published artifact records are retained in
[Validation history](validation-history.md#published-rc3). Local development
candidate records are maintained separately from these public instructions.
