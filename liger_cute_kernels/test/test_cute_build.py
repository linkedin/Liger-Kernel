from __future__ import annotations

import importlib.util
import runpy
import shutil
import subprocess
import sys

from pathlib import Path

import pytest
import setuptools

_MODULE_PATH = Path(__file__).resolve().parents[1] / "cute_build.py"
_SPEC = importlib.util.spec_from_file_location("lck_cute_build", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
cute_build = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cute_build)


def test_wheel_offers_optional_cuda_nvshmem_dependencies(monkeypatch):
    metadata = {}
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: metadata.update(kwargs))
    monkeypatch.syspath_prepend(str(_MODULE_PATH.parent))

    runpy.run_path(str(_MODULE_PATH.parent / "setup.py"), run_name="__main__")

    nvshmem = [requirement for requirement in metadata["install_requires"] if requirement.startswith("nvidia-nvshmem-")]
    assert nvshmem == []
    assert metadata["extras_require"] == {
        "cu12": ["nvidia-nvshmem-cu12==3.4.5"],
        "cu13": ["nvidia-nvshmem-cu13==3.4.5"],
    }


def test_prepare_nvshmem_home_adapts_versioned_pypi_layout(tmp_path, monkeypatch):
    home = tmp_path / "site-packages" / "nvidia" / "nvshmem"
    (home / "include").mkdir(parents=True)
    (home / "lib").mkdir()
    (home / "include" / "nvshmem.h").touch()
    (home / "lib" / "libnvshmem_host.so.3").touch()
    (home / "lib" / "libnvshmem_device.a").touch()
    monkeypatch.setattr(cute_build, "_nvshmem_home_candidates", lambda: [home])

    compat = cute_build._prepare_nvshmem_home(tmp_path / "build")

    assert compat is not None
    assert (compat / "include").resolve() == (home / "include").resolve()
    assert (compat / "lib" / "libnvshmem_host.so").resolve() == (home / "lib" / "libnvshmem_host.so.3").resolve()
    assert (compat / "lib" / "libnvshmem_device.a").resolve() == (home / "lib" / "libnvshmem_device.a").resolve()


def test_cmake_base_args_propagates_cuda_arch(monkeypatch):
    monkeypatch.setenv("LIGER_CUTE_CUDA_ARCH", "100f")

    assert "-DLIGER_CUTE_CUDA_ARCH=100f" in cute_build._cmake_base_args()


def test_lck_cuda_arches_supports_multi_arch(monkeypatch):
    monkeypatch.delenv(cute_build.CUDA_ARCH_ENV, raising=False)
    monkeypatch.setenv(cute_build.CUDA_ARCHES_ENV, "90a,100f")

    assert cute_build.lck_cuda_arches() == ("90a", "100f")
    assert cute_build.packaged_core_name("90a", multi_arch=True) == "libliger_cute_kernels_sm90a.so"
    assert cute_build.packaged_core_name("100f", multi_arch=True) == "libliger_cute_kernels_sm100f.so"


def test_lck_version_matches_root_package(tmp_path, monkeypatch):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "liger-kernel"\nversion = "8.7.6"\n')
    monkeypatch.setattr(cute_build, "ROOT_PYPROJECT", pyproject)
    monkeypatch.delenv(cute_build.VERSION_ENV, raising=False)

    assert cute_build.lck_version() == "8.7.6"


def test_lck_version_override(monkeypatch):
    monkeypatch.setenv(cute_build.VERSION_ENV, "9.8.7")

    assert cute_build.lck_version() == "9.8.7"


def test_lck_wheel_tag_is_python_abi_independent(monkeypatch):
    monkeypatch.setenv(cute_build.WHEEL_PLATFORM_ENV, "manylinux_2_35_x86_64")

    assert cute_build.lck_wheel_tag("linux_x86_64") == ("py3", "none", "manylinux_2_35_x86_64")


def test_lck_wheel_tag_rejects_invalid_override(monkeypatch):
    monkeypatch.setenv(cute_build.WHEEL_PLATFORM_ENV, "manylinux/invalid")

    with pytest.raises(ValueError, match=cute_build.WHEEL_PLATFORM_ENV):
        cute_build.lck_wheel_tag("linux_x86_64")


def test_build_core_passes_prepared_nvshmem_home(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    build_temp = tmp_path / "cmake"
    compat_home = tmp_path / "nvshmem-compat"
    calls = []

    def fake_check_call(command):
        calls.append(command)
        if "--build" in command:
            build_temp.mkdir(parents=True, exist_ok=True)
            (build_temp / cute_build.CORE_SO).touch()

    monkeypatch.setattr(cute_build, "_prepare_nvshmem_home", lambda _: compat_home)
    monkeypatch.setattr(cute_build.subprocess, "check_call", fake_check_call)
    monkeypatch.setattr(cute_build, "_stage_optional_core_artifacts", lambda *args, **kwargs: None)

    result = cute_build.build_core(out_dir, build_temp)

    assert result == out_dir / cute_build.CORE_SO
    assert result.exists()
    configure = calls[0]
    assert f"-DNVSHMEM_HOME={compat_home}" in configure
    assert "-DLIGER_CUTE_BUILD_BINDINGS=OFF" in configure


def test_build_core_respects_parallel_job_limit(tmp_path, monkeypatch):
    build_temp = tmp_path / "cmake"
    calls = []

    def fake_check_call(command):
        calls.append(command)
        if "--build" in command:
            build_temp.mkdir(parents=True, exist_ok=True)
            (build_temp / cute_build.CORE_SO).touch()

    monkeypatch.setenv(cute_build.BUILD_JOBS_ENV, "4")
    monkeypatch.setattr(cute_build, "_prepare_nvshmem_home", lambda _: None)
    monkeypatch.setattr(cute_build.subprocess, "check_call", fake_check_call)

    cute_build._build_core_for_arch(build_temp, "90a")

    build = next(command for command in calls if "--build" in command)
    assert build[-2:] == ["-j", "4"]


def test_cmake_args_enable_sm90_nonrdc_moe(monkeypatch):
    monkeypatch.setenv(cute_build.SM90_NONRDC_MOE_BUILD_ENV, "1")

    assert "-DLIGER_CUTE_ENABLE_SM90_NONRDC_MOE=ON" in cute_build._cmake_base_args()


def test_cmake_args_disable_sm90_nonrdc_moe(monkeypatch):
    monkeypatch.delenv(cute_build.SM90_NONRDC_MOE_BUILD_ENV, raising=False)

    assert "-DLIGER_CUTE_ENABLE_SM90_NONRDC_MOE=OFF" in cute_build._cmake_base_args()


@pytest.mark.parametrize("cuda_includes", ["/cuda/include", "/cuda/include;/cuda/include/cccl"])
def test_nonrdc_cuda_include_list(tmp_path, cuda_includes):
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is required to exercise CUDA include-list expansion")
    source = (_MODULE_PATH.parent / "csrc/core/CMakeLists.txt").read_text()
    start = source.index("    set(_nonrdc_moe_include_args")
    end = source.index("    endforeach()", start) + len("    endforeach()")
    script = tmp_path / "includes.cmake"
    output = tmp_path / "includes.txt"
    script.write_text(
        f'set(CUDAToolkit_INCLUDE_DIRS "{cuda_includes}")\n'
        'set(CUTLASS_INCLUDE_DIRS "/cutlass/include;/cutlass/tools/util/include")\n'
        + source[start:end]
        + f'\nfile(WRITE "{output.as_posix()}" "${{_nonrdc_moe_include_args}}")\n'
    )

    subprocess.run([cmake, "-P", str(script)], check=True, capture_output=True, text=True)

    arguments = output.read_text().split(";")
    assert all(argument.startswith("-I") for argument in arguments)
    for directory in cuda_includes.split(";"):
        assert f"-I{directory}" in arguments
    assert "-I/cutlass/include" in arguments
    assert "-I/cutlass/tools/util/include" in arguments


def test_nonrdc_nvshmem_module_compiles_and_exports_state(tmp_path):
    nvcc = shutil.which("nvcc")
    ptxas = shutil.which("ptxas")
    if nvcc is None or ptxas is None:
        pytest.skip("CUDA compiler tools are required for the non-RDC module probe")
    home = next(
        (path for path in cute_build._nvshmem_home_candidates() if (path / "include" / "nvshmem.h").is_file()),
        None,
    )
    if home is None:
        pytest.skip("NVSHMEM headers are required for the non-RDC module probe")
    source = tmp_path / "module.cu"
    source.write_text(
        'extern "C" __global__ void probe(unsigned long long* output) {\n'
        "    *output = reinterpret_cast<unsigned long long>(&nvshmemi_device_state_d);\n"
        "}\n"
    )
    ptx = tmp_path / "module.ptx"
    visible_ptx = tmp_path / "module.visible.ptx"
    header = _MODULE_PATH.parent / "csrc/core/src/moe/nonrdc_nvshmem_module_sm90.cuh"

    subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "--ptx",
            "-arch=sm_90a",
            f"-I{home / 'include'}",
            "-DLIGER_CUTE_SM90_NONRDC_BUILD_FINGERPRINT=1ULL",
            "-include",
            str(header),
            str(source),
            "-o",
            str(ptx),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(_MODULE_PATH.parent / "cmake/export_nonrdc_nvshmem_ptx.py"),
            str(ptx),
            str(visible_ptx),
        ],
        check=True,
    )
    subprocess.run(
        [ptxas, "--warning-as-error", "-arch=sm_90a", str(visible_ptx), "-o", str(tmp_path / "module.cubin")],
        check=True,
    )


def test_stage_optional_nonrdc_cubin(tmp_path):
    source = tmp_path / "build" / "csrc" / "core"
    output = tmp_path / "output"
    source.mkdir(parents=True)
    output.mkdir()
    cubin = source / cute_build.SM90_NONRDC_MOE_CUBIN
    cubin.write_bytes(b"cubin")

    cute_build._stage_optional_core_artifacts(tmp_path / "build", output, required=True)

    assert (output / cute_build.SM90_NONRDC_MOE_CUBIN).read_bytes() == b"cubin"


def test_stage_required_nonrdc_cubin_rejects_missing(tmp_path):
    with pytest.raises(RuntimeError, match="was not built"):
        cute_build._stage_optional_core_artifacts(tmp_path, tmp_path, required=True)
