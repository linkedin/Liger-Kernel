"""Exercise the actual messaging helpers without requiring multiple hosts."""

import ctypes
import importlib.util
import os
import shutil
import subprocess

from pathlib import Path

import pytest

try:
    import torch
    import torch.multiprocessing as mp
except ImportError:
    torch = None
    mp = None

_NDEV = torch.cuda.device_count() if torch is not None and torch.cuda.is_available() else 0


def _load_probe(path, host):
    ctypes.CDLL(str(host), mode=ctypes.RTLD_GLOBAL)
    bootstrap = Path(host).parent / "nvshmem_bootstrap_uid.so.3"
    if bootstrap.is_file():
        ctypes.CDLL(str(bootstrap), mode=ctypes.RTLD_GLOBAL)
    library = ctypes.CDLL(str(path))
    library.remote_ring_uid_size.restype = ctypes.c_size_t
    library.remote_ring_get_uid.argtypes = [ctypes.c_void_p]
    library.remote_ring_test.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 4
    return library


@pytest.fixture(scope="module")
def transport_probe(tmp_path_factory):
    major = torch.cuda.get_device_capability()[0]
    if major not in (9, 10):
        pytest.skip("requires Hopper or Blackwell")
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("requires nvcc to compile the transport probe")
    try:
        spec = importlib.util.find_spec("nvidia.nvshmem")
    except ModuleNotFoundError:
        spec = None
    home = os.environ.get("NVSHMEM_HOME")
    if home is None and spec is not None:
        home = next(iter(spec.submodule_search_locations or []), None)
    if home is None:
        pytest.skip("requires NVSHMEM headers and libraries")
    home = Path(home)
    lib_dir = home / "lib" if (home / "lib").is_dir() else home / "lib64"
    host = next(
        (lib_dir / name for name in ("libnvshmem_host.so.3", "libnvshmem_host.so") if (lib_dir / name).exists())
    )
    root = Path(__file__).resolve().parents[1]
    output = tmp_path_factory.mktemp("remote_ring") / "probe.so"
    arch = "90a" if major == 9 else "100f"
    subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-shared",
            "-rdc=true",
            "-DNVSHMEM_ENABLE_ALL_DEVICE_INLINING=ON",
            "-Xcompiler=-fPIC",
            f"-arch=sm_{arch}",
            f"-I{root / 'csrc/core/include'}",
            f"-I{home / 'include'}",
            str(root / "tests/cpp/remote_ring_transport_probe.cu"),
            "-Xlinker",
            str(host),
            str(lib_dir / "libnvshmem_device.a"),
            "-Xlinker",
            f"-rpath,{lib_dir}",
            "-o",
            str(output),
        ],
        check=True,
        text=True,
    )
    return output, host


def _worker(rank, library_path, host, unique_id, world_size, count, capture):
    library = _load_probe(library_path, host)
    uid = ctypes.create_string_buffer(unique_id)
    result = library.remote_ring_test(uid, rank, world_size, count, capture)
    assert result == 0, f"rank {rank}: transport returned {result}"


@pytest.mark.skipif(_NDEV < 2, reason="requires at least two CUDA devices")
@pytest.mark.parametrize("count", [1, 33, 4097])
@pytest.mark.parametrize("capture", [False, True])
def test_remote_ring_payload_signal_and_slot_reuse(transport_probe, monkeypatch, count, capture):
    monkeypatch.setenv("NVSHMEM_REMOTE_TRANSPORT", "none")
    monkeypatch.setenv("NVSHMEM_DISABLE_NCCL", "1")
    monkeypatch.setenv("NVSHMEM_SYMMETRIC_SIZE", "128M")
    library_path, host = transport_probe
    library = _load_probe(library_path, host)
    uid = ctypes.create_string_buffer(library.remote_ring_uid_size())
    assert library.remote_ring_get_uid(uid) == 0
    mp.spawn(_worker, args=(str(library_path), str(host), uid.raw, 2, count, capture), nprocs=2, join=True)
