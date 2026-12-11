"""A6 (920r1) MTE2 pre-allocation / L2-prefetch experiment: IR, accuracy, perf.

The kernel (stream_matmul.py) is plain TLA with no feature parameters; the
frontend (triton-ascend) is untouched.  The features are switched on the
compiler side (AscendNPU-IR) via environment variables read by the nd2nz
lowering (experiment-only knobs, absent means disabled):

  TLA_TEST_PREALLOC=1                appended "--enable-pre-allocation" to the
                                     bishengir-compile options at run time
                                     (monkeypatched by this test; the
                                     triton-ascend sources are untouched)
  BISHENGIR_ND2NZ_L2_CACHE_MODE=3    L2 prefetch encoding on all nd2nz loads
                                     (3 = normal prefetch; 11 / 15 are the
                                     inter-domain-share / exclusive variants)

A/B comparison: run this file repeatedly with different combinations of the
two variables and compare the printed timings, e.g. on the A6 machine:

  # baseline
  TLA_TEST_STAGE=run pytest -q .../prealloc_prefetch -k test_run
  # L2 prefetch
  BISHENGIR_ND2NZ_L2_CACHE_MODE=3 TLA_TEST_STAGE=run pytest -q ... -k test_run
  # MTE2 pre-allocation
  TLA_TEST_PREALLOC=1 TLA_TEST_STAGE=run pytest -q ... -k test_run
  # both
  TLA_TEST_PREALLOC=1 BISHENGIR_ND2NZ_L2_CACHE_MODE=3 \
      TLA_TEST_STAGE=run TLA_RUN_PERF=1 pytest -q ... -k test_perf

Note: the IR stage compiles only up to the ttadapter boundary, so the
attributes injected by the final compiler do not show up in test_ir; the
lit test nd2nz-pre-allocate.mlir in AscendNPU-IR covers the lowering itself.

Note: the extra compile flags are NOT part of the kernel cache key, so each
variant must use its own cache directory, otherwise a later run reuses the
binary compiled for the previous variant:

  TRITON_CACHE_DIR=/tmp/tla_cache_baseline  ... pytest ...
  TRITON_CACHE_DIR=/tmp/tla_cache_prefetch  ... pytest ...

Target arch: A6 is GEN6 in backend/utils.py (_ARCH_TABLE prefixes
"Ascend910_96" / "Ascend960"); test_compiler.py maps "Ascend910_9691" to
libdevice.9201.bc (9201 == 920r1).  Offline compilation needs an exact
TargetDevice enum symbol (language/tla/compiler.py: family names like
"Ascend960" resolve nowhere), so A6Options uses "Ascend910_9691".
If the A6 machine reports a different SoC name (e.g. Ascend910_9699 /
Ascend960DT_9691), set A6Options.arch accordingly.

Run from the repository root:
  TLA_TEST_STAGE=ir  pytest -q third_party/ascend/unittest/tla_ut/kernels/prealloc_prefetch
  TLA_TEST_STAGE=run pytest -q third_party/ascend/unittest/tla_ut/kernels/prealloc_prefetch -k test_run
  TLA_TEST_STAGE=run TLA_RUN_PERF=1 pytest -q third_party/ascend/unittest/tla_ut/kernels/prealloc_prefetch -k test_perf
"""

import json
import os
from pathlib import Path

import pytest

from kernels.utils import benchmark, load_kernel
from utils.tla_test_utils import Options, compile_offline, get_stages, lower_offline

SEED = 1103


def _knobs():
    """Report the experiment switches the compiler will see for this run."""
    return {
        "TLA_TEST_PREALLOC": os.environ.get("TLA_TEST_PREALLOC", "<unset>"),
        "BISHENGIR_ND2NZ_L2_CACHE_MODE": os.environ.get("BISHENGIR_ND2NZ_L2_CACHE_MODE", "<unset>"),
    }


def _install_prealloc_hook():
    """Append ``--enable-pre-allocation`` to the bishengir-compile options
    when TLA_TEST_PREALLOC=1, by monkeypatching the backend's option
    builder at run time.  The triton-ascend sources are not modified.
    """
    if os.environ.get("TLA_TEST_PREALLOC") != "1":
        return
    try:
        from triton.backends.ascend import compiler as ascend_compiler
    except ImportError:
        return
    original = ascend_compiler.get_common_bishengir_compile_options
    if getattr(original, "_tla_prealloc_hooked", False):
        return

    def wrapped(metadata):
        opts = list(original(metadata))
        opts.append("--enable-pre-allocation")
        return opts

    wrapped._tla_prealloc_hooked = True
    ascend_compiler.get_common_bishengir_compile_options = wrapped


_install_prealloc_hook()


class A6Options(Options):
    arch = "Ascend910_9691"  # 920r1; adjust to the SoC-reported symbol if different


@pytest.fixture(scope="module")
def kernel():
    return load_kernel(Path(__file__).with_name("stream_matmul.py"))


@pytest.fixture(scope="module")
def a6_runtime():
    """Device gate: kernels/conftest.py's npu_runtime targets Ascend 950."""
    if not get_stages()[2]:
        pytest.skip("Device stage is disabled")
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Requires an NPU")
    name = torch.npu.get_device_name(torch.npu.current_device())
    if not any(tag in name for tag in ("960", "9691", "9699")):
        pytest.skip(f"Requires Ascend A6 (920r1), got {name}")
    return torch


def _constants(kernel):
    return dict(M=kernel.M, N=kernel.N, K=kernel.K, TILE_M=kernel.TILE_M, TILE_N=kernel.TILE_N,
                TILE_K=kernel.TILE_K)


def test_ir(kernel, output_dir):
    """Structural check of the lowered module.

    Expects 8 hivm.hir.nd2nz (4 prologue + 4 in the K-loop body),
    4 hivm.hir.mmadL1 and 1 hivm.hir.fixpipe.  The lowering is the same
    regardless of the experiment knobs, which only take effect in the
    final compiler stage.
    """
    module, ctx = compile_offline(kernel.stream_matmul, kernel.SIGNATURE, _constants(kernel),
                                  output_dir, A6Options())
    text = str(lower_offline(module, ctx, output_dir))
    assert text.count("hivm.hir.nd2nz ") == 8
    assert text.count("hivm.hir.mmadL1 ") == 4
    assert text.count("hivm.hir.fixpipe ") == 1
    print("IR PASS: stream_matmul")


def _inputs(torch, kernel):
    generator = torch.Generator().manual_seed(SEED)
    a = torch.randn((kernel.M, kernel.K), generator=generator, dtype=torch.float16)
    b = torch.randn((kernel.K, kernel.N), generator=generator, dtype=torch.float16)
    return a, b


def test_run(a6_runtime, kernel):
    """fp32-reference accuracy; the DMA attributes must not change results."""
    torch = a6_runtime
    a, b = _inputs(torch, kernel)
    x, y = a.npu(), b.npu()
    expected = a.float() @ b.float()
    call = kernel.prepare_call(x, y)
    actual = call().cpu()
    torch.npu.synchronize()
    assert torch.isfinite(actual).all(), "non-finite output"
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-1)
    print("ACCURACY PASS: stream_matmul", _knobs(),
          "max_abs_error", (actual - expected).abs().max().item())


def test_perf(perf_output, a6_runtime, kernel):
    """Benchmark the kernel; compare across runs with different env knobs."""
    torch = a6_runtime
    a, b = _inputs(torch, kernel)
    x, y = a.npu(), b.npu()
    expected = a.float() @ b.float()
    call = kernel.prepare_call(x, y)
    actual = call()
    torch.npu.synchronize()
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-3, atol=1e-1)
    out_dir = perf_output / "stream_matmul"
    out_dir.mkdir(parents=True, exist_ok=True)
    benchmark(call, out_dir)
    report = json.loads((out_dir / "result.json").read_text())
    print("stream_matmul perf:", _knobs(),
          f"device {report['device_us']:.1f} us  wall {report['wall_us']:.1f} us")
