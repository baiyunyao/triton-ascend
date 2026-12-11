"""Streaming K-loop matmul used to evaluate MTE2 pre-allocation and
L2 prefetch on A6 (920r1).

The kernel itself is deliberately plain: it uses the ordinary TLA
``load_gm_to_l1`` with no extra parameters, so the frontend (triton-ascend)
needs no changes at all.

How the features are switched on
--------------------------------
The two features are toggled on the compiler side (AscendNPU-IR), via
environment variables read by the nd2nz lowering (experiment-only knobs):

- ``BISHENGIR_ND2NZ_PRE_ALLOCATE=1``
      every nd2nz (GM -> L1) load is emitted with MTE2 pre-allocation on.
- ``BISHENGIR_ND2NZ_L2_CACHE_MODE=3``
      every nd2nz load is emitted with L2 prefetch mode (0x3, normal
      prefetch).  11 / 15 are the inter-domain-share / exclusive prefetch
      encodings if the data is shared across cores.

A/B comparison therefore needs no code change: run the same test twice,
once without the variables (baseline) and once with them set.

Kernel design
-------------
A (M, K) is laid out K-major (a row-major (K, M) view), so the K reduction
loop streams one (TILE_K, TILE_M) K-slab and one (TILE_K, TILE_N) V-slab
per iteration from GM into L1 and accumulates with mmad.  The A stream is
a long single-use stream, exactly the pattern the two features target.
Each (TILE_K, *) slab is 128x128 f16 = 32 KB; the compiler's double
buffering turns the per-stream L1 budget into 64 KB per matrix, so the
steady-state loop is "wait for the previous slab to be consumed, then
load the next one" -- the waiting is what both features try to hide.

Layout
------
loads:   a_l1(tk, tm) <- A_view(tk, tm),   b_l1(tk, tn) <- B(tk, tn)
compute: acc += mmad(a_l1, b_l1)
epilogue: fixpipe(acc -> c_gm)
"""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as tla

M, N, K = 1024, 1024, 8192
TILE_M, TILE_N, TILE_K = 128, 128, 128

SIGNATURE = "a_ptr: *fp16, b_ptr: *fp16"


@triton.jit
def stream_matmul(a_ptr: tl.pointer_type(tl.float16), b_ptr: tl.pointer_type(tl.float16),
                  M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, TILE_M: tl.constexpr,
                  TILE_N: tl.constexpr, TILE_K: tl.constexpr):
    # a_ptr is row-major (M, K); viewing it as (K, M) keeps the original
    # (row, col) addressing, i.e. element (k, m) of the view is a[m, k].
    a_view = tl.reorder_tensor_view(a_ptr, [K, M])
    b_gm = tl.reorder_tensor_view(b_ptr, [K, N])
    c_gm = tl.reorder_tensor_view(b_ptr, [M, N])

    a_l1 = tla.alloc_l1([TILE_K, TILE_M], tl.float16)
    b_l1 = tla.alloc_l1([TILE_K, TILE_N], tl.float16)
    acc = tla.alloc_l0c([TILE_M, TILE_N], tl.float32)

    for k_i in range(0, tl.cdiv(K, TILE_K)):
        a_tile = tla.slice(a_view, [TILE_K, TILE_M], [k_i * TILE_K, 0])
        tla.load_gm_to_l1(a_tile, a_l1)
        b_tile = tla.slice(b_gm, [TILE_K, TILE_N], [k_i * TILE_K, 0])
        tla.load_gm_to_l1(b_tile, b_l1)
        acc = tla.mmad(a_l1, b_l1, acc)

    tla.fixpipe_l0c_to_gm(acc, c_gm)


def prepare_call(a, b, M=M, N=N, K=K, TILE_M=TILE_M, TILE_N=TILE_N, TILE_K=TILE_K):
    compiled = stream_matmul.run(a, b, M, N, K, TILE_M, TILE_N, TILE_K,
                                 kernel_name="stream_matmul", warmup=True, grid=(1,))
    return lambda: stream_matmul.run(a, b, M, N, K, TILE_M, TILE_N, TILE_K,
                                     kernel_name="stream_matmul", warmup=False, grid=(1,))
