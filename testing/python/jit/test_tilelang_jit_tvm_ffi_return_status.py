"""Exercise dynamic allocation statuses in the LLVM host wrapper."""

import pytest
import torch
import tilelang
import tilelang.language as T


@pytest.fixture(scope="module")
def pair_kernel():
    n = T.dynamic("n")

    @T.prim_func
    def main(
        A: T.Tensor((n,), "float32"),
        B: T.Tensor((n,), "float32"),
        C: T.Tensor((n,), "float32"),
        D: T.Tensor((n,), "float32"),
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as bx:
            for i in T.Parallel(128):
                idx = bx * 128 + i
                if idx < n:
                    C[idx] = A[idx] + B[idx]
                    D[idx] = A[idx] - B[idx]

    return tilelang.compile(main, out_idx=[2, 3], execution_backend="tvm_ffi")


@pytest.mark.parametrize("n", [1, 127, 256])
def test_dynamic_multiple_outputs(pair_kernel, n):
    a = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    c, d = pair_kernel(a, b)
    torch.testing.assert_close(c, a + b)
    torch.testing.assert_close(d, a - b)


def test_input_error_propagates(pair_kernel):
    a = torch.randn(127, device="cuda")
    b = torch.randn(128, device="cuda")
    with pytest.raises(RuntimeError, match="shape"):
        pair_kernel(a, b)


def test_array_error_releases_outputs():
    import gc
    import tvm_ffi

    @T.prim_func
    def output_array_failure(
        A: T.Tensor((128,), "float32"),
        C: T.Tensor((128,), "float32"),
        D: T.Tensor((128,), "float32"),
    ):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(128):
                C[i] = A[i] + T.float32(2)
                D[i] = A[i] - T.float32(2)

    kernel = tilelang.compile(output_array_failure, out_idx=[1, 2], execution_backend="tvm_ffi")
    a = torch.randn(128, device="cuda")
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    original = tvm_ffi.get_global_func("ffi.Array")

    def fail_array(*args):
        raise RuntimeError("forced ffi.Array failure")

    try:
        tvm_ffi.register_global_func("ffi.Array", fail_array, override=True)
        with pytest.raises(RuntimeError, match="forced ffi.Array failure"):
            kernel(a)
    finally:
        tvm_ffi.register_global_func("ffi.Array", original, override=True)
    gc.collect()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == baseline
