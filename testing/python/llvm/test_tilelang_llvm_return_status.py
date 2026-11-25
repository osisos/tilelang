"""LLVM must preserve dynamic packed-ABI status codes used by output allocation."""

import ctypes

import pytest

from tilelang import tvm
from tvm import tirx


@pytest.mark.parametrize("status", [0, -1, -7, 19])
def test_llvm_dynamic_return_status(tmp_path, status):
    value = tirx.Var("status", "int32")
    func = tirx.PrimFunc(
        [value],
        tirx.Evaluate(tirx.ret(value)),
        ret_type=tvm.ir.PrimType("int32"),
    ).with_attr("global_symbol", "return_status")
    mod = tvm.IRModule({"return_status": func})
    lib = tvm.get_global_func("target.build.llvm")(mod, tvm.target.Target("llvm"))
    path = tmp_path / "return_status.so"
    lib.export_library(str(path))
    dll = ctypes.CDLL(str(path))
    run = dll.return_status
    run.argtypes = [ctypes.c_int32]
    run.restype = ctypes.c_int32
    assert run(status) == status


def test_llvm_existing_int64_zero_return(tmp_path):
    func = tirx.PrimFunc(
        [],
        tirx.Evaluate(tirx.ret(tirx.IntImm("int64", 0))),
        ret_type=tvm.ir.PrimType("int32"),
    ).with_attr("global_symbol", "return_zero")
    lib = tvm.get_global_func("target.build.llvm")(
        tvm.IRModule({"return_zero": func}), tvm.target.Target("llvm")
    )
    path = tmp_path / "return_zero.so"
    lib.export_library(str(path))
    dll = ctypes.CDLL(str(path))
    run = dll.return_zero
    run.argtypes = []
    run.restype = ctypes.c_int32
    assert run() == 0
