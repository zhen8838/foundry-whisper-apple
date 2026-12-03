"""Native Metal dispatch and the IOSurfaces shared with compiled ANE entries."""

import ctypes as ct
from math import prod

import torch


class Metal:
    def __init__(self, directory, lifetime):
        self.lib = ct.CDLL(str(directory / "libwhisper.dylib"))
        self.lifetime = lifetime
        p, u32, size = ct.c_void_p, ct.c_uint32, ct.c_size_t
        for name, result, *args in (
            ("device", p, ct.c_char_p), ("device_destroy", None, p),
            ("pipeline", p, p, ct.c_char_p), ("pipeline_destroy", None, p),
            ("buffer", p, p, size, ct.c_bool, ct.POINTER(u32)), ("buffer_destroy", None, p),
            ("copy", ct.c_int, p, p, size, ct.c_bool),
            ("run", ct.c_int, p, p, ct.POINTER(p), u32, p, size, ct.POINTER(u32), ct.POINTER(ct.c_uint64)),
        ):
            fn = getattr(self.lib, f"metal_{name}")
            fn.restype, fn.argtypes = result, args
        self.handle = self.lib.metal_device(bytes(directory / "whisper.metallib"))
        if not self.handle:
            raise RuntimeError("could not initialize the Whisper Metal library")
        lifetime.callback(self.lib.metal_device_destroy, self.handle)

    def pipeline(self, name):
        handle = self.lib.metal_pipeline(self.handle, name.encode())
        if not handle:
            raise RuntimeError(f"could not build Metal pipeline {name}")
        self.lifetime.callback(self.lib.metal_pipeline_destroy, handle)
        return handle

    def buffer(self, shape, dtype=torch.float16, *, shared=False):
        return Buffer(self, shape, dtype, shared)

    def constant(self, tensor):
        buffer = self.buffer(tuple(tensor.shape), tensor.dtype)
        buffer.write(tensor)
        return buffer

    def run(self, pipeline, buffers, groups, threads, params=b""):
        array = (ct.c_void_p * len(buffers))(*(buffer.handle for buffer in buffers))
        dims = (ct.c_uint32 * 6)(*groups, *threads)
        elapsed = ct.c_uint64()
        status = self.lib.metal_run(self.handle, pipeline, array, len(array), params, len(params), dims, ct.byref(elapsed))
        if status:
            raise RuntimeError(f"Metal dispatch failed with status {status}")
        return elapsed.value

class Buffer:
    def __init__(self, metal, shape, dtype, shared):
        self.metal, self.shape, self.dtype = metal, shape, dtype
        self.nbytes = prod(shape) * dtype.itemsize
        id_ = ct.c_uint32()
        self.handle = metal.lib.metal_buffer(metal.handle, self.nbytes, shared, ct.byref(id_))
        if not self.handle:
            raise RuntimeError(f"could not allocate Metal buffer {shape}")
        metal.lifetime.callback(metal.lib.metal_buffer_destroy, self.handle)
        if shared and not id_.value:
            raise RuntimeError(f"could not allocate IOSurface {shape}")
        self.id = id_.value

    def write(self, tensor):
        if tensor.device.type != "cpu" or tensor.dtype != self.dtype or tuple(tensor.shape) != self.shape:
            raise ValueError(f"expected a CPU {self.dtype} tensor of shape {self.shape}")
        self.copy(tensor.contiguous(), True)

    def read(self):
        tensor = torch.empty(self.shape, dtype=self.dtype)
        self.copy(tensor, False)
        return tensor

    def copy(self, tensor, write):
        if self.metal.lib.metal_copy(self.handle, tensor.data_ptr(), self.nbytes, write):
            raise RuntimeError("Metal host copy failed")
