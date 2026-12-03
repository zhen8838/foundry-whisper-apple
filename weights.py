"""Resource views over the six-bit Whisper checkpoint's MIL and binary constants."""

import re
import struct
from dataclasses import dataclass
from math import prod
from pathlib import Path

import numpy as np
import torch

from model import CHANNELS, EPSILON, FEATURE_SHAPE, TILE
from scheduled import ROLES

HEADER = struct.Struct("<IIQQ")
OFFSET = re.compile(r"offset = tensor<uint64, \[\]>\((\d+)\)")
TENSOR = re.compile(r"tensor<fp16, \[([\d, ]+)\]> (\w+) = constexpr_lut_to_dense\(\)")
PRODUCER = re.compile(r"\b(\w+) = (\w+)\(")
FRONT_SHAPES = ((CHANNELS, 128, 1, 3), (CHANNELS, CHANNELS, 1, 3))


def weight_name(index, role):
    suffix = f"self_attn_{role}_proj" if role in ("q", "k", "v", "o") else role
    return f"layers_{index}_{suffix}_weight_to_fp16"


def unpack_indices(packed, bits, shape):
    count = prod(shape)
    if bits != 6 or packed.dtype != np.uint8 or packed.size != (count * bits + 7) // 8:
        raise ValueError(f"invalid {bits}-bit indices for {shape}")
    raw = np.unpackbits(packed, count=count * bits, bitorder="little")
    return np.packbits(raw.reshape(count, bits), axis=1, bitorder="little").reshape(shape)


@dataclass(frozen=True)
class PaletteWeight:
    codebook: np.ndarray
    indices: np.ndarray

    def dense_fp16(self):
        return torch.from_numpy(self.codebook[self.indices])


class BlobWeights:
    def __init__(self, model):
        self.path = Path(model)
        lines = (self.path / "model.mil").read_text().splitlines()
        self.ops = {match[1]: (match[2], line) for line in lines if (match := PRODUCER.search(line))}
        self.tensors = {match[2]: (tuple(map(int, match[1].split(","))), tuple(map(int, OFFSET.findall(line))))
                        for line in lines if (match := TENSOR.search(line))}
        self.convs = {match[1]: line for line in lines
                      if " = conv(" in line and (match := re.search(r"\bweight = (\w+)", line))}
        self.blob = np.memmap(self.path / "weights/weight.bin", dtype=np.uint8, mode="r")

    def array(self, offset, dtype, count):
        code = {"<f2": 1, "u1": 3}[dtype]
        if offset < 0 or offset + HEADER.size > len(self.blob):
            raise ValueError(f"{self.path}: blob header outside file at {offset}")
        marker, format_, size, start = HEADER.unpack_from(self.blob, offset)
        if (marker != 0xDEADBEEF or format_ != code or size != count * np.dtype(dtype).itemsize
                or start < offset + HEADER.size or start + size > len(self.blob)):
            raise ValueError(f"{self.path}: invalid {dtype} blob for {count} values at {offset}")
        return np.frombuffer(self.blob, dtype=dtype, offset=start, count=count)

    def operation(self, name, kind):
        actual, line = self.ops[name]
        if actual != kind:
            raise ValueError(f"{self.path}: expected {name} to be a {kind}, got {actual}")
        return line

    def constant(self, name, shape):
        line = self.operation(name, "const")
        (offset,) = OFFSET.findall(line)
        value = self.array(int(offset), "<f2", prod(shape)).copy().reshape(shape)
        if not np.isfinite(value).all():
            raise ValueError(f"{self.path}: non-finite constant {name}")
        return torch.from_numpy(value)

    def palette_named(self, name, shape, bits):
        actual, (packed_offset, lut_offset) = self.tensors[name]
        if actual != shape:
            raise ValueError(f"{self.path}: unexpected shape {actual} for {name}, expected {shape}")
        table = self.array(lut_offset, "<f2", 1 << bits).copy()
        if not np.isfinite(table).all():
            raise ValueError(f"{self.path}: non-finite {name} codebook")
        packed = self.array(packed_offset, "u1", (prod(shape) * bits + 7) // 8)
        return PaletteWeight(table, unpack_indices(packed, bits, shape))

    def convolution_bias(self, weight, channels, *, optional=False):
        name = argument(self.convs[weight], "bias", optional=optional)
        return torch.zeros(channels, dtype=torch.float16) if name is None else self.constant(name, (channels,))

    def epsilon(self, line):
        scalar = self.operation(argument(line, "epsilon"), "const")
        return float.fromhex(re.search(r"val = tensor<fp16, \[\]>\(([^)]+)\)", scalar)[1])

    def affine(self, batch):
        layer = self.operation(argument(batch, "x"), "layer_norm")
        if self.epsilon(layer) != EPSILON:
            raise ValueError(f"{self.path}: checkpoint LayerNorm epsilon differs from the H14 schedule")
        mean, variance, gamma, beta = (self.constant(argument(batch, name), (CHANNELS,)).float()
                                        for name in ("mean", "variance", "gamma", "beta"))
        return mean, variance, gamma, beta, self.epsilon(batch)


def argument(line, key, *, optional=False):
    found = re.search(rf"\b{key} = (\w+)", line)
    if found is None:
        if optional:
            return None
        raise ValueError(f"missing MIL operand {key}")
    return found[1]


class WhisperResource:
    """Lazily decode one tensor at a time through the runtime Resource protocol."""

    def __init__(self, model, scope=()):
        self.model = model if isinstance(model, BlobWeights) else BlobWeights(model)
        self.scope = scope

    def subtree(self, seg):
        return WhisperResource(self.model, (*self.scope, seg))

    def load_group(self, name):
        return None

    def load(self, name):
        if self.scope == ("front",):
            return self.front(name)
        if self.scope == ("tail",) and name == "parameters":
            mean, variance, gamma, beta, epsilon = self.model.affine(
                self.model.operation("encoder_output_embeds", "batch_norm"))
            scale = gamma.numpy() / np.sqrt(variance.numpy() + epsilon)
            return torch.from_numpy(np.concatenate((scale, beta.numpy(), mean.numpy(), [EPSILON])).astype("<f4"))
        projections = {"pre_attention": "q", "post_attention": "fc1"}
        if len(self.scope) != 3 or self.scope[0] != "layers" or self.scope[2] not in projections:
            raise KeyError((self.scope, name))
        index = int(self.scope[1])
        if name == "affine":
            projection = weight_name(index, projections[self.scope[2]])
            batch = self.model.operation(argument(self.model.convs[projection], "x"), "batch_norm")
            mean, variance, gamma, beta, epsilon = self.model.affine(batch)
            scale = gamma * torch.rsqrt(variance + epsilon)
            shift = beta - mean * scale
            return torch.stack((scale, shift)).reshape(2, 1, CHANNELS, 1, 1).expand(-1, -1, -1, -1, TILE).half().contiguous()
        kind, role = name.split("_", 1)
        shape = ROLES[role]
        parameter = weight_name(index, role)
        if kind == "w":
            return self.model.palette_named(parameter, (*shape, 1, 1), 6).dense_fp16()
        if kind == "b":
            return self.model.convolution_bias(parameter, shape[0], optional=role == "k")
        raise KeyError((self.scope, name))

    def front(self, name):
        if name == "pos":
            pos_add = self.model.operation("inputs_1_cast_fp16", "add")
            return self.model.constant(argument(pos_add, "y"), FEATURE_SHAPE)
        if name not in ("w1", "w2", "b1", "b2"):
            raise KeyError(name)
        shape = FRONT_SHAPES[int(name[1]) - 1]
        (weight,) = (key for key, (actual, _) in self.model.tensors.items() if actual == shape)
        if name[0] == "w":
            return self.model.palette_named(weight, shape, 6).dense_fp16()
        return self.model.convolution_bias(weight, shape[0])
