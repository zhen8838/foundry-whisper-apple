"""Whisper's scheduled TileFoundry programs for the M2 Pro ANE."""

from dataclasses import dataclass, replace
from functools import lru_cache

from tilefoundry.dsl import (
    B,
    BinaryKind,
    ConstTensor,
    DType,
    Layout,
    Mesh,
    ReduceKind,
    S,
    ShardLayout,
    T,
    Tensor,
    Topology,
    func,
    module,
    tf,
)
from tilefoundry_apple import ane, metal

from model import (
    CHANNELS,
    EPSILON,
    HEADS,
    HIDDEN,
    MEL_SHAPE,
    PITCH,
    ROWS,
    TILE,
    TOKENS,
    PostAttention,
    PreAttention,
)

TARGET = ane.Target("apple.m2_pro.ane")
ENGINES = (Topology("engine", 1),)
PROGRAMS = {"PreAttention": PreAttention, "PostAttention": PostAttention}
ROLES = {
    param.name[2:]: tuple(map(int, param.type.shape[:2]))
    for program in PROGRAMS.values()
    for param in program.entry_function().params
    if param.name.startswith("w_")
}


def feature(channels, width, *, rows=1, pitch=None, row_stride=None, storage="gmem"):
    shape = (1, channels, rows, width)
    pitch = rows * width if pitch is None else pitch
    row_stride = width if row_stride is None else row_stride
    return Tensor[shape, "f16", Layout(shape, (channels * pitch, pitch, row_stride, 1)), storage]


Surface = feature(CHANNELS, TILE, rows=ROWS)
Tile = feature(CHANNELS, TILE, storage="smem")
Affine = feature(CHANNELS, TILE)
Store = feature(CHANNELS, TILE, pitch=PITCH)
Transposed = feature(TILE, CHANNELS, storage="smem")
Statistic = feature(1, TILE, storage="smem")
Hidden = feature(HIDDEN, TILE, storage="smem")
CHANNEL_MEAN = 1 / CHANNELS


@module(entry="pre_attention", target=TARGET, topologies=ENGINES)
class PreAttentionSchedule:
    @func
    def pre_attention(
        x: Surface, scale: Affine, ln_bias: Affine,
        w_q: ConstTensor[(CHANNELS, CHANNELS, 1, 1), "f16p6"], b_q: ConstTensor[(CHANNELS,), "f16"],
        w_k: ConstTensor[(CHANNELS, CHANNELS, 1, 1), "f16p6"], b_k: ConstTensor[(CHANNELS,), "f16"],
        w_v: ConstTensor[(CHANNELS, CHANNELS, 1, 1), "f16p6"], b_v: ConstTensor[(CHANNELS,), "f16"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)):
            q = tf.empty(Surface)
            k = tf.empty(Surface)
            v = tf.empty(Surface)
            for row in range(ROWS):
                xs = tf.schedule((x[:, :, row : row + 1, :], tf.empty(Tile)), op=T.ane.load())
                xt = tf.schedule((xs, tf.empty(Transposed)), op=T.ane.bypass(perm=(2, 1, 0)))
                avg = tf.schedule((xt, tf.empty(Statistic)), op=T.ane.reduce(
                    axes=(3,), keepdim=True, kind=ReduceKind.SUM, scale=CHANNEL_MEAN, to_width=True))
                centered = tf.schedule((xs, avg, tf.empty(Tile)), op=T.ane.binary(kind=BinaryKind.SUB))
                ct = tf.schedule((centered, tf.empty(Transposed)), op=T.ane.bypass(perm=(2, 1, 0)))
                inv = tf.schedule((ct, tf.empty(Statistic)), op=T.ane.reduce(
                    axes=(3,), keepdim=True, kind=ReduceKind.SUM, square=True,
                    post=T.ane.Post.RSQRT, epsilon=EPSILON, scale=CHANNEL_MEAN, to_width=True))
                normalized = tf.schedule((centered, inv, tf.empty(Tile)), op=T.ane.binary(kind=BinaryKind.MUL))
                gain = tf.schedule((scale, tf.empty(Tile)), op=T.ane.load())
                scaled = tf.schedule((normalized, gain, tf.empty(Tile)), op=T.ane.binary(kind=BinaryKind.MUL))
                shift = tf.schedule((ln_bias, tf.empty(Tile)), op=T.ane.load())
                norm = tf.schedule((scaled, shift, tf.empty(Tile)), op=T.ane.binary(kind=BinaryKind.ADD))
                query = tf.schedule((norm, w_q, tf.empty(Tile), b_q), op=T.ane.conv())
                key = tf.schedule((norm, w_k, tf.empty(Tile), b_k), op=T.ane.conv())
                value = tf.schedule((norm, w_v, tf.empty(Tile), b_v), op=T.ane.conv())
                qs = tf.schedule((query, tf.empty(Store)), op=T.ane.store())
                ks = tf.schedule((key, tf.empty(Store)), op=T.ane.store())
                vs = tf.schedule((value, tf.empty(Store)), op=T.ane.store())
                q = tf.insert_slice(q, qs, (0, 0, row, 0))
                k = tf.insert_slice(k, ks, (0, 0, row, 0))
                v = tf.insert_slice(v, vs, (0, 0, row, 0))
            return q, k, v


@module(entry="post_attention", target=TARGET, topologies=ENGINES)
class PostAttentionSchedule:
    @func
    def post_attention(
        a: Surface, x: Surface, scale: Affine, ln_bias: Affine,
        w_o: ConstTensor[(CHANNELS, CHANNELS, 1, 1), "f16p6"], b_o: ConstTensor[(CHANNELS,), "f16"],
        w_fc1: ConstTensor[(HIDDEN, CHANNELS, 1, 1), "f16p6"], b_fc1: ConstTensor[(HIDDEN,), "f16"],
        w_fc2: ConstTensor[(CHANNELS, HIDDEN, 1, 1), "f16p6"], b_fc2: ConstTensor[(CHANNELS,), "f16"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)):
            out = tf.empty(Surface)
            for row in range(ROWS):
                attn = tf.schedule((a[:, :, row : row + 1, :], tf.empty(Tile)), op=T.ane.load())
                projected = tf.schedule((attn, w_o, tf.empty(Tile), b_o), op=T.ane.conv())
                skip = tf.schedule((x[:, :, row : row + 1, :], tf.empty(Tile)), op=T.ane.load())
                residual = tf.schedule((projected, skip, tf.empty(Tile)), op=T.ane.binary(kind=BinaryKind.ADD))
                xt = tf.schedule((residual, tf.empty(Transposed)), op=T.ane.bypass(perm=(2, 1, 0)))
                avg = tf.schedule((xt, tf.empty(Statistic)), op=T.ane.reduce(
                    axes=(3,), keepdim=True, kind=ReduceKind.SUM, scale=CHANNEL_MEAN, to_width=True))
                centered = tf.schedule((residual, avg, tf.empty(Tile)), op=T.ane.binary(kind=BinaryKind.SUB))
                ct = tf.schedule((centered, tf.empty(Transposed)), op=T.ane.bypass(perm=(2, 1, 0)))
                inv = tf.schedule((ct, tf.empty(Statistic)), op=T.ane.reduce(
                    axes=(3,), keepdim=True, kind=ReduceKind.SUM, square=True,
                    post=T.ane.Post.RSQRT, epsilon=EPSILON, scale=CHANNEL_MEAN, to_width=True))
                normalized = tf.schedule((centered, inv, tf.empty(Tile)), op=T.ane.binary(kind=BinaryKind.MUL))
                gain = tf.schedule((scale, tf.empty(Tile)), op=T.ane.load())
                scaled = tf.schedule((normalized, gain, tf.empty(Tile)), op=T.ane.binary(kind=BinaryKind.MUL))
                shift = tf.schedule((ln_bias, tf.empty(Tile)), op=T.ane.load())
                norm = tf.schedule((scaled, shift, tf.empty(Tile)), op=T.ane.binary(kind=BinaryKind.ADD))
                hidden = tf.schedule((norm, w_fc1, tf.empty(Hidden), b_fc1),
                                     op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
                mlp = tf.schedule((hidden, w_fc2, tf.empty(Tile), b_fc2), op=T.ane.conv())
                result = tf.schedule((mlp, residual, tf.empty(Tile)), op=T.ane.binary(kind=BinaryKind.ADD))
                stored = tf.schedule((result, tf.empty(Store)), op=T.ane.store())
                out = tf.insert_slice(out, stored, (0, 0, row, 0))
            return out


SCHEDULES = {"PreAttention": PreAttentionSchedule, "PostAttention": PostAttentionSchedule}


METAL_TARGET = metal.Target("apple.m2_pro.gpu")
METAL_SIMDGROUPS = 4
METAL_KEYS = 16
METAL_LD = METAL_KEYS + 4
METAL_TG = Topology("threadgroup", 48 * HEADS)
METAL_TH = Topology("thread", METAL_SIMDGROUPS * 32)
METAL_LANE_MESH = Mesh((METAL_TH,), layout=Layout(((METAL_SIMDGROUPS, 32),), ((32, 1),)))
METAL_LANES = ShardLayout(Layout((METAL_SIMDGROUPS, 32), (0, 0)), (S(0), S(1)), METAL_LANE_MESH)
METAL_UNIFORM = ShardLayout(Layout((), ()), (B(),), METAL_LANE_MESH)

# Shared IOSurface layout with ANE: channel stride == PITCH (1,536 fp16 = 12 * 128).
GpuQTile = Tensor[(METAL_SIMDGROUPS, 8, 8), "f16", Layout((METAL_SIMDGROUPS, 8, 8), (8, PITCH, 1)), "gmem"]
GpuKVBlock = Tensor[(METAL_SIMDGROUPS, 8, 8), "f16", Layout((METAL_SIMDGROUPS, 8, 8), (0, METAL_LD, 1)), "smem"]
GpuOutTile = Tensor[(METAL_SIMDGROUPS, 8, 8), "f16", Layout((METAL_SIMDGROUPS, 8, 8), (8, PITCH, 1)), "gmem"]


@module(entry="attention", target=METAL_TARGET, topologies=(METAL_TG, METAL_TH))
class AttentionSchedule:
    @func
    def attention(
        q_tile: GpuQTile,
        k_block: GpuKVBlock,
        v_block: GpuKVBlock,
        row_stat: Tensor[(METAL_SIMDGROUPS, 32), "f32", METAL_LANES, "rmem"],
        xor1: Tensor[(), "u16", METAL_UNIFORM, "rmem"],
        xor8: Tensor[(), "u16", METAL_UNIFORM, "rmem"],
    ):
        with Mesh(("thread",), layout=Layout(((METAL_SIMDGROUPS, 2, 4, 2, 2),), ((32, 1, 2, 8, 16),))) as simd:
            frag = ShardLayout(
                Layout((METAL_SIMDGROUPS, (2, 4), (2, 2, 2)), (0, (0, 0), (0, 0, 1))),
                (S(0), S(4), S(2), S(3), S(1)),
                simd,
            )
            qf = tf.schedule((tf.empty(Tensor[(METAL_SIMDGROUPS, 8, 8), "f16", frag, "rmem"]), q_tile),
                             op=T.metal.ldmatrix(dtype=DType.f16, transpose=True))
            kf = tf.schedule((tf.empty(Tensor[(METAL_SIMDGROUPS, 8, 8), "f16", frag, "rmem"]), k_block),
                             op=T.metal.ldmatrix(dtype=DType.f16))
            vf = tf.schedule((tf.empty(Tensor[(METAL_SIMDGROUPS, 8, 8), "f16", frag, "rmem"]), v_block),
                             op=T.metal.ldmatrix(dtype=DType.f16, transpose=True))
            sf = tf.schedule((tf.empty(Tensor[(METAL_SIMDGROUPS, 8, 8), "f16", frag, "rmem"]), qf, kf),
                             op=T.metal.matmul(dtype=DType.f16))
            acc = tf.schedule((tf.empty(Tensor[(METAL_SIMDGROUPS, 8, 8), "f16", frag, "rmem"]), sf, vf),
                              op=T.metal.matmul(dtype=DType.f16))
            acc = tf.schedule((acc, sf, vf, acc), op=T.metal.mma(dtype=DType.f16))
            out = tf.schedule((tf.empty(GpuOutTile), acc), op=T.metal.stmatrix(dtype=DType.f16, transpose=True))
        with Mesh(("thread",), layout=Layout(((METAL_SIMDGROUPS, 32),), ((32, 1),))) as lanes_mesh:
            lanes = ShardLayout(Layout((METAL_SIMDGROUPS, 32), (0, 0)), (S(0), S(1)), lanes_mesh)
            r1 = tf.schedule((tf.empty(Tensor[(METAL_SIMDGROUPS, 32), "f32", lanes, "rmem"]), row_stat, xor1),
                             op=T.metal.shuffle(kind=T.metal.ShuffleKind.XOR, dtype=DType.f32))
            r2 = tf.schedule((tf.empty(Tensor[(METAL_SIMDGROUPS, 32), "f32", lanes, "rmem"]), r1, xor8),
                             op=T.metal.shuffle(kind=T.metal.ShuffleKind.XOR, dtype=DType.f32))
        return out, r2


def make_ane(kind):
    return replace(SCHEDULES[kind], name=kind)


WINDOW_WIDTH = 256
CONV2_CHANNEL_GROUP = 160
MELS = MEL_SHAPE[1]


@dataclass(frozen=True)
class Window:
    start: int
    width: int

    @property
    def first(self):
        return self.start == 0

    @property
    def mel_start(self):
        return 2 * self.start - (1 if self.first else 2)

    @property
    def intermediate_width(self):
        return 2 * self.width + (not self.first)

    @property
    def mel_width(self):
        return self.intermediate_width + 2


WINDOWS = tuple(Window(start, min(WINDOW_WIDTH, TOKENS - start))
                for start in range(0, TOKENS, WINDOW_WIDTH))


def front_feature(channels, width, *, local=False, pitch=None):
    alignment = 8 if local else 32
    pitch = -(-width // alignment) * alignment if pitch is None else pitch
    return feature(channels, width, pitch=pitch, row_stride=pitch, storage="smem" if local else "gmem")


@lru_cache
def convolution1(width):
    Source = front_feature(MELS, width + 2)
    InputTile = front_feature(MELS, width + 2, local=True)
    OutputTile = front_feature(CHANNELS, width, local=True)
    Output = front_feature(CHANNELS, width)

    @module(entry="forward", target=TARGET, topologies=ENGINES)
    class Conv1:
        @func
        def forward(x: Source, w1: ConstTensor[(CHANNELS, MELS, 1, 3), "f16"], b1: ConstTensor[(CHANNELS,), "f16"]):
            with Mesh(("engine",), layout=(1,), names=("engine",)):
                xs = tf.schedule((x, tf.empty(InputTile)), op=T.ane.load())
                y = tf.schedule((xs, w1, tf.empty(OutputTile), b1), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
                return tf.schedule((y, tf.empty(Output)), op=T.ane.store())

    return replace(Conv1, name=f"FrontConv1W{width}")


@lru_cache
def convolution2(width, first):
    Source = front_feature(CHANNELS, 2 * width + (not first))
    Output = front_feature(CHANNELS, width)
    Part = front_feature(CONV2_CHANNEL_GROUP, width)
    padding = (0, int(first))

    @module(entry="forward", target=TARGET, topologies=ENGINES)
    class Conv2:
        @func
        def forward(x: Source, w2: ConstTensor[(CHANNELS, CHANNELS, 1, 3), "f16p6"], b2: ConstTensor[(CHANNELS,), "f16"]):
            with Mesh(("engine",), layout=(1,), names=("engine",)):
                out = tf.empty(Output)
                for group in range(CHANNELS // CONV2_CHANNEL_GROUP):
                    start = CHANNELS - (group + 1) * CONV2_CHANNEL_GROUP
                    part = tf.schedule(
                        (x, w2[start : start + CONV2_CHANNEL_GROUP, :, :, :], tf.empty(Part),
                         b2[start : start + CONV2_CHANNEL_GROUP]),
                        op=T.ane.conv(stride=(1, 2), padding=padding, nonlinear=T.ane.Nonlinear.GELU, source_dma=True))
                    out = tf.insert_slice(out, part, (0, start, 0, 0))
                return out

    return replace(Conv2, name=f"FrontConv2W{width}P{int(first)}C{CONV2_CHANNEL_GROUP}")


@lru_cache
def add_position(start, width):
    Compact = front_feature(CHANNELS, width)
    Local = front_feature(CHANNELS, width, local=True)
    Stored = front_feature(CHANNELS, width, pitch=PITCH)
    Output = front_feature(CHANNELS, PITCH)

    @module(entry="forward", target=TARGET, topologies=ENGINES)
    class Position:
        @func
        def forward(x: Compact, pos: Compact):
            with Mesh(("engine",), layout=(1,), names=("engine",)):
                lhs = tf.schedule((x, tf.empty(Local)), op=T.ane.load())
                rhs = tf.schedule((pos, tf.empty(Local)), op=T.ane.load())
                total = tf.schedule((lhs, rhs, tf.empty(Local)), op=T.ane.binary(kind=BinaryKind.ADD))
                stored = tf.schedule((total, tf.empty(Stored)), op=T.ane.store())
                return tf.insert_slice(tf.empty(Output), stored, (0, 0, 0, start))

    return replace(Position, name=f"FrontPositionT{start}")


def front_entries():
    return tuple(dict.fromkeys(entry for window in WINDOWS for entry in (
        convolution1(window.intermediate_width),
        convolution2(window.width, window.first),
        add_position(window.start, window.width),
    )))
