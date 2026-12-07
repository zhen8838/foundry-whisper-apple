"""Whisper large-v3-turbo encoder HIR and the D17 activation boundary."""

from tilefoundry import func, module
from tilefoundry.dsl import ConstTensor, Mesh, ModuleList, Tensor, Topology, tf
from tilefoundry.ir import types
from tilefoundry_apple import ane

CHANNELS, HIDDEN, ROWS, TILE = 1280, 5120, 12, 128
TOKENS, FRAMES, HEADS, LAYERS = 1500, 3000, 20, 32
HEAD_DIM = CHANNELS // HEADS
PITCH = ROWS * TILE
EPSILON = float.fromhex("0x1.5p-17")
SCALE = HEAD_DIM ** -0.25
ATTN_SCALE = HEAD_DIM ** -0.5
MEL_SHAPE = (1, 128, 1, FRAMES)
FEATURE_SHAPE = (1, CHANNELS, 1, TOKENS)
POSITION_LAYOUT = types.Layout(FEATURE_SHAPE, (CHANNELS * TOKENS, TOKENS, TOKENS, 1))
SURFACE_SHAPE = (1, CHANNELS, ROWS, TILE)

ANE_TARGET = ane.Target("apple.m2_pro.ane")
ANE_ENGINES = (Topology("engine", 1),)


@module(entry="layer", target=ANE_TARGET, topologies=ANE_ENGINES)
class EncoderLayer:
    """Monolithic encoder layer HIR matching WhisperKit's 1x1-conv graph before splitting."""

    @func
    def layer(
        x: Tensor[FEATURE_SHAPE, "f16"],
        g1: ConstTensor[(CHANNELS,), "f16"], b1: ConstTensor[(CHANNELS,), "f16"],
        w_q: ConstTensor[(CHANNELS, CHANNELS, 1, 1), "f16"], b_q: ConstTensor[(CHANNELS,), "f16"],
        w_k: ConstTensor[(CHANNELS, CHANNELS, 1, 1), "f16"], b_k: ConstTensor[(CHANNELS,), "f16"],
        w_v: ConstTensor[(CHANNELS, CHANNELS, 1, 1), "f16"], b_v: ConstTensor[(CHANNELS,), "f16"],
        w_o: ConstTensor[(CHANNELS, CHANNELS, 1, 1), "f16"], b_o: ConstTensor[(CHANNELS,), "f16"],
        g2: ConstTensor[(CHANNELS,), "f16"], b2: ConstTensor[(CHANNELS,), "f16"],
        w_fc1: ConstTensor[(HIDDEN, CHANNELS, 1, 1), "f16"], b_fc1: ConstTensor[(HIDDEN,), "f16"],
        w_fc2: ConstTensor[(CHANNELS, HIDDEN, 1, 1), "f16"], b_fc2: ConstTensor[(CHANNELS,), "f16"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)):
            tokens = tf.transpose(x, perm=(0, 2, 3, 1))
            norm1 = tf.transpose(tf.layer_norm(tokens, g1, b1, axis=3, eps=EPSILON), perm=(0, 3, 1, 2))
            q = tf.conv2d(norm1, w_q, b_q, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
            k = tf.conv2d(norm1, w_k, b_k, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
            v = tf.conv2d(norm1, w_v, b_v, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)

            qh = tf.transpose(tf.reshape(q, new_shape=(1, HEADS, HEAD_DIM, TOKENS)), perm=(0, 1, 3, 2))
            kh = tf.reshape(k, new_shape=(1, HEADS, HEAD_DIM, TOKENS))
            vh = tf.transpose(tf.reshape(v, new_shape=(1, HEADS, HEAD_DIM, TOKENS)), perm=(0, 1, 3, 2))
            scores = tf.matmul(qh, kh) * tf.cast(ATTN_SCALE, dtype="f16")
            probs = tf.softmax(scores, axis=-1)
            attn = tf.reshape(tf.transpose(tf.matmul(probs, vh), perm=(0, 1, 3, 2)), new_shape=FEATURE_SHAPE)

            skip = x + tf.conv2d(attn, w_o, b_o, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
            norm2 = tf.transpose(tf.layer_norm(tf.transpose(skip, perm=(0, 2, 3, 1)), g2, b2, axis=3, eps=EPSILON), perm=(0, 3, 1, 2))
            hidden = tf.gelu(tf.conv2d(norm2, w_fc1, b_fc1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1))
            return skip + tf.conv2d(hidden, w_fc2, b_fc2, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)


@module(entry="scores", target=ANE_TARGET, topologies=ANE_ENGINES)
class Scores:
    """Single-head QK^T placed in ANE L2 to check on-chip capacity."""

    @func
    def scores(
        q: Tensor[(1, 1, TOKENS, HEAD_DIM), "f16", "smem"],
        k: Tensor[(1, 1, HEAD_DIM, TOKENS), "f16", "smem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)):
            return tf.matmul(q, k)


@module(entry="forward")
class Front:
    @func
    def forward(
        mel: Tensor[MEL_SHAPE, "f16"],
        w1: ConstTensor[(CHANNELS, 128, 1, 3), "f16"], b1: ConstTensor[(CHANNELS,), "f16"],
        w2: ConstTensor[(CHANNELS, CHANNELS, 1, 3), "f16"], b2: ConstTensor[(CHANNELS,), "f16"],
        pos: ConstTensor[FEATURE_SHAPE, "f16", POSITION_LAYOUT],
    ):
        x = tf.conv2d(mel, w1, b1, stride=(1, 1), padding=(0, 1), dilation=(1, 1), groups=1)
        x = tf.gelu(x, approximate="none")
        x = tf.conv2d(x, w2, b2, stride=(1, 2), padding=(0, 1), dilation=(1, 1), groups=1)
        return tf.gelu(x, approximate="none") + pos


@module(entry="forward")
class Layout:
    @func
    def forward(x: Tensor[FEATURE_SHAPE, "f16"]):
        pad = tf.zeros(Tensor[(1, CHANNELS, 1, PITCH - TOKENS), "f16"])
        return tf.reshape(tf.concat([x, pad], axis=3), new_shape=SURFACE_SHAPE)


@module(entry="pre_attention")
class PreAttention:
    @func
    def pre_attention(
        x: Tensor[SURFACE_SHAPE, "f16"], g: ConstTensor[(CHANNELS,), "f16"], b: ConstTensor[(CHANNELS,), "f16"],
        w_q: ConstTensor[(CHANNELS, CHANNELS, 1, 1), "f16"], b_q: ConstTensor[(CHANNELS,), "f16"],
        w_k: ConstTensor[(CHANNELS, CHANNELS, 1, 1), "f16"], b_k: ConstTensor[(CHANNELS,), "f16"],
        w_v: ConstTensor[(CHANNELS, CHANNELS, 1, 1), "f16"], b_v: ConstTensor[(CHANNELS,), "f16"],
    ):
        tokens = tf.transpose(x, perm=(0, 2, 3, 1))
        norm = tf.transpose(tf.layer_norm(tokens, g, b, axis=3, eps=EPSILON), perm=(0, 3, 1, 2))
        q = tf.conv2d(norm, w_q, b_q, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
        k = tf.conv2d(norm, w_k, b_k, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
        v = tf.conv2d(norm, w_v, b_v, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
        return q, k, v


@module(entry="forward")
class Attention:
    @func
    def forward(q: Tensor[SURFACE_SHAPE, "f16"], k: Tensor[SURFACE_SHAPE, "f16"], v: Tensor[SURFACE_SHAPE, "f16"]):
        q = tf.reshape(q, new_shape=(1, HEADS, HEAD_DIM, PITCH))[:, :, :, :TOKENS]
        k = tf.reshape(k, new_shape=(1, HEADS, HEAD_DIM, PITCH))[:, :, :, :TOKENS]
        v = tf.reshape(v, new_shape=(1, HEADS, HEAD_DIM, PITCH))[:, :, :, :TOKENS]
        qt = tf.transpose(tf.cast(q, dtype="f32"), perm=(0, 1, 3, 2))
        kt = tf.cast(k, dtype="f32")
        vt = tf.transpose(tf.cast(v, dtype="f32"), perm=(0, 1, 3, 2))
        score = tf.matmul(qt, kt) * (SCALE * SCALE)
        feature = tf.transpose(tf.matmul(tf.softmax(score, axis=-1), vt), perm=(0, 1, 3, 2))
        pad = tf.zeros(Tensor[(1, HEADS, HEAD_DIM, PITCH - TOKENS), "f16"])
        return tf.reshape(tf.concat([tf.cast(feature, dtype="f16"), pad], axis=3), new_shape=SURFACE_SHAPE)


@module(entry="post_attention")
class PostAttention:
    @func
    def post_attention(
        a: Tensor[SURFACE_SHAPE, "f16"], x: Tensor[SURFACE_SHAPE, "f16"],
        g: ConstTensor[(CHANNELS,), "f16"], b: ConstTensor[(CHANNELS,), "f16"],
        w_o: ConstTensor[(CHANNELS, CHANNELS, 1, 1), "f16"], b_o: ConstTensor[(CHANNELS,), "f16"],
        w_fc1: ConstTensor[(HIDDEN, CHANNELS, 1, 1), "f16"], b_fc1: ConstTensor[(HIDDEN,), "f16"],
        w_fc2: ConstTensor[(CHANNELS, HIDDEN, 1, 1), "f16"], b_fc2: ConstTensor[(CHANNELS,), "f16"],
    ):
        skip = x + tf.conv2d(a, w_o, b_o, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
        tokens = tf.transpose(skip, perm=(0, 2, 3, 1))
        norm = tf.transpose(tf.layer_norm(tokens, g, b, axis=3, eps=EPSILON), perm=(0, 3, 1, 2))
        hidden = tf.gelu(tf.conv2d(norm, w_fc1, b_fc1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1))
        return skip + tf.conv2d(hidden, w_fc2, b_fc2, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)


@module(entry="forward")
class Tail:
    @func
    def forward(x: Tensor[SURFACE_SHAPE, "f16"], g: ConstTensor[(CHANNELS,), "f32"], b: ConstTensor[(CHANNELS,), "f32"]):
        feature = tf.reshape(x, new_shape=(1, CHANNELS, 1, PITCH))[:, :, :, :TOKENS]
        tokens = tf.transpose(feature, perm=(0, 2, 3, 1))
        return tf.transpose(tf.layer_norm(tokens, g, b, axis=3, eps=EPSILON), perm=(0, 3, 1, 2))


@module(entry="forward")
class Layer:
    pre_attention = ModuleList(PreAttention)
    attention = ModuleList(Attention)
    post_attention = ModuleList(PostAttention)

    @func
    def forward(x: Tensor[SURFACE_SHAPE, "f16"]):
        q, k, v = pre_attention(x)
        return post_attention(attention(q, k, v), x)


@module(entry="encode")
class Whisper:
    front = ModuleList(Front)
    layout = ModuleList(Layout)
    layers = ModuleList((Layer,) * LAYERS)
    tail = ModuleList(Tail)

    @func
    def encode(mel: Tensor[MEL_SHAPE, "f16"]):
        x = layout(front(mel))
        x = layers[0](x)
        x = layers[1](x)
        x = layers[2](x)
        x = layers[3](x)
        x = layers[4](x)
        x = layers[5](x)
        x = layers[6](x)
        x = layers[7](x)
        x = layers[8](x)
        x = layers[9](x)
        x = layers[10](x)
        x = layers[11](x)
        x = layers[12](x)
        x = layers[13](x)
        x = layers[14](x)
        x = layers[15](x)
        x = layers[16](x)
        x = layers[17](x)
        x = layers[18](x)
        x = layers[19](x)
        x = layers[20](x)
        x = layers[21](x)
        x = layers[22](x)
        x = layers[23](x)
        x = layers[24](x)
        x = layers[25](x)
        x = layers[26](x)
        x = layers[27](x)
        x = layers[28](x)
        x = layers[29](x)
        x = layers[30](x)
        return tail(layers[31](x))
