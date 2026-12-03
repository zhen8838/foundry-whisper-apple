"""Whisper's runtime.Module tree over compiled ANE and handwritten Metal children."""

import hashlib
import json
import platform
import struct
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import tilefoundry as tf
from tilefoundry import analysis, runtime
from tilefoundry.schedule import finalize
from tilefoundry_apple import ane
from tilefoundry_apple.ane.runtime.module import AneCompiledModule

from kernels import Metal
from model import (
    CHANNELS,
    FEATURE_SHAPE,
    HEADS,
    LAYERS,
    MEL_SHAPE,
    PITCH,
    SURFACE_SHAPE,
    TILE,
    TOKENS,
    Attention,
    Front,
    Layer,
    PostAttention,
    PreAttention,
    Tail,
    Whisper,
)
from scheduled import PROGRAMS, WINDOWS, add_position, convolution1, convolution2, front_entries, make_ane


ROOT = Path(__file__).resolve().parent
LAYER_IMAGES = {f"{kind}{index:02d}": (kind, index) for index in range(LAYERS) for kind in PROGRAMS}


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(model):
    source = hashlib.sha256(platform.platform().encode())
    files = [ROOT / name for name in ("model.py", "scheduled.py", "weights.py", "runtime_model.py")]
    files.extend(sorted(path for path in (ROOT / "kernels").iterdir() if path.is_file()))
    for package in (tf, ane):
        files.extend(sorted(p for p in Path(package.__file__).parent.rglob("*") if p.suffix in (".py", ".cpp", ".h")))
    files.extend((model / "model.mil", model / "weights/weight.bin"))
    for path in files:
        source.update(file_sha256(path).encode())
    return source.hexdigest()


def compile_module(authored):
    checked = analysis.check_program(authored, authored.entry_function())
    lowered = finalize(analysis.analyze(*checked, analysis=("memory",)))
    return tf.build(lowered)


def pack_image(compiled, resource, directory, label):
    image = compiled.packed_image(resource)
    digest = hashlib.sha256(image).hexdigest()
    (directory / f"{label}.hwx").write_bytes(image)
    print(f"packed {label} {digest}", flush=True)
    return digest


class ImageCache:
    def __init__(self, directory, resource):
        self.directory = directory.resolve() / fingerprint(resource.model.path)
        index = self.directory / "images.json"
        self.hit = index.is_file()
        if not self.hit:
            self.directory.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.directory.parent) as work:
                staging = Path(work)
                digests = self.prepare(resource, staging)
                (staging / index.name).write_text(json.dumps(digests))
                try:
                    staging.rename(self.directory)
                except OSError:
                    if not index.is_file():
                        raise
                    self.hit = True
        self.digests = json.loads(index.read_text())
        front_names = tuple(entry.name for entry in front_entries())
        if tuple(self.digests) != (*LAYER_IMAGES, *front_names):
            raise RuntimeError("packed image directory does not describe all encoder entries")
        self.templates = {name: AneCompiledModule.from_library(self.directory / f"{name}.so")
                          for name in (*PROGRAMS, *front_names)}

    def prepare(self, resource, directory):
        subprocess.run([ROOT / "kernels/build.sh", directory], check=True)
        digests = {}
        with ExitStack() as stack:
            templates = {}
            for kind in PROGRAMS:
                compiled = compile_module(make_ane(kind))
                stack.callback(compiled.close)
                compiled.export_library(directory / f"{kind}.so")
                templates[kind] = compiled
            for label, (kind, index) in LAYER_IMAGES.items():
                scope = PROGRAMS[kind].entry_function().name
                sub = resource.subtree("layers").subtree(str(index)).subtree(scope)
                digests[label] = pack_image(templates[kind], sub, directory, label)
        front = resource.subtree("front")
        for entry in front_entries():
            compiled = compile_module(entry)
            try:
                digests[entry.name] = pack_image(compiled, front, directory, entry.name)
                compiled.export_library(directory / f"{entry.name}.so")
            finally:
                compiled.close()
        return digests

    def image(self, label):
        payload = (self.directory / f"{label}.hwx").read_bytes()
        if hashlib.sha256(payload).hexdigest() != self.digests[label]:
            raise RuntimeError(f"packed ANE image {label} has changed")
        return payload


class ProvisionError(RuntimeError):
    pass


def run_sudo(*args):
    result = subprocess.run(["sudo", "-n", *args], capture_output=True, text=True)
    if result.returncode == 0:
        return
    credentials = subprocess.run(["sudo", "-n", "-v"], capture_output=True)
    if credentials.returncode != 0:
        raise ProvisionError("ANE cache requires sudo credentials. Run `sudo -v` first.")
    raise ProvisionError(f"ANE cache: sudo {args[0]} failed: {result.stderr.strip()}")


def stage_image(payload, cached, work, on_created):
    staged = work / "model.hwx"
    staged.write_bytes(payload)
    run_sudo("mkdir", "-p", str(cached.parent.parent))
    run_sudo("mkdir", str(cached.parent))
    on_created(cached)
    run_sudo("cp", str(staged), str(cached))


def remove_image(cached):
    run_sudo("rm", "-f", str(cached))
    run_sudo("rmdir", str(cached.parent))


def load_bound_image(module, image, work, lifetime, surfaces):
    def provision(payload, path):
        if payload != image:
            raise ValueError("provision image differs from the byte-verified launcher image")
        stage_image(payload, path, work, lambda created: lifetime.callback(remove_image, created))

    try:
        module.load_image(image, provision=provision)
    except BaseException:
        module.close()
        raise
    lifetime.callback(module.close)
    for name, buffer in surfaces.items():
        module.bind(name, buffer.id)


def ceildiv(n, d):
    return (n + d - 1) // d


class AneFront(runtime.Module):
    """Transfer the window halo on the CPU and run all arithmetic on the ANE."""

    module = Front

    def __init__(self, images, metal, output, work):
        super().__init__("AneFront", entry="forward")
        self.images, self.metal, self.output, self.work = images, metal, output, work
        self.zero_output = torch.zeros(SURFACE_SHAPE, dtype=torch.float16)

    def stage(self, entry, surfaces):
        template = self.images.templates[entry.name]
        module = AneCompiledModule(template.type, template.entry_fn, template.library_path)
        load_bound_image(module, self.images.image(entry.name), self.work, self.metal.lifetime, surfaces)
        return module

    def surface(self, channels, width):
        pitch = ceildiv(width, 32) * 32
        return self.metal.buffer((1, channels, 1, pitch), shared=True)

    def load(self, resource, *, placement=None):
        position = resource.load("pos")
        passes, windows = {}, []
        for window in WINDOWS:
            key = window.width, window.first
            if key not in passes:
                mel = self.surface(MEL_SHAPE[1], window.mel_width)
                middle = self.surface(CHANNELS, window.intermediate_width)
                activation = self.surface(CHANNELS, window.width)
                first = self.stage(convolution1(window.intermediate_width), {"x": mel, "out": middle})
                second = self.stage(convolution2(*key), {"x": middle, "out": activation})
                host_mel = torch.zeros(mel.shape, dtype=torch.float16)
                passes[key] = mel, activation, host_mel, first, second
            mel, activation, host_mel, first, second = passes[key]
            pos = self.surface(CHANNELS, window.width)
            payload = torch.zeros(pos.shape, dtype=torch.float16)
            payload[..., :window.width] = position[..., window.start:window.start + window.width]
            pos.write(payload)
            add = self.stage(add_position(window.start, window.width),
                             {"x": activation, "pos": pos, "out": self.output})
            windows.append((window, mel, host_mel, first, second, add))
        self.windows = tuple(windows)
        super().load(resource, placement=placement)

    def forward(self, mel):
        start = time.perf_counter_ns()
        padded = torch.nn.functional.pad(mel, (1, 1))
        self.output.write(self.zero_output)
        ready = time.perf_counter_ns()
        stages = dict(front_prepare=ready - start, front_conv1=0, front_conv2=0, front_position=0)
        for window, surface, host_mel, first, second, add in self.windows:
            offset = window.mel_start + 1
            start = time.perf_counter_ns()
            host_mel[..., :window.mel_width] = padded[..., offset:offset + window.mel_width]
            surface.write(host_mel)
            submitted = time.perf_counter_ns()
            first.run_bound()
            middle = time.perf_counter_ns()
            second.run_bound()
            activated = time.perf_counter_ns()
            add.run_bound()
            finish = time.perf_counter_ns()
            stages["front_prepare"] += submitted - start
            stages["front_conv1"] += middle - submitted
            stages["front_conv2"] += activated - middle
            stages["front_position"] += finish - activated
        return stages


class MetalAttention(runtime.Module):
    module = Attention

    def __init__(self, metal, pipeline, buffers):
        super().__init__("MetalAttention", entry="forward")
        self.metal, self.pipeline, self.buffers = metal, pipeline, buffers
        self.arguments = struct.pack("=IIIIf", TOKENS, PITCH, 0, PITCH, 0.18033688011112042)

    def forward(self):
        return self.metal.run(self.pipeline, self.buffers, (PITCH // 32, HEADS, 1), (128, 1, 1), self.arguments)


class MetalTail(runtime.Module):
    module = Tail

    def __init__(self, metal, source):
        super().__init__("MetalTail", entry="forward")
        self.metal, self.source = metal, source
        self.pipeline = metal.pipeline("tail_norm")
        self.output = metal.buffer(FEATURE_SHAPE)

    def load(self, resource, *, placement=None):
        self.parameters = self.metal.constant(resource.load("parameters"))
        super().load(resource, placement=placement)

    def forward(self):
        return self.metal.run(self.pipeline, (self.source, self.output, self.parameters),
                              (ceildiv(TOKENS, 32), 1, 1), (32, 8, 1))


class AneLayer(AneCompiledModule):
    def __init__(self, images, authored, index, metal, surfaces, work):
        template = images.templates[authored.name]
        super().__init__(template.type, template.entry_fn, template.library_path)
        self.module = authored
        self.images, self.label, self.metal = images, f"{authored.name}{index:02d}", metal
        self.surfaces, self.work = surfaces, work

    def load(self, resource, *, placement=None):
        if placement is not None:
            raise ValueError("Whisper uses a single H14 ANE")
        affine = tuple(self.metal.buffer((1, CHANNELS, 1, TILE), shared=True) for _ in range(2))
        for buffer, tensor in zip(affine, resource.load("affine"), strict=True):
            buffer.write(tensor)
        load_bound_image(self, self.images.image(self.label), self.work, self.metal.lifetime,
                         {**self.surfaces, "scale": affine[0], "ln_bias": affine[1]})

    def forward(self):
        self.run_bound()


class EncoderLayer(runtime.Module):
    module = Layer

    def __init__(self, pre_attention, attention, post_attention):
        super().__init__("EncoderLayer", entry="forward", children={
            "pre_attention": pre_attention, "attention": attention, "post_attention": post_attention,
        })
        self.pre_attention, self.attention, self.post_attention = pre_attention, attention, post_attention

    def forward(self):
        start = time.perf_counter_ns()
        self.pre_attention()
        after_pre = time.perf_counter_ns()
        self.attention()
        after_attention = time.perf_counter_ns()
        self.post_attention()
        end = time.perf_counter_ns()
        return after_pre - start, after_attention - after_pre, end - after_attention


class WhisperEncoder(runtime.Module):
    """Load the checkpoint once and encode a fixed 30-second mel window."""

    module = Whisper

    def __init__(self, cache):
        super().__init__("WhisperEncoder", entry="encode")
        self.cache = Path(cache)
        self.lifetime = ExitStack()
        self.ready = False

    def load(self, resource, *, placement=None):
        if self.ready:
            raise RuntimeError("Whisper encoder is already loaded")
        started = time.perf_counter_ns()
        with ExitStack() as stack:
            work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="whisper-h14-")))
            images = ImageCache(self.cache, resource)
            self.cache_hit = images.hit
            self.pack_or_check_ns = time.perf_counter_ns() - started
            started = time.perf_counter_ns()
            metal = Metal(images.directory, stack)
            x, next_x, q, k, v, a = (metal.buffer(SURFACE_SHAPE, shared=True) for _ in range(6))
            attention_pipeline = metal.pipeline("fused_float")
            layers = []
            for index in range(LAYERS):
                source, target = (x, next_x) if index % 2 == 0 else (next_x, x)
                qkv = images.templates["PreAttention"].type.output_params
                outputs = {param.name: surface for param, surface in zip(qkv, (q, k, v), strict=True)}
                pre_attention = AneLayer(images, PreAttention, index, metal, {"x": source, **outputs}, work)
                post_attention = AneLayer(images, PostAttention, index, metal,
                                          {"x": source, "a": a, "out": target}, work)
                attention = MetalAttention(metal, attention_pipeline, (q, k, v, a))
                layers.append(EncoderLayer(pre_attention, attention, post_attention))
            self.front = AneFront(images, metal, x, work)
            self.tail = MetalTail(metal, x)
            self.layers = tuple(layers)
            self.children = {"front": self.front, "layers": self.layers, "tail": self.tail}
            super().load(resource, placement=placement)
            self.lifetime.enter_context(stack.pop_all())
        self.load_ns = time.perf_counter_ns() - started
        self.ready = True

    def forward(self, mel):
        if not self.ready:
            raise RuntimeError("load the Whisper checkpoint before encoding")
        start = time.perf_counter_ns()
        front_timing = self.front(mel)
        after_front = time.perf_counter_ns()
        pre_ns = attention_ns = post_ns = 0
        for layer in self.layers:
            pre, attention, post = layer()
            pre_ns += pre
            attention_ns += attention
            post_ns += post
        after_layers = time.perf_counter_ns()
        tail_gpu_ns = self.tail()
        end = time.perf_counter_ns()
        self.timing_ns = {**front_timing, "front": after_front - start,
                          "layers": after_layers - after_front, "pre_attention": pre_ns,
                          "attention": attention_ns, "post_attention": post_ns, "tail": end - after_layers,
                          "tail_gpu": tail_gpu_ns,
                          "encode": end - start}
        result = self.tail.output.read()
        if not result.isfinite().all():
            raise RuntimeError("non-finite Whisper encoder output")
        return result

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.ready = False
        self.lifetime.close()
