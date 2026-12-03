"""Measure Whisper encoder latency and relative L2 against a CPU fp16 reference."""

import argparse
from pathlib import Path

import numpy as np

from model import FEATURE_SHAPE, LAYERS
from preprocess import read_wav_mel
from runtime_model import ProvisionError, WhisperEncoder
from weights import WhisperResource


STAGES = {
    "encode": "Full encoder",
    "front": "Front end",
    "pre_attention": f"PreAttention ×{LAYERS}",
    "attention": f"Attention ×{LAYERS}",
    "post_attention": f"PostAttention ×{LAYERS}",
    "tail": "Tail",
}
WARMUP = 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True, help="16 kHz mono PCM16 WAV")
    parser.add_argument("--reference", type=Path, required=True, help="CPU fp16 features in a .npy file")
    parser.add_argument("--runs", type=int, default=50, help="timed encodes after 3 warm-ups (default: %(default)s)")
    parser.add_argument("--weights", type=Path, default=Path("data/g6_km.mlmodelc"),
                        help="compiled weights directory (default: %(default)s)")
    parser.add_argument("--cache", type=Path, default=Path("cache"),
                        help="image cache directory (default: %(default)s)")
    parser.add_argument("--output", type=Path, help="save the final encode to a .npy file")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.output is not None and args.output.suffix != ".npy":
        parser.error("--output must end in .npy")

    mel, nframes = read_wav_mel(args.audio)
    reference = np.load(args.reference, allow_pickle=False)
    if not isinstance(reference, np.ndarray) or reference.shape != FEATURE_SHAPE or reference.dtype != np.float16:
        parser.error(f"--reference must contain a single fp16 array of shape {FEATURE_SHAPE}")
    tokens = nframes // 640
    if tokens == 0:
        parser.error("--audio must contain at least 640 samples")
    prefix = reference[..., :tokens].astype(np.float64)
    norm = np.linalg.norm(prefix.ravel())
    if not np.isfinite(norm) or norm == 0:
        parser.error("the reference speech prefix must have a finite, nonzero L2 norm")

    samples = []
    try:
        with WhisperEncoder(args.cache) as encoder:
            encoder.load(WhisperResource(args.weights))
            for _ in range(WARMUP):
                encoder(mel)
            for _ in range(args.runs):
                features = encoder(mel).numpy()
                samples.append([encoder.timing_ns[key] for key in STAGES])
    except ProvisionError as error:
        parser.exit(1, f"{error}\n")

    if args.output is not None:
        np.save(args.output, features, allow_pickle=False)
    p10, p50, p90 = np.percentile(samples, [10, 50, 90], axis=0) / 1e6
    print(f"Latency in ms ({WARMUP} warm-ups, {args.runs} timed runs)")
    print(f"{'Stage':<20} {'P10':>8} {'P50':>8} {'P90':>8}")
    for stage, low, median, high in zip(STAGES.values(), p10, p50, p90, strict=True):
        print(f"{stage:<20} {low:8.2f} {median:8.2f} {high:8.2f}")
    delta = features[..., :tokens].astype(np.float64) - prefix
    print(f"Relative L2 over {tokens} speech tokens = {np.linalg.norm(delta.ravel()) / norm:.4f}")


if __name__ == "__main__":
    main()
