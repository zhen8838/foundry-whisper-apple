"""Encode one WAV or fp16 mel using the Whisper H14 runtime module."""

import argparse
import json
from pathlib import Path

import numpy as np

from preprocess import read_mel
from runtime_model import ProvisionError, WhisperEncoder
from weights import WhisperResource


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help=".npz file containing features and timing_json")
    parser.add_argument("--weights", type=Path, default=Path("data/g6_km.mlmodelc"),
                        help="compiled weights directory (default: %(default)s)")
    parser.add_argument("--cache", type=Path, default=Path("cache"),
                        help="image cache directory (default: %(default)s)")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("output must end in .npz")
    mel = read_mel(args.input)
    try:
        with WhisperEncoder(args.cache) as encoder:
            encoder.load(WhisperResource(args.weights))
            features = encoder(mel)
            timing = {"cache_hit": encoder.cache_hit, "pack_or_check_ns": encoder.pack_or_check_ns,
                      "load_ns": encoder.load_ns, "stages_ns": encoder.timing_ns}
    except ProvisionError as error:
        parser.exit(1, f"{error}\n")
    np.savez(args.output, features=features.numpy(), timing_json=np.array(json.dumps(timing)))
    print(json.dumps({"output": str(args.output), **timing}), flush=True)


if __name__ == "__main__":
    main()
