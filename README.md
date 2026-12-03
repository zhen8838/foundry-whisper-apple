# Whisper large-v3-turbo encoder on Apple M2 Pro

This TileFoundry implementation encodes up to 30 seconds of audio into 1,500 feature vectors of width 1,280. The Apple Neural Engine runs the convolutional front end, projections, and feed-forward layers with a 6-bit checkpoint. Metal runs attention and the final normalization. [Model](model.py) · [ANE schedules](scheduled.py)

## Run

Use TileFoundry’s Python 3.12 environment with the Apple target, NumPy, and PyTorch installed. Building the kernels requires Xcode’s Metal toolchain. Place the compiled checkpoint in `data/g6_km.mlmodelc/` with `model.mil` and `weights/weight.bin` inside, or pass its directory with `--weights`.

From the repository root, activate the environment and refresh sudo credentials so the runtime can register its ANE images. The first run builds the kernels and caches the images locally.

```bash
source /path/to/TileFoundry/.venv/bin/activate
sudo -v
python run.py input.wav features.npz
```

The input can be a 16 kHz mono PCM16 WAV or an fp16 log-mel array of shape `[1, 128, 1, 3000]` in `.npy` or raw `.mel` format. The output archive contains `features` (fp16, `[1, 1280, 1, 1500]`) and `timing_json`.

## Encoder latency

![Median encoder latency on M2 Pro. TileFoundry 292.2 ms, WhisperKit 391.5 ms, and Mashbox 455.3 ms.](docs/encoder-latency.png)

Each encoder received the same precomputed 30-second mel window on a 32 GB M2 Pro. Bars show median latency over 20 warmed calls, from host input to host output. Mashbox also computes and returns the decoder’s cross-attention keys and values. A separate Core ML run with the same 6-bit weights as TileFoundry measured 290.4 ms.

## Check accuracy

Compare an audio file against its CPU fp16 reference features. The script reports relative L2 error over the speech prefix and per-stage latency.

```bash
python eval.py --audio input.wav --reference reference.npy
```
