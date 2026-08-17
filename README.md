# Local AI Image Detector

A privacy-first Chrome extension that flags likely AI-generated images directly in your browser — **100% on-device inference, no network calls, no data ever leaves your machine.**

## How it works

- A content script watches the page for high-resolution `<img>` elements (including lazy-loaded / srcset-swapped images).
- Each candidate image is handed to an offscreen document running two ONNX vision models in an ensemble:
  - `vit_ai_detector_int8.onnx` (weight 0.6)
  - `model3.onnx` (weight 0.4)
- Each model scores the image twice — once normally, once mirror-flipped (test-time augmentation) — and the two passes are averaged.
- The two models' averaged scores are combined using their configured weights into a single AI-probability score.
- A colored outline + badge (🤖 AI / 📸 Real) is painted onto the image based on that score.

Everything — model loading, preprocessing, and inference — runs locally via [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (WASM, with a WebGPU fallback). No image data, scores, or telemetry are ever sent off-device.

## Accuracy — please read before relying on this

This is an early-stage, experimental project. The ensemble weighting was tuned on a **small internal test set of 29 images** and reached **~72.6% balanced accuracy** on that set.

That number should **not** be read as a general-purpose accuracy figure:
- 29 images is too small a sample to be statistically meaningful.
- The test images came from a limited number of sources, so the model may be picking up on source-specific artifacts (compression, resolution, style) rather than a truly general "AI vs. real" signal.
- It has not been validated against a larger, independently-sourced benchmark.

In short: treat the badge as a rough, unverified signal — not a verdict. Contributions that help build a larger, more diverse labeled evaluation set are very welcome (see below).

## Installation (unpacked, for development/testing)

1. Clone this repo (see note on large files below).
2. Go to `chrome://extensions`.
3. Enable **Developer mode** (top right).
4. Click **Load unpacked** and select the repo folder.
5. Browse normally — badges will appear on qualifying images (>150×150px rendered size) as they load.

## A note on large files

This repo includes two model files and an ONNX Runtime WASM binary that exceed GitHub's 100MB per-file limit:

| File | Size |
|---|---|
| `vit_ai_detector_int8.onnx` | ~306 MB |
| `ort-wasm-simd-threaded.jsep.wasm` | ~26 MB |
| `model3.onnx` | ~89 MB |

These are tracked with [Git LFS](https://git-lfs.com/). Install Git LFS before cloning:

```bash
git lfs install
git clone <your-repo-url>
```

If you fork or re-upload this project, make sure `git lfs track` covers `*.onnx` and `*.wasm` (see `.gitattributes`), or GitHub will reject the push.

## Project structure

```
manifest.json              Extension manifest (MV3)
background.js              Service worker: queues images, manages the offscreen document lifecycle
content.js                 Watches the page for images, sends them for analysis, paints result badges
offscreen.html / offscreen.js   Offscreen document: loads both ONNX models and runs inference
ort.min.js                 ONNX Runtime Web (bundled)
ort-wasm-simd-threaded.jsep.mjs / .wasm   ONNX Runtime WASM backend (bundled)
vit_ai_detector_int8.onnx  Model 1 (ViT, int8 quantized)
model3.onnx                Model 2
```

## Known limitations

- Accuracy is unverified beyond the small internal test set described above (see "Accuracy" section).
- Only images larger than 150×150px (rendered) are analyzed.
- Inference runs per-image on CPU (WASM); pages with many large images may take a few seconds to fully annotate.
- Each analysis job has a 20-second timeout; the model boot itself is capped at ~10 seconds.

## Contributing

The most valuable contribution right now is a larger, more diverse labeled evaluation set (real photos + AI-generated images from a wide range of generators and sources) so the ensemble weights and reported accuracy can be properly validated rather than tuned on 29 images.

## License

MIT — see `LICENSE`.
