# SVG Vectorizer Studio

**English** | [日本語](README.ja.md)

A high-precision raster-to-SVG vectorization toolset powered by **Real-ESRGAN 4x AI super-resolution**, **AVX2 + OpenMP native C acceleration**, edge-preserving bilateral filtering, K-Means color quantization, and OpenCV contour tracing with Bezier curve fitting.

## Features

- **Real-ESRGAN 4x AI Upscaling (ONNX Runtime)**: Enhances blurry or low-resolution illustrations before vectorization. Automatically downloads `RealESRGAN_x4plus_anime_6B.pth` and exports it to ONNX on first run.
- **Native C Core Acceleration (`src/native_core.c`)**: Compiled with AVX2 + OpenMP on Windows for fast palette assignment, despeckling, mask dilation, and Bezier path generation (with automatic Python fallback).
- **Dark Line Art Protection**: Preserves crisp ink outlines and dark edges as a dedicated top-level Bezier layer while eliminating seam gaps between adjacent color regions.
- **Bilingual Desktop GUI (`src/svg_vectorizer_gui.py`)**: Real-time parameter controls, presets, zoom/pan preview, original/vector comparison, and an **EN / JA language toggle** (auto-detected from OS locale).
- **Lightweight Compression & Restoration Modes**: Optional filters to prune tiny noise contours for smaller SVGs or denoise/sharpen rough input images.
- **CLI Support (`src/vectorize_cli.py`)**: Scriptable command-line interface for automation and batch workflows.

## Benchmark (Real-World Photo: 2000×1500px)

Comparison against `vtracer` (default color spline preset: `layer_difference=16`, `hierarchical=stacked`, `filter_speckle=4`) on a challenging sky/cloud/ocean photo with smooth gradients and fine sea foam:

| Tool | Time | Paths | SVG Size | PSNR (higher is better) | MAE (lower is better) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `vtracer` (color spline) | 7.24 s | 9,298 | 5,418 KB | 17.30 dB | 26.49 |
| **SVG Vectorizer Studio (Standard)** | 5.52 s | 75,378 | 19,242 KB | **34.39 dB** | **3.35** |
| **SVG Vectorizer Studio (Compress)** | **3.31 s** | 19,708 | **2,969 KB** | **33.17 dB (+15.87 dB)** | **3.44** |

### Full Comparison
![Full Photo Benchmark](docs/images/benchmark_photo_full.png)

### Zoomed Comparison (Horizon, Clouds & Sea Foam)
![Zoomed Photo Benchmark](docs/images/benchmark_photo_crop.png)

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the Desktop GUI

```bash
python src/svg_vectorizer_gui.py
```

On Windows, you can also double-click `SVG_Vectorizer_Studio.bat` (or `SVG_Vectorizer_Studio.vbs` to launch without a console window).

### 3. Command-Line Usage

```bash
# Basic conversion
python src/vectorize_cli.py input.jpg -o output.svg -k 96

# With Real-ESRGAN 4x AI upscaling and lightweight compression
python src/vectorize_cli.py input.png -o output.svg --ai --compress
```

### CLI Options

| Option | Default | Description |
| --- | --- | --- |
| `-o`, `--output` | `<input>.svg` | Output SVG file path |
| `-k`, `--colors` | `96` | Number of color clusters |
| `--smooth` | `5` | Bilateral smoothing strength |
| `--eps` | `0.35` | Bezier curve approximation epsilon (lower = finer) |
| `--min-area` | `0.8` | Minimum contour area to keep |
| `--stroke` | `1.00` | Gap compensation and line art strength |
| `--no-preserve-lines` | off | Disable dark line art top-layer protection |
| `--restore` | off | Enable denoising and edge sharpening pre-processing |
| `--ai` | off | Enable Real-ESRGAN 4x AI super-resolution |
| `--compress` | off | Enable lightweight compression mode |

## Project Structure

```text
svg-vectorizer-studio/
├── src/
│   ├── svg_vectorizer_gui.py   # Bilingual Tkinter desktop GUI
│   ├── vectorize_cli.py        # CLI tool & core vectorization pipeline
│   ├── ai_upscaler.py          # Real-ESRGAN ONNX Runtime upscaler
│   ├── native_core.c           # AVX2 + OpenMP native C extension source
│   ├── native_core.py          # ctypes loader & MSVC auto-build helper
│   ├── native_core_v6.dll      # Prebuilt Windows x64 native core
│   └── app_icon.ico            # Application icon
├── SVG_Vectorizer_Studio.bat   # Windows launcher
├── SVG_Vectorizer_Studio.vbs   # Windows silent launcher
├── requirements.txt
├── LICENSE
├── README.md
└── README.ja.md
```

## Notes

- Pre-trained model weights (`models/*.pth`, `models/*.onnx`) are excluded from the repository and downloaded automatically on first AI run.
- To rebuild `native_core_v6.dll` on Windows, install Visual Studio Build Tools (MSVC `cl.exe`); `src/native_core.py` will compile it automatically if the DLL is missing.

## License

[MIT License](LICENSE)

### Third-Party Credits

- **Real-ESRGAN** (`RealESRGAN_x4plus_anime_6B`, downloaded automatically at runtime): Copyright (c) 2021, Xintao Wang — [BSD 3-Clause License](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE).
