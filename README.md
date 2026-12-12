# TEM Particle Morphometry

Measure individual particles in transmission electron microscopy (TEM) images. The `tem` CLI reads original grayscale TIFFs and COCO segmentation masks. It exports per-particle measurements, sample summaries, and optional overlays with annotation IDs.

## Measure the bundled example

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the repository root. The project uses Python 3.12. This example runs on a CPU.

```bash
uv sync --locked
uv run --locked tem measure \
  --images examples/synthetic-tem/fields \
  --coco examples/synthetic-tem/instances.coco.json \
  --out runs/example \
  --no-overlays
```

Open `runs/example/particles.csv`. The example yields 56 particle rows across four synthetic views, including an empty control. The CSV includes projected area, equivalent circular diameter, ellipse axes, Feret diameters, circularity, solidity, hole measurements, and mean raw intensity. Remove `--no-overlays` to write annotated PNGs. The output also includes `summary.csv`, `size_distribution.csv`, and `run.json` with source hashes and measurement definitions.

For your own data, set `--images` to the TIFF directory and `--coco` to a COCO JSON that names those files. The measurement command supports polygon and run-length-encoded segmentations. Physical units require a pixel scale. For anisotropic images, supply `x_nm_per_px` and `y_nm_per_px` in the TIFF metadata or COCO image record. The example uses `nm_per_px` for square pixels. The program decodes each mask within its bounding box in memory.

## Generate synthetic data and run the tests

```bash
uv run --locked python scripts/generate_synthetic_tem.py \
  --out data/synthetic/generated --fields 2 --pixels 256 --cell-pixels 1024 --seed 42 --cell-truth
uv run --locked pytest
```

The generator writes grayscale TIFFs and reference masks with known geometry. It can also generate 2K, 4K, and 8K scenes for tiling experiments. [Example data and provenance](examples/synthetic-tem/README.md)

## Set up optional SAM 3.1 inference

Use a Linux machine with an NVIDIA GPU and a driver compatible with CUDA 12.8. Obtain download access through the [official Meta SAM 3.1 repository](https://huggingface.co/facebook/sam3.1) and authenticate with Hugging Face.

```bash
uv sync --locked --extra gpu
uv run --locked --extra gpu hf download facebook/sam3.1 sam3.1_multiplex.pt \
  --local-dir models/SAM3.1
uv run --locked --extra gpu tem run \
  --input examples/synthetic-tem/fields \
  --out runs/sam31-demo
```

Set `--checkpoint` or `TEM_SAM31_CHECKPOINT` to use a checkpoint in a different directory. On a shared GPU cluster, run the commands that use the GPU inside a scheduler allocation. CUDA and the pinned SAM module have passed runtime checks on an A100. End-to-end runs with the official checkpoint and accuracy checks on real TEM images are pending.

## Project notes

- [Technical notes in Chinese](docs/tem-image-processing.zh-CN.md) explain imaging assumptions and measurement definitions.
- [Roadmap in Chinese](docs/roadmap.zh-CN.md) records the processing design and acceptance criteria.

Project code and the bundled synthetic examples use the [MIT license](LICENSE). Meta distributes the SAM 3.1 checkpoint under its [own terms](https://huggingface.co/facebook/sam3.1).
