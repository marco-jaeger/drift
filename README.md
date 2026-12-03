# DRIFT: **D**etection and **R**e-**I**dentification of Icebergs as **F**low **T**racers

[![Python](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23809054.svg)](https://doi.org/10.5281/zenodo.23809054)

This repository provides an automated multi-object tracking framework that
detects and tracks icebergs from time-lapse imagery and turns their
trajectories into velocity fields to reveal circulation patterns within
glacier fjords.

<table>
  <tr>
    <td width="33%" align="center"><img src="https://github.com/marco-jaeger/drift/releases/download/v1.0.0/detections.jpg" height="170" alt="Detected icebergs with bounding boxes"></td>
    <td width="33%" align="center"><img src="https://github.com/marco-jaeger/drift/releases/download/v1.0.0/tracking.gif" height="170" alt="Tracked icebergs with segmented outlines"></td>
    <td width="33%" align="center"><img src="https://github.com/marco-jaeger/drift/releases/download/v1.0.0/tracks_pixel.png" height="170" alt="Trajectories in image space coloured by drift speed"></td>
  </tr>
  <tr>
    <td align="center"><b>Detection</b></td>
    <td align="center"><b>Tracking and outlines</b></td>
    <td align="center"><b>Trajectories in image space</b></td>
  </tr>
  <tr>
    <td align="center"><img src="https://github.com/marco-jaeger/drift/releases/download/v1.0.0/tracks_map.png" height="170" alt="UTM trajectories coloured by drift speed"></td>
    <td align="center"><img src="https://github.com/marco-jaeger/drift/releases/download/v1.0.0/circulation_vectors.png" height="170" alt="Gridded velocity vectors"></td>
    <td align="center"><img src="https://github.com/marco-jaeger/drift/releases/download/v1.0.0/circulation_streamlines.png" height="170" alt="Circulation streamlines"></td>
  </tr>
  <tr>
    <td align="center"><b>Georeferenced Trajectories</b></td>
    <td align="center"><b>Velocity field</b></td>
    <td align="center"><b>Circulation Streamlines</b></td>
  </tr>
</table>



## Key Features
- Hybrid association of appearance and motion to track hundreds to thousands icebergs per frame, across varying conditions
- Iceberg outlines from SAM, giving per-iceberg sizes and waterline-based
  tracer points
- Camera projection turning pixel tracks into georeferenced trajectories in UTM coordinates, drift velocities and streamline
  fields, optionally split by iceberg size or time window
- Start right away with the pretrained detection and embedding models, or
  train from scratch on your own annotated data
- Built-in visualization at every stage: annotated frames, videos, and GIFs



## Installation

Make sure [uv](https://docs.astral.sh/uv/) is installed on your system.

```bash
git clone https://github.com/marco-jaeger/drift.git
cd drift

uv sync
```

## Data and Models

The trained models and the dataset of the paper are on Zenodo:
[doi.org/10.5281/zenodo.23809054](https://doi.org/10.5281/zenodo.23809054).
Download and unpack them inside the repository folder, so they land in
`models/`, `data/`, and `results/`.

**Models only** (to run DRIFT on your own images, 0.2 GB):

```bash
cd drift
curl -L -o models.zip "https://zenodo.org/records/23809055/files/models.zip?download=1"
unzip models.zip
```

Put your images into `data/<name>/<sequence>/images/`. Georeferencing also needs
a calibrated camera model (`data/<name>/camera.json`), and an optional water mask
(`data/<name>/mask.jpg`) removes detections on land and glacier ice (see
[docs](docs/pipeline.md)). For the EKaS hill camera, both files are in
`ekas-hill.zip`:

```bash
curl -L -o ekas-hill.zip "https://zenodo.org/records/23809055/files/ekas-hill.zip?download=1"
unzip -j ekas-hill.zip data/ekas-hill/camera.json data/ekas-hill/mask.jpg -d data/<name>/
```

**Models and data** (to reproduce the paper, 7.2 GB):

```bash
cd drift
for f in models ekas-hill-train ekas-hill ekas-fjord eqip-sermia detections_tracks embeddings; do
  curl -L -o "$f.zip" "https://zenodo.org/records/23809055/files/$f.zip?download=1"
  unzip -q "$f.zip"
done
```

## Pipeline

```bash
uv run src/run.py <command> [key=value ...]
```

| Command           | Module           | Purpose                                            |
|-------------------|------------------|----------------------------------------------------|
| `train-detection` | detection.py     | Train Faster R-CNN (k-fold) on the train dataset   |
| `detect`          | detection.py     | Multi-scale sliding-window detection (+embeddings) |
| `train-embedding` | embedding.py     | Train the DINOv2 appearance model                  |
| `embed`           | embedding.py     | Embeddings for detections or ground truth          |
| `track`           | tracking.py      | Multi-object tracking                              |
| `eval`            | evaluation.py    | CLEAR/Identity metrics vs ground truth             |
| `visualize`       | visualize.py     | Annotated frames (boxes/IDs/outlines), video, GIF  |
| `extract-outlines`| outlines.py      | Segment tracked detections (SAM or Otsu)           |
| `georeference`    | georeference.py  | Project tracks to UTM, sizes, trajectory figures   |
| `circulation`     | circulation.py   | Gridded velocity fields and streamline panels      |

Defaults live in each module's config dataclass; CLI `key=value` overrides
them. Every command writes the fully resolved config next to its outputs. 

Typical chain on a new dataset:

```bash
uv run src/run.py detect dataset=ekas-hill
uv run src/run.py track dataset=ekas-hill
uv run src/run.py extract-outlines dataset=ekas-hill   # optional and slow, but gives more precise positions and iceberg sizes
uv run src/run.py georeference dataset=ekas-hill
uv run src/run.py circulation dataset=ekas-hill
uv run src/run.py visualize dataset=ekas-hill draw_outlines=true
```

For a step-by-step walkthrough with more detailed explanations see [docs](docs/).

### 24h time-lapse video
[![24h timelapse](https://github.com/marco-jaeger/drift/releases/download/v1.0.0/24h_timelapse_thumb.jpg)](https://github.com/marco-jaeger/drift/releases/download/v1.0.0/24h_timelapse.mp4)


## License

DRIFT is released under the [MIT license](LICENSE).

**Happy tracking!**
