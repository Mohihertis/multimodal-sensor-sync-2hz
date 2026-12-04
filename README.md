# Multimodal Sensor Sync at 2 Hz

> **Status: Work in progress.** This is an experimental implementation, not a finished or validated dataset release. The code and four synthetic tests are available, but final end-to-end verification evidence for the real acquisition and a shareable sample have not yet been published. The selection counts below are provisional log results.

Camera, LiDAR, and millimeter-wave radar timestamp alignment for building a continuous 2 Hz dataset from asynchronous recordings.

The pipeline uses LiDAR as the time reference. It estimates a fixed camera offset and a linear radar clock model, then creates a strict 500 ms target grid. Each slot gets at most one unused source file from each modality. A slot that fails the measured timing thresholds is recorded as missing instead of being filled with a distant frame.

## Features

- Parses camera SEI timestamps, radar timestamps from `seconds_fraction.json`, and LiDAR timestamps from `cloud_<epoch>.pcd` filenames.
- Checks the camera image-to-timestamp mapping against video PTS and SEI positions with `ffprobe`.
- Keeps epoch timestamps as integer nanoseconds; centers time before fitting radar drift.
- Derives hard matching thresholds from sampling periods and nearest-neighbor residuals, with optional CLI overrides.
- Reports clock offsets, radar drift in ppm, quality grades, missing slots, source traceability, and continuity breaks.
- Copies selected files only in the `materialize` phase. The other phases inspect or write metadata and plots.
- Prints copy progress every 100 triplets during `materialize`.

## Requirements

- Python 3.10 or newer
- [FFmpeg](https://ffmpeg.org/) with `ffprobe` on `PATH` (for camera video mapping)
- `matplotlib` for the QA plots

```bash
python -m pip install -r requirements.txt
```

## Usage

Run the phases in order. Replace every path with your own acquisition paths.

```bash
python sync_camera_radar_lidar_2hz.py --phase audit \
  --camera-video /data/camera.mp4 \
  --camera-frames /data/camera_frames \
  --camera-timestamps /data/camera_frames/frame_timestamps_parsed.txt \
  --radar-dir /data/radar \
  --lidar-dir /data/lidar \
  --output /data/synced_2hz
```

For the remaining phases, use the same path arguments and change `--phase` to `calibrate`, then `select`, `materialize`, and `verify`. `--phase all` runs all five phases in that order. To inspect the first 20 target slots before a full selection, add `--max-target-slots 20` to `--phase select`; omit it for the full dataset. No phase randomly samples or globally sorts triplets by quality.

On Windows CMD, use one line per phase and double-quote paths containing spaces. Run `python sync_camera_radar_lidar_2hz.py --help` for all options.

Run the synthetic checks without any sensor files:

```bash
python -m unittest discover -s tests -v
```

## Output

```text
output/
  camera/000000.jpg
  lidar/000000.pcd
  radar/000000.json
  metadata/
    source_audit.json
    clock_model.json
    candidate_triplets.csv
    selected_manifest.csv
    missing_slots.csv
    continuity_report.json
    verification.json
  qa/
    time_residuals.png
    interval_histogram.png
    missing_slots_timeline.png
```

`target_index` preserves the actual position on the 500 ms grid even when slots are missing. `frame_id` numbers the selected files consecutively. A new `sequence_id` starts after each missing target slot. The manifest contains original paths, original and corrected timestamps, timing errors, and the A–D quality grade.

The source audit can inspect an optional older manifest with `--old-dataset`. Its grid and LiDAR/radar selections are reused only when the time range and original filenames match the current acquisition.

## Example run

In one 20-minute acquisition, the pipeline parsed 17,980 camera timestamps for 17,996 extracted images, 12,002 radar files, and 11,998 LiDAR files. Its selection log reported 2,389 theoretical slots, 2,385 selected triplets, and 4 missing slots. This is a log excerpt, not an independently published dataset or final `verify` report; run `--phase verify` on your own materialized output. The counts are not a fixed output size or benchmark.

## Remaining work

- Publish a redacted `verify` report, continuity summary, and QA plots from a complete real-data run.
- Reconcile the selection log with the older 2,392-triplet reference dataset and document any grid or time-range differences.
- Add end-to-end tests for missing slots, sequence boundaries, source-file uniqueness, materialization, and verification.
- Provide a small, authorized, privacy-reviewed sample and a complete Windows CMD walkthrough. Raw recordings are not part of this repository.

## Data handling

This repository contains code and documentation only. Video, JPG, PCD, radar JSON, manifests with local source paths, and materialized datasets are intentionally excluded. Review the rights and privacy of any acquisition before sharing its data separately.
