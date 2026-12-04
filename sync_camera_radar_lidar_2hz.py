#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
相机 / 激光雷达 / 毫米波雷达连续 2 Hz 数据集重构。

设计原则
--------
1. 全部 epoch 时间戳以 int 纳秒保存；只在计算短时间残差和线性回归时使用浮点数。
2. 以 LiDAR 时间轴为参考，在公共时间范围内建立严格 500 ms 网格。
3. 每个网格位置按时间顺序做最近邻、一对一匹配；不做全局质量排序。
4. 超过数据驱动硬阈值的网格位置记录为 missing slot，不强行补帧。
5. materialize 只复制，不移动、不删除、不修改源文件。
6. 旧 manifest 只有同时通过时间范围和原始 LiDAR/Radar 文件名验证后才可复用。

典型工作流
----------
python sync_camera2_radar_lidar_2hz.py --phase audit ...
python sync_camera2_radar_lidar_2hz.py --phase calibrate ...
python sync_camera2_radar_lidar_2hz.py --phase select ...
python sync_camera2_radar_lidar_2hz.py --phase materialize ...
python sync_camera2_radar_lidar_2hz.py --phase verify ...

也可使用 --phase all。建议先分阶段检查 metadata，再运行 materialize。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
from bisect import bisect_left
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence


NS_PER_SECOND = 1_000_000_000
NS_PER_MS = 1_000_000
DEFAULT_GRID_MS = 500
CAMERA_IMAGE_RE = re.compile(r"^output_(\d+)\.jpg$", re.IGNORECASE)
RADAR_RE = re.compile(r"^(\d{10})_(\d{1,9})\.json$", re.IGNORECASE)
LIDAR_RE = re.compile(r"^cloud_(\d+)\.pcd$", re.IGNORECASE)


CAMERA_INDEX_FIELDS = [
    "camera_ordinal",
    "camera_image_index",
    "camera_name",
    "camera_path",
    "camera_raw_timestamp_ns",
    "camera_timestamp_source_order",
    "video_pts_ms",
    "video_has_user_data_sei",
]
RADAR_INDEX_FIELDS = [
    "radar_ordinal",
    "radar_name",
    "radar_path",
    "radar_raw_timestamp_ns",
]
LIDAR_INDEX_FIELDS = [
    "lidar_ordinal",
    "lidar_name",
    "lidar_path",
    "lidar_raw_timestamp_ns",
    "parsed_timestamp_unit",
]

MANIFEST_FIELDS = [
    "frame_id",
    "sequence_id",
    "target_index",
    "target_timestamp",
    "target_timestamp_ns",
    "camera_source_name",
    "camera_source_path",
    "lidar_source_name",
    "lidar_source_path",
    "radar_source_name",
    "radar_source_path",
    "camera_raw_timestamp_ns",
    "camera_corrected_timestamp_ns",
    "lidar_raw_timestamp_ns",
    "lidar_corrected_timestamp_ns",
    "radar_raw_timestamp_ns",
    "radar_corrected_timestamp_ns",
    "camera_target_error_ms",
    "abs_camera_target_error_ms",
    "lidar_target_error_ms",
    "abs_lidar_target_error_ms",
    "radar_target_error_ms",
    "abs_radar_target_error_ms",
    "camera_lidar_error_ms",
    "abs_camera_lidar_error_ms",
    "radar_lidar_error_ms",
    "abs_radar_lidar_error_ms",
    "camera_radar_error_ms",
    "abs_camera_radar_error_ms",
    "quality_grade",
    "grid_source",
    "old_manifest_lidar_reused",
    "old_manifest_radar_reused",
]

CANDIDATE_FIELDS = [
    "frame_id",
    "sequence_id",
    "target_index",
    "target_timestamp",
    "target_timestamp_ns",
    "status",
    "missing_reason",
    "camera_source_name",
    "camera_source_path",
    "lidar_source_name",
    "lidar_source_path",
    "radar_source_name",
    "radar_source_path",
    "camera_raw_timestamp_ns",
    "camera_corrected_timestamp_ns",
    "lidar_raw_timestamp_ns",
    "lidar_corrected_timestamp_ns",
    "radar_raw_timestamp_ns",
    "radar_corrected_timestamp_ns",
    "camera_target_error_ms",
    "abs_camera_target_error_ms",
    "lidar_target_error_ms",
    "abs_lidar_target_error_ms",
    "radar_target_error_ms",
    "abs_radar_target_error_ms",
    "camera_lidar_error_ms",
    "abs_camera_lidar_error_ms",
    "radar_lidar_error_ms",
    "abs_radar_lidar_error_ms",
    "camera_radar_error_ms",
    "abs_camera_radar_error_ms",
    "quality_grade",
    "grid_source",
    "old_manifest_lidar_reused",
    "old_manifest_radar_reused",
]


def log(message: str) -> None:
    print(message, flush=True)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{description}不存在: {path}")


def require_dir(path: Path, description: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"{description}不存在: {path}")


def percentile(values: Sequence[float | int], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = min(1.0, max(0.0, q)) * (len(ordered) - 1)
    lo = int(math.floor(position))
    hi = int(math.ceil(position))
    if lo == hi:
        return float(ordered[lo])
    fraction = position - lo
    return float(ordered[lo]) * (1.0 - fraction) + float(ordered[hi]) * fraction


def mad(values: Sequence[float | int]) -> float:
    if not values:
        return 0.0
    center = statistics.median(values)
    return float(statistics.median(abs(float(v) - float(center)) for v in values))


def stats_ms_from_ns(values_ns: Sequence[int]) -> dict[str, Any]:
    if not values_ns:
        return {"count": 0}
    values_ms = [float(v) / NS_PER_MS for v in values_ns]
    return {
        "count": len(values_ms),
        "min": min(values_ms),
        "mean": statistics.fmean(values_ms),
        "p50": percentile(values_ms, 0.50),
        "p95": percentile(values_ms, 0.95),
        "p99": percentile(values_ms, 0.99),
        "max": max(values_ms),
    }


def signed_and_abs_stats_ms(residuals_ns: Sequence[int]) -> dict[str, Any]:
    if not residuals_ns:
        return {"count": 0}
    signed_ms = [r / NS_PER_MS for r in residuals_ns]
    abs_ns = [abs(r) for r in residuals_ns]
    return {
        "signed": {
            "count": len(signed_ms),
            "min": min(signed_ms),
            "mean": statistics.fmean(signed_ms),
            "p50": percentile(signed_ms, 0.50),
            "p95": percentile(signed_ms, 0.95),
            "p99": percentile(signed_ms, 0.99),
            "max": max(signed_ms),
        },
        "absolute": stats_ms_from_ns(abs_ns),
    }


def series_audit(timestamps_ns: Sequence[int]) -> dict[str, Any]:
    if not timestamps_ns:
        return {"count": 0}
    diffs = [timestamps_ns[i] - timestamps_ns[i - 1] for i in range(1, len(timestamps_ns))]
    positive = [x for x in diffs if x > 0]
    period_stats = stats_ms_from_ns(positive)
    median_period_ns = statistics.median(positive) if positive else None
    return {
        "count": len(timestamps_ns),
        "start_timestamp_ns": int(timestamps_ns[0]),
        "end_timestamp_ns": int(timestamps_ns[-1]),
        "duration_s": (timestamps_ns[-1] - timestamps_ns[0]) / NS_PER_SECOND,
        "duplicate_interval_count": sum(1 for x in diffs if x == 0),
        "negative_interval_count": sum(1 for x in diffs if x < 0),
        "interval_ms": period_stats,
        "interval_mad_ms": mad(positive) / NS_PER_MS if positive else None,
        "nominal_hz_from_median": (
            NS_PER_SECOND / float(median_period_ns) if median_period_ns else None
        ),
    }


def ns_to_error_ms(value_ns: Optional[int]) -> Any:
    if value_ns is None:
        return ""
    return value_ns / NS_PER_MS


def infer_epoch_unit_and_to_ns(value: int) -> tuple[str, int]:
    magnitude = abs(value)
    if magnitude >= 100_000_000_000_000_000:
        return "ns", value
    if magnitude >= 100_000_000_000_000:
        return "us", value * 1_000
    if magnitude >= 100_000_000_000:
        return "ms", value * NS_PER_MS
    if magnitude >= 1_000_000_000:
        return "s", value * NS_PER_SECOND
    raise ValueError(f"无法判断 epoch 时间戳单位: {value}")


def parse_decimal_epoch_to_ns(text: str) -> int:
    stripped = text.strip()
    if re.fullmatch(r"[+-]?\d+", stripped):
        _, value_ns = infer_epoch_unit_and_to_ns(int(stripped))
        return value_ns
    number = Decimal(stripped)
    return int((number * Decimal(NS_PER_SECOND)).to_integral_value(rounding=ROUND_HALF_UP))


def decode_user_data_hex(hex_text: str) -> str:
    return bytes.fromhex(hex_text).decode("ascii").strip("\x00\r\n ")


def parse_camera_timestamp_file(path: Path) -> tuple[list[int], dict[str, Any]]:
    require_file(path, "相机 SEI 时间戳文件")
    user_data_re = re.compile(r"User Data=([0-9A-Fa-f]+)")
    integer_re = re.compile(r"(?<!\d)(\d{10,19})(?!\d)")
    pts_re = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")
    timestamps: list[int] = []
    modes: Counter[str] = Counter()
    bad_lines: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line_number, line in enumerate(f, start=1):
            value_ns: Optional[int] = None
            match = user_data_re.search(line)
            try:
                if match:
                    decoded = decode_user_data_hex(match.group(1))
                    value_ns = parse_decimal_epoch_to_ns(decoded)
                    modes["user_data_hex"] += 1
                else:
                    match = integer_re.search(line)
                    if match:
                        value_ns = parse_decimal_epoch_to_ns(match.group(1))
                        modes["plain_epoch"] += 1
                    else:
                        match = pts_re.search(line)
                        if match:
                            value_ns = int(
                                (Decimal(match.group(1)) * Decimal(NS_PER_SECOND)).to_integral_value(
                                    rounding=ROUND_HALF_UP
                                )
                            )
                            modes["relative_pts"] += 1
            except Exception as exc:
                bad_lines.append({"line": line_number, "error": str(exc), "text": line[:200]})
                continue
            if value_ns is not None:
                timestamps.append(value_ns)
    if not timestamps:
        raise RuntimeError(f"未从相机时间戳文件解析出时间戳: {path}")
    if any(timestamps[i] <= timestamps[i - 1] for i in range(1, len(timestamps))):
        raise RuntimeError("相机 SEI 时间戳不是严格递增，需先检查解析文件")
    return timestamps, {
        "mode_counts": dict(modes),
        "bad_line_count": len(bad_lines),
        "bad_line_examples": bad_lines[:20],
    }


def enumerate_camera_images(directory: Path) -> list[dict[str, Any]]:
    require_dir(directory, "相机图像目录")
    rows: list[dict[str, Any]] = []
    for path in directory.iterdir():
        if not path.is_file():
            continue
        match = CAMERA_IMAGE_RE.match(path.name)
        if not match:
            continue
        rows.append(
            {
                "image_index": int(match.group(1)),
                "name": path.name,
                "path": str(path.resolve()),
            }
        )
    rows.sort(key=lambda x: (x["image_index"], x["name"]))
    if not rows:
        raise RuntimeError(f"未找到 output_*.jpg: {directory}")
    indices = [x["image_index"] for x in rows]
    if len(indices) != len(set(indices)):
        raise RuntimeError("相机图像编号重复")
    return rows


def probe_video_frames(video_path: Path, ffprobe_exe: str) -> list[dict[str, Any]]:
    require_file(video_path, "相机视频")
    command = [
        ffprobe_exe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_frames",
        "-show_entries",
        "frame=pts_time,best_effort_timestamp_time:frame_side_data=side_data_type",
        "-of",
        "compact=p=0:nk=0",
        str(video_path),
    ]
    log("  正在只读扫描视频逐帧 PTS/SEI side-data；4K 20 分钟视频可能需要数分钟……")
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"未找到 ffprobe（当前值: {ffprobe_exe}）。请安装 FFmpeg 或用 --ffprobe 指定路径。"
        ) from exc
    assert process.stdout is not None
    frames: list[dict[str, Any]] = []
    pts_pattern = re.compile(
        r"(?:best_effort_timestamp_time|pts_time)=(-?\d+(?:\.\d+)?)"
    )
    for line in process.stdout:
        match = pts_pattern.search(line)
        if not match:
            continue
        frames.append(
            {
                "ordinal": len(frames),
                "pts_ms": float(match.group(1)) * 1000.0,
                "has_user_data_sei": "User Data Unregistered SEI message" in line,
            }
        )
    stderr = process.stderr.read() if process.stderr is not None else ""
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"ffprobe 失败（exit={return_code}）: {stderr[-2000:]}")
    if not frames:
        raise RuntimeError("ffprobe 未返回任何视频帧")
    return frames


def linear_fit_centered(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    if len(x) != len(y) or len(x) < 2:
        raise RuntimeError("线性拟合至少需要两个成对样本")
    x_mean = statistics.fmean(x)
    y_mean = statistics.fmean(y)
    denominator = sum((v - x_mean) ** 2 for v in x)
    if denominator <= 0:
        raise RuntimeError("线性拟合自变量方差为零")
    slope = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y)) / denominator
    intercept = y_mean - slope * x_mean
    return slope, intercept


def camera_pts_alignment_metrics(
    timestamp_ns: Sequence[int],
    video_frames: Sequence[dict[str, Any]],
    mapping: Sequence[int],
) -> dict[str, Any]:
    x_ref = timestamp_ns[len(timestamp_ns) // 2]
    x = [(t - x_ref) / NS_PER_MS for t in timestamp_ns]
    y = [float(video_frames[j]["pts_ms"]) for j in mapping]
    slope, intercept = linear_fit_centered(x, y)
    for _ in range(3):
        residuals = [yy - (slope * xx + intercept) for xx, yy in zip(x, y)]
        center = statistics.median(residuals)
        scale = max(0.001, 1.4826 * mad(residuals))
        keep = [abs(r - center) <= 4.5 * scale for r in residuals]
        if sum(keep) < max(100, len(x) // 2):
            break
        slope, intercept = linear_fit_centered(
            [xx for xx, ok in zip(x, keep) if ok],
            [yy for yy, ok in zip(y, keep) if ok],
        )
    residuals = [yy - (slope * xx + intercept) for xx, yy in zip(x, y)]
    abs_residuals = [abs(r) for r in residuals]
    return {
        "pts_ms_per_camera_ms": slope,
        "pts_intercept_at_camera_reference_ms": intercept,
        "camera_reference_timestamp_ns": int(x_ref),
        "alignment_residual_ms": {
            "count": len(abs_residuals),
            "min": min(abs_residuals),
            "mean": statistics.fmean(abs_residuals),
            "p50": percentile(abs_residuals, 0.50),
            "p95": percentile(abs_residuals, 0.95),
            "p99": percentile(abs_residuals, 0.99),
            "max": max(abs_residuals),
        },
    }


def align_camera_timestamps_to_video(
    timestamp_ns: Sequence[int],
    video_frames: Sequence[dict[str, Any]],
) -> tuple[list[int], dict[str, Any]]:
    """
    把按出现顺序解析的 SEI 时间戳映射到视频帧 ordinal。

    如果带 User Data SEI side-data 的视频帧数量与解析时间戳数量完全一致，
    直接使用 side-data 位置。否则用视频 PTS 与相机绝对时间的相对变化做
    带限单调动态规划：每个时间戳只能映射到一个视频帧，且帧 ordinal 严格递增。
    """
    n = len(timestamp_ns)
    m = len(video_frames)
    if n > m:
        raise RuntimeError(f"相机时间戳数 {n} 大于视频帧数 {m}，无法一对一映射")
    sei_positions = [i for i, frame in enumerate(video_frames) if frame["has_user_data_sei"]]
    if len(sei_positions) == n:
        mapping = sei_positions
        method = "ffprobe_side_data_exact"
    else:
        difference = m - n
        if difference > max(1000, int(0.10 * m)):
            raise RuntimeError(
                f"视频帧数与相机时间戳数相差 {difference}，超出安全自动对齐范围"
            )
        pts_ms = [float(frame["pts_ms"]) for frame in video_frames]
        timestamp_ref = timestamp_ns[0]
        camera_elapsed_ms = [(t - timestamp_ref) / NS_PER_MS for t in timestamp_ns]
        duration = max(1e-9, camera_elapsed_ms[-1] - camera_elapsed_ms[0])
        slope = (pts_ms[-1] - pts_ms[0]) / duration
        intercept = pts_ms[0]
        mapping = list(range(n))
        backtrace: list[list[int]] = []
        for _iteration in range(3):
            typical_period_ms = statistics.median(
                pts_ms[i] - pts_ms[i - 1] for i in range(1, len(pts_ms))
                if pts_ms[i] > pts_ms[i - 1]
            )
            huber_scale = max(1.0, typical_period_ms * 0.35)
            previous = [math.inf] * (difference + 1)
            initial_back = [0] * (difference + 1)
            for skipped in range(difference + 1):
                j = skipped
                residual = pts_ms[j] - (slope * camera_elapsed_ms[0] + intercept)
                abs_residual = abs(residual)
                cost = (
                    0.5 * residual * residual
                    if abs_residual <= huber_scale
                    else huber_scale * (abs_residual - 0.5 * huber_scale)
                )
                if sei_positions and not video_frames[j]["has_user_data_sei"]:
                    cost += 2.0 * huber_scale * huber_scale
                previous[skipped] = cost
            backtrace = [initial_back]
            for i in range(1, n):
                current = [math.inf] * (difference + 1)
                predecessors = [0] * (difference + 1)
                prefix_value = math.inf
                prefix_index = 0
                for skipped in range(difference + 1):
                    if previous[skipped] < prefix_value:
                        prefix_value = previous[skipped]
                        prefix_index = skipped
                    j = i + skipped
                    residual = pts_ms[j] - (slope * camera_elapsed_ms[i] + intercept)
                    abs_residual = abs(residual)
                    cost = (
                        0.5 * residual * residual
                        if abs_residual <= huber_scale
                        else huber_scale * (abs_residual - 0.5 * huber_scale)
                    )
                    if sei_positions and not video_frames[j]["has_user_data_sei"]:
                        cost += 2.0 * huber_scale * huber_scale
                    current[skipped] = prefix_value + cost
                    predecessors[skipped] = prefix_index
                previous = current
                backtrace.append(predecessors)
            state = min(range(difference + 1), key=lambda s: previous[s])
            new_mapping = [0] * n
            for i in range(n - 1, -1, -1):
                new_mapping[i] = i + state
                if i > 0:
                    state = backtrace[i][state]
            mapping = new_mapping
            x_ref = camera_elapsed_ms[len(camera_elapsed_ms) // 2]
            x = [v - x_ref for v in camera_elapsed_ms]
            y = [pts_ms[j] for j in mapping]
            slope, centered_intercept = linear_fit_centered(x, y)
            intercept = centered_intercept - slope * x_ref
        method = "ffprobe_pts_monotonic_dp"
    if len(mapping) != n or len(set(mapping)) != n:
        raise RuntimeError("相机时间戳到视频帧的自动映射不是一对一")
    if any(mapping[i] <= mapping[i - 1] for i in range(1, len(mapping))):
        raise RuntimeError("相机时间戳到视频帧的自动映射不是严格递增")
    metrics = camera_pts_alignment_metrics(timestamp_ns, video_frames, mapping)
    video_intervals = [
        video_frames[i]["pts_ms"] - video_frames[i - 1]["pts_ms"]
        for i in range(1, len(video_frames))
        if video_frames[i]["pts_ms"] > video_frames[i - 1]["pts_ms"]
    ]
    median_video_period = statistics.median(video_intervals)
    p95_alignment = metrics["alignment_residual_ms"]["p95"]
    confidence_ratio = p95_alignment / median_video_period if median_video_period else math.inf
    metrics.update(
        {
            "method": method,
            "video_frame_count": m,
            "timestamp_count": n,
            "video_user_data_side_data_frame_count": len(sei_positions),
            "unmapped_video_frame_count": m - n,
            "first_mapped_video_ordinal": mapping[0],
            "last_mapped_video_ordinal": mapping[-1],
            "median_video_period_ms": median_video_period,
            "p95_alignment_over_median_period": confidence_ratio,
            "mapping_confidence": (
                "high"
                if method == "ffprobe_side_data_exact" or confidence_ratio <= 0.60
                else "ambiguous"
            ),
        }
    )
    return mapping, metrics


def build_camera_index(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    timestamps_ns, timestamp_parse = parse_camera_timestamp_file(args.camera_timestamps)
    images = enumerate_camera_images(args.camera_frames)
    image_indices = [x["image_index"] for x in images]
    contiguous = image_indices == list(range(image_indices[0], image_indices[0] + len(images)))
    video_frames: list[dict[str, Any]] = []
    mapping_metrics: dict[str, Any]
    if args.camera_mapping in {"auto", "ffprobe"}:
        if args.camera_video is None:
            if args.camera_mapping == "ffprobe":
                raise RuntimeError("--camera-mapping ffprobe 必须提供 --camera-video")
        else:
            video_frames = probe_video_frames(args.camera_video, args.ffprobe)
    if video_frames:
        if len(video_frames) != len(images):
            raise RuntimeError(
                f"视频帧数 {len(video_frames)} 与图像数 {len(images)} 不一致；"
                "无法验证 output 编号与视频帧 ordinal 的关系"
            )
        mapping, mapping_metrics = align_camera_timestamps_to_video(
            timestamps_ns, video_frames
        )
    else:
        if len(timestamps_ns) != len(images) and not args.allow_ambiguous_camera_mapping:
            raise RuntimeError(
                f"相机图像 {len(images)} 张、时间戳 {len(timestamps_ns)} 条。"
                "缺少视频 PTS 证据时不能安全顺序绑定。请提供 --camera-video，"
                "或明确使用 --camera-mapping sequential "
                "--allow-ambiguous-camera-mapping。"
            )
        mapping = list(range(min(len(timestamps_ns), len(images))))
        timestamps_ns = timestamps_ns[: len(mapping)]
        mapping_metrics = {
            "method": "sequential_explicit" if args.camera_mapping == "sequential" else "sequential_equal_count",
            "video_frame_count": None,
            "timestamp_count": len(timestamps_ns),
            "unmapped_video_frame_count": len(images) - len(timestamps_ns),
            "first_mapped_video_ordinal": mapping[0] if mapping else None,
            "last_mapped_video_ordinal": mapping[-1] if mapping else None,
            "mapping_confidence": (
                "user_override"
                if args.allow_ambiguous_camera_mapping and len(images) != len(timestamps_ns)
                else "high"
            ),
        }
    shifted_mapping = [ordinal + args.camera_index_shift for ordinal in mapping]
    if min(shifted_mapping) < 0 or max(shifted_mapping) >= len(images):
        raise RuntimeError("--camera-index-shift 导致图像 ordinal 越界")
    if len(set(shifted_mapping)) != len(shifted_mapping):
        raise RuntimeError("--camera-index-shift 后出现重复图像")
    rows: list[dict[str, Any]] = []
    for source_order, (timestamp_ns, ordinal) in enumerate(
        zip(timestamps_ns, shifted_mapping)
    ):
        image = images[ordinal]
        frame = video_frames[ordinal] if video_frames else None
        rows.append(
            {
                "camera_ordinal": ordinal,
                "camera_image_index": image["image_index"],
                "camera_name": image["name"],
                "camera_path": image["path"],
                "camera_raw_timestamp_ns": int(timestamp_ns),
                "camera_timestamp_source_order": source_order,
                "video_pts_ms": frame["pts_ms"] if frame else "",
                "video_has_user_data_sei": (
                    int(bool(frame["has_user_data_sei"])) if frame else ""
                ),
            }
        )
    if any(
        rows[i]["camera_raw_timestamp_ns"] <= rows[i - 1]["camera_raw_timestamp_ns"]
        for i in range(1, len(rows))
    ):
        raise RuntimeError("绑定后的相机时间戳不是严格递增")
    mapped_ordinals = {int(x["camera_ordinal"]) for x in rows}
    unmapped_examples = [
        images[i]["name"] for i in range(len(images)) if i not in mapped_ordinals
    ][:50]
    mapping_metrics.update(
        {
            "camera_index_shift_applied": args.camera_index_shift,
            "first_image_index": image_indices[0],
            "last_image_index": image_indices[-1],
            "image_numbering_contiguous": contiguous,
            "first_timestamp_mapped_image": rows[0]["camera_name"],
            "last_timestamp_mapped_image": rows[-1]["camera_name"],
            "unmapped_image_count": len(images) - len(rows),
            "unmapped_image_examples": unmapped_examples,
            "one_frame_offset_detected": bool(
                rows and rows[0]["camera_ordinal"] not in {0}
            ),
        }
    )
    if mapping_metrics.get("mapping_confidence") == "ambiguous" and not args.allow_ambiguous_camera_mapping:
        raise RuntimeError(
            "相机时间戳与视频 PTS 的自动对齐置信度不足。"
            "请检查 source_audit.json，确认后可用 "
            "--allow-ambiguous-camera-mapping 显式继续，或指定 --camera-index-shift。"
        )
    return rows, {
        "image_count": len(images),
        "timestamp_parse": timestamp_parse,
        "mapping": mapping_metrics,
        "timestamp_series": series_audit(
            [int(x["camera_raw_timestamp_ns"]) for x in rows]
        ),
    }


def build_radar_index(directory: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    require_dir(directory, "毫米波雷达目录")
    rows: list[dict[str, Any]] = []
    ignored: list[str] = []
    for path in directory.iterdir():
        if not path.is_file() or path.suffix.lower() != ".json":
            continue
        match = RADAR_RE.match(path.name)
        if not match:
            ignored.append(path.name)
            continue
        seconds = int(match.group(1))
        fraction = match.group(2)
        fraction_ns = int(fraction.ljust(9, "0"))
        timestamp_ns = seconds * NS_PER_SECOND + fraction_ns
        rows.append(
            {
                "radar_name": path.name,
                "radar_path": str(path.resolve()),
                "radar_raw_timestamp_ns": timestamp_ns,
            }
        )
    rows.sort(key=lambda x: (x["radar_raw_timestamp_ns"], x["radar_name"]))
    for ordinal, row in enumerate(rows):
        row["radar_ordinal"] = ordinal
    if not rows:
        raise RuntimeError(f"未解析出毫米波雷达 JSON: {directory}")
    timestamps = [int(x["radar_raw_timestamp_ns"]) for x in rows]
    if len(timestamps) != len(set(timestamps)):
        raise RuntimeError("毫米波雷达文件名时间戳重复")
    return rows, {
        "ignored_json_count": len(ignored),
        "ignored_json_examples": ignored[:50],
        "timestamp_series": series_audit(timestamps),
    }


def build_lidar_index(directory: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    require_dir(directory, "LiDAR 目录")
    rows: list[dict[str, Any]] = []
    ignored: list[str] = []
    units: Counter[str] = Counter()
    for path in directory.iterdir():
        if not path.is_file() or path.suffix.lower() != ".pcd":
            continue
        match = LIDAR_RE.match(path.name)
        if not match:
            ignored.append(path.name)
            continue
        unit, timestamp_ns = infer_epoch_unit_and_to_ns(int(match.group(1)))
        units[unit] += 1
        rows.append(
            {
                "lidar_name": path.name,
                "lidar_path": str(path.resolve()),
                "lidar_raw_timestamp_ns": timestamp_ns,
                "parsed_timestamp_unit": unit,
            }
        )
    rows.sort(key=lambda x: (x["lidar_raw_timestamp_ns"], x["lidar_name"]))
    for ordinal, row in enumerate(rows):
        row["lidar_ordinal"] = ordinal
    if not rows:
        raise RuntimeError(f"未解析出 LiDAR PCD: {directory}")
    if len(units) != 1:
        raise RuntimeError(f"LiDAR 文件名混用了时间戳单位: {dict(units)}")
    timestamps = [int(x["lidar_raw_timestamp_ns"]) for x in rows]
    if len(timestamps) != len(set(timestamps)):
        raise RuntimeError("LiDAR 文件名时间戳重复")
    return rows, {
        "parsed_unit_counts": dict(units),
        "ignored_pcd_count": len(ignored),
        "ignored_pcd_examples": ignored[:50],
        "timestamp_series": series_audit(timestamps),
    }


def choose_column(columns: Iterable[str], candidates: Sequence[str]) -> Optional[str]:
    mapping = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in mapping:
            return mapping[candidate.lower()]
    return None


def extract_manifest_timestamp_ns(row: dict[str, str], column: str) -> int:
    value = row[column].strip()
    if not value:
        raise ValueError("empty timestamp")
    if column.lower().endswith("_ns"):
        return int(Decimal(value))
    return parse_decimal_epoch_to_ns(value)


def validate_old_manifest_candidate(
    manifest_path: Path,
    camera_rows: Sequence[dict[str, Any]],
    radar_rows: Sequence[dict[str, Any]],
    lidar_rows: Sequence[dict[str, Any]],
    grid_ns: int,
) -> dict[str, Any]:
    try:
        rows = read_csv(manifest_path)
    except Exception as exc:
        return {"path": str(manifest_path), "valid": False, "read_error": str(exc)}
    if not rows:
        return {"path": str(manifest_path), "valid": False, "row_count": 0}
    columns = rows[0].keys()
    target_column = choose_column(
        columns,
        [
            "target_timestamp_ns",
            "window_center_timestamp_ns",
            "lidar_timestamp_ns",
            "target_timestamp",
            "lidar_ts_ms",
        ],
    )
    lidar_name_column = choose_column(
        columns, ["lidar_source_name", "pcd_filename", "lidar_name"]
    )
    radar_name_column = choose_column(
        columns, ["radar_source_name", "radar_json_filename", "radar_name"]
    )
    result: dict[str, Any] = {
        "path": str(manifest_path.resolve()),
        "row_count": len(rows),
        "target_column": target_column,
        "lidar_name_column": lidar_name_column,
        "radar_name_column": radar_name_column,
    }
    if not target_column or not lidar_name_column or not radar_name_column:
        result.update(
            {
                "valid": False,
                "reason": "缺少目标时间、LiDAR 原始文件名或 Radar 原始文件名列",
            }
        )
        return result
    targets: list[int] = []
    for row in rows:
        try:
            targets.append(extract_manifest_timestamp_ns(row, target_column))
        except Exception:
            continue
    targets = sorted(set(targets))
    if not targets:
        result.update({"valid": False, "reason": "无法解析旧 manifest 时间范围"})
        return result
    current_start = min(
        int(camera_rows[0]["camera_raw_timestamp_ns"]),
        int(radar_rows[0]["radar_raw_timestamp_ns"]),
        int(lidar_rows[0]["lidar_raw_timestamp_ns"]),
    )
    current_end = max(
        int(camera_rows[-1]["camera_raw_timestamp_ns"]),
        int(radar_rows[-1]["radar_raw_timestamp_ns"]),
        int(lidar_rows[-1]["lidar_raw_timestamp_ns"]),
    )
    margin_ns = 5 * NS_PER_SECOND
    time_inside = sum(
        current_start - margin_ns <= t <= current_end + margin_ns for t in targets
    ) / len(targets)
    old_duration = max(1, targets[-1] - targets[0])
    overlap = max(0, min(targets[-1], current_end) - max(targets[0], current_start))
    range_overlap_ratio = overlap / old_duration
    lidar_names = {str(x["lidar_name"]) for x in lidar_rows}
    radar_names = {str(x["radar_name"]) for x in radar_rows}
    old_lidar = [r[lidar_name_column] for r in rows if r.get(lidar_name_column)]
    old_radar = [r[radar_name_column] for r in rows if r.get(radar_name_column)]
    lidar_match_ratio = (
        sum(name in lidar_names for name in old_lidar) / len(old_lidar)
        if old_lidar
        else 0.0
    )
    radar_match_ratio = (
        sum(name in radar_names for name in old_radar) / len(old_radar)
        if old_radar
        else 0.0
    )
    target_diffs = [targets[i] - targets[i - 1] for i in range(1, len(targets))]
    grid_ratio = (
        sum(diff % grid_ns == 0 for diff in target_diffs) / len(target_diffs)
        if target_diffs
        else 1.0
    )
    valid = (
        time_inside >= 0.95
        and range_overlap_ratio >= 0.90
        and lidar_match_ratio >= 0.95
        and radar_match_ratio >= 0.95
        and grid_ratio >= 0.99
    )
    result.update(
        {
            "valid": valid,
            "target_count": len(targets),
            "target_start_ns": targets[0],
            "target_end_ns": targets[-1],
            "time_inside_current_range_ratio": time_inside,
            "range_overlap_ratio": range_overlap_ratio,
            "lidar_filename_match_ratio": lidar_match_ratio,
            "radar_filename_match_ratio": radar_match_ratio,
            "grid_multiple_ratio": grid_ratio,
            "reason": (
                "时间范围、原始 LiDAR/Radar 文件名和 500 ms 网格均通过"
                if valid
                else "时间范围或原始文件名验证未通过"
            ),
        }
    )
    return result


def find_and_validate_old_manifest(
    old_dataset: Optional[Path],
    camera_rows: Sequence[dict[str, Any]],
    radar_rows: Sequence[dict[str, Any]],
    lidar_rows: Sequence[dict[str, Any]],
    grid_ns: int,
) -> dict[str, Any]:
    if old_dataset is None:
        return {"requested": False, "valid": False, "reason": "未提供 --old-dataset"}
    if not old_dataset.is_dir():
        return {
            "requested": True,
            "valid": False,
            "reason": f"旧数据集目录不存在: {old_dataset}",
        }
    candidates = [
        path
        for path in old_dataset.rglob("*.csv")
        if "manifest" in path.name.lower() or "index" in path.name.lower()
    ]
    candidates.sort(
        key=lambda p: (
            0 if p.name.lower() == "selected_manifest_materialized.csv" else 1,
            len(p.parts),
            str(p),
        )
    )
    validations = [
        validate_old_manifest_candidate(
            path, camera_rows, radar_rows, lidar_rows, grid_ns
        )
        for path in candidates
    ]
    valid_candidates = [x for x in validations if x.get("valid")]
    selected = valid_candidates[0] if valid_candidates else (validations[0] if validations else None)
    return {
        "requested": True,
        "search_root": str(old_dataset.resolve()),
        "candidate_count": len(candidates),
        "valid": bool(valid_candidates),
        "selected_manifest": selected,
        "candidates": validations,
        "reason": (
            "找到并验证通过旧 manifest"
            if valid_candidates
            else "未找到同时通过时间范围和原始文件名验证的旧 manifest"
        ),
    }


def metadata_paths(output_dir: Path) -> dict[str, Path]:
    metadata = output_dir / "metadata"
    qa = output_dir / "qa"
    return {
        "metadata": metadata,
        "qa": qa,
        "source_audit": metadata / "source_audit.json",
        "camera_index": metadata / "camera_index.csv",
        "radar_index": metadata / "radar_index.csv",
        "lidar_index": metadata / "lidar_index.csv",
        "clock_model": metadata / "clock_model.json",
        "candidate_triplets": metadata / "candidate_triplets.csv",
        "selected_manifest": metadata / "selected_manifest.csv",
        "missing_slots": metadata / "missing_slots.csv",
        "continuity_report": metadata / "continuity_report.json",
        "verification": metadata / "verification.json",
    }


def phase_audit(args: argparse.Namespace) -> None:
    paths = metadata_paths(args.output)
    ensure_dir(paths["metadata"])
    ensure_dir(paths["qa"])
    log("[audit] 解析相机图像、SEI 时间戳及视频帧映射")
    camera_rows, camera_audit = build_camera_index(args)
    log("[audit] 解析毫米波雷达文件名时间戳")
    radar_rows, radar_audit = build_radar_index(args.radar_dir)
    log("[audit] 解析 LiDAR 文件名时间戳并检测单位")
    lidar_rows, lidar_audit = build_lidar_index(args.lidar_dir)
    old_manifest = find_and_validate_old_manifest(
        args.old_dataset,
        camera_rows,
        radar_rows,
        lidar_rows,
        args.grid_ms * NS_PER_MS,
    )
    write_csv(paths["camera_index"], camera_rows, CAMERA_INDEX_FIELDS)
    write_csv(paths["radar_index"], radar_rows, RADAR_INDEX_FIELDS)
    write_csv(paths["lidar_index"], lidar_rows, LIDAR_INDEX_FIELDS)
    audit = {
        "schema_version": 1,
        "inputs": {
            "camera_video": str(args.camera_video.resolve()) if args.camera_video else None,
            "camera_frames": str(args.camera_frames.resolve()),
            "camera_timestamps": str(args.camera_timestamps.resolve()),
            "radar_dir": str(args.radar_dir.resolve()),
            "lidar_dir": str(args.lidar_dir.resolve()),
            "old_dataset": str(args.old_dataset.resolve()) if args.old_dataset else None,
            "output": str(args.output.resolve()),
        },
        "grid_ms": args.grid_ms,
        "camera": camera_audit,
        "radar": radar_audit,
        "lidar": lidar_audit,
        "old_manifest": old_manifest,
    }
    write_json(paths["source_audit"], audit)
    log(f"[audit] 完成: {paths['source_audit']}")
    log(
        "  数量: camera_timed={0}, radar={1}, lidar={2}".format(
            len(camera_rows), len(radar_rows), len(lidar_rows)
        )
    )
    log(
        "  相机首条时间戳映射到 {0}; 旧 manifest 有效={1}".format(
            camera_audit["mapping"]["first_timestamp_mapped_image"],
            old_manifest["valid"],
        )
    )


def load_index_rows(paths: dict[str, Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    for key in ("camera_index", "radar_index", "lidar_index"):
        require_file(paths[key], f"{key}（请先运行 --phase audit）")
    camera = read_csv(paths["camera_index"])
    radar = read_csv(paths["radar_index"])
    lidar = read_csv(paths["lidar_index"])
    camera_rows: list[dict[str, Any]] = []
    for row in camera:
        item = dict(row)
        for field in (
            "camera_ordinal",
            "camera_image_index",
            "camera_raw_timestamp_ns",
            "camera_timestamp_source_order",
        ):
            item[field] = int(item[field])
        camera_rows.append(item)
    radar_rows: list[dict[str, Any]] = []
    for row in radar:
        item = dict(row)
        item["radar_ordinal"] = int(item["radar_ordinal"])
        item["radar_raw_timestamp_ns"] = int(item["radar_raw_timestamp_ns"])
        radar_rows.append(item)
    lidar_rows: list[dict[str, Any]] = []
    for row in lidar:
        item = dict(row)
        item["lidar_ordinal"] = int(item["lidar_ordinal"])
        item["lidar_raw_timestamp_ns"] = int(item["lidar_raw_timestamp_ns"])
        lidar_rows.append(item)
    return camera_rows, radar_rows, lidar_rows


def nearest_index(sorted_values: Sequence[int], target: int) -> Optional[int]:
    if not sorted_values:
        return None
    position = bisect_left(sorted_values, target)
    candidates: list[int] = []
    if position < len(sorted_values):
        candidates.append(position)
    if position > 0:
        candidates.append(position - 1)
    return min(candidates, key=lambda i: (abs(sorted_values[i] - target), sorted_values[i], i))


def uniform_sample(values: Sequence[int], maximum: int) -> list[int]:
    if len(values) <= maximum:
        return list(values)
    return [values[round(i * (len(values) - 1) / (maximum - 1))] for i in range(maximum)]


def evaluate_offset(
    source_ns: Sequence[int], anchor_ns: Sequence[int], offset_ns: int
) -> tuple[int, float, float, float]:
    corrected = [t + offset_ns for t in source_ns]
    residuals: list[int] = []
    for anchor in anchor_ns:
        index = nearest_index(corrected, anchor)
        if index is not None:
            residuals.append(abs(corrected[index] - anchor))
    return (
        len(residuals),
        float(percentile(residuals, 0.50) or math.inf),
        float(percentile(residuals, 0.95) or math.inf),
        statistics.fmean(residuals) if residuals else math.inf,
    )


def search_fixed_offset(
    source_ns: Sequence[int],
    anchor_ns: Sequence[int],
    search_range_ms: float,
    label: str,
    override_ms: Optional[float] = None,
) -> dict[str, Any]:
    if override_ms is not None:
        offset_ns = int(round(override_ms * NS_PER_MS))
        anchors = uniform_sample(anchor_ns, 4000)
        count, p50, p95, mean_value = evaluate_offset(
            source_ns, anchors, offset_ns
        )
        return {
            "label": label,
            "offset_ns": offset_ns,
            "offset_ms": override_ms,
            "source": "user_override",
            "search_range_ms": search_range_ms,
            "anchor_sample_count": len(anchors),
            "residual_at_best_ms": {
                "count": count,
                "mean": mean_value / NS_PER_MS,
                "p50": p50 / NS_PER_MS,
                "p95": p95 / NS_PER_MS,
            },
        }
    range_ns = int(round(search_range_ms * NS_PER_MS))
    central = [
        t
        for t in anchor_ns
        if source_ns[0] + range_ns <= t <= source_ns[-1] - range_ns
    ]
    anchors = uniform_sample(central if central else anchor_ns, 4000)
    stages = [
        (NS_PER_MS, -range_ns, range_ns),
    ]
    best_offset = 0
    best_score: Optional[tuple[float, ...]] = None
    evaluated = 0
    evaluations: dict[int, tuple[int, float, float, float]] = {}
    for step_ns, low, high in stages:
        for offset_ns in range(low, high + 1, step_ns):
            count, p50, p95, mean_value = evaluate_offset(
                source_ns, anchors, offset_ns
            )
            evaluations[offset_ns] = (count, p50, p95, mean_value)
            score = (-count, p50, p95, mean_value, abs(offset_ns), offset_ns)
            evaluated += 1
            if best_score is None or score < best_score:
                best_score = score
                best_offset = offset_ns
    refine_step = 100_000
    refine_low = best_offset - 2 * NS_PER_MS
    refine_high = best_offset + 2 * NS_PER_MS
    for offset_ns in range(refine_low, refine_high + 1, refine_step):
        count, p50, p95, mean_value = evaluate_offset(source_ns, anchors, offset_ns)
        evaluations[offset_ns] = (count, p50, p95, mean_value)
        score = (-count, p50, p95, mean_value, abs(offset_ns), offset_ns)
        evaluated += 1
        if best_score is None or score < best_score:
            best_score = score
            best_offset = offset_ns
    best_count, best_p50, best_p95, best_mean = evaluations[best_offset]
    equivalence_tolerance_ns = 1.0 * NS_PER_MS
    near_equivalent = [
        offset_ns
        for offset_ns, (count, p50, p95, mean_value) in evaluations.items()
        if count == best_count
        and p50 <= best_p50 + equivalence_tolerance_ns
        and p95 <= best_p95 + equivalence_tolerance_ns
        and mean_value <= best_mean + equivalence_tolerance_ns
    ]
    # 15 Hz camera 与 10 Hz LiDAR、以及两个约 10 Hz 传感器都可能产生周期性
    # offset 别名。残差在 1 ms 内统计等价时，选择绝对修正量最小者，避免错误
    # 地跨到相邻采样周期；所有等价候选都会写入 clock_model 供人工复核。
    best_offset = min(near_equivalent, key=lambda value: (abs(value), value))
    count, p50, p95, mean_value = evaluate_offset(source_ns, anchors, best_offset)
    return {
        "label": label,
        "offset_ns": int(best_offset),
        "offset_ms": best_offset / NS_PER_MS,
        "source": "automatic_search",
        "search_range_ms": search_range_ms,
        "coarse_step_ms": 1.0,
        "refine_step_ms": 0.1,
        "evaluated_candidate_count": evaluated,
        "anchor_sample_count": len(anchors),
        "periodic_alias_policy": (
            "among candidates within 1 ms of the best p50/p95/mean residual, "
            "choose the smallest absolute offset"
        ),
        "near_equivalent_offset_ms": [
            value / NS_PER_MS
            for value in sorted(near_equivalent, key=lambda x: (abs(x), x))[:50]
        ],
        "residual_at_best_ms": {
            "count": count,
            "mean": mean_value / NS_PER_MS,
            "p50": p50 / NS_PER_MS,
            "p95": p95 / NS_PER_MS,
        },
    }


def corrected_radar_timestamp(
    raw_ns: int, raw_reference_ns: int, scale_a: float, offset_at_reference_ns: int
) -> int:
    return (
        raw_reference_ns
        + int(round(scale_a * (raw_ns - raw_reference_ns)))
        + offset_at_reference_ns
    )


def build_mutual_radar_lidar_pairs(
    radar_raw_ns: Sequence[int],
    lidar_ns: Sequence[int],
    raw_reference_ns: int,
    scale_a: float,
    offset_at_reference_ns: int,
    gate_ns: int,
) -> list[tuple[int, int]]:
    corrected = [
        corrected_radar_timestamp(t, raw_reference_ns, scale_a, offset_at_reference_ns)
        for t in radar_raw_ns
    ]
    radar_to_lidar: dict[int, int] = {}
    for radar_index, value in enumerate(corrected):
        lidar_index = nearest_index(lidar_ns, value)
        if lidar_index is not None and abs(value - lidar_ns[lidar_index]) <= gate_ns:
            radar_to_lidar[radar_index] = lidar_index
    lidar_to_radar: dict[int, int] = {}
    for lidar_index, value in enumerate(lidar_ns):
        radar_index = nearest_index(corrected, value)
        if radar_index is not None and abs(corrected[radar_index] - value) <= gate_ns:
            lidar_to_radar[lidar_index] = radar_index
    return [
        (radar_index, lidar_index)
        for radar_index, lidar_index in radar_to_lidar.items()
        if lidar_to_radar.get(lidar_index) == radar_index
    ]


def robust_fit_radar_model(
    radar_raw_ns: Sequence[int],
    lidar_ns: Sequence[int],
    initial_offset_ns: int,
    radar_period_ns: int,
    lidar_period_ns: int,
) -> dict[str, Any]:
    raw_reference_ns = int(radar_raw_ns[len(radar_raw_ns) // 2])
    scale_a = 1.0
    offset_at_reference_ns = int(initial_offset_ns)
    gate_ns = int(round(0.45 * min(radar_period_ns, lidar_period_ns)))
    iterations: list[dict[str, Any]] = []
    final_pairs: list[tuple[int, int]] = []
    for iteration in range(1, 8):
        pairs = build_mutual_radar_lidar_pairs(
            radar_raw_ns,
            lidar_ns,
            raw_reference_ns,
            scale_a,
            offset_at_reference_ns,
            gate_ns,
        )
        if len(pairs) < 20:
            raise RuntimeError(
                f"雷达线性时钟拟合只有 {len(pairs)} 个互为最近邻样本，无法稳定拟合"
            )
        active = list(pairs)
        fitted_a = scale_a
        fitted_offset_ms = offset_at_reference_ns / NS_PER_MS
        for _ in range(4):
            x_ms = [
                (radar_raw_ns[ri] - raw_reference_ns) / NS_PER_MS
                for ri, _ in active
            ]
            y_ms = [
                (lidar_ns[li] - raw_reference_ns) / NS_PER_MS for _, li in active
            ]
            fitted_a, fitted_offset_ms = linear_fit_centered(x_ms, y_ms)
            residual_ms = [
                yy - (fitted_a * xx + fitted_offset_ms)
                for xx, yy in zip(x_ms, y_ms)
            ]
            center = statistics.median(residual_ms)
            sigma = max(0.001, 1.4826 * mad(residual_ms))
            keep = [abs(r - center) <= 4.5 * sigma for r in residual_ms]
            if sum(keep) == len(active) or sum(keep) < 20:
                break
            active = [pair for pair, ok in zip(active, keep) if ok]
        new_offset_ns = int(round(fitted_offset_ms * NS_PER_MS))
        delta_a = abs(fitted_a - scale_a)
        delta_offset_ns = abs(new_offset_ns - offset_at_reference_ns)
        scale_a = fitted_a
        offset_at_reference_ns = new_offset_ns
        final_pairs = active
        corrected_residuals = [
            corrected_radar_timestamp(
                radar_raw_ns[ri], raw_reference_ns, scale_a, offset_at_reference_ns
            )
            - lidar_ns[li]
            for ri, li in active
        ]
        iterations.append(
            {
                "iteration": iteration,
                "mutual_pair_count": len(pairs),
                "robust_inlier_count": len(active),
                "scale_a": scale_a,
                "drift_ppm": (scale_a - 1.0) * 1_000_000.0,
                "offset_at_reference_ms": offset_at_reference_ns / NS_PER_MS,
                "delta_a": delta_a,
                "delta_offset_ms": delta_offset_ns / NS_PER_MS,
                "absolute_residual_ms": stats_ms_from_ns(
                    [abs(x) for x in corrected_residuals]
                ),
            }
        )
        if delta_a <= 1e-11 and delta_offset_ns <= 10_000:
            break
    final_pairs = build_mutual_radar_lidar_pairs(
        radar_raw_ns,
        lidar_ns,
        raw_reference_ns,
        scale_a,
        offset_at_reference_ns,
        gate_ns,
    )
    residuals = [
        corrected_radar_timestamp(
            radar_raw_ns[ri], raw_reference_ns, scale_a, offset_at_reference_ns
        )
        - lidar_ns[li]
        for ri, li in final_pairs
    ]
    decimal_a = Decimal(str(scale_a))
    equivalent_b_ns = (
        Decimal(offset_at_reference_ns)
        + (Decimal(1) - decimal_a) * Decimal(raw_reference_ns)
    ).to_integral_value(rounding=ROUND_HALF_UP)
    return {
        "formula": (
            "t_corrected_ns = raw_reference_ns + round(scale_a * "
            "(t_raw_ns - raw_reference_ns)) + offset_at_reference_ns"
        ),
        "equivalent_formula": "t_corrected = a * t_raw + b",
        "raw_reference_ns": raw_reference_ns,
        "scale_a": scale_a,
        "equivalent_b_ns": str(equivalent_b_ns),
        "offset_at_reference_ns": offset_at_reference_ns,
        "offset_at_reference_ms": offset_at_reference_ns / NS_PER_MS,
        "drift_ppm": (scale_a - 1.0) * 1_000_000.0,
        "initial_offset_ns": initial_offset_ns,
        "initial_offset_ms": initial_offset_ns / NS_PER_MS,
        "fit_gate_ms": gate_ns / NS_PER_MS,
        "final_mutual_pair_count": len(final_pairs),
        "fit_residual": signed_and_abs_stats_ms(residuals),
        "iterations": iterations,
    }


def residuals_anchor_to_source(
    anchor_ns: Sequence[int], corrected_source_ns: Sequence[int]
) -> list[int]:
    residuals: list[int] = []
    for anchor in anchor_ns:
        if anchor < corrected_source_ns[0] or anchor > corrected_source_ns[-1]:
            continue
        index = nearest_index(corrected_source_ns, anchor)
        if index is not None:
            residuals.append(corrected_source_ns[index] - anchor)
    return residuals


def derive_sensor_hard_threshold(
    residuals_ns: Sequence[int],
    source_timestamps_ns: Sequence[int],
    override_ms: Optional[float],
    label: str,
) -> dict[str, Any]:
    intervals = [
        source_timestamps_ns[i] - source_timestamps_ns[i - 1]
        for i in range(1, len(source_timestamps_ns))
        if source_timestamps_ns[i] > source_timestamps_ns[i - 1]
    ]
    absolute = [abs(x) for x in residuals_ns]
    if not intervals or not absolute:
        raise RuntimeError(f"无法为 {label} 推导硬阈值")
    period_p95_ns = float(percentile(intervals, 0.95) or 0)
    interval_mad_ns = mad(intervals)
    residual_p99_ns = float(percentile(absolute, 0.99) or 0)
    residual_mad_ns = mad(absolute)
    sampling_ceiling_ns = 0.5 * period_p95_ns + max(
        3.0 * interval_mad_ns, 1.0 * NS_PER_MS
    )
    empirical_tail_ns = residual_p99_ns + max(
        3.0 * residual_mad_ns, 1.0 * NS_PER_MS
    )
    derived_ns = int(round(min(sampling_ceiling_ns, empirical_tail_ns)))
    if override_ms is not None:
        hard_ns = int(round(override_ms * NS_PER_MS))
        source = "user_override"
    else:
        hard_ns = max(1, derived_ns)
        source = "data_driven"
    return {
        "label": label,
        "hard_threshold_ns": hard_ns,
        "hard_threshold_ms": hard_ns / NS_PER_MS,
        "source": source,
        "user_override_ms": override_ms,
        "derivation": {
            "source_period_p95_ms": period_p95_ns / NS_PER_MS,
            "source_interval_mad_ms": interval_mad_ns / NS_PER_MS,
            "residual_p99_ms": residual_p99_ns / NS_PER_MS,
            "residual_mad_ms": residual_mad_ns / NS_PER_MS,
            "sampling_half_period_ceiling_with_jitter_ms": sampling_ceiling_ns
            / NS_PER_MS,
            "empirical_p99_plus_3mad_ms": empirical_tail_ns / NS_PER_MS,
            "formula": "min(0.5*period_p95 + max(3*interval_MAD,1ms), residual_p99 + max(3*residual_MAD,1ms))",
        },
    }


def derive_lidar_target_threshold(
    lidar_ns: Sequence[int], grid_ns: int, override_ms: Optional[float]
) -> dict[str, Any]:
    intervals = [
        lidar_ns[i] - lidar_ns[i - 1]
        for i in range(1, len(lidar_ns))
        if lidar_ns[i] > lidar_ns[i - 1]
    ]
    period_p95_ns = float(percentile(intervals, 0.95) or 0)
    interval_mad_ns = mad(intervals)
    derived = int(
        round(
            min(
                grid_ns / 2,
                period_p95_ns / 2 + max(3.0 * interval_mad_ns, 1.0 * NS_PER_MS),
            )
        )
    )
    hard_ns = (
        int(round(override_ms * NS_PER_MS)) if override_ms is not None else derived
    )
    return {
        "label": "lidar_to_target",
        "hard_threshold_ns": hard_ns,
        "hard_threshold_ms": hard_ns / NS_PER_MS,
        "source": "user_override" if override_ms is not None else "data_driven",
        "user_override_ms": override_ms,
        "derivation": {
            "lidar_period_p95_ms": period_p95_ns / NS_PER_MS,
            "lidar_interval_mad_ms": interval_mad_ns / NS_PER_MS,
            "grid_half_width_ms": grid_ns / 2 / NS_PER_MS,
            "formula": "min(grid/2, 0.5*lidar_period_p95 + max(3*interval_MAD,1ms))",
        },
    }


def phase_calibrate(args: argparse.Namespace) -> None:
    paths = metadata_paths(args.output)
    require_file(paths["source_audit"], "source_audit.json（请先运行 --phase audit）")
    camera_rows, radar_rows, lidar_rows = load_index_rows(paths)
    camera_raw = [int(x["camera_raw_timestamp_ns"]) for x in camera_rows]
    radar_raw = [int(x["radar_raw_timestamp_ns"]) for x in radar_rows]
    lidar_raw = [int(x["lidar_raw_timestamp_ns"]) for x in lidar_rows]
    log("[calibrate] 搜索相机固定时钟偏移")
    camera_search = search_fixed_offset(
        camera_raw,
        lidar_raw,
        args.camera_offset_search_ms,
        "camera_to_lidar",
        args.camera_offset_ms,
    )
    log("[calibrate] 搜索毫米波雷达固定偏移初值")
    radar_search = search_fixed_offset(
        radar_raw,
        lidar_raw,
        args.radar_offset_search_ms,
        "radar_to_lidar_initial",
        args.radar_initial_offset_ms,
    )
    radar_intervals = [
        radar_raw[i] - radar_raw[i - 1] for i in range(1, len(radar_raw))
        if radar_raw[i] > radar_raw[i - 1]
    ]
    lidar_intervals = [
        lidar_raw[i] - lidar_raw[i - 1] for i in range(1, len(lidar_raw))
        if lidar_raw[i] > lidar_raw[i - 1]
    ]
    log("[calibrate] 用中心化时间拟合毫米波雷达线性漂移")
    radar_model = robust_fit_radar_model(
        radar_raw,
        lidar_raw,
        radar_search["offset_ns"],
        int(statistics.median(radar_intervals)),
        int(statistics.median(lidar_intervals)),
    )
    camera_corrected = [t + int(camera_search["offset_ns"]) for t in camera_raw]
    radar_corrected = [
        corrected_radar_timestamp(
            t,
            int(radar_model["raw_reference_ns"]),
            float(radar_model["scale_a"]),
            int(radar_model["offset_at_reference_ns"]),
        )
        for t in radar_raw
    ]
    overlap_start = max(camera_corrected[0], radar_corrected[0], lidar_raw[0])
    overlap_end = min(camera_corrected[-1], radar_corrected[-1], lidar_raw[-1])
    if overlap_start >= overlap_end:
        raise RuntimeError("校时后三模态不存在公共时间范围")
    lidar_overlap = [t for t in lidar_raw if overlap_start <= t <= overlap_end]
    camera_residuals = residuals_anchor_to_source(lidar_overlap, camera_corrected)
    radar_residuals = residuals_anchor_to_source(lidar_overlap, radar_corrected)
    camera_threshold = derive_sensor_hard_threshold(
        camera_residuals,
        camera_raw,
        args.camera_hard_ms,
        "camera_to_lidar",
    )
    radar_threshold = derive_sensor_hard_threshold(
        radar_residuals,
        radar_raw,
        args.radar_hard_ms,
        "radar_to_lidar",
    )
    lidar_target_threshold = derive_lidar_target_threshold(
        lidar_raw,
        args.grid_ms * NS_PER_MS,
        args.lidar_target_hard_ms,
    )
    model = {
        "schema_version": 1,
        "timestamp_unit": "ns_int64",
        "camera": {
            "formula": "t_camera_corrected_ns = t_camera_raw_ns + offset_ns",
            "offset_ns": int(camera_search["offset_ns"]),
            "offset_ms": camera_search["offset_ms"],
            "search": camera_search,
            "nearest_lidar_residual": signed_and_abs_stats_ms(camera_residuals),
        },
        "radar": {
            **radar_model,
            "initial_fixed_offset_search": radar_search,
            "nearest_lidar_residual_full_overlap": signed_and_abs_stats_ms(
                radar_residuals
            ),
        },
        "overlap": {
            "start_timestamp_ns": overlap_start,
            "end_timestamp_ns": overlap_end,
            "duration_s": (overlap_end - overlap_start) / NS_PER_SECOND,
        },
        "sampling": {
            "camera": series_audit(camera_raw),
            "radar": series_audit(radar_raw),
            "lidar": series_audit(lidar_raw),
        },
        "hard_thresholds": {
            "camera_to_lidar": camera_threshold,
            "radar_to_lidar": radar_threshold,
            "lidar_to_target": lidar_target_threshold,
        },
        "quality_grade_policy": {
            "score": "max(abs_lidar_target/hard_lidar_target, abs_camera_lidar/hard_camera, abs_radar_lidar/hard_radar)",
            "A": "score <= 0.25",
            "B": "0.25 < score <= 0.50",
            "C": "0.50 < score <= 0.75",
            "D": "0.75 < score <= 1.00",
            "FAIL": "score > 1.00",
        },
    }
    write_json(paths["clock_model"], model)
    log(f"[calibrate] 完成: {paths['clock_model']}")
    log(
        "  camera offset={0:.3f} ms; radar offset@ref={1:.3f} ms; drift={2:.3f} ppm".format(
            model["camera"]["offset_ms"],
            model["radar"]["offset_at_reference_ms"],
            model["radar"]["drift_ppm"],
        )
    )
    log(
        "  hard thresholds: lidar-target={0:.3f}, camera-lidar={1:.3f}, radar-lidar={2:.3f} ms".format(
            lidar_target_threshold["hard_threshold_ms"],
            camera_threshold["hard_threshold_ms"],
            radar_threshold["hard_threshold_ms"],
        )
    )


def manifest_old_rows(
    source_audit: dict[str, Any], grid_ns: int
) -> tuple[dict[int, dict[str, str]], Optional[int], dict[str, Any]]:
    old = source_audit.get("old_manifest", {})
    if not old.get("valid"):
        return {}, None, {"used": False, "reason": old.get("reason")}
    selected = old.get("selected_manifest") or {}
    manifest_path = Path(selected["path"])
    rows = read_csv(manifest_path)
    if not rows:
        return {}, None, {"used": False, "reason": "旧 manifest 为空"}
    columns = rows[0].keys()
    target_column = selected["target_column"]
    lidar_column = selected["lidar_name_column"]
    radar_column = selected["radar_name_column"]
    target_index_column = choose_column(
        columns, ["target_index", "window_id_500ms", "keyframe_index"]
    )
    parsed: list[tuple[int, Optional[int], dict[str, str]]] = []
    for row in rows:
        try:
            target = extract_manifest_timestamp_ns(row, target_column)
        except Exception:
            continue
        index_value = None
        if target_index_column and row.get(target_index_column, "").strip():
            try:
                index_value = int(Decimal(row[target_index_column]))
            except Exception:
                index_value = None
        parsed.append((target, index_value, row))
    parsed.sort(key=lambda x: x[0])
    if not parsed:
        return {}, None, {"used": False, "reason": "旧 manifest 无可解析目标时间"}
    if all(index is not None for _, index, _ in parsed):
        base_index = min(int(index) for _, index, _ in parsed if index is not None)
        normalized = [
            (target, int(index) - base_index, row)
            for target, index, row in parsed
        ]
    else:
        first_target = parsed[0][0]
        normalized = [
            (target, int(round((target - first_target) / grid_ns)), row)
            for target, _, row in parsed
        ]
    t0_candidates = [target - index * grid_ns for target, index, _ in normalized]
    t0 = int(statistics.median(t0_candidates))
    if any(abs(value - t0) > 1_000 for value in t0_candidates):
        raise RuntimeError("旧 manifest 的 target_index 与 target_timestamp 不构成严格 500 ms 网格")
    by_index: dict[int, dict[str, str]] = {}
    for target, index, row in normalized:
        copy = dict(row)
        copy["_target_ns"] = str(target)
        copy["_lidar_name"] = row[lidar_column]
        copy["_radar_name"] = row[radar_column]
        by_index[index] = copy
    return by_index, t0, {
        "used": True,
        "manifest_path": str(manifest_path),
        "row_count": len(parsed),
        "min_target_index": min(by_index),
        "max_target_index": max(by_index),
        "reconstructed_grid_slot_count": max(by_index) - min(by_index) + 1,
        "lidar_name_column": lidar_column,
        "radar_name_column": radar_column,
    }


def nearest_unused_index(
    sorted_values: Sequence[int], target: int, used: set[int]
) -> Optional[int]:
    if not sorted_values:
        return None
    position = bisect_left(sorted_values, target)
    left = position - 1
    right = position
    while left >= 0 or right < len(sorted_values):
        left_distance = abs(sorted_values[left] - target) if left >= 0 else math.inf
        right_distance = (
            abs(sorted_values[right] - target) if right < len(sorted_values) else math.inf
        )
        if left_distance <= right_distance:
            candidate = left
            left -= 1
        else:
            candidate = right
            right += 1
        if candidate not in used:
            return candidate
    return None


def quality_grade(
    lidar_target_abs_ns: int,
    camera_lidar_abs_ns: int,
    radar_lidar_abs_ns: int,
    lidar_hard_ns: int,
    camera_hard_ns: int,
    radar_hard_ns: int,
) -> str:
    score = max(
        lidar_target_abs_ns / lidar_hard_ns,
        camera_lidar_abs_ns / camera_hard_ns,
        radar_lidar_abs_ns / radar_hard_ns,
    )
    if score <= 0.25:
        return "A"
    if score <= 0.50:
        return "B"
    if score <= 0.75:
        return "C"
    if score <= 1.00:
        return "D"
    return "FAIL"


def add_error_fields(
    row: dict[str, Any],
    target_ns: int,
    camera_raw_ns: Optional[int],
    camera_corrected_ns: Optional[int],
    lidar_ns: Optional[int],
    radar_raw_ns: Optional[int],
    radar_corrected_ns: Optional[int],
) -> None:
    camera_target = (
        camera_corrected_ns - target_ns if camera_corrected_ns is not None else None
    )
    lidar_target = lidar_ns - target_ns if lidar_ns is not None else None
    radar_target = (
        radar_corrected_ns - target_ns if radar_corrected_ns is not None else None
    )
    camera_lidar = (
        camera_corrected_ns - lidar_ns
        if camera_corrected_ns is not None and lidar_ns is not None
        else None
    )
    radar_lidar = (
        radar_corrected_ns - lidar_ns
        if radar_corrected_ns is not None and lidar_ns is not None
        else None
    )
    camera_radar = (
        camera_corrected_ns - radar_corrected_ns
        if camera_corrected_ns is not None and radar_corrected_ns is not None
        else None
    )
    for name, value in (
        ("camera_target", camera_target),
        ("lidar_target", lidar_target),
        ("radar_target", radar_target),
        ("camera_lidar", camera_lidar),
        ("radar_lidar", radar_lidar),
        ("camera_radar", camera_radar),
    ):
        row[f"{name}_error_ms"] = ns_to_error_ms(value)
        row[f"abs_{name}_error_ms"] = ns_to_error_ms(abs(value) if value is not None else None)


def build_targets(
    source_audit: dict[str, Any],
    clock_model: dict[str, Any],
    grid_ns: int,
    max_target_slots: Optional[int],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[int, dict[str, str]]]:
    old_by_index, old_t0, old_info = manifest_old_rows(source_audit, grid_ns)
    targets: list[dict[str, Any]] = []
    if old_info.get("used") and old_t0 is not None:
        max_index = int(old_info["max_target_index"])
        for index in range(0, max_index + 1):
            targets.append(
                {
                    "target_index": index,
                    "target_ns": old_t0 + index * grid_ns,
                    "old_row": old_by_index.get(index),
                }
            )
        grid_source = "validated_old_manifest"
        t0 = old_t0
    else:
        overlap_start = int(clock_model["overlap"]["start_timestamp_ns"])
        overlap_end = int(clock_model["overlap"]["end_timestamp_ns"])
        t0 = ((overlap_start + grid_ns - 1) // grid_ns) * grid_ns
        if t0 > overlap_end:
            raise RuntimeError("公共时间范围不足一个目标时刻")
        count = (overlap_end - t0) // grid_ns + 1
        for index in range(int(count)):
            targets.append(
                {"target_index": index, "target_ns": t0 + index * grid_ns, "old_row": None}
            )
        grid_source = "ceil_common_overlap_to_epoch_500ms"
    truncated = False
    original_count = len(targets)
    if max_target_slots is not None and len(targets) > max_target_slots:
        targets = targets[:max_target_slots]
        truncated = True
    return (
        targets,
        {
            "grid_source": grid_source,
            "t0_ns": t0,
            "grid_ns": grid_ns,
            "original_slot_count": original_count,
            "selected_run_slot_count": len(targets),
            "truncated_for_smoke_test": truncated,
            "old_manifest": old_info,
        },
        old_by_index,
    )


def generate_qa_plots(
    qa_dir: Path,
    selected_rows: Sequence[dict[str, Any]],
    missing_rows: Sequence[dict[str, Any]],
    thresholds: dict[str, Any],
    grid_ms: int,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "生成 QA 图需要 matplotlib。请先运行: python -m pip install matplotlib"
        ) from exc
    ensure_dir(qa_dir)
    fig, ax = plt.subplots(figsize=(12, 5))
    if selected_rows:
        first_target = int(selected_rows[0]["target_timestamp_ns"])
        x = [
            (int(row["target_timestamp_ns"]) - first_target) / NS_PER_SECOND / 60
            for row in selected_rows
        ]
        ax.plot(x, [float(r["camera_lidar_error_ms"]) for r in selected_rows], ".", ms=2, label="camera-lidar")
        ax.plot(x, [float(r["radar_lidar_error_ms"]) for r in selected_rows], ".", ms=2, label="radar-lidar")
        ax.plot(x, [float(r["lidar_target_error_ms"]) for r in selected_rows], ".", ms=2, label="lidar-target")
        for value, color in (
            (thresholds["camera_to_lidar"]["hard_threshold_ms"], "C0"),
            (thresholds["radar_to_lidar"]["hard_threshold_ms"], "C1"),
            (thresholds["lidar_to_target"]["hard_threshold_ms"], "C2"),
        ):
            ax.axhline(value, color=color, alpha=0.25, lw=0.8)
            ax.axhline(-value, color=color, alpha=0.25, lw=0.8)
    ax.set_title("Time residuals")
    ax.set_xlabel("elapsed target time (min)")
    ax.set_ylabel("signed residual (ms)")
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(qa_dir / "time_residuals.png", dpi=160)
    plt.close(fig)

    lidar_times = [int(row["lidar_raw_timestamp_ns"]) for row in selected_rows]
    intervals_ms = [
        (lidar_times[i] - lidar_times[i - 1]) / NS_PER_MS
        for i in range(1, len(lidar_times))
    ]
    fig, ax = plt.subplots(figsize=(10, 5))
    if intervals_ms:
        ax.hist(intervals_ms, bins=min(80, max(10, int(math.sqrt(len(intervals_ms))))), color="steelblue")
        ax.axvline(grid_ms, color="black", ls="--", lw=1, label=f"grid={grid_ms} ms")
        ax.axvline(750, color="red", ls=":", lw=1, label="break=750 ms")
        ax.legend()
    ax.set_title("Adjacent selected LiDAR intervals")
    ax.set_xlabel("interval (ms)")
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(qa_dir / "interval_histogram.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 3.5))
    if missing_rows:
        reasons = sorted({str(row["missing_reason"]) for row in missing_rows})
        reason_index = {reason: i for i, reason in enumerate(reasons)}
        x = [int(row["target_index"]) for row in missing_rows]
        y = [reason_index[str(row["missing_reason"])] for row in missing_rows]
        ax.scatter(x, y, s=12)
        ax.set_yticks(range(len(reasons)), reasons)
    else:
        ax.text(0.5, 0.5, "No missing slots", ha="center", va="center", transform=ax.transAxes)
        ax.set_yticks([])
    ax.set_title("Missing slots timeline")
    ax.set_xlabel("target_index")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(qa_dir / "missing_slots_timeline.png", dpi=160)
    plt.close(fig)


def selected_error_summary(rows: Sequence[dict[str, Any]], field: str) -> dict[str, Any]:
    values_ns = [
        int(round(abs(float(row[field])) * NS_PER_MS))
        for row in rows
        if row.get(field, "") not in ("", None)
    ]
    return stats_ms_from_ns(values_ns)


def phase_select(args: argparse.Namespace) -> None:
    paths = metadata_paths(args.output)
    require_file(paths["source_audit"], "source_audit.json（请先运行 --phase audit）")
    require_file(paths["clock_model"], "clock_model.json（请先运行 --phase calibrate）")
    source_audit = read_json(paths["source_audit"])
    clock_model = read_json(paths["clock_model"])
    camera_rows, radar_rows, lidar_rows = load_index_rows(paths)
    camera_offset_ns = int(clock_model["camera"]["offset_ns"])
    radar_reference_ns = int(clock_model["radar"]["raw_reference_ns"])
    radar_scale_a = float(clock_model["radar"]["scale_a"])
    radar_offset_ref_ns = int(clock_model["radar"]["offset_at_reference_ns"])
    camera_corrected = [
        int(row["camera_raw_timestamp_ns"]) + camera_offset_ns for row in camera_rows
    ]
    radar_corrected = [
        corrected_radar_timestamp(
            int(row["radar_raw_timestamp_ns"]),
            radar_reference_ns,
            radar_scale_a,
            radar_offset_ref_ns,
        )
        for row in radar_rows
    ]
    lidar_times = [int(row["lidar_raw_timestamp_ns"]) for row in lidar_rows]
    if any(camera_corrected[i] <= camera_corrected[i - 1] for i in range(1, len(camera_corrected))):
        raise RuntimeError("校正后的相机时间戳不是严格递增")
    if any(radar_corrected[i] <= radar_corrected[i - 1] for i in range(1, len(radar_corrected))):
        raise RuntimeError("校正后的毫米波雷达时间戳不是严格递增")
    grid_ns = args.grid_ms * NS_PER_MS
    targets, grid_info, old_by_index = build_targets(
        source_audit, clock_model, grid_ns, args.max_target_slots
    )
    thresholds = clock_model["hard_thresholds"]
    camera_hard = int(thresholds["camera_to_lidar"]["hard_threshold_ns"])
    radar_hard = int(thresholds["radar_to_lidar"]["hard_threshold_ns"])
    lidar_hard = int(thresholds["lidar_to_target"]["hard_threshold_ns"])
    camera_name_to_index = {str(row["camera_name"]): i for i, row in enumerate(camera_rows)}
    radar_name_to_index = {str(row["radar_name"]): i for i, row in enumerate(radar_rows)}
    lidar_name_to_index = {str(row["lidar_name"]): i for i, row in enumerate(lidar_rows)}
    used_camera: set[int] = set()
    used_radar: set[int] = set()
    used_lidar: set[int] = set()
    candidate_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    old_reuse = grid_info["old_manifest"].get("used", False)
    log(f"[select] 处理 {len(targets)} 个严格 {args.grid_ms} ms 目标时刻")
    for target in targets:
        target_index = int(target["target_index"])
        target_ns = int(target["target_ns"])
        old_row = target.get("old_row")
        base: dict[str, Any] = {
            "frame_id": "",
            "sequence_id": "",
            "target_index": target_index,
            "target_timestamp": target_ns,
            "target_timestamp_ns": target_ns,
            "status": "missing",
            "missing_reason": "",
            "quality_grade": "FAIL",
            "grid_source": grid_info["grid_source"],
            "old_manifest_lidar_reused": 0,
            "old_manifest_radar_reused": 0,
        }
        reasons: list[str] = []
        lidar_index: Optional[int] = None
        radar_index: Optional[int] = None
        camera_index: Optional[int] = None
        if old_reuse:
            if old_row is None:
                reasons.append("missing_in_validated_old_manifest")
            else:
                lidar_index = lidar_name_to_index.get(old_row["_lidar_name"])
                radar_index = radar_name_to_index.get(old_row["_radar_name"])
                if lidar_index is None:
                    reasons.append("old_lidar_file_not_found")
                elif lidar_index in used_lidar:
                    reasons.append("old_lidar_duplicate_reuse")
                else:
                    base["old_manifest_lidar_reused"] = 1
                if radar_index is None:
                    reasons.append("old_radar_file_not_found")
                elif radar_index in used_radar:
                    reasons.append("old_radar_duplicate_reuse")
                else:
                    base["old_manifest_radar_reused"] = 1
        else:
            lidar_index = nearest_unused_index(lidar_times, target_ns, used_lidar)
            if lidar_index is None:
                reasons.append("no_unused_lidar")
        lidar_ns: Optional[int] = lidar_times[lidar_index] if lidar_index is not None else None
        if lidar_ns is not None and abs(lidar_ns - target_ns) > lidar_hard:
            reasons.append("lidar_to_target_hard_threshold")
        if lidar_ns is not None and not reasons:
            camera_index = nearest_unused_index(camera_corrected, lidar_ns, used_camera)
            if radar_index is None:
                radar_index = nearest_unused_index(radar_corrected, lidar_ns, used_radar)
            if camera_index is None:
                reasons.append("no_unused_camera")
            if radar_index is None:
                reasons.append("no_unused_radar")
        camera_raw_ns: Optional[int] = (
            int(camera_rows[camera_index]["camera_raw_timestamp_ns"])
            if camera_index is not None
            else None
        )
        camera_corr_ns: Optional[int] = (
            camera_corrected[camera_index] if camera_index is not None else None
        )
        radar_raw_ns: Optional[int] = (
            int(radar_rows[radar_index]["radar_raw_timestamp_ns"])
            if radar_index is not None
            else None
        )
        radar_corr_ns: Optional[int] = (
            radar_corrected[radar_index] if radar_index is not None else None
        )
        if (
            lidar_ns is not None
            and camera_corr_ns is not None
            and abs(camera_corr_ns - lidar_ns) > camera_hard
        ):
            reasons.append("camera_to_lidar_hard_threshold")
        if (
            lidar_ns is not None
            and radar_corr_ns is not None
            and abs(radar_corr_ns - lidar_ns) > radar_hard
        ):
            reasons.append("radar_to_lidar_hard_threshold")
        if camera_index is not None:
            base.update(
                {
                    "camera_source_name": camera_rows[camera_index]["camera_name"],
                    "camera_source_path": camera_rows[camera_index]["camera_path"],
                    "camera_raw_timestamp_ns": camera_raw_ns,
                    "camera_corrected_timestamp_ns": camera_corr_ns,
                }
            )
        if lidar_index is not None:
            base.update(
                {
                    "lidar_source_name": lidar_rows[lidar_index]["lidar_name"],
                    "lidar_source_path": lidar_rows[lidar_index]["lidar_path"],
                    "lidar_raw_timestamp_ns": lidar_ns,
                    "lidar_corrected_timestamp_ns": lidar_ns,
                }
            )
        if radar_index is not None:
            base.update(
                {
                    "radar_source_name": radar_rows[radar_index]["radar_name"],
                    "radar_source_path": radar_rows[radar_index]["radar_path"],
                    "radar_raw_timestamp_ns": radar_raw_ns,
                    "radar_corrected_timestamp_ns": radar_corr_ns,
                }
            )
        add_error_fields(
            base,
            target_ns,
            camera_raw_ns,
            camera_corr_ns,
            lidar_ns,
            radar_raw_ns,
            radar_corr_ns,
        )
        if (
            not reasons
            and lidar_ns is not None
            and camera_corr_ns is not None
            and radar_corr_ns is not None
            and lidar_index is not None
            and camera_index is not None
            and radar_index is not None
        ):
            grade = quality_grade(
                abs(lidar_ns - target_ns),
                abs(camera_corr_ns - lidar_ns),
                abs(radar_corr_ns - lidar_ns),
                lidar_hard,
                camera_hard,
                radar_hard,
            )
            base["quality_grade"] = grade
            if grade == "FAIL":
                reasons.append("quality_score_over_hard_threshold")
            else:
                base["status"] = "selected"
                base["missing_reason"] = ""
                used_lidar.add(lidar_index)
                used_camera.add(camera_index)
                used_radar.add(radar_index)
                selected_rows.append(dict(base))
        if reasons:
            base["missing_reason"] = ";".join(sorted(set(reasons)))
            missing_rows.append(dict(base))
        candidate_rows.append(dict(base))
    sequence_number = -1
    previous_target_index: Optional[int] = None
    for frame_number, row in enumerate(selected_rows):
        current_index = int(row["target_index"])
        if previous_target_index is None or current_index != previous_target_index + 1:
            sequence_number += 1
        row["frame_id"] = f"{frame_number:06d}"
        row["sequence_id"] = f"{sequence_number:04d}"
        previous_target_index = current_index
    selected_lookup = {int(row["target_index"]): row for row in selected_rows}
    for row in candidate_rows:
        selected = selected_lookup.get(int(row["target_index"]))
        if selected:
            row["frame_id"] = selected["frame_id"]
            row["sequence_id"] = selected["sequence_id"]
    missing_lookup = {int(row["target_index"]): row for row in missing_rows}
    missing_rows = [missing_lookup[index] for index in sorted(missing_lookup)]
    write_csv(paths["candidate_triplets"], candidate_rows, CANDIDATE_FIELDS)
    write_csv(paths["selected_manifest"], selected_rows, MANIFEST_FIELDS)
    write_csv(paths["missing_slots"], missing_rows, CANDIDATE_FIELDS)
    selected_lidar = [int(row["lidar_raw_timestamp_ns"]) for row in selected_rows]
    lidar_intervals_ns = [
        selected_lidar[i] - selected_lidar[i - 1]
        for i in range(1, len(selected_lidar))
    ]
    breaks = [
        {
            "previous_frame_id": selected_rows[i - 1]["frame_id"],
            "next_frame_id": selected_rows[i]["frame_id"],
            "previous_target_index": int(selected_rows[i - 1]["target_index"]),
            "next_target_index": int(selected_rows[i]["target_index"]),
            "lidar_interval_ms": lidar_intervals_ns[i - 1] / NS_PER_MS,
        }
        for i in range(1, len(selected_rows))
        if lidar_intervals_ns[i - 1] > 750 * NS_PER_MS
    ]
    grade_counts = Counter(str(row["quality_grade"]) for row in selected_rows)
    reason_counts = Counter(str(row["missing_reason"]) for row in missing_rows)
    old_lidar_matches = sum(
        int(row.get("old_manifest_lidar_reused", 0)) for row in selected_rows
    )
    old_radar_matches = sum(
        int(row.get("old_manifest_radar_reused", 0)) for row in selected_rows
    )
    continuity = {
        "schema_version": 1,
        "grid": grid_info,
        "counts": {
            "theoretical_slots": len(targets),
            "successful_slots": len(selected_rows),
            "missing_slots": len(missing_rows),
            "sequence_count": sequence_number + 1 if selected_rows else 0,
        },
        "missing_reason_counts": dict(reason_counts),
        "quality_grade_counts": {
            grade: grade_counts.get(grade, 0) for grade in ("A", "B", "C", "D")
        },
        "matching_error_absolute_ms": {
            "camera_to_lidar": selected_error_summary(
                selected_rows, "abs_camera_lidar_error_ms"
            ),
            "radar_to_lidar": selected_error_summary(
                selected_rows, "abs_radar_lidar_error_ms"
            ),
            "lidar_to_target": selected_error_summary(
                selected_rows, "abs_lidar_target_error_ms"
            ),
        },
        "adjacent_selected_lidar_interval_ms": stats_ms_from_ns(lidar_intervals_ns),
        "lidar_break_threshold_ms": 750,
        "lidar_break_count": len(breaks),
        "lidar_breaks": breaks,
        "source_reuse_checks": {
            "camera_unique_count": len(
                {row["camera_source_path"] for row in selected_rows}
            ),
            "lidar_unique_count": len(
                {row["lidar_source_path"] for row in selected_rows}
            ),
            "radar_unique_count": len(
                {row["radar_source_path"] for row in selected_rows}
            ),
        },
        "old_manifest_comparison": {
            "valid_old_manifest_used": old_reuse,
            "old_manifest_row_count": grid_info["old_manifest"].get("row_count"),
            "old_manifest_row_count_is_2392": (
                grid_info["old_manifest"].get("row_count") == 2392
                if old_reuse
                else None
            ),
            "reconstructed_old_grid_slot_count": grid_info["old_manifest"].get(
                "reconstructed_grid_slot_count"
            ),
            "current_theoretical_slots_equal_reconstructed_old_grid": (
                len(targets)
                == grid_info["old_manifest"].get("reconstructed_grid_slot_count")
                if old_reuse and not grid_info.get("truncated_for_smoke_test")
                else None
            ),
            "selected_rows_reusing_old_lidar": old_lidar_matches,
            "selected_rows_reusing_old_radar": old_radar_matches,
            "old_lidar_selection_consistency_ratio": (
                old_lidar_matches / len(selected_rows) if selected_rows and old_reuse else None
            ),
            "old_radar_selection_consistency_ratio": (
                old_radar_matches / len(selected_rows) if selected_rows and old_reuse else None
            ),
        },
        "clock_summary": {
            "camera_offset_ms": clock_model["camera"]["offset_ms"],
            "radar_offset_at_reference_ms": clock_model["radar"][
                "offset_at_reference_ms"
            ],
            "radar_drift_ppm": clock_model["radar"]["drift_ppm"],
            "camera_calibration_residual": clock_model["camera"][
                "nearest_lidar_residual"
            ],
            "radar_calibration_residual": clock_model["radar"][
                "nearest_lidar_residual_full_overlap"
            ],
        },
        "hard_thresholds": thresholds,
    }
    write_json(paths["continuity_report"], continuity)
    generate_qa_plots(
        paths["qa"], selected_rows, missing_rows, thresholds, args.grid_ms
    )
    log(
        f"[select] 完成: theoretical={len(targets)}, selected={len(selected_rows)}, "
        f"missing={len(missing_rows)}, sequences={continuity['counts']['sequence_count']}"
    )
    log(f"  manifest: {paths['selected_manifest']}")


def phase_materialize(args: argparse.Namespace) -> None:
    paths = metadata_paths(args.output)
    require_file(paths["selected_manifest"], "selected_manifest.csv（请先运行 --phase select）")
    rows = read_csv(paths["selected_manifest"])
    camera_dir = args.output / "camera"
    lidar_dir = args.output / "lidar"
    radar_dir = args.output / "radar"
    ensure_dir(camera_dir)
    ensure_dir(lidar_dir)
    ensure_dir(radar_dir)
    copied = Counter()
    skipped = Counter()
    log(f"[materialize] 将复制 {len(rows)} 组三模态文件；不会移动或删除源文件")
    copy_plan: list[tuple[str, Path, Path]] = []
    for row in rows:
        frame_id = row["frame_id"]
        operations = [
            ("camera", Path(row["camera_source_path"]), camera_dir / f"{frame_id}.jpg"),
            ("lidar", Path(row["lidar_source_path"]), lidar_dir / f"{frame_id}.pcd"),
            ("radar", Path(row["radar_source_path"]), radar_dir / f"{frame_id}.json"),
        ]
        for modality, source, destination in operations:
            require_file(source, f"{modality} 源文件")
            if destination.exists():
                if not args.resume_materialize:
                    raise FileExistsError(
                        f"目标文件已存在: {destination}。为防止混入旧结果，"
                        "请使用新的输出目录；若确认是同一次中断任务，可加 --resume-materialize。"
                    )
                source_stat = source.stat()
                destination_stat = destination.stat()
                if (
                    destination_stat.st_size != source_stat.st_size
                    or abs(destination_stat.st_mtime_ns - source_stat.st_mtime_ns)
                    > 1_000_000
                ):
                    raise RuntimeError(
                        f"--resume-materialize 检测到大小或修改时间不一致: {destination}"
                    )
            copy_plan.append((modality, source, destination))
    # 所有源文件和目标冲突先完成预检，再开始复制，避免在中途才发现旧输出。
    for operation_index, (modality, source, destination) in enumerate(copy_plan, start=1):
        if destination.exists():
            skipped[modality] += 1
        else:
            shutil.copy2(source, destination)
            copied[modality] += 1
        if operation_index % 300 == 0 or operation_index == len(copy_plan):
            completed_triplets = operation_index // 3
            log(
                f"[materialize] {completed_triplets}/{len(rows)} 组 "
                f"({completed_triplets / len(rows):.1%})"
            )
    report = {
        "selected_manifest": str(paths["selected_manifest"]),
        "expected_per_modality": len(rows),
        "copied_this_run": dict(copied),
        "skipped_existing_same_size": dict(skipped),
        "operation": "copy2_only",
        "source_files_moved_or_deleted": False,
    }
    write_json(paths["metadata"] / "materialization.json", report)
    log(f"[materialize] 完成: {paths['metadata'] / 'materialization.json'}")


def verify_strict_increasing(values: Sequence[int]) -> bool:
    return all(values[i] > values[i - 1] for i in range(1, len(values)))


def phase_verify(args: argparse.Namespace) -> None:
    paths = metadata_paths(args.output)
    for key in ("selected_manifest", "candidate_triplets", "missing_slots", "continuity_report"):
        require_file(paths[key], f"{key}（请先完成 select）")
    selected = read_csv(paths["selected_manifest"])
    candidates = read_csv(paths["candidate_triplets"])
    missing = read_csv(paths["missing_slots"])
    continuity = read_json(paths["continuity_report"])
    errors: list[str] = []
    warnings: list[str] = []
    expected_ids = [f"{i:06d}" for i in range(len(selected))]
    actual_ids = [row["frame_id"] for row in selected]
    if actual_ids != expected_ids:
        errors.append("frame_id 不唯一连续或未从 000000 开始")
    target_indices = [int(row["target_index"]) for row in selected]
    target_times = [int(row["target_timestamp_ns"]) for row in selected]
    grid_ns = int(continuity["grid"]["grid_ns"])
    t0_ns = int(continuity["grid"]["t0_ns"])
    if any(t != t0_ns + index * grid_ns for t, index in zip(target_times, target_indices)):
        errors.append("selected_manifest 的目标时间不满足 t0 + target_index * 500ms")
    candidate_indices = [int(row["target_index"]) for row in candidates]
    candidate_times = [int(row["target_timestamp_ns"]) for row in candidates]
    if candidate_indices != list(range(len(candidates))):
        errors.append("candidate_triplets 的 target_index 不连续")
    if any(t != t0_ns + index * grid_ns for t, index in zip(candidate_times, candidate_indices)):
        errors.append("candidate_triplets 的完整目标网格不严格")
    if len(selected) + len(missing) != len(candidates):
        errors.append("成功槽 + 缺失槽 != 理论槽")
    source_fields = [
        "camera_source_path",
        "lidar_source_path",
        "radar_source_path",
    ]
    for field in source_fields:
        values = [row[field] for row in selected]
        if len(values) != len(set(values)):
            errors.append(f"{field} 存在重复使用")
        missing_sources = [value for value in values if not Path(value).is_file()]
        if missing_sources:
            errors.append(f"{field} 有 {len(missing_sources)} 个源文件不存在")
    timestamp_fields = [
        "camera_raw_timestamp_ns",
        "camera_corrected_timestamp_ns",
        "lidar_raw_timestamp_ns",
        "radar_raw_timestamp_ns",
        "radar_corrected_timestamp_ns",
    ]
    monotonic_checks: dict[str, bool] = {}
    for field in timestamp_fields:
        values = [int(row[field]) for row in selected]
        ok = verify_strict_increasing(values)
        monotonic_checks[field] = ok
        if not ok:
            errors.append(f"{field} 不是严格递增")
    directories = {
        "camera": (args.output / "camera", ".jpg"),
        "lidar": (args.output / "lidar", ".pcd"),
        "radar": (args.output / "radar", ".json"),
    }
    materialized_counts: dict[str, int] = {}
    expected_filename_sets = {
        "camera": {f"{frame_id}.jpg" for frame_id in expected_ids},
        "lidar": {f"{frame_id}.pcd" for frame_id in expected_ids},
        "radar": {f"{frame_id}.json" for frame_id in expected_ids},
    }
    for modality, (directory, suffix) in directories.items():
        files = list(directory.glob(f"*{suffix}")) if directory.is_dir() else []
        names = {path.name for path in files}
        materialized_counts[modality] = len(files)
        if names != expected_filename_sets[modality]:
            missing_names = expected_filename_sets[modality] - names
            extra_names = names - expected_filename_sets[modality]
            errors.append(
                f"{modality} 输出文件集合不匹配: missing={len(missing_names)}, extra={len(extra_names)}"
            )
    if len(set(materialized_counts.values())) != 1:
        errors.append("camera/lidar/radar 输出目录文件数量不一致")
    lidar_times = [int(row["lidar_raw_timestamp_ns"]) for row in selected]
    lidar_intervals = [
        lidar_times[i] - lidar_times[i - 1] for i in range(1, len(lidar_times))
    ]
    breaks = [x for x in lidar_intervals if x > 750 * NS_PER_MS]
    old_comparison = continuity.get("old_manifest_comparison", {})
    if old_comparison.get("valid_old_manifest_used"):
        old_count = old_comparison.get("old_manifest_row_count")
        if old_count == 2392:
            warnings.append("有效旧 manifest 含 2392 行；一致性计数见 old_manifest_comparison")
    verification = {
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "counts": {
            "theoretical_slots": len(candidates),
            "successful_slots": len(selected),
            "missing_slots": len(missing),
            "materialized": materialized_counts,
        },
        "frame_id_continuous": actual_ids == expected_ids,
        "target_grid_strict": not any(
            t != t0_ns + index * grid_ns for t, index in zip(candidate_times, candidate_indices)
        ),
        "timestamp_monotonic_checks": monotonic_checks,
        "source_traceability_ok": not any("源文件不存在" in error for error in errors),
        "source_reuse_ok": not any("重复使用" in error for error in errors),
        "matching_error_absolute_ms": {
            "camera_to_lidar": selected_error_summary(
                selected, "abs_camera_lidar_error_ms"
            ),
            "radar_to_lidar": selected_error_summary(
                selected, "abs_radar_lidar_error_ms"
            ),
            "lidar_to_target": selected_error_summary(
                selected, "abs_lidar_target_error_ms"
            ),
        },
        "adjacent_selected_lidar_interval_ms": stats_ms_from_ns(lidar_intervals),
        "selected_lidar_breaks_over_750ms": len(breaks),
        "quality_grade_counts": dict(
            Counter(row["quality_grade"] for row in selected)
        ),
        "missing_reason_counts": dict(
            Counter(row["missing_reason"] for row in missing)
        ),
        "old_manifest_comparison": old_comparison,
    }
    write_json(paths["verification"], verification)
    if errors:
        log(f"[verify] 未通过，共 {len(errors)} 项错误。详见 {paths['verification']}")
        for error in errors:
            log(f"  - {error}")
        raise SystemExit(2)
    log(f"[verify] 全部验收检查通过: {paths['verification']}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="构建相机2、毫米波雷达、LiDAR 连续 2 Hz 时间对齐数据集"
    )
    parser.add_argument(
        "--phase",
        required=True,
        choices=["audit", "calibrate", "select", "materialize", "verify", "all"],
    )
    parser.add_argument("--camera-video", type=Path)
    parser.add_argument("--camera-frames", type=Path, required=True)
    parser.add_argument("--camera-timestamps", type=Path, required=True)
    parser.add_argument("--radar-dir", type=Path, required=True)
    parser.add_argument("--lidar-dir", type=Path, required=True)
    parser.add_argument("--old-dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument(
        "--camera-mapping",
        choices=["auto", "ffprobe", "sequential"],
        default="auto",
        help="auto/ffprobe 使用视频证据；sequential 仅用于人工确认后的显式退路",
    )
    parser.add_argument(
        "--camera-index-shift",
        type=int,
        default=0,
        help="人工确认后才使用；将自动映射的视频帧 ordinal 整体平移",
    )
    parser.add_argument(
        "--allow-ambiguous-camera-mapping",
        action="store_true",
        help="仅在人工检查后允许低置信度或计数不等的顺序映射",
    )
    parser.add_argument("--grid-ms", type=int, default=DEFAULT_GRID_MS)
    parser.add_argument("--camera-offset-search-ms", type=float, default=250.0)
    parser.add_argument("--radar-offset-search-ms", type=float, default=250.0)
    parser.add_argument(
        "--camera-offset-ms",
        type=float,
        help="人工确认后的相机固定偏移覆盖值；默认自动搜索并处理周期别名",
    )
    parser.add_argument(
        "--radar-initial-offset-ms",
        type=float,
        help="人工确认后的雷达线性拟合初始偏移覆盖值",
    )
    parser.add_argument("--camera-hard-ms", type=float)
    parser.add_argument("--radar-hard-ms", type=float)
    parser.add_argument("--lidar-target-hard-ms", type=float)
    parser.add_argument(
        "--max-target-slots",
        type=int,
        help="仅用于小规模 smoke test；正式运行不要设置",
    )
    parser.add_argument(
        "--resume-materialize",
        action="store_true",
        help="只跳过与源文件大小相同的已存在目标文件，不覆盖、不删除",
    )
    args = parser.parse_args(argv)
    if args.grid_ms <= 0:
        parser.error("--grid-ms 必须大于 0")
    if args.max_target_slots is not None and args.max_target_slots <= 0:
        parser.error("--max-target-slots 必须大于 0")
    for value, name in (
        (args.camera_offset_search_ms, "--camera-offset-search-ms"),
        (args.radar_offset_search_ms, "--radar-offset-search-ms"),
    ):
        if value <= 0:
            parser.error(f"{name} 必须大于 0")
    return args


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    ensure_dir(args.output)
    if args.phase == "all":
        for phase in ("audit", "calibrate", "select", "materialize", "verify"):
            log(f"\n========== phase: {phase} ==========")
            if phase == "audit":
                phase_audit(args)
            elif phase == "calibrate":
                phase_calibrate(args)
            elif phase == "select":
                phase_select(args)
            elif phase == "materialize":
                phase_materialize(args)
            elif phase == "verify":
                phase_verify(args)
        return
    {
        "audit": phase_audit,
        "calibrate": phase_calibrate,
        "select": phase_select,
        "materialize": phase_materialize,
        "verify": phase_verify,
    }[args.phase](args)


if __name__ == "__main__":
    main()

