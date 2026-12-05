"""Pair ETH camera-based and annotation-based forecasts at observation age 2 s."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

STEP = 6  # ETH annotation frame index, corresponding to 0.4 s in info.txt
CALIBRATION_END = 1200
MATCH_GATE = 0.8
TRACK_GATE = 0.6
TRACK_MAX_GAP = 6


def transform(points, matrix):
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    return homogeneous[:, :2] / homogeneous[:, 2:]


def assign(distances, gate):
    rows, cols = linear_sum_assignment(np.where(distances <= gate, distances, 1e6))
    return [(r, c) for r, c in zip(rows, cols) if distances[r, c] <= gate]


def detect(gray, background, homography):
    mask = (cv2.absdiff(gray, background) > 18).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    regions = stats[1:]
    x, y, width, height, area = regions.T
    keep = (area >= 22) & (area <= 1700) & (width >= 4) & (width <= 46) & (height >= 5) & (height <= 65)
    pixels = np.column_stack((y[keep] + height[keep] - 1, x[keep] + width[keep] / 2))
    return transform(pixels, homography)


def track_video(video, homography, annotation):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f'Cannot open video: {video}')
    video_fps = capture.get(cv2.CAP_PROP_FPS)
    background_frames = []
    offsets = (-1, 0, 1)
    matches = {offset: {} for offset in offsets}
    detection_count = 0
    calibration_position_errors = {offset: [] for offset in offsets}
    evaluation_position_errors = {offset: [] for offset in offsets}
    calibration_without_swap = {offset: 0 for offset in offsets}
    calibration_labels = sum(len(labels) for frame, labels in annotation.items()
                             if 781 <= frame < CALIBRATION_END - 1)
    evaluation_labels = sum(len(labels) for frame, labels in annotation.items()
                            if frame >= CALIBRATION_END)
    tracks = {}
    next_id = 1
    try:
        for frame in range(max(annotation) + 2):
            ok, image = capture.read()
            if not ok:
                raise ValueError(f'Video ended before annotation, at frame {frame}')
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if frame < 780:
                if frame % 15 == 0:
                    background_frames.append(gray)
                continue
            if frame == 780:
                background = np.median(background_frames, axis=0).astype(np.uint8)
            detections = detect(gray, background, homography)
            detection_count += len(detections)
            tracks = {ident: state for ident, state in tracks.items() if frame - state[0] <= TRACK_MAX_GAP}
            ids = list(tracks)
            predictions = np.asarray([point + velocity * (frame - last)
                                      for last, point, velocity in tracks.values()]).reshape(-1, 2)
            observed_ids = {}
            for row, col in assign(cdist(predictions, detections), TRACK_GATE):
                ident = ids[row]
                last, point, _ = tracks[ident]
                tracks[ident] = (frame, detections[col], (detections[col] - point) / (frame - last))
                observed_ids[col] = ident
            for col, detection in enumerate(detections):
                if col not in observed_ids:
                    tracks[next_id] = (frame, detection, np.zeros(2))
                    observed_ids[col] = next_id
                    next_id += 1
            for offset in offsets:
                annotation_frame = frame - offset
                labels = annotation.get(annotation_frame)
                calibration = 781 <= annotation_frame < CALIBRATION_END - 1
                evaluation = annotation_frame >= CALIBRATION_END
                if not labels or not (calibration or evaluation):
                    continue
                section = calibration_position_errors if calibration else evaluation_position_errors
                distances = cdist(list(labels.values()), detections)
                for row, col in assign(distances, MATCH_GATE):
                    matches[offset][annotation_frame, list(labels)[row]] = observed_ids[col], detections[col]
                    section[offset].append(float(distances[row, col]))
                if calibration:
                    pixels = transform(detections, np.linalg.inv(homography))
                    unswapped = transform(pixels[:, ::-1], homography)
                    calibration_without_swap[offset] += len(
                        assign(cdist(list(labels.values()), unswapped), MATCH_GATE))
    finally:
        capture.release()
    selected_offset = max(offsets, key=lambda offset: (
        len(calibration_position_errors[offset]),
        -float(np.median(calibration_position_errors[offset])),
        -abs(offset),
    ))
    diagnostic = {
        'video_header_fps': video_fps, 'calibration_end_exclusive': CALIBRATION_END,
        'selected_video_index_minus_annotation_index': selected_offset,
        'calibration_annotations': calibration_labels,
        'calibration_frame_offset_checks': {
            offset: {'matches': len(calibration_position_errors[offset]),
                     'matches_without_axis_swap': calibration_without_swap[offset],
                     'median_matching_distance_m': float(np.median(calibration_position_errors[offset]))}
            for offset in offsets
        },
        'post_calibration_matches': len(evaluation_position_errors[selected_offset]),
        'post_calibration_annotations': evaluation_labels,
        'post_calibration_median_matching_distance_m': float(np.median(evaluation_position_errors[selected_offset])),
        'all_detected_regions': detection_count,
    }
    return matches, diagnostic


def evaluate(trajectories, matches):
    errors, exclusions = [], defaultdict(int)
    for ident, track in trajectories.items():
        if min(track) < CALIBRATION_END:
            exclusions['calibration_pedestrian'] += 1
            continue
        windows = [f for f in sorted(track) if all(f + k * STEP in track for k in range(-7, 3))]
        if not windows:
            exclusions['missing_reference_history_or_target'] += 1
            continue
        frame = windows[(len(windows) - 1) // 2]
        frames = [frame - k * STEP for k in [7, 6, 5]]
        observed = [matches.get((f, ident)) for f in frames]
        if any(point is None for point in observed):
            exclusions['missing_matched_camera_detection'] += 1
            continue
        if len({point[0] for point in observed}) != 1:
            exclusions['different_camera_track_ids'] += 1
            continue
        target = .75 * track[frame + STEP] + .25 * track[frame + 2 * STEP]

        def predict(points):
            earlier, previous, last = points
            return [last + (last - previous) * (2.5 / .4),
                    last + (last - earlier) * (2.5 / .8)]

        camera = np.linalg.norm(np.asarray(predict([point[1] for point in observed])) - target, axis=1)
        reference = np.linalg.norm(np.asarray(predict([track[f] for f in frames])) - target, axis=1)
        errors.append((ident, frame, observed[0][0], *camera, *reference))
    return errors, dict(exclusions)


def summarize(pairs):
    if not len(pairs):
        raise ValueError('No paired predictions')
    short, long = np.asarray(pairs).T
    delta = long - short
    indices = np.random.default_rng(2303).integers(0, len(delta), size=(10000, len(delta)))
    return {
        'median_0_4_m': float(np.median(short)),
        'median_0_8_m': float(np.median(long)),
        'p90_0_4_m': float(np.quantile(short, .9)),
        'p90_0_8_m': float(np.quantile(long, .9)),
        'paired_median_0_8_minus_0_4_m': float(np.median(delta)),
        'paired_median_ci95_m': np.quantile(np.median(delta[indices], axis=1), [.025, .975]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--annotation', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('camera_results'))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    anno, trajectories = defaultdict(dict), defaultdict(dict)
    for frame, ident, x, _, y, *_ in np.loadtxt(args.annotation):
        point = np.array([x, y])
        anno[int(frame)][int(ident)] = point
        trajectories[int(ident)][int(frame)] = point
    matches, diagnostic = track_video(args.video, np.loadtxt(args.calibration), anno)
    selected = diagnostic['selected_video_index_minus_annotation_index']
    errors, exclusions = evaluate(trajectories, matches[selected])
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'camera_errors.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['pedestrian_id', 'forecast_frame', 'track_id', 'camera_0_4_m', 'camera_0_8_m',
                         'reference_0_4_m', 'reference_0_8_m'])
        writer.writerows(errors)
    qualified = len(errors) + exclusions.get('missing_matched_camera_detection', 0) + exclusions.get('different_camera_track_ids', 0)
    hashes = {}
    for name in ('video', 'calibration', 'annotation'):
        with getattr(args, name).open('rb') as file:
            hashes[name] = hashlib.file_digest(file, 'sha256').hexdigest()
    report = {
        'input_sha256': hashes,
        'observation_age_s': 2, 'forecast_horizon_s': 0.5,
        'dataset_pedestrians': len(trajectories),
        'eligible_reference_pedestrians': qualified,
        'paired_pedestrians': len(errors), 'exclusions': exclusions, 'detection': diagnostic,
    }
    if errors:
        rows = np.asarray(errors)
        report['camera_forecasts'] = summarize(rows[:, 3:5])
        report['reference_forecasts_on_same_pedestrians'] = summarize(rows[:, 5:7])
    report['alignment_sensitivity'] = {}
    for offset, offset_matches in matches.items():
        alternate_errors, _ = evaluate(trajectories, offset_matches)
        report['alignment_sensitivity'][offset] = {
            'paired_pedestrians': len(alternate_errors),
            'camera_forecasts': summarize(np.asarray(alternate_errors)[:, 3:5]) if alternate_errors else None,
        }
    (args.output / 'camera_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
