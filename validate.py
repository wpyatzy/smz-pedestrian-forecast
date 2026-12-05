"""Reproduce the external Zara1 validation and the MLP seed checks."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from reproduce import AGES, load, read_tracks, samples

SEEDS = (2303, 2304, 2305, 2306, 2307)
ZARA_SHA256 = "1147a1962a09abfb86f28c6cddcac862e095a0cf129b3016385b69eacdd09d85"


def external_test(path, writer):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ZARA_SHA256:
        raise ValueError(f"Unexpected Zara1 dataset bytes: {path}")
    tracks = defaultdict(dict)
    for frame, ident, x, y in np.loadtxt(path):
        assert frame == int(frame) and ident == int(ident) and frame % 10 == 0
        assert int(frame) not in tracks[int(ident)]
        tracks[int(ident)][int(frame)] = np.array([x, y])
    windows, keys = load("zara1", tracks)
    errors = []
    for (ident, frame), data in zip(keys, windows, strict=True):
        history, target = data[(len(data) - 1) // 2]
        origin = history[2]  # t0 - 2.0 s at a spacing of 0.4 s
        short = origin + (origin - history[1]) / 0.4 * 2.5
        long = origin + (origin - history[0]) / 0.8 * 2.5
        a, b = np.linalg.norm(short - target), np.linalg.norm(long - target)
        writer.writerow((ident, frame, a, b, b - a))
        errors.append((a, b))
    a, b = np.transpose(errors)
    delta = b - a
    rng = np.random.default_rng(2303)
    idx = rng.integers(0, len(delta), size=(10000, len(delta)))
    ci = np.quantile(np.median(delta[idx], axis=1), [.025, .975])
    decision = "longer_window" if ci[1] < 0 else "shorter_window" if ci[0] > 0 else "inconclusive"
    return dict(n=len(delta), total_pedestrians=len(tracks), age_s=2, forecast_horizon_s=.5,
                median_short=float(np.median(a)), median_long=float(np.median(b)),
                difference_of_medians=float(np.median(b)-np.median(a)),
                median_paired_difference=float(np.median(delta)), ci95=ci.tolist(),
                lower_error_share=float(np.mean(delta < 0)), decision=decision)


def seed_check(eth_path, hotel_path, writer):
    paths = {"eth": eth_path, "hotel": hotel_path}
    scenes = {name: load(name, read_tracks(path, name))[0] for name, path in paths.items()}
    keys = {name: load(name, read_tracks(path, name))[1] for name, path in paths.items()}
    designs = {"baseline": (False, False), "adapted": (True, True)}
    data = {}
    for scene, test in scenes.items():
        train = scenes["hotel" if scene == "eth" else "eth"]
        for name, (tail, age) in designs.items():
            tr = samples(train, tail, age, True)
            te = samples(test, tail, age, False)
            data[scene, name] = (np.concatenate([x for x,_,_ in tr]),
                                 np.concatenate([y for _,y,_ in tr]), te)
    results = []
    for seed in SEEDS:
        pooled = defaultdict(list)
        for (scene, name), (x, y, test) in data.items():
            model = make_pipeline(StandardScaler(), MLPRegressor(
                hidden_layer_sizes=(32,32), solver="adam", max_iter=160,
                batch_size=128, random_state=seed, tol=0, n_iter_no_change=160))
            model.fit(x, y)
            for age, (test_x, target, _) in zip(AGES, test, strict=True):
                errors = np.linalg.norm(model.predict(test_x) - target, axis=1)
                pooled[age, name].extend(errors)
                for (ident, frame), error in zip(keys[scene], errors, strict=True):
                    writer.writerow((seed, scene, ident, frame, age, name, error))
        for age in AGES:
            base, adapted = [np.asarray(pooled[age, name]) for name in designs]
            results.append(dict(seed=seed, age_s=age, n=len(base),
                                median_baseline=float(np.median(base)),
                                median_adapted=float(np.median(adapted)),
                                median_paired_difference=float(np.median(adapted-base))))
        print(f"Completed seed {seed}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zara1", required=True, type=Path)
    parser.add_argument("--eth", required=True, type=Path)
    parser.add_argument("--hotel", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("validation"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/"zara1_errors.csv").open("w", newline="", encoding="utf-8") as file:
        writer=csv.writer(file)
        writer.writerow(("pedestrian_id","forecast_frame","error_window_04_m",
                         "error_window_08_m","paired_difference_m"))
        zara = external_test(args.zara1, writer)
    (args.output/"zara1_summary.json").write_text(json.dumps(zara, indent=2)+"\n")
    print(zara, flush=True)
    with (args.output/"seed_errors.csv").open("w", newline="", encoding="utf-8") as file:
        writer=csv.writer(file)
        writer.writerow(("seed","scene","pedestrian_id","forecast_frame","observation_age_s","method","error_m"))
        seeds = seed_check(args.eth, args.hotel, writer)
    (args.output/"seed_summary.json").write_text(json.dumps(seeds, indent=2)+"\n")


if __name__ == "__main__":
    main()
