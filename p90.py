"""Calculate the P90 columns in Table 6 from saved trajectory errors."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

METHODS = ("cv_two_points", "cv_three_points")
AGES = (0, 0.8, 1.2, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("results/trajectory_errors.csv"))
    args = parser.parse_args()
    errors = defaultdict(dict)
    with args.csv.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["experiment"] != "3" or row["method"] not in METHODS:
                continue
            key = (row["scene"], row["pedestrian_id"], row["forecast_frame"])
            group = errors[float(row["observation_age_s"]), row["method"]]
            if key in group:
                raise ValueError(f"Duplicate trajectory: {key}")
            group[key] = float(row["error_m"])
    print("observation_age_s,cv_two_points_p90_m,cv_three_points_p90_m")
    for age in AGES:
        two, three = (errors[age, method] for method in METHODS)
        if len(two) != 623 or two.keys() != three.keys():
            raise ValueError(f"Expected 623 matching trajectories for observation age {age:g} s")
        p90_two = np.quantile(list(two.values()), 0.9, method="linear")
        p90_three = np.quantile(list(three.values()), 0.9, method="linear")
        print(f"{age:g},{p90_two:.3f},{p90_three:.3f}")


if __name__ == "__main__":
    main()
