"""Run the SMZ experiments with local data and Python wheels."""
import argparse
import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ETH = Path("data/ewap_dataset/seq_eth")
HOTEL = Path("data/ewap_dataset/seq_hotel/obsmat.txt")
ZARA = Path("data/zara1.txt")
INPUTS = {
    ETH / "obsmat.txt": "d452ae2185ecb1164c2fdf31e75f6236f4c2ffc02c751a6b2ae921740cbc60d1",
    HOTEL: "2b8577595204a6b780b80258fd50da35adb7293e3e06ad6f8e1b60965e7dde6e",
    ZARA: "1147a1962a09abfb86f28c6cddcac862e095a0cf129b3016385b69eacdd09d85",
    ETH / "H.txt": "b6b116c0e1ff9d2b26019d7a43341d6f2518163f6c74545f55a10fd66d523020",
    ETH / "seq_eth.avi": "7dead1bf721ed0fa24c9d6a9e8c39e1c80b83ab76c9b0dc492e8adc725f7434b",
}
PLATFORMS = {
    ("Windows", "amd64"): "windows-x64",
    ("Windows", "x86_64"): "windows-x64",
    ("Darwin", "arm64"): "macos-arm64",
    ("Linux", "x86_64"): "linux-x64",
}


def run(*arguments, env, stdout=None):
    command = [sys.executable, *map(str, arguments)]
    print(">", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, check=True)


def check_inputs():
    invalid = []
    for path, digest in INPUTS.items():
        file = ROOT / path
        if not file.is_file():
            invalid.append(f"missing: {path}")
            continue
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                invalid.append(f"SHA-256 mismatch: {path}")
    if invalid:
        raise SystemExit("Full offline bundle required; see README.md.\n" + "\n".join(invalid))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify input checksums without running")
    parser.add_argument("--output", type=Path, default=ROOT / "rerun_offline")
    args = parser.parse_args()
    check_inputs()
    if args.check:
        print("Verified five input files.")
        return

    target = PLATFORMS.get((platform.system(), platform.machine().lower()))
    if target is None or sys.version_info[:2] != (3, 12):
        raise SystemExit("Use the bundled Python 3.12 for Windows x64, macOS Apple Silicon or Linux x64.")
    wheels = ROOT / "wheels" / target
    if not list(wheels.glob("*.whl")):
        raise SystemExit(f"Missing local wheels: {wheels}. Use SMZ_offline.zip.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    deps = ROOT / ".offline_env" / target
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(PYTHONNOUSERSITE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1")
    run("-m", "pip", "--isolated", "install", "--no-index", "--only-binary=:all:",
        "--find-links", wheels, "--target", deps, "--upgrade",
        "-r", ROOT / "requirements-offline.txt", env=env)
    env["PYTHONPATH"] = str(deps)
    sources = ("--eth", ETH / "obsmat.txt", "--hotel", HOTEL)
    run("reproduce.py", *sources, "--output", output / "results", env=env)
    with (output / "p90.csv").open("w", encoding="utf-8", newline="") as file:
        run("p90.py", output / "results/trajectory_errors.csv", env=env, stdout=file)
    run("validate.py", *sources, "--zara1", ZARA, "--output", output / "validation", env=env)
    run("camera_check.py", "--video", ETH / "seq_eth.avi", "--calibration", ETH / "H.txt",
        "--annotation", ETH / "obsmat.txt", "--output", output / "camera_results", env=env)
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
