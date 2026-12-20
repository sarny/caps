"""Run prequential CAPS experiments on external numeric streams."""

import argparse
import csv
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from build import ROOT


REGISTRY = ROOT / "streams.json"
SEEDS = (401, 402, 403)


def input_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_rows(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_one(path, dataset, seed, output, limit, save_predictions, expected):
    from caps import CAPS
    import jpype
    import numpy as np
    import pandas as pd
    from capymoa.stream import Schema

    from metrics import compute_main_metrics
    from rwa_metric import calculate_rwa

    digest = input_hash(path)
    if expected and digest != expected["sha256"]:
        raise ValueError(f"{path} differs from the prepared study input in streams.json.")

    # Use the same binary64 CSV reader and row representation as the study.
    data = pd.read_csv(path, header=None, dtype=float).to_numpy()
    samples, columns = data.shape
    if samples < 2 or columns < 2 or not np.isfinite(data).all():
        raise ValueError("Expected finite predictors and labels, with at least two rows.")
    classes = np.unique(data[:, -1]).tolist()
    if len(classes) < 2 or classes != list(range(len(classes))):
        raise ValueError("The final column must contain consecutive integer labels starting at zero.")
    prefix = max(1, min(2000, samples // 20))
    features = columns - 1
    if expected and (samples, features, classes, prefix) != (
        expected["samples"], expected["features"], expected["classes"], expected["pretrain_samples"],
    ):
        raise ValueError(f"{dataset} has an unexpected schema or pretraining size.")
    count = samples if limit is None else min(samples, prefix + limit)

    protocol = jpype.JClass("org.caps.moa.FullProtocol")
    header = protocol.header(dataset, features, len(classes))
    schema = Schema(moa_header=header)
    output.mkdir(parents=True, exist_ok=False)
    diagnostics = output / "diagnostics.csv"

    with TemporaryDirectory(prefix="caps-") as directory:
        binary_stream = Path(directory) / "stream.bin"
        binary_predictions = Path(directory) / "predictions.bin"
        with binary_stream.open("wb") as file:
            for start in range(0, count, 8192):
                data[start:min(start + 8192, count)].astype(">f8", order="C", copy=True).tofile(file)
        del data
        start = time.perf_counter()
        learner = CAPS(schema, random_seed=seed).moa_learner
        native_time = float(protocol.evaluate(
            learner, header, str(binary_stream), str(binary_predictions), str(diagnostics),
            prefix, count, False,
        ))
        elapsed = time.perf_counter() - start
        dtype = np.dtype([("truth", ">i4"), ("prediction", ">i4"), ("score", ">f8", (len(classes),))])
        records = np.memmap(binary_predictions, mode="r", dtype=dtype)
        truth = records["truth"].astype(np.int32)
        prediction = records["prediction"].astype(np.int32)
        scores = records["score"].astype(np.float64)
        del records

    evaluated = count - prefix
    if (len(truth) != evaluated or not np.isfinite(scores).all()
            or not np.allclose(scores.sum(axis=1), 1.0, atol=1e-10)
            or not np.array_equal(prediction, scores.argmax(axis=1))):
        raise RuntimeError("The evaluator returned inconsistent predictions.")

    measurements = {str(m.getName()): int(m.getValue()) for m in learner.getModelMeasurementsImpl()}
    if (measurements["boost SGBT updates"] != count
            or measurements["boost training mode"] != 5
            or measurements["minimum observed RandomSubspaceHT experts"] != 10
            or measurements["maximum active stable and boost experts"] > 20):
        raise RuntimeError("Runtime measurements do not match the final CAPS configuration.")
    drift = np.asarray(learner.driftPoints(), dtype=np.int64)
    if save_predictions:
        np.savez_compressed(output / "predictions.npz",
                            y_true=truth, y_pred=prediction, y_proba=scores, drift_points=drift)

    blocks = []
    for start in range(0, evaluated, 500):
        end = min(start + 500, evaluated)
        rwa = calculate_rwa(truth[start:end], prediction[start:end], classes)
        blocks.append({"Block_End": end, "RWA_Score": float(rwa)})
    write_rows(output / "block_rwa.csv", blocks)
    metrics = compute_main_metrics(truth, prediction, scores, len(classes))
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )
    write_rows(output / "metrics.csv", [{
        "Dataset": dataset, "Model": "CAPS", "Seed": seed, "Pretrain_Samples": prefix,
        "Total_Samples_Evaluated": evaluated, **metrics, "Total_Time_s": elapsed,
        "Native_Loop_Time_s": native_time, "Throughput_rows_per_s": evaluated / elapsed,
        "Peak_Process_RSS_MiB": peak_rss, "SGBT_Voting_Rows": measurements["boost SGBT voting rows"],
    }])
    (output / "run.json").write_text(json.dumps({
        "dataset": dataset, "model": "CAPS", "seed": seed, "input_sha256": digest,
        "samples": samples, "features": features, "classes": [int(c) for c in classes],
        "pretrain_samples": prefix, "evaluated_samples": evaluated,
        "packed_fimtdd": bool(jpype.JClass("java.lang.Boolean").getBoolean("caps.packedFimtdd")),
        "java_version": str(jpype.JClass("java.lang.System").getProperty("java.version")),
        "measurements": measurements,
    }, indent=2) + "\n")
    print(f"{dataset}, seed {seed}: {evaluated} scored rows in {elapsed:.2f} s", flush=True)


def summarize(output, completed):
    rows = []
    for run in completed:
        with (run / "metrics.csv").open(newline="") as file:
            rows.extend(csv.DictReader(file))
    write_rows(output / "metrics.csv", rows)
    metrics = ("Macro_F1", "Mean_Minority_F1", "Mean_Minority_Recall", "Majority_Recall", "RWA_Score", "G_Mean")
    scores = []
    for dataset in dict.fromkeys(row["Dataset"] for row in rows):
        runs = [row for row in rows if row["Dataset"] == dataset]
        scores.append({"Dataset": dataset, **{
            metric: math.fsum(float(run[metric]) for run in runs) / len(runs) for metric in metrics
        }})
    write_rows(output / "dataset_means.csv", scores)
    write_rows(output / "overall_means.csv", [{metric: math.fsum(row[metric] for row in scores) / len(scores)
                                                for metric in metrics}])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path, help="Run on a single caller-supplied prepared CSV.")
    source.add_argument("--data-root", type=Path, help="Directory holding the inputs listed in streams.json.")
    parser.add_argument("--stream", action="append", help="Study stream name; repeat for a subset of the panel.")
    parser.add_argument("--seed", action="append", type=int, help="Repeat to set multiple seeds; default 401–403.")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the results.")
    parser.add_argument("--limit", type=int, help="Maximum scored observations per run, for smoke checks.")
    parser.add_argument("--save-predictions", action="store_true", help="Save full per-row predictions and scores.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    registry = json.loads(REGISTRY.read_text())
    seeds = tuple(dict.fromkeys(args.seed or SEEDS))
    names = list(dict.fromkeys(args.stream or []))
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if names and (unknown := set(names) - set(registry)):
        parser.error(f"Unknown study streams: {', '.join(sorted(unknown))}.")
    if args.csv and names and not args.worker:
        parser.error("Use --stream with --data-root.")
    if args.worker:
        dataset = names[0] if names else args.csv.stem
        run_one(args.csv, dataset, seeds[0], args.output, args.limit, args.save_predictions,
                registry[dataset] if names else None)
        return

    if args.csv:
        jobs = [(args.csv.stem, args.csv, False)]
    else:
        jobs = [(name, args.data_root / registry[name]["path"], True) for name in (names or registry)]
    for _, path, _ in jobs:
        if not path.is_file():
            parser.error(f"Input not found: {path}")

    args.output.mkdir(parents=True, exist_ok=False)
    completed = []
    for name, path, study_input in jobs:
        for seed in seeds:
            destination = args.output / name / f"seed_{seed}"
            command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                       "--csv", str(path.resolve()), "--seed", str(seed), "--output", str(destination)]
            if study_input:
                command.extend(("--stream", name))
            if args.limit is not None:
                command.extend(("--limit", str(args.limit)))
            if args.save_predictions:
                command.append("--save-predictions")
            env = os.environ.copy()
            if study_input and name == "waveform":
                env["CAPS_JVM_ARGS"] = env.get(
                    "CAPS_JVM_ARGS",
                    "-Xms32m -Xmx8g -Xss4m -XX:ActiveProcessorCount=2 "
                    "-XX:+DisableExplicitGC -Dweka.packageManager.loadPackages=false",
                ) + " -Dcaps.packedFimtdd=true"
            with TemporaryDirectory(prefix="caps-weka-") as weka_home:
                env["WEKA_HOME"] = weka_home
                subprocess.run(command, env=env, check=True)
            completed.append(destination)
            summarize(args.output, completed)


if __name__ == "__main__":
    main()
