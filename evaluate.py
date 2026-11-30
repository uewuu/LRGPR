"""Evaluate frozen LRGPR checkpoints on ChaLearn First Impressions."""

import argparse
import csv
import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from lrgpr.data import FEATURE_NAMES, TEST_SAMPLE_COUNT, FirstImpressionsTestDataset
from lrgpr.metrics import (
    METRIC_NAMES,
    TRAITS,
    TraitMetrics,
    calculate_metrics,
    summarize_seeds,
)
from lrgpr.model import load_lrgpr_checkpoint

BATCH_SIZE = 8
MATMUL_PRECISION = "medium"

# The experiment records include a full hash for seed 42 and prefixes for
# the other two checkpoints used in the paper's three-seed comparison.
PAPER_CHECKPOINT_HASHES = {
    42: "614ed939303fcdb17b25591596bfcf119accb68472ae8c0704ef5729e9202869",
    2024: "03425b2263f6",
    3407: "40f1d7527cb3",
}


def _parse_inputs() -> tuple[argparse.Namespace, dict[int, Path]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", required=True, type=Path,
        help="Data directory containing cache/split_test and standardization.",
    )
    parser.add_argument(
        "--affect8", required=True, type=Path,
        help="Frozen test Affect8 .npz shared across the three seeds.",
    )
    parser.add_argument(
        "--checkpoint", required=True, nargs=2, action="append", metavar=("SEED", "PATH"),
        help="Repeat for each checkpoint to evaluate.",
    )
    parser.add_argument(
        "--output-dir", required=True, type=Path,
        help="New directory for the predictions and metric tables.",
    )
    parser.add_argument(
        "--device", default="auto", help="auto, cpu, or a CUDA device (e.g. cuda:0).",
    )
    parser.add_argument(
        "--num-workers", type=int, default=0,
        help="Number of data loading workers. Defaults to 0 (single-process loading).",
    )
    parser.add_argument(
        "--verify-paper-checkpoints", action="store_true",
        help="Require checkpoint SHA-256 values to match the paper's records.",
    )
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative.")

    checkpoints = {}
    for seed_text, path in args.checkpoint:
        try:
            seed = int(seed_text)
        except ValueError:
            parser.error(f"Expected an integer seed, got {seed_text!r}.")
        if seed < 0 or seed in checkpoints:
            parser.error(f"Expected a unique non-negative seed, got {seed}.")
        checkpoints[seed] = Path(path)
    return args, checkpoints


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _check_input_unchanged(path: Path, expected_sha256: str) -> None:
    if _sha256(path) != expected_sha256:
        raise RuntimeError(f"Input file changed during evaluation: {path}")


def _paper_checkpoint_match(seed: int, digest: str) -> bool:
    expected = PAPER_CHECKPOINT_HASHES.get(seed)
    return expected is not None and digest.startswith(expected)


@torch.inference_mode()
def _predict(
    path: Path,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    model = load_lrgpr_checkpoint(path).to(device)
    sample_ids = []
    predictions = []
    targets = []
    for batch in loader:
        features = [batch[name].to(device) for name in FEATURE_NAMES]
        masks = [batch[f"{name}_mask"].to(device) for name in FEATURE_NAMES]
        scores = model(features, masks, batch["affect8"].to(device)).cpu().numpy()
        labels = batch["app"].numpy()
        ids = batch["sample_id"]
        if scores.shape != (len(ids), len(TRAITS)) or labels.shape != scores.shape:
            raise ValueError("Expected one OCEAN prediction and label vector per sample ID.")
        predictions.append(scores)
        targets.append(labels)
        sample_ids.extend(ids)

    if len(sample_ids) != TEST_SAMPLE_COUNT or len(set(sample_ids)) != TEST_SAMPLE_COUNT:
        raise ValueError(f"Expected {TEST_SAMPLE_COUNT} unique test samples.")

    scores = np.concatenate(predictions)
    if not np.isfinite(scores).all():
        raise ValueError("The checkpoint produced a non-finite test prediction.")
    # Match the test-time clamp used in the frozen training project.
    np.clip(scores, 0.0, 1.0, out=scores)
    return sample_ids, scores, np.concatenate(targets)


def _write_csv(
    path: Path,
    header: Sequence[str],
    rows: Iterable[Sequence[str | float]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def _write_seed_outputs(
    directory: Path,
    ids: list[str],
    scores: np.ndarray,
    targets: np.ndarray,
    metrics: TraitMetrics,
) -> None:
    directory.mkdir()
    for index in range(len(TRAITS)):
        rows = (
            (float(score), float(target), sample_id)
            for score, target, sample_id in zip(
                scores[:, index], targets[:, index], ids, strict=True,
            )
        )
        _write_csv(
            directory / f"test_predictions_{index}.csv",
            ("Prediction", "GroundTruth", "SampleID"),
            rows,
        )
    rows = (
        (trait, *(values[name] for name in METRIC_NAMES))
        for trait, values in metrics.items()
    )
    _write_csv(
        directory / "metrics.csv", ("Trait", *METRIC_NAMES), rows,
    )


def _write_summary(path: Path, metrics_by_seed: dict[int, TraitMetrics]) -> None:
    summary = summarize_seeds(metrics_by_seed)
    fields = ("mean", "sample_sd")
    header = ("Trait", *(f"{name}_{field}" for name in METRIC_NAMES for field in fields))
    rows = (
        (trait, *(values[name][field] for name in METRIC_NAMES for field in fields))
        for trait, values in summary.items()
    )
    _write_csv(path, header, rows)


def main() -> None:
    args, checkpoints = _parse_inputs()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory. Already exists: {output}")

    hashes = {seed: _sha256(path) for seed, path in checkpoints.items()}
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("The same checkpoint was supplied for multiple seeds.")
    matches = {seed: _paper_checkpoint_match(seed, digest) for seed, digest in hashes.items()}
    if args.verify_paper_checkpoints:
        mismatched = [seed for seed, matched in matches.items() if not matched]
        if mismatched:
            raise ValueError(
                f"Checkpoint SHA-256 does not match the paper for seeds {mismatched}."
            )

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Use --device cpu or a CUDA-enabled PyTorch build."
        )
    torch.set_float32_matmul_precision(MATMUL_PRECISION)

    affect8_hash = _sha256(args.affect8)
    dataset = FirstImpressionsTestDataset(args.data_root, args.affect8)
    _check_input_unchanged(args.affect8, affect8_hash)
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False,
        num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
        pin_memory=device.type == "cuda",
    )

    manifest = {
        "test_samples": TEST_SAMPLE_COUNT,
        "affect8_sha256": affect8_hash,
        "device": str(device),
        "batch_size": BATCH_SIZE,
        "float32_matmul_precision": MATMUL_PRECISION,
        "checkpoints": {
            seed: {
                "file": path.name,
                "sha256": hashes[seed],
                "paper_hash_match": matches[seed],
            }
            for seed, path in checkpoints.items()
        },
    }

    # Commit the results together so a failed run cannot leave a partial table.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".lrgpr-eval-", dir=output.parent) as scratch:
        staging = Path(scratch) / "results"
        staging.mkdir()
        metrics_by_seed = {}
        reference_ids = reference_targets = None
        for seed, path in checkpoints.items():
            status = "paper checkpoint matched" if matches[seed] else "no paper hash match"
            _check_input_unchanged(path, hashes[seed])
            print(f"Evaluating seed {seed} on {device} ({status}).", flush=True)
            ids, scores, targets = _predict(path, loader, device)
            _check_input_unchanged(path, hashes[seed])
            if reference_ids is None:
                reference_ids, reference_targets = ids, targets
            elif ids != reference_ids or not np.array_equal(targets, reference_targets):
                raise ValueError(
                    f"Seed {seed} did not use the same ordered test samples and labels."
                )
            metrics = calculate_metrics(scores, targets)
            metrics_by_seed[seed] = metrics
            _write_seed_outputs(staging / f"seed_{seed}", ids, scores, targets, metrics)
            macro = metrics["Macro"]
            print(f"Seed {seed}: RACC={macro['RACC']:.6f}, PCC={macro['PCC']:.6f}.", flush=True)

        if len(metrics_by_seed) > 1:
            _write_summary(staging / "metrics_across_seeds.csv", metrics_by_seed)
        _check_input_unchanged(args.affect8, affect8_hash)
        (staging / "run.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
        )
        staging.rename(output)

    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
