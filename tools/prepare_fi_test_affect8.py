"""Rebuild ChaLearn Test Affect8 from the cached MSP-DIM outputs and fitted pipeline."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import joblib
import numpy as np

from prepare_fi_test_cache import read_test_ids


AFFECT_MODEL = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
SCORE_NAMES = ("arousal", "dominance", "valence")
RAW_DIM = 1024
PLS_DIM = 5
AFFECT_DIM = PLS_DIM + len(SCORE_NAMES)
OUTPUT_NAME = "taar_affect_pls5_adv3_test_seed42.npz"
REFERENCE_ATOL = 1e-6


def read_raw_features(directory, sample_ids):
    if not directory.is_dir():
        raise FileNotFoundError(f"Raw Test MSP-DIM cache directory not found: {directory}")

    embeddings = np.empty((len(sample_ids), RAW_DIM), dtype=np.float32)
    scores = np.empty((len(sample_ids), len(SCORE_NAMES)), dtype=np.float32)
    for index, sample_id in enumerate(sample_ids):
        path = directory / f"{sample_id}.npz"
        try:
            with np.load(path, allow_pickle=False) as raw:
                metadata = (raw["sample_id"].item(), raw["split"].item(), raw["model_name"].item())
                if metadata != (sample_id, "test", AFFECT_MODEL):
                    raise ValueError("Unexpected sample ID, split, or model.")
                if tuple(raw["score_names"].reshape(-1)) != SCORE_NAMES:
                    raise ValueError("Unexpected order of arousal, dominance, and valence.")
                embedding = np.asarray(raw["embedding"], dtype=np.float32).reshape(-1)
                score = np.asarray(raw["scores"], dtype=np.float32).reshape(-1)
                if embedding.shape != (RAW_DIM,) or score.shape != (len(SCORE_NAMES),):
                    raise ValueError(f"Unexpected raw feature shapes: {embedding.shape}, {score.shape}.")
                if not np.isfinite(embedding).all() or not np.isfinite(score).all():
                    raise ValueError("Non-finite emotion features.")
                embeddings[index] = embedding
                scores[index] = score
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as error:
            raise ValueError(f"Unable to read {path}: {error}") from error
        if (index + 1) % 500 == 0 or index + 1 == len(sample_ids):
            print(f"[RAW CACHE] {index + 1}/{len(sample_ids)}", flush=True)
    return embeddings, scores


def project_features(pipeline, embeddings, scores):
    pls, scaler = pipeline["pls"], pipeline["scaler"]
    if pls.n_components != PLS_DIM:
        raise ValueError(f"Expected a fitted PLS{PLS_DIM} pipeline.")
    projected = pls.transform(embeddings).astype(np.float32)
    if projected.shape != (len(embeddings), PLS_DIM):
        raise ValueError(f"Unexpected PLS feature shape: {projected.shape}.")
    unscaled = np.concatenate([projected, scores], axis=1).astype(np.float32)
    affect8 = scaler.transform(unscaled).astype(np.float32)
    if affect8.shape != (len(embeddings), AFFECT_DIM) or not np.isfinite(affect8).all():
        raise ValueError(f"Invalid Affect8 output: {affect8.shape}.")
    return affect8, unscaled


def compare_reference(path, sample_ids, values):
    with np.load(path, allow_pickle=False) as reference:
        ref_ids = reference["test_sample_id"].astype(str).reshape(-1)
        ref_values = np.asarray(reference["test_affect8"], dtype=np.float32)
    if len(ref_ids) != len(sample_ids) or set(ref_ids) != set(sample_ids):
        raise ValueError("The reference Affect8 archive has a different set of test IDs.")
    if ref_values.shape != values.shape or not np.isfinite(ref_values).all():
        raise ValueError("Invalid reference Affect8 feature matrix.")
    reference_index = {sample_id: index for index, sample_id in enumerate(ref_ids)}
    aligned = ref_values[[reference_index[sample_id] for sample_id in sample_ids]]
    max_diff = float(np.max(np.abs(aligned.astype(np.float64) - values.astype(np.float64))))
    if max_diff > REFERENCE_ATOL:
        raise ValueError(f"Affect8 differs from the reference: max_abs_diff={max_diff:.3e}.")
    return max_diff


def build_cache(args):
    output_dir = args.output_dir.absolute()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output_dir} already exists.")
    sample_ids = read_test_ids(args.test_ids)
    pipeline = joblib.load(args.pipeline)
    embeddings, scores = read_raw_features(args.raw_test_dir, sample_ids)
    affect8, unscaled = project_features(pipeline, embeddings, scores)
    max_diff = None
    if args.reference_affect8 is not None:
        max_diff = compare_reference(args.reference_affect8, sample_ids, affect8)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="fi-test-affect8-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "affect8"
        staging.mkdir()
        np.savez_compressed(
            staging / OUTPUT_NAME,
            test_sample_id=np.asarray(sample_ids, dtype=str),
            test_affect8=affect8,
            test_affect8_unscaled=unscaled,
            score_names=np.asarray(SCORE_NAMES, dtype=str),
            affect_model=np.asarray(AFFECT_MODEL),
            pls_components=np.asarray(PLS_DIM, dtype=np.int32),
            pls_target=np.asarray("direct_ocean_train_only"),
            scaler_fit_split=np.asarray("train_only"),
            transform_only=np.asarray(True),
            pipeline_refit=np.asarray(False),
        )
        staging.rename(output_dir)

    if max_diff is not None:
        print(f"[AFFECT8 REFERENCE PASS] {len(sample_ids)} IDs; max_abs_diff={max_diff:.3e}")
    print(f"[READY] {affect8.shape} -> {output_dir / OUTPUT_NAME}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-ids", required=True, type=Path, help="Paper test IDs, one per line.")
    parser.add_argument("--raw-test-dir", required=True, type=Path,
                        help="Affect MSP-DIM Test directory with one .npz per sample.")
    parser.add_argument("--pipeline", required=True, type=Path,
                        help="Trusted local joblib containing the fitted Train-only PLS and scaler.")
    parser.add_argument("--reference-affect8", type=Path, help="Optional original Test Affect8 archive.")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for the rebuilt archive.")
    args = parser.parse_args()
    try:
        build_cache(args)
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as error:
        parser.exit(1, f"[ERROR] {error}\n")


if __name__ == "__main__":
    main()
