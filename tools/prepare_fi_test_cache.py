"""Build the LRGPR test cache from local ChaLearn First Impressions features."""

import argparse
import pickle
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


TEST_SAMPLE_COUNT = 1999
TRAITS = ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")
FEATURE_WIDTHS = {"dinov2_face": 384, "wavlm": 768, "roberta": 1024, "egemaps_lld": 25}


def read_test_ids(path):
    sample_ids = path.read_text(encoding="utf-8-sig").splitlines()
    if len(sample_ids) != TEST_SAMPLE_COUNT:
        raise ValueError(f"Expected {TEST_SAMPLE_COUNT} test IDs in {path}, found {len(sample_ids)}.")
    for sample_id in sample_ids:
        if not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*", sample_id):
            raise ValueError(f"Invalid test ID in {path}: {sample_id!r}")
    if len({sample_id.casefold() for sample_id in sample_ids}) != TEST_SAMPLE_COUNT:
        raise ValueError(f"Duplicate test IDs or filename collisions in {path}.")
    return sample_ids


def load_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream, encoding="latin1")


def read_labels(path, sample_ids):
    annotations = load_pickle(path)
    labels = {}
    for sample_id in sample_ids:
        video_name = f"{sample_id}.mp4"
        try:
            values = np.asarray([annotations[trait][video_name] for trait in TRAITS], dtype=np.float32)
        except KeyError as error:
            raise ValueError(f"Missing {error.args[0]!r} in {path} while reading {video_name}.") from error
        if values.shape != (5,) or not np.isfinite(values).all():
            raise ValueError(f"Expected five finite OCEAN scores for {video_name} in {path}.")
        labels[sample_id] = values
    return labels


def index_features(directory, suffix, sample_ids):
    if not directory.is_dir():
        raise FileNotFoundError(f"Feature directory not found: {directory}")
    paths = {}
    for path in directory.rglob(f"*{suffix}"):
        if path.stem not in sample_ids or not path.is_file():
            continue
        if path.stem in paths:
            raise ValueError(f"Multiple feature files for {path.stem}: {paths[path.stem]} and {path}")
        paths[path.stem] = path
    missing = sorted(sample_ids - paths.keys())
    if missing:
        raise ValueError(f"{directory} is missing {len(missing)} test features; first ID: {missing[0]}")
    return paths


def read_features(sample_id, dino_paths, wavlm_paths, roberta, egemaps_paths):
    dino = load_pickle(dino_paths[sample_id])
    if isinstance(dino, tuple) and len(dino) == 2:
        _, dino = dino
    wavlm = np.load(wavlm_paths[sample_id], allow_pickle=False)
    if wavlm.ndim == 3 and wavlm.shape[0] == 1:
        wavlm = wavlm[0]
    sources = {
        "dinov2_face": dino,
        "wavlm": wavlm,
        "roberta": roberta[sample_id],
        "egemaps_lld": np.load(egemaps_paths[sample_id], allow_pickle=False),
    }
    features = {}
    for name, width in FEATURE_WIDTHS.items():
        values = np.asarray(sources[name], dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != width or values.shape[0] == 0:
            raise ValueError(f"{sample_id} {name}: expected nonempty (T, {width}), found {values.shape}.")
        if not np.isfinite(values).all():
            raise ValueError(f"{sample_id} {name}: contains non-finite values.")
        features[name] = values
    return features


def check_egemaps_stats(path):
    width = FEATURE_WIDTHS["egemaps_lld"]
    with np.load(path, allow_pickle=False) as stats:
        for key in ("mean", "std"):
            values = np.asarray(stats[key], dtype=np.float32)
            if values.shape not in {(width,), (1, width)} or not np.isfinite(values).all():
                raise ValueError(f"Expected {width} finite eGeMAPS {key} entries in {path}.")


def check_reference(path, record):
    reference = load_pickle(path)
    for name, values in record.items():
        if name not in reference:
            raise ValueError(f"Reference cache {path} is missing {name}.")
        expected = np.asarray(reference[name], dtype=np.float32)
        if not np.array_equal(values, expected):
            raise ValueError(f"{path.stem} {name}: differs from the reference cache {path}.")


def build_cache(args):
    output = args.output_data_root.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output data root: {output} already exists.")

    sample_ids = read_test_ids(args.test_ids)
    labels = read_labels(args.annotations, sample_ids)
    features_root = args.features_root
    selected = set(sample_ids)
    dino_paths = index_features(args.dinov2_face_dir or features_root / "dinov2_face", ".pkl", selected)
    wavlm_paths = index_features(args.wavlm_dir or features_root / "wavlm", ".npy", selected)
    egemaps_paths = index_features(args.egemaps_lld_dir or features_root / "egemaps_lld", ".npy", selected)
    roberta_path = args.roberta_pickle or features_root / "text" / "fi_roberta.pkl"
    roberta = load_pickle(roberta_path)
    missing_text = sorted(selected - roberta.keys())
    if missing_text:
        raise ValueError(f"{roberta_path} is missing {len(missing_text)} test IDs; first ID: {missing_text[0]}")

    stats_path = args.egemaps_stats or features_root / "standardization" / "egemaps_lld.npz"
    check_egemaps_stats(stats_path)
    if args.reference_split is not None and not args.reference_split.is_dir():
        raise FileNotFoundError(f"Reference split directory not found: {args.reference_split}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="fi-test-cache-", dir=output.parent) as staging:
        data_root = Path(staging) / "data"
        split = data_root / "cache" / "split_test"
        split.mkdir(parents=True)
        standardization = data_root / "standardization"
        standardization.mkdir()
        shutil.copyfile(stats_path, standardization / "egemaps_lld.npz")

        for index, sample_id in enumerate(sample_ids, start=1):
            record = read_features(sample_id, dino_paths, wavlm_paths, roberta, egemaps_paths)
            record["ocean"] = labels[sample_id]
            filename = f"{sample_id}.pkl"
            if args.reference_split is not None:
                check_reference(args.reference_split / filename, record)
            with (split / filename).open("wb") as stream:
                pickle.dump(record, stream, protocol=pickle.HIGHEST_PROTOCOL)
            if index % 500 == 0 or index == len(sample_ids):
                print(f"[CACHE] {index}/{len(sample_ids)}", flush=True)

        data_root.rename(output)

    if args.reference_split is not None:
        print(f"[REFERENCE PASS] Four features and OCEAN labels match for {len(sample_ids)} test IDs.")
    print(f"[READY] {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-ids", type=Path, required=True, help="Reference test IDs, one per line.")
    parser.add_argument("--annotations", type=Path, required=True, help="Local annotation_test.pkl.")
    parser.add_argument("--features-root", type=Path, default=Path("datas"),
                        help="Directory containing dinov2_face, wavlm, egemaps_lld and text/fi_roberta.pkl.")
    parser.add_argument("--dinov2-face-dir", type=Path, help="Alternate DINOv2 face feature directory.")
    parser.add_argument("--wavlm-dir", type=Path, help="Alternate WavLM feature directory.")
    parser.add_argument("--egemaps-lld-dir", type=Path, help="Alternate eGeMAPS-LLD feature directory.")
    parser.add_argument("--roberta-pickle", type=Path, help="Alternate location of fi_roberta.pkl.")
    parser.add_argument("--egemaps-stats", type=Path,
                        help="Reference eGeMAPS statistics. Defaults to standardization/egemaps_lld.npz under the features root.")
    parser.add_argument("--reference-split", type=Path,
                        help="Compare each reconstructed record with this split_test directory.")
    parser.add_argument("--output-data-root", type=Path, required=True,
                        help="New directory for cache/split_test and the copied eGeMAPS statistics.")
    args = parser.parse_args()
    try:
        build_cache(args)
    except (OSError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as error:
        parser.exit(1, f"[ERROR] {error}\n")


if __name__ == "__main__":
    main()
