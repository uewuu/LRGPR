"""Read the frozen ChaLearn First Impressions test inputs for LRGPR."""

import pickle
from collections.abc import Mapping
from pathlib import Path, PureWindowsPath

import numpy as np
import torch
from exordium.utils.normalize import standardization
from exordium.utils.padding import pad_or_crop_time_dim
from torch import Tensor
from torch.utils.data import Dataset

# Feature width and fixed time length, in the order used by the model.
FEATURE_SPECS = {
    "dinov2_face": (384, 450),
    "wavlm": (768, 1500),
    "roberta": (1024, 80),
    "egemaps_lld": (25, 1500),
}
FEATURE_NAMES = tuple(FEATURE_SPECS)
TEST_SAMPLE_COUNT = 1999


def _as_text(value: object) -> str:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _load_test_affect8(path: Path, expected_samples: int) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        id_key = "test_sample_id" if "test_sample_id" in cache else "sample_id"
        affect_key = "test_affect8" if "test_affect8" in cache else "affect8"
        if id_key not in cache or affect_key not in cache:
            raise ValueError(f"Missing sample IDs or Affect8 values in {path}.")

        sample_ids = [_as_text(value) for value in cache[id_key].reshape(-1)]
        affect = np.asarray(cache[affect_key], dtype=np.float32)
        if "pls_components" in cache and int(cache["pls_components"].item()) != 5:
            raise ValueError(f"Expected five PLS components in {path}.")
        provenance = {
            "scaler_fit_split": "train_only",
            "pls_target": "direct_ocean_train_only",
        }
        for key, expected in provenance.items():
            if key in cache and _as_text(cache[key].item()) != expected:
                raise ValueError(f"Expected {key}={expected!r} in {path}.")

    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError(f"Duplicate test sample IDs in {path}.")
    if len(sample_ids) != expected_samples or affect.shape != (expected_samples, 8):
        raise ValueError(
            f"Expected {expected_samples} IDs and an ({expected_samples}, 8) "
            f"Affect8 array in {path}. Found {len(sample_ids)} IDs and {affect.shape}."
        )
    if not np.isfinite(affect).all():
        raise ValueError(f"Non-finite Affect8 values in {path}.")
    return dict(zip(sample_ids, affect, strict=True))


def _load_egemaps_statistics(path: Path) -> tuple[Tensor, Tensor]:
    width = FEATURE_SPECS["egemaps_lld"][0]
    with np.load(path, allow_pickle=False) as stats:
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["std"], dtype=np.float32)

    if mean.shape not in {(width,), (1, width)} or std.shape not in {
        (width,),
        (1, width),
    }:
        raise ValueError(
            f"Expected mean and std for {width} eGeMAPS features in {path}."
        )
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError(f"Non-finite eGeMAPS standardization statistics in {path}.")
    return torch.from_numpy(mean.reshape(width)), torch.from_numpy(std.reshape(width))


class FirstImpressionsTestDataset(Dataset):
    """Read trusted local feature pickles and the fixed test Affect8 cache.

    The data root contains cache/split_test and standardization/egemaps_lld.npz.
    The Affect8 cache identifies the evaluation samples. Feature shards are
    read in the original Windows filename order on every platform, and each
    shard's stem is its sample ID.

    Each item contains a sample ID, the OCEAN labels under ``app``, its
    Affect8 vector, and one feature tensor and validity mask per modality.
    """

    def __init__(
        self,
        data_root: str | Path,
        affect8_path: str | Path,
        *,
        expected_samples: int = TEST_SAMPLE_COUNT,
    ) -> None:
        if expected_samples < 1:
            raise ValueError("Expected sample count must be positive.")

        root = Path(data_root)
        shard_dir = root / "cache" / "split_test"
        if not shard_dir.is_dir():
            raise FileNotFoundError(f"Test feature directory not found at {shard_dir}.")
        paths = sorted(
            (
                path
                for path in shard_dir.iterdir()
                if path.suffix.lower() == ".pkl" and path.is_file()
            ),
            key=lambda path: PureWindowsPath(path.name),
        )
        if not paths:
            raise FileNotFoundError(f"No test feature shards found in {shard_dir}.")

        self._affect8 = _load_test_affect8(Path(affect8_path), expected_samples)
        missing = self._affect8.keys() - {path.stem for path in paths}
        if missing:
            raise ValueError(
                f"Missing test feature shards for {len(missing)} Affect8 IDs, "
                f"including {sorted(missing)[:5]}."
            )
        self._paths = [path for path in paths if path.stem in self._affect8]
        self._mean, self._std = _load_egemaps_statistics(
            root / "standardization" / "egemaps_lld.npz"
        )

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int) -> dict[str, str | Tensor]:
        path = self._paths[index]
        with path.open("rb") as file:
            record = pickle.load(file)

        if not isinstance(record, Mapping):
            raise ValueError(f"Expected a feature record in {path}.")
        missing = [name for name in (*FEATURE_NAMES, "ocean") if name not in record]
        if missing:
            raise KeyError(f"Feature shard {path.name} is missing fields {missing}.")

        labels = np.asarray(record["ocean"], dtype=np.float32)
        if labels.shape != (5,) or not np.isfinite(labels).all():
            raise ValueError(f"Expected five finite OCEAN scores in {path.name}.")

        sample: dict[str, str | Tensor] = {
            "sample_id": path.stem,
            "app": torch.from_numpy(labels),
            "affect8": torch.tensor(self._affect8[path.stem], dtype=torch.float32),
        }
        for name, (width, time_steps) in FEATURE_SPECS.items():
            feature = torch.FloatTensor(record[name])
            if feature.ndim != 2 or feature.shape[1] != width:
                raise ValueError(
                    f"Expected {name} with shape (T, {width}) in {path.name}. "
                    f"Found {tuple(feature.shape)}."
                )
            if name == "egemaps_lld":
                feature = standardization(feature, mean=self._mean, std=self._std)
            sample[name], sample[f"{name}_mask"] = pad_or_crop_time_dim(
                feature, time_steps
            )
        return sample
