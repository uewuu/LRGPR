# LRGPR evaluation on ChaLearn First Impressions

This repository evaluates the pretrained LRGPR student model for multimodal personality recognition. The evaluation uses the paper's frozen test cache and checkpoints for seeds 42, 2024, and 3407. Each checkpoint is evaluated on the same 1,999 test samples.

## Code

| File | Purpose |
| --- | --- |
| `evaluate.py` | Runs test inference and exports predictions and metrics. |
| `lrgpr/data.py` | Reads the four feature streams, the five personality labels, and Affect8. |
| `lrgpr/model.py` | Defines the student model and loads the checkpoint weights. |
| `lrgpr/metrics.py` | Computes RACC, Pearson correlation, and statistics across seeds. |
| `tools/prepare_fi_test_cache.py` | Assembles the test cache from pre-extracted features and OCEAN annotations. |
| `tools/prepare_fi_test_affect8.py` | Applies the fitted PLS and standardization transforms to the test emotion features. |

## Environment

The three-seed reference evaluation ran on Windows with the following versions.

| Component | Verified version |
| --- | --- |
| Python | `3.11.14` |
| PyTorch | `2.5.1+cu118` |
| CUDA version of the PyTorch build | `11.8` |
| NumPy | `1.26.4` |
| Exordium | `1.4.2` |

In a Python 3.11.14 environment, install the CUDA 11.8 build of PyTorch and the other evaluation dependencies.

```text
python -m pip install torch==2.5.1+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.26.4 exordium==1.4.2
```

Check that the two Exordium preprocessing functions can be imported and that PyTorch detects CUDA.

```text
python -c "import torch; from exordium.utils.normalize import standardization; from exordium.utils.padding import pad_or_crop_time_dim; print(torch.__version__, torch.cuda.is_available())"
```

On the reference CUDA setup, the check should print `2.5.1+cu118 True`. [PyTorch wheel index](https://download.pytorch.org/whl/cu118/torch/) · [Exordium 1.4.2 on PyPI](https://pypi.org/project/exordium/1.4.2/)

## Evaluation inputs

The prepared test inputs cover 1,999 clips from the original ChaLearn First Impressions test split. Download the assets and place them at the paths below, relative to the repository root. [Release v0.1.0](https://github.com/uewuu/LRGPR/releases/tag/v0.1.0)

| Released asset | Local path | Contents and use | Download |
| --- | --- | --- | --- |
| `split_test.7z.001` through `.007` | Extract to `datas/cache/` | Four feature streams and five reference OCEAN scores per test clip. Required for evaluation. | [Seven archive parts](#download-and-extract-the-test-cache) |
| `lrgpr_chalearn_test_affect8.npz` | `datas/cache/taar_pls5_adv3_seed42/lrgpr_chalearn_test_affect8.npz` | Test IDs and 8-dimensional Affect8 vectors shared by all three seeds. Required for evaluation. | [Download](https://github.com/uewuu/LRGPR/releases/download/v0.1.0/lrgpr_chalearn_test_affect8.npz) |
| `egemaps_lld.npz` | `datas/standardization/egemaps_lld.npz` | Training-set means and standard deviations for the 25 eGeMAPS features. Required for evaluation. | [Download](https://github.com/uewuu/LRGPR/releases/download/v0.1.0/egemaps_lld.npz) |
| `annotation_test.pkl` | `annotations/annotation_test.pkl` | Original ChaLearn test annotations for verifying the test cohort and [rebuilding the cache](#rebuild-the-test-caches). | [Download](https://github.com/uewuu/LRGPR/releases/download/v0.1.0/annotation_test.pkl) |

### Download and extract the test cache

Download all seven parts (about 11.4 GiB total) into the same directory. Open `split_test.7z.001` with 7-Zip and extract it to `datas/cache/`. The resulting directory `datas/cache/split_test/` contains 1,999 `.pkl` records. Each record stores the scores in its `ocean` field in O, C, E, A, N order. The loader matches Affect8 to the records by sample ID.

| Part | Download |
| --- | --- |
| 001 | [split_test.7z.001](https://github.com/uewuu/LRGPR/releases/download/v0.1.0/split_test.7z.001) |
| 002 | [split_test.7z.002](https://github.com/uewuu/LRGPR/releases/download/v0.1.0/split_test.7z.002) |
| 003 | [split_test.7z.003](https://github.com/uewuu/LRGPR/releases/download/v0.1.0/split_test.7z.003) |
| 004 | [split_test.7z.004](https://github.com/uewuu/LRGPR/releases/download/v0.1.0/split_test.7z.004) |
| 005 | [split_test.7z.005](https://github.com/uewuu/LRGPR/releases/download/v0.1.0/split_test.7z.005) |
| 006 | [split_test.7z.006](https://github.com/uewuu/LRGPR/releases/download/v0.1.0/split_test.7z.006) |
| 007 | [split_test.7z.007](https://github.com/uewuu/LRGPR/releases/download/v0.1.0/split_test.7z.007) |

Each archive part has a SHA-256 digest in the release asset list. [Release v0.1.0](https://github.com/uewuu/LRGPR/releases/tag/v0.1.0)

ChaLearn provides the original videos, transcripts, and annotations. For source data access and applicable terms, see the [dataset portal](https://chalearnlap.cvc.uab.es/dataset/24/description/) and [test data access page](https://chalearnlap.cvc.uab.cat/dataset/24/data/43/description/).

Verify copies of the reference preprocessing files against these SHA-256 digests.

| Reference file | SHA-256 |
| --- | --- |
| `egemaps_lld.npz` | `aa481ef0cb768bf4be241a396d392ddff3332e4171ec81990c7bef5638ec34cc` |
| `lrgpr_chalearn_test_affect8.npz` | `402948b1b1958f84862d8d89b3992415e0b52a9374bc749825d5f152c2b376ea` |

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath @(
    '.\datas\standardization\egemaps_lld.npz'
    '.\datas\cache\taar_pls5_adv3_seed42\lrgpr_chalearn_test_affect8.npz'
)
```

### Rebuild the test caches

The rebuild starts with the four pre-extracted feature streams, test annotations, and the fitted preprocessing files listed below. The commands use PowerShell and run from the repository root. The Affect8 step requires `joblib` and a `scikit-learn` version compatible with the saved pipeline.

| Cache key | Reference extractor | Width | Input under `datas/` |
| --- | --- | ---: | --- |
| `dinov2_face` | DINOv2 ViT-S/14 on cropped face frames | 384 | `dinov2_face/` with a `.pkl` per clip |
| `wavlm` | WavLM Base+ on 16 kHz speech | 768 | `wavlm/` with a `.npy` per clip |
| `roberta` | RoBERTa-large on the official transcripts | 1024 | `text/fi_roberta.pkl` keyed by sample ID |
| `egemaps_lld` | openSMILE eGeMAPSv02 low-level descriptors | 25 | `egemaps_lld/` with a `.npy` per clip |

#### Create the test ID list

Place the reference `annotation_test.pkl` at `annotations/annotation_test.pkl`. Its SHA-256 is `1d758f806581497ee17fdb1bc00c89d37b3321ffd588c3116fad4f8f479f3f4b`. The reference cache includes all 2,000 annotated video IDs except `ZO5JoyVTat8.003`, which is absent from the archived test features.

```powershell
@'
import pickle
from pathlib import Path

with Path('annotations/annotation_test.pkl').open('rb') as stream:
    annotations = pickle.load(stream, encoding='latin1')
ids = {Path(name).stem for name in annotations['openness']}
excluded = 'ZO5JoyVTat8.003'
if len(ids) != 2000 or excluded not in ids:
    raise ValueError('Expected the 2,000 reference test annotation IDs.')
ids.remove(excluded)
Path('test_sample_ids.txt').write_text(
    '\n'.join(sorted(ids, key=str.casefold)) + '\n', encoding='ascii'
)
'@ | python -
```

#### Assemble the four-stream cache

Provide the reference training-set statistics at `datas/standardization/egemaps_lld.npz`. The assembler copies this file into the new data root and joins the four features and OCEAN labels by sample ID.

```powershell
python .\tools\prepare_fi_test_cache.py `
    --test-ids .\test_sample_ids.txt `
    --annotations .\annotations\annotation_test.pkl `
    --features-root .\datas `
    --output-data-root .\datas_fi_rebuilt
```

#### Rebuild Affect8

Provide the original fitted pipeline at `datas/cache/taar_pls5_adv3_seed42/taar_pls5_adv3_pipeline.joblib` and the per-clip speech-emotion features under `datas/cache/affect_audio_mspdim/test/`. Each clip archive contains a 1,024-dimensional embedding and three scores in arousal, dominance, and valence order from `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`.

The pipeline contains a five-component partial least squares (PLS) projection fitted to training OCEAN labels and a standardizer fitted to the eight concatenated training features. The export applies these fitted transforms to the test features.

```powershell
$affect = '.\datas\cache\taar_pls5_adv3_seed42'
python .\tools\prepare_fi_test_affect8.py `
    --test-ids .\test_sample_ids.txt `
    --raw-test-dir .\datas\cache\affect_audio_mspdim\test `
    --pipeline "$affect\taar_pls5_adv3_pipeline.joblib" `
    --output-dir .\datas_fi_rebuilt\cache\taar_pls5_adv3_seed42
```

If the reference caches are available, pass `--reference-split .\datas\cache\split_test` to the four-stream assembler and `--reference-affect8 "$affect\lrgpr_chalearn_test_affect8.npz"` to the Affect8 exporter. In the verified rebuild, all 1,999 four-stream records and labels matched, and the maximum absolute difference in Affect8 values was zero.

### Checkpoints

Download the three reference student checkpoints to `checkpoints/`, or pass their locations directly to `--checkpoint`. Verify each file against the SHA-256 for its seed.

| Seed | Filename | SHA-256 | Download |
| --- | --- | --- | --- |
| 42 | `lrgpr_chalearn_seed42.ckpt` | `614ed939303fcdb17b25591596bfcf119accb68472ae8c0704ef5729e9202869` | [Download](https://github.com/uewuu/LRGPR/releases/download/v0.1.0/lrgpr_chalearn_seed42.ckpt) |
| 2024 | `lrgpr_chalearn_seed2024.ckpt` | `03425b2263f616354624ebc05cb95e8bf80fdbd57fd6a9b07b0e75ac07aeeb07` | [Download](https://github.com/uewuu/LRGPR/releases/download/v0.1.0/lrgpr_chalearn_seed2024.ckpt) |
| 3407 | `lrgpr_chalearn_seed3407.ckpt` | `40f1d7527cb31071ebc1de7c407e3c09f283942fc1df515a2a0a0a8f39017342` | [Download](https://github.com/uewuu/LRGPR/releases/download/v0.1.0/lrgpr_chalearn_seed3407.ckpt) |

The full digests above come from `run.json` for the three-seed reference evaluation. `--verify-paper-checkpoints` checks the full SHA-256 for seed 42 and the recorded prefixes for seeds 2024 and 3407.

To check each downloaded file against its full digest, use `Get-FileHash` in PowerShell with the corresponding path.

```powershell
Get-FileHash -LiteralPath '.\checkpoints\lrgpr_chalearn_seed2024.ckpt' -Algorithm SHA256 | Format-List Hash, Path
```

## Run evaluation

From the repository root, run Seed 42 with the prepared inputs under `datas/`. For a locally rebuilt four-stream cache, set `$dataRoot` to `'.\datas_fi_rebuilt'`. The example uses the released Affect8 archive. To use a locally rebuilt Affect8 archive, set `$affect8` to the file produced by the Affect8 exporter.

```powershell
$dataRoot = '.\datas'
$affect8 = '.\datas\cache\taar_pls5_adv3_seed42\lrgpr_chalearn_test_affect8.npz'
python .\evaluate.py `
    --data-root "$dataRoot" `
    --affect8 "$affect8" `
    --checkpoint 42 .\checkpoints\lrgpr_chalearn_seed42.ckpt `
    --device cuda:0 `
    --verify-paper-checkpoints `
    --output-dir .\retest_seed42
```

The Seed 42 evaluation with rebuilt inputs reproduced macro RACC **0.917264** and macro PCC **0.701998**. The three-seed run below uses the reference cache to generate the paper's across-seed summary.

```text
python evaluate.py --data-root datas --affect8 datas/cache/taar_pls5_adv3_seed42/lrgpr_chalearn_test_affect8.npz --checkpoint 42 checkpoints/lrgpr_chalearn_seed42.ckpt --checkpoint 2024 checkpoints/lrgpr_chalearn_seed2024.ckpt --checkpoint 3407 checkpoints/lrgpr_chalearn_seed3407.ckpt --device cuda:0 --verify-paper-checkpoints --output-dir retest_three_seeds
```

Use a new output directory for each run. The script prints the start and result of each seed, followed by the saved output directory. The reference run used `cuda:0`, a batch size of 8, and `medium` float32 matrix multiplication precision.

## Verified test results

| Seed | Macro RACC | Macro PCC |
| --- | ---: | ---: |
| 42 | 0.917264 | 0.701998 |
| 2024 | 0.917470 | 0.705111 |
| 3407 | 0.917517 | 0.706939 |
| Mean ± sample SD | 0.917417 ± 0.000135 | 0.704683 ± 0.002498 |

Predictions are clamped to [0, 1] before scoring. Per-trait RACC is one minus mean absolute error, and PCC is Pearson's correlation coefficient. The macro values average the five trait scores. The across-seed summary uses the sample standard deviation of the three seed results. For seed 42, the maximum absolute difference from the archived predictions was 2.980 × 10⁻⁸ across all five traits.

## Outputs

| File within the output directory | Contents |
| --- | --- |
| `seed_<seed>/metrics.csv` | RACC and PCC for O, C, E, A, N, and the `Macro` row. |
| `seed_<seed>/test_predictions_0.csv` through `test_predictions_4.csv` | Predictions, labels, and sample IDs for the five OCEAN traits in order. |
| `metrics_across_seeds.csv` | Means and sample standard deviations for each metric when at least two checkpoints are evaluated. |
| `run.json` | Test sample count, evaluation settings, and the checkpoint and Affect8 SHA-256 digests. |
