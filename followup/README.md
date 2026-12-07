# Controlled fingerprinting follow-up

This experiment tests functional-category generalization to unseen products. It
does not assume earlier literature is wrong or require a particular F1 score.
Historical model scripts, processed inputs, and result JSON are not rewritten.

## Run

From the repository root, create an environment and install the tested versions:

```sh
uv venv .venv
uv pip install --python .venv/bin/python -r followup/requirements.lock
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m followup.packets \
  '../fingerprinting ml/datasets/cic 22' \
  --output processed/followup_v1/cic
.venv/bin/python -m followup.suite \
  --cic processed/followup_v1/cic/flows.parquet \
  --output results/followup_v1 --budget-hours 3
```

The capture path is an explicit CLI input, not a required directory layout.
Extraction refuses existing output directories. The suite resumes completed
runs when the input hashes and matrix match. Failed/interrupted output is
preserved for diagnosis; retry it in a new versioned suite directory. The budget
applies to the suite's wall time, including data loading and evaluation, not to
environment setup, extraction, or implementation. A running experiment is
terminated at the deadline. No neural sweep or download runs automatically.

Run one experiment with `python -m followup.experiment --help`. Inputs are the
existing UNSW parquet, reconstructed CIC flows, or the legacy CIC parquet. Use
`--dataset unsw|cic|cic_legacy`, `--protocol random|future|unseen|audit_random`,
`--features compact|rich|legacy|no_identifiers`, `--seed`, `--model rf|cnn|lstm`,
and a fresh `--output`. PCA is a single-record RF variant (`--pca`); the matched
RF uses summary statistics over the same history (`--history`). The suite only
schedules scientifically supported combinations.

For a bounded neural training-duration check, pass `--neural-epochs 30` to an
individual experiment in a fresh output directory. The default remains five
epochs; validation checkpoint selection and early stopping remain unchanged.
The completed check is documented in `results/neural_budget_check/README.md`.

Run the separate width comparison with `.venv/bin/python -m followup.capacity`.
It compares the saved 30-epoch-ceiling baseline to 2x and 4x wider CNNs and
LSTMs on UNSW unseen-product assignment 42. Individual runs accept
`--neural-width-multiplier 1|2|4`; defaults preserve the original architectures.
All widths use the same validation checkpoint selection and early stopping.

Completed width comparison (UNSW unseen products, split/model seed 42):

| Model | Width | Trainable parameters | Test record macro-F1 | Test 60s macro-F1 |
|---|---:|---:|---:|---:|
| CNN | 1x | 13,829 | 0.0564 | 0.0623 |
| CNN | 2x | 37,893 | 0.0658 | 0.0673 |
| CNN | 4x | 116,741 | 0.0635 | 0.0731 |
| LSTM | 1x | 30,789 | 0.1917 | 0.1794 |
| LSTM | 2x | 94,341 | 0.0776 | 0.0623 |
| LSTM | 4x | 319,749 | 0.0362 | 0.0431 |

The 1x rows reuse the saved training-budget baselines. Source, split and
membership files match byte for byte for every wider run; dependency versions
and shared training settings also match. All four saved prediction sets passed
`tests/validate_followup.py`. Details are in
`results/neural_capacity_check/comparison.json` and `validation.json`.
CNN gains are small and LSTM performance decreases with width here. This is
exploratory evidence from one partition and initialization, with fixed Adam
settings and familiar-product validation; it does not rule out gains from other
architectures, tuning, or partitions. Width changes preserve depth and history.

## Optimizer tuning check

Run `.venv/bin/python -m followup.tune_neural --output results/neural_tuning_repeat`
with a fresh output directory. The fixed UNSW unseen-product assignment 42 sweep
uses original model widths and six Adam configurations per family: learning rates
0.0003/0.001/0.003 crossed with weight decay 0/0.0001. Batch size 256, a 30-epoch
ceiling and patience two remain fixed. Both candidate selections are frozen using
known-product validation macro-F1 before either selected checkpoint is evaluated
on test data; checkpoints are evaluated without retraining. Losing candidates
are not scored on test data.

| Model | Baseline validation F1 | Tuned validation F1 | Baseline unseen F1 | Tuned unseen F1 |
|---|---:|---:|---:|---:|
| CNN | 0.9876 | 0.9893 | 0.0564 | 0.0638 |
| LSTM | 0.9896 | 0.9922 | 0.1917 | 0.0897 |

Validation selects CNN learning rate 0.003 and LSTM learning rate 0.001, both with
weight decay 0.0001. Tuning gives a small CNN gain and a substantial LSTM loss on
unseen products. This six-point optimizer sweep does not close the gap; it does
not establish that hyperparameter tuning never helps. It is exploratory, uses
one partition/initialization and familiar-product validation, and varies width
and optimizer settings separately. Both baseline training histories reproduce
exactly. Training/validation input fingerprints and saved split artifacts match;
the two selected prediction sets pass independent validation. Original inputs
and baseline results remain unchanged. See `results/neural_tuning_check/SUMMARY.txt`
for commands, all candidate validation scores and the verification artifacts.

## Training seeds and history lengths

Run `.venv/bin/python -m followup.seed_history --output results/neural_seed_history_repeat`
with a fresh output directory. On fixed UNSW unseen-product assignment 42, this
repeats original-width CNN/LSTM training at seeds 42/43/44 with 20-record histories,
and compares histories of 5/10/20 at training seed 42. It reuses the two saved
controls and runs eight new cases. This is one factor at a time, not a full grid.
Widths and optimizer settings remain at their original defaults. Checkpoints
use familiar-product validation; all prespecified test outcomes are reported.

| Model | Training seed 42 | Seed 43 | Seed 44 | Mean test F1 |
|---|---:|---:|---:|---:|
| CNN, history 20 | 0.0564 | 0.0416 | 0.0753 | 0.0578 |
| LSTM, history 20 | 0.1917 | 0.1969 | 0.0864 | 0.1583 |

| Model | History 5 test F1 | History 10 test F1 | History 20 test F1 | Length preferred by validation |
|---|---:|---:|---:|---:|
| CNN, seed 42 | 0.1224 | 0.0977 | 0.0564 | 20 |
| LSTM, seed 42 | 0.2128 | 0.2510 | 0.1917 | 10 |

History tuning helps LSTM under the validation selection rule: test F1 improves
from 0.1917 to 0.2510. Shorter CNN histories also improve test F1, but validation
still prefers length 20; its test-best length is not a validation-selected win.
Training randomness produces substantial variation, especially for LSTM. These
seeds do not add independent product replications, and shorter histories have
not been replicated across seeds. This remains exploratory on one assignment.
See `results/neural_seed_history_check/SUMMARY.txt` for details and checks.

Individual experiments accept `--neural-model-seed` (initialization and minibatch
order) and `--neural-history-length` (1-20 records including the target). Defaults
remain 42 and 20. `--seed` continues to control product/split assignment; endpoint
sampling remains fixed. History clipping preserves session boundaries and uses
the most recent records, while keeping right padding at tensor length 20.

## Evaluation contract

- Merge IP Camera/Smart Camera into Camera. Other labels inherit the original
  project taxonomy; e.g. Philips Hue is still a Smart Bulb in CIC. Original-label
  sensitivity runs are reported separately.
- Numbered Echo Dot, Teckin, and Yutron units are conservatively grouped as one
  product each. Other IDs represent distinct named products. This mapping is an
  operational definition, not independent verification of firmware or hardware.
- Require two products per category. Hold out one per category by seeded hash;
  deduplicate repeated assignments. Seeds 42/43/44 alter partitions, not model
  initialization. Report mean/range, not confidence intervals over flows.
- Random records: stratified 60/20/20, explicitly permitting capture/product
  sharing. Future traffic: per-device chronological 60/20/20. Unseen products:
  whole test product groups and per-device chronological 80/20 train/validation.
- Tied start times stay together in chronological splits. Exclude measurement
  intervals ending at or beyond the next split boundary. Histories reset at
  split/device/capture boundaries and gaps over 40s (CIC) or 600s (UNSW).
- Cap training at 20,000 endpoints/category and validation at 4,000. Evaluate
  every eligible test record. Fit preprocessing on selected training endpoints
  only. Test data never select features, PCA dimensions, epochs, or settings.
- A declared category must have train/validation/test support. Macro-F1 uses
  exactly that category list. Save support and confusion matrices with scores.
- The legacy audit retains all original labels and the old stratified 80/20
  split, training order, native RF NaN handling, and 100-tree seed-42 model.
  Its identifier-removal control also removes epoch time, numeric address
  aliases, and capture-order window IDs. The strict allowlist uses median
  imputation/missingness indicators and encoded protocol/service-port categories.

## Features and provenance

Compact inputs are packet count, byte total, average size, split-local gap,
transport protocol, and service-port categories. Rich UNSW inputs add retained
directional counts, payload-size statistics, durations, interarrival statistics,
and ratios. The [dataset field definitions](https://datadryad.org/dataset/doi:10.5061/dryad.w0vt4b94b)
identify source/destination as initiator/responder and duration/interarrival
units as seconds. Convert duration to milliseconds as in the existing cleaner.
Reject missing/out-of-era starts, impossible ends, and ends outside the
2016–2017 capture era. Record invalid/negative feature counts; impute numeric
missingness from training only. Do not infer device-relative direction from a
source field name.

CIC endpoints come directly from `Device List.xlsx`. A folder supplies the
candidate label; only frames involving that device's inventory MAC contribute
to it. Unmapped devices, duplicated captures, absent endpoints, non-TCP/UDP,
fragments, malformed/truncated frames, and cloud placeholders without local
contents are counted as exclusions. The local
capture subset contains power and interaction experiments, not continuous
idle/active observations. Extraction sorts timestamps, bounds bidirectional
five-tuple records to 60s from their first packet, ends TCP on FIN/RST, and
separates an observed new opening handshake. TCP teardown ACKs may create
additional short records. Initial TCP window/header values require an observed
SYN in that direction. No payload contents become features. Size is IP bytes,
which differs from UNSW payload bytes; do not pool these datasets.

Only explicit traffic allowlists enter clean models. MAC/IP identifiers,
absolute time, filenames, activity phases, flow sequence numbers, and labels
remain metadata. Their removal does not prove that every environmental or
activity confound has been removed.

## Outputs and interpretation

`processed/followup_v1/cic` holds extracted flows, the endpoint manifest, and
per-capture hashes/exclusions. Each `results/followup_v1/runs/*` directory holds
source and split manifests, full membership, fitted preprocessing/model,
probabilities keyed by record ID, observation predictions, quality summaries,
versions, settings, runtimes, and metrics. Regenerable large files are ignored
by Git; the small JSON manifests and results remain reviewable. `summary.csv`,
`aggregate.csv`, `status.json`, and `REPORT.md` provide
the small reviewable results. Each run refuses to overwrite existing output.

The fitted `.joblib` and `.pt` artifacts from the completed v1 runs were removed
in an authorized disk-space cleanup. Reports, JSON manifests, predictions, and
observation tables remain intact. `results/followup_v1/model_artifact_cleanup.json`
records the removed files and their hashes. Regenerate models in a fresh output
directory if needed; the suite skips runs whose result JSON already exists.

The 60s metric assigns records to wall-clock bins by start time and averages
probabilities within device/capture/session. A flow can finish after its start
bin, so these are retrospective observation summaries, not a guaranteed
60-second deployment latency. Categories must still all have observation
support. Neural runs use ordered length-20 histories with five epochs maximum
and known-product validation checkpoints. The matched RF receives mean/std/min/
max summaries of the same traffic fields, service encodings, history records,
and training endpoints. Neural models standardize numeric inputs using training
data; the RF retains native numeric units. These affine transforms preserve the
information supplied to the models. Histories follow flow start times; aggregate
features require completed flows. Sequence comparisons are retrospective and do
not establish online causal availability or deployment latency when flows overlap.

Unseen-product validation is necessarily limited for categories with only two
products: validation contains training products. Settings are fixed rather than
tuned to the test products. Repeated assignments and categories have small
sample sizes. Report random/future/unseen findings separately. A gap diagnoses
our setup; attributing a similar pitfall to a named paper requires checking that
paper's actual task, data, features, and split. All follow-up results remain
exploratory because earlier test results were already inspected.
