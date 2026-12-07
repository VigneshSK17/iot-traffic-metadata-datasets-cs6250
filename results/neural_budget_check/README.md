# Neural training budget check

Repeat the matched UNSW unseen-product assignment 42 with the epoch ceiling
raised from 5 to 30. Keep model initialization, product assignment, input fields,
selected training/validation endpoints, and validation checkpoint selection fixed.
The existing early-stopping patience remains two epochs. Test scores do not
select the stopping point or checkpoint.

| Model | Epochs completed | Best validation epoch | Validation macro-F1 | Unseen-product test macro-F1 |
|---|---:|---:|---:|---:|
| CNN | 6 | 4 | 0.9876 | 0.0564 |
| LSTM | 7 | 5 | 0.9896 | 0.1917 |

Both runs select the same checkpoints and give identical test metrics to their
five-epoch counterparts in `results/followup_v1`. Source, split and membership
files match byte for byte; the first five training epochs match exactly.
`comparison.json` records these checks and code hashes.

This weakens the explanation that the five-epoch ceiling alone caused poor
transfer under this training and selection procedure. It does not test a new
architecture, learning rate, early-stopping policy, initialization, or product
assignment, and it does not rule out better results from other optimization.
Validation still contains familiar training products. These are exploratory runs.

Reproduce from the repository root (use a fresh output directory):

```sh
.venv/bin/python -m followup.experiment \
  --input processed/unsw_iot_dataset.parquet --dataset unsw \
  --protocol unseen --features rich --seed 42 --model cnn \
  --neural-epochs 30 \
  --output results/neural_budget_check/runs/unsw_unseen_rich_42_cnn_30
```

Use `--model lstm` and a different output directory for the LSTM.
Validate saved predictions with
`.venv/bin/python tests/validate_followup.py results/neural_budget_check`.
Large generated artifacts stay local and are ignored by Git.
