# Fingerprinting follow-up results

Exploratory evaluation; earlier test results were already inspected. High F1 is not an acceptance criterion.

## Completed experiments

| Dataset | Protocol | Features | Model | Seed | Record F1 | 60s F1 |
|---|---|---|---|---:|---:|---:|
| cic | future | compact | rf | 42 | 0.5527 | 0.6277 |
| cic | future | compact | rf | 43 | 0.5527 | 0.6277 |
| cic | future | compact | rf | 44 | 0.5527 | 0.6277 |
| cic | future | rich | rf | 42 | 0.6818 | 0.7383 |
| cic | future | rich + PCA | rf | 42 | 0.6053 | 0.6603 |
| cic | future | rich | rf | 43 | 0.6818 | 0.7383 |
| cic | future | rich | rf | 44 | 0.6818 | 0.7383 |
| cic_legacy | audit_random | legacy | rf | 42 | 0.9984 | 0.9961 |
| cic_legacy | audit_random | no_identifiers | rf | 42 | 0.9712 | 0.9827 |
| cic_legacy | audit_random | rich | rf | 42 | 0.8379 | 0.8578 |
| cic | random | compact | rf | 42 | 0.7128 | 0.8043 |
| cic | random | compact | rf | 43 | 0.6990 | 0.7912 |
| cic | random | compact | rf | 44 | 0.6713 | 0.7542 |
| cic | random | rich | rf | 42 | 0.8193 | 0.9164 |
| cic | random | rich | rf | 43 | 0.8252 | 0.9203 |
| cic | random | rich | rf | 44 | 0.8381 | 0.9145 |
| cic | unseen | compact | rf | 42 | 0.3890 | 0.4704 |
| cic | unseen | compact | rf | 43 | 0.3562 | 0.3829 |
| cic | unseen | compact | rf | 44 | 0.4610 | 0.4432 |
| cic | unseen | rich | rf | 42 | 0.4259 | 0.5454 |
| cic | unseen | rich (original labels) | rf | 42 | 0.4064 | 0.5092 |
| cic | unseen | rich + PCA | rf | 42 | 0.3872 | 0.5317 |
| cic | unseen | rich | rf | 43 | 0.4055 | 0.4100 |
| cic | unseen | rich | rf | 44 | 0.4757 | 0.4514 |
| unsw | future | compact | rf | 42 | 0.7512 | 0.8380 |
| unsw | future | compact | rf | 43 | 0.7512 | 0.8380 |
| unsw | future | compact | rf | 44 | 0.7512 | 0.8380 |
| unsw | future | rich | rf | 42 | 0.7604 | 0.8454 |
| unsw | future | rich + PCA | rf | 42 | 0.7166 | 0.8246 |
| unsw | future | rich | rf | 43 | 0.7604 | 0.8454 |
| unsw | future | rich | rf | 44 | 0.7604 | 0.8454 |
| unsw | random | compact | rf | 42 | 0.8249 | 0.8372 |
| unsw | random | compact | rf | 43 | 0.8258 | 0.8381 |
| unsw | random | compact | rf | 44 | 0.8244 | 0.8370 |
| unsw | random | rich | rf | 42 | 0.8707 | 0.8812 |
| unsw | random | rich | rf | 43 | 0.8729 | 0.8837 |
| unsw | random | rich | rf | 44 | 0.8718 | 0.8833 |
| unsw | unseen | compact | rf | 42 | 0.1084 | 0.0800 |
| unsw | unseen | compact | rf | 43 | 0.0865 | 0.1237 |
| unsw | unseen | compact | rf | 44 | 0.2004 | 0.2385 |
| unsw | unseen | rich | rf | 42 | 0.1513 | 0.1420 |
| unsw | unseen | rich + history | cnn | 42 | 0.0564 | 0.0623 |
| unsw | unseen | rich + history | rf | 42 | 0.1132 | 0.1495 |
| unsw | unseen | rich + history | lstm | 42 | 0.1917 | 0.1794 |
| unsw | unseen | rich (original labels) | rf | 42 | 0.1378 | 0.1107 |
| unsw | unseen | rich + PCA | rf | 42 | 0.1067 | 0.1391 |
| unsw | unseen | rich | rf | 43 | 0.1475 | 0.1125 |
| unsw | unseen | rich | rf | 44 | 0.1853 | 0.1959 |

## Interpretation limits

- Random records share products and may share captures; future and unseen-product protocols answer different questions.
- The CIC legacy audit uses original labels and the old 80/20 split. It is not directly comparable to the reconstructed-flow matrix.
- Feature changes on a fixed split test shortcut sensitivity. Importance scores alone do not establish causation.
- Unseen-product validation contains known training products. Small product counts limit conclusions about generalization.
- Repeated assignments share training data; mean/range describe sensitivity, not independent confidence intervals.
- Fixed 60s bins average available record probabilities and are bounded by capture/session; they are not a live latency guarantee.
- CIC covers scripted power/interaction traffic. Action labels and product categories can be confounded.
- UNSW payload sizes differ from CIC IP-byte sizes. Datasets are evaluated separately.
- This experiment does not establish that any named earlier study was misleading. That requires matching its task, features, and protocol.

## Reproducibility

Each run stores source hashes, product assignments, membership, feature quality, model settings, versions, probabilities, and confusion matrices. See `status.json` for skipped, duplicate, failed, or budget-limited jobs. `aggregate.csv` reports mean/range over completed assignments only.
