# What the follow-up establishes

All 48 scheduled experiments completed. The primary result is a gap between recognizing known products and assigning functional categories to unseen named products. This does not establish that earlier papers reported misleading results.

## Main RF result

Rich clean features; macro-F1 per record. Random and unseen rows show the mean and range across seeds 42/43/44. Future cutoffs and the model seed are fixed: its three seed-labelled reruns are identical and represent **one unique temporal partition**, not three independent replications.

| Dataset | Random records | Future, known products | Unseen products |
|---|---:|---:|---:|
| UNSW | 0.8718 (0.8707–0.8729) | 0.7604 | 0.1613 (0.1475–0.1853) |
| CIC | 0.8276 (0.8193–0.8381) | 0.6818 | 0.4357 (0.4055–0.4757) |

Richer statistics do not close the unseen-product gap. These protocols change what generalization is required; differences are not a causal estimate of leakage alone. The datasets have different category sets and feature semantics, so their absolute scores should not be ranked as an isolated dataset effect.

## Which explanations were tested

- **Capture identifiers:** the legacy CIC RF reproduces 0.9984 F1. Removing absolute timestamps, numeric address aliases, and capture-order window IDs gives 0.9712 on the same record split. Thus these identifiers are not the entire explanation for high random-split performance. The strict traffic allowlist gives 0.8379, but also removes legitimate richer statistics; that contrast cannot be attributed solely to leakage.
- **Feature recovery:** reconstructed CIC rich fingerprints and retained UNSW statistics improve several controls, but gains do not consistently transfer to unseen products. Successful individual categories coexist with poor aggregate generalization.
- **PCA:** training-only standardization and PCA retaining 95% variance reduced record F1 in all four fixed comparisons below. This tests one specified PCA setup, not every possible feature selection method.

| Dataset / protocol / seed 42 | Rich RF | Rich RF + PCA |
|---|---:|---:|
| unsw / future | 0.7604 | 0.7166 |
| unsw / unseen | 0.1513 | 0.1067 |
| cic / future | 0.6818 | 0.6053 |
| cic / unseen | 0.4259 | 0.3872 |

**Observation aggregation:** 60-second scores are included in `summary.csv`. Aggregation does not improve every split, and these scores use a different prediction unit. Bins contain available records assigned by start time; a flow may finish after the bin ends. They do not demonstrate a 60-second live deployment latency.

## Matched history comparison

UNSW unseen-product assignment 42, same input fields, histories, selected training endpoints and validation scheme; RF uses mean/std/min/max summaries, while neural models retain order. Neural numeric standardization is information-preserving. These are single-seed, single-assignment comparisons, not a robust model ranking or an order-ablation experiment.

| Model | Best known-product validation F1 | Unseen-product record F1 |
|---|---:|---:|
| RF, single record | not used for selection | 0.1513 |
| RF, history summaries | not used for selection | 0.1132 |
| CNN, ordered history | 0.9876 | 0.0564 |
| LSTM, ordered history | 0.9896 | 0.1917 |

High known-product validation F1 does not validate unseen-product generalization. Histories follow start times and require completed flow aggregates; sequence comparisons remain retrospective when flows overlap.

## Coverage and limits

Each assignment has one held-out product group per eligible category. The three assignments are distinct overall, but several categories always hold out the same product. Coverage below must accompany any claim about repeated assignments.

| Dataset | Category | Distinct held-out products across three assignments |
|---|---|---|
| unsw | Camera | `unsw_canary_camera`, `unsw_samsung_camera`, `unsw_tp_link_camera` |
| unsw | Doorbell | `unsw_ring_doorbell` |
| unsw | Smart Hub | `unsw_samsung_smartthings` |
| unsw | Smart Plug | `unsw_ihome` |
| unsw | Smart Speaker | `unsw_amazon_echo`, `unsw_triby_speaker` |
| cic | Camera | `cic_homeeyecam`, `cic_nestcam`, `cic_netatmocam` |
| cic | Smart Bulb | `cic_globelamp` |
| cic | Smart Hub | `cic_eufyhomebase` |
| cic | Smart Plug | `cic_amazonplug`, `cic_teckin` |
| cic | Smart Speaker | `cic_echodot`, `cic_echostudio`, `cic_sonosone` |

- CIC recovery: 10,090 flow records, 29 devices, 592 included captures. 119 supported-device captures were cloud placeholders; 273 were outside the existing device mapping; 1 had no attributable TCP/UDP packets. The source subset covers scripted power and interaction experiments, not long-running idle/active traffic.
- Product groups follow named products, conservatively merging numbered Echo Dot, Teckin, and Yutron units. Hardware/firmware equivalence has not been independently verified.
- The functional taxonomy is inherited except for merging camera categories; it may not correspond to invariant network behavior. Original-taxonomy sensitivity results use six categories and rebuilt category-preserving held-out assignments, so they are not a pure relabeling of the same test records.
- Unseen-product validation contains training products, especially unavoidable with two-product categories. Hyperparameters were fixed, but validation remains mismatched to the main generalization target.
- Statistics, protocols, state coverage, observation granularity, and label targets differ from earlier studies. In particular, this is not an exact IoTSpot reproduction. To criticize a named paper, match its actual task, representation, and deployment split first.
- Follow-up results are exploratory because earlier tests were inspected. More devices and independent sites, better activity coverage, and held-out-product validation would be needed for stronger deployment claims.

## Reproduce and inspect

See `../../followup/README.md` for commands. `suite.json` pins input/code hashes and the matrix; small per-run JSON preserves features, support, assignments, settings, and versions. Large models and prediction arrays remain local and are ignored by Git. `validation.json` independently reconciles saved predictions, category coverage, product separation, probabilities, confusion matrices, F1, and observation counts.
