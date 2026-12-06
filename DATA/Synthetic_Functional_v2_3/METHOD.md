# V2.3 generation method: exercise recognition and severity scenarios

> **V2.3 (25 Nov 2026).** Same generator, donors, class design and counts as V2.2; only the **timing of healthy
> movement** changed, so that healthy synthetic reps move at the recorded speed:
>
> | Setting (`config.json`) | V2.2 | V2.3 |
> |---|---|---|
> | `baseline_speed_multiplier` | 0.9-1.6 (on average 1.37x slower than recorded) | 0.85-1.15 (centred on recorded speed) |
> | `slow_baseline_probability` | 0.25 | 0.15 (slower healthy movers, e.g. older people) |
> | `slow_baseline_multiplier` | 1.3-2.0 | 1.15-1.45 |
>
> Moderate and severe slowing (1.1-1.5x and 1.3-2.0x, plus a pause at the turn) is applied on top, unchanged, so
> the order healthy < moderate < severe in rep duration (and the reverse in range of motion) is kept.
> Effect on healthy rep duration vs the recordings (standardised mean difference): heel slide 2.2 -> 0.6,
> seated extension 0.8 -> 0.2, sit-to-stand 2.9 -> 0.7. Session IDs use the `V23` prefix. `prepared/` is copied
> unchanged from V2.2 (only the stored config hash was updated, as `prepare()` does not use the timing settings).
> Rebuilt with `python generate_cohort.py` then `python demo_models.py train`; all 30 batches PASS and the 15
> package tests pass. Text below this note is inherited from V2.2 unless it says otherwise.

Prepared 2026-11-24. Version: functional-scenarios-v2.2.0. This document describes the delivered implementation, not a clinically validated model of impairment.

## Session design: unpaired, different donors per class

- Every (class, number) session draws from its own random stream (stream offset 1000 x class index).
- Donors use one seeded six-donor permutation with a class rotation of `donor_offset_per_class` = 2 positions. For session number N the baseline, moderate and severe donors are therefore three different people, and each class stays balanced (16-17 sessions per donor).
- Family IDs are unique per session (V22FB/V22FM/V22FS + number). There are no cross-class families and no exact copies to deduplicate.

Rationale: real cohorts are cross-sectional; impaired and baseline sessions come from different people. Trade-off: a paired design (one donor session rendered under all three scenarios) would isolate the limitation effect exactly; this design adds between-donor variation to class comparisons, balanced by design. Limit: with six donors, every class still descends from the same six people. Fully disjoint donor pools per class were rejected because a classifier could then learn donor identity in place of severity.

## Purpose and scope

V2.2 provides one consistently processed dataset for two demonstrations:

1. Three-exercise classification: heel slide, seated knee extension and sit-to-stand.
2. Three-level scenario classification: baseline, moderate and severe movement limitation, separately for heel slide and seated extension.

The main cohort has 100 synthetic session bundles per scenario, 300 in total. They are 300 unpaired sessions; session number N uses a different donor in each class. All descend from six actual participants; synthetic generation does not increase the number of independently observed people.

The earlier healthy-labelled data describe the observed baseline. Neither their recordings nor this generator establish a healthy diagnosis. Moderate and severe are engineered scenario labels, not clinical grades. The scope does not include walking or sit-to-stand severity. Sit-to-stand remains available for exercise recognition and is explicitly marked not_modelled for severity in every scenario.

## What changed from v1 and v2.0

| Property | V1 observed-pattern data | V2.0 functional scenarios | V2.2 dataset |
| --- | --- | --- | --- |
| Main cohort | 100 observed-pattern sessions | 10 baseline, 10 moderate, 100 severe | 100 unpaired sessions per scenario |
| Exercises | Three target exercises, plus supporting walking | Heel slide and seated extension | All three target exercises |
| Severity coverage | None | Heel slide and seated extension | Same two; sit-to-stand explicitly ineligible |
| Timing | Original cleaned clocks for features | Resampled per repetition | Same grid for all three exercises and scenarios |
| Sensor variation | Additive normalized-resistance perturbations | Common log-resistance forward-change renderer | Same renderer across all classes |
| Feature R0 | Recomputed from augmented session | Original donor-session reference | Original donor-session reference for all classes |
| Resistance precision | Two decimal places | Four decimal places | Four decimal places everywhere |
| Export | Original 44-column compatible files | Per-repetition profiles | Per-repetition profiles plus separate task tables |

V2.2 is generated as a separate version; it does not append incompatible sit-to-stand rows to frozen v2.0 exports. Its version-dependent random stream and newly included repetitions mean session IDs do not identify the same numerical samples as v2.0.

This removes the identified cross-version processing differences from class comparisons. It does not demonstrate that all remaining differences represent real clinical impairment. Do not merge v1 baseline with v2.2 limited-motion classes and describe the result as a controlled same-generator comparison.

## Source screening and calibration

The input is the audited v1 source manifest and prepared original-session arrays. Original CSV/workbook alignment, clock cleaning and four excluded static sessions are inherited. Source cache hashes are verified before importing templates. There are 359 eligible leg-repetition templates across eight real donors and three exercises.

P01-P06 alone supply main-cohort templates, the fitted textile forward models and measurement-noise calibration. P07 supplies validation references; P08 supplies test references. Their data never enter the fitted renderer, feature scaling or classifiers. Their templates are included for explicitly separated evaluations. The earlier v2 baseline forward assessment is descriptive and did not select simulation ranges.

For each source repetition, the implementation:

1. Uses its existing exercise and per-leg boundaries, retaining at least 10 samples and at least 97% angle-reference quality within the original engineering bounds.
2. Calculates each channel's R0 as the median resistance over the first 0.5 s of that leg's original source session. This operational reference is not guaranteed to be motion-free.
3. Interpolates angle and resistance to 201 phase points, retaining the source duration.
4. Smooths only angle with a nine-point Hann window.
5. Retains at least 30 degrees of smoothed source excursion.

The reference angles come from the original IMU calculation; they are not independent motion-capture measurements. These screens are engineering quality choices, not diagnostic thresholds.

## Session generation (v2.2: unpaired)

Donors are allocated in seeded balanced round-robin order, rotated by two positions per class. Each session selects one eligible source session of its donor and uses its repetitions. Left, right or bilateral limitation is selected at session level for the two eligible exercises. One shared limitation-intensity draw links excursion reduction and slowing, with small per-repetition jitter.

Each session draws its own baseline offset, response gain, drift, base speed and noise-stream seeds. The cohort assembler verifies that each session number has three distinct donors and source sessions, that each class is balanced over donors, and that no exact duplicate feature vectors exist.

Synthetic IDs have prefixes V22B, V22M or V22S. Family IDs (one per session) use V22FB, V22FM or V22FS. One session bundle contains separate per-leg profiles; it is not a new volunteer or a continuous synchronized recording.

## Movement transformation

For source angle theta(t), retained fraction r and exercise-specific anchor a:

```text
theta_new(t) = a + r * (theta(t) - a)
```

Heel slides anchor at the source minimum, so limitation lowers maximum flexion. Seated extensions anchor at the source maximum, so limitation raises the minimum angle: the knee does not extend as far. For example, a seated range from 80 down to 5 degrees becomes 80 down to 42.5 degrees at r=0.5. Scaling every angle toward zero would give the wrong interpretation for this task.

| Parameter | Baseline eligible movement | Moderate affected movement | Severe affected movement |
| --- | --- | --- | --- |
| Retained excursion | 1.00 | 0.65-0.90 | 0.35-0.70 |
| Limitation duration multiplier | 1.00 | 1.10-1.50 | 1.30-2.00 |
| Extra dwell | 0 s | 0-0.5 s | 0.3-1.5 s |

These are predefined engineering assumptions, not empirical estimates of impaired people. Adjacent intervals overlap deliberately. A severe movement need not be more limited than an unrelated moderate movement with a different donor/intensity. The assembler checks that mean retained excursion over affected repetitions orders severe < moderate < baseline (a class-level check; v2.2 has no paired repetitions).

Each repetition also uses class-independent base timing 0.9-1.6 times the source duration and jitter 0.95-1.05. A session-level 25% sampling probability selects slower controls; non-affected movements then use a 1.3-2.0 speed multiplier with timing jitter. This includes slow baseline examples. The table is not the final total duration bound: applicable multipliers combine and dwell is added separately.

Excursion jitter is at most +/-0.025 and stays inside the declared scenario range. A smooth logistic cumulative time deformation stretches the turning-point region. It creates dwell without an abrupt splice. New time knots must remain strictly increasing.

Sit-to-stand always retains r=1 and extra dwell=0. Its donor excursion is preserved, while common baseline timing and measurement variation still apply. The implementation rejects an attempted sit-to-stand limitation transform. The available data do not identify chair-height, assistance or successful/failed rise effects sufficiently to assign severity from knee range alone.

## Common textile renderer

One empirical NumPy ridge model per exercise predicts three-channel log-resistance changes relative to repetition start. Its fixed inputs are angle/100, powers of that angle, angular velocity, absolute velocity, a smooth direction indicator, angle-direction interactions, exponentially smoothed angle history with a 0.3 s time constant, and angle-minus-history. Basis functions are differenced against the starting value. Training-only weighted RMS scaling is used; ridge alpha is fixed at 0.01.

Each training donor contributes equal total fitting weight within an exercise, distributed across that donor's repetitions. The model captures empirical sensor trends; it does not infer pain, joint load, tissue stiffness or physical material properties.

Let F_original and F_new be predicted log-response changes for source and transformed movement. The renderer transports the donor residual:

```text
y_original = log(R_original / R0)
y_new = y_original + (F_new - F_original)
```

Before exponentiation, it applies a log-baseline offset within +/-0.02, response gain within +/-3%, smooth log-drift endpoint within +/-0.01, and correlated noise calibrated from the six training donors. These conditions do not depend on the class. The allowed absolute forward log-response change is ln(4); a violation fails generation, rather than clipping or silently reseeding.

The original residual is transported along phase. Some residual behaviour may depend on the original motion/loading, so this is a substantive, unvalidated assumption. Exact recovery under an identity transform is algebraic and is not independent evidence that the model predicts impaired sensors.

Every output uses a uniform endpoint-inclusive grid near 100 Hz with maximum spacing 0.01 s. Timestamps are rounded to eight decimal places before feature extraction; resistance is rounded to four decimal places. All three scenario branches use the same steps. No unchanged original IMU fields are attached to transformed movement.

## Calibration and features

All real-reference and synthetic feature vectors use:

```text
z = 100 * (R / source_session_R0 - 1)
```

The original source-session reference is used for every scenario. Unlike v1, it is not recomputed separately after synthetic perturbation. This makes the reference convention consistent across classes, although sensor offsets remain observable because the reference is fixed. New real recordings require a consistent measured calibration reference; the system cannot infer a deployment R0 from labels.

The 22 predictors are six statistics per channel (standard deviation, 10th and 90th percentiles, range, mean absolute time derivative, and last-five minus first-five sample mean), three cross-channel correlations, and repetition duration. Channel values are normalized using the above equation.

Do not use source IDs, family IDs, batch/category fields, affected flags, angle/ROM, retained excursion or transformation parameters as predictors. Exercise is a target for the first model and a routing condition for the severity heads, not an extra numerical feature in the 22-feature vector.

## Labels and task views

- exercise is one of the three exercise classes.
- scenario_label is the session-level generation category.
- movement_label is baseline/moderate/severe for eligible movements; unaffected legs remain baseline.
- severity_eligible is 1 only for heel slides and seated extensions.
- For every sit-to-stand, movement_label=not_modelled, severity_eligible=0 and affected=0. This is an abstention status, not a fourth severity grade.

combined/features_all.csv retains every session's repetitions for auditing. In v2.2 the deduplication step (family, repetition, movement label) removes nothing, so the all-scenario table equals features_all.csv; file names are kept for compatibility. The exercise baseline view uses only the 100 baseline sessions. The severity view excludes sit-to-stand and keeps unaffected legs of moderate/severe sessions as baseline-labelled samples. Balanced session counts do not imply balanced per-leg labels; the classifier uses weighting.

## Model demonstrations and evaluation separation

demo_models.py implements multinomial softmax regression directly with NumPy. It uses training-only weighted standardization, fixed L2 alpha=0.01 and 1,200 gradient steps. The intercept is unpenalized. Training weights equalize real/synthetic pool mass, then donor mass, then class mass within donor. Hyperparameters are fixed; no validation/test score selects them or changes the generator.

Three exercise fits are compared: real-only, real plus synthetic baseline, and real plus all unique synthetic scenarios. The delivered routed demonstration uses the last, chosen for coverage before examining results, not because it wins every evaluation. Separate severity heads are trained for heel slide and seated extension using the deduplicated synthetic training rows. Duration-only and textile-only fits are diagnostic comparisons.

Real exercise evaluation uses P07 and P08's original references, with common template/resampling/feature preprocessing but no synthetic noise or time deformation. These are distinct from the synthetic evaluation. Synthetic evaluations create ten unpaired sessions per class each from P07 and P08 (all from that one held-out donor) with the same fixed P01-P06 renderer/noise model. Their feature files are under evaluation, clearly labelled validation/test, and never enter the 300-session training cohort.

Known-exercise severity metrics route using the reference exercise label. Predicted-exercise cascade metrics use the actual first model and count unsupported outputs as severity errors on eligible movements. Joint accuracy requires both exercise and severity to be correct. Predicted sit-to-stand returns severity not_modelled; there is no invented severity head. Probabilities are uncalibrated model outputs.

The synthetic evaluation measures recognition of the designed simulator on different donors. It is not evidence of clinical performance. There is only one real donor in each evaluation split. Many correlated repetitions and synthetic variants do not make that a large independent test population. Leave-donor-out studies would require refitting both renderer/noise calibration and classifiers inside each fold.

## Verification and limits

Checks cover checksums, source lineage, donor isolation, finite positive resistance, time monotonicity, stated ROM/duration equations, source angle bounds, exercise/side/eligibility labels, recomputed feature values, class-level excursion ordering, distinct donors per session number, per-class donor balance, absence of duplicate feature vectors, exact replay and overwrite refusal. The tests also cover classifier learning on a simple known dataset, JSON roundtrips, balanced weighting and abstention handling.

Baseline forward reconstruction MAE remains substantial: roughly 10-21 percentage points of source R0 across the three exercises/channels. Individual transformed forward inputs can exceed coordinate-wise training ranges even while simulated knee angles stay within donor bounds. Each repetition reports that diagnostic; it is not proof of joint support or physical realism. Exact results and counts appear in prepared/forward_assessment.json and combined/validation_summary.json.

The full-feature severity model is compared honestly with duration-only and textile-only versions. If duration alone performs as well or better, the result must not be described as proof of discriminative textile biomechanics. Likewise, a small improvement on one real test donor is not evidence that augmentation helps the population, especially when the validation donor deteriorates.

This package supports presegmented offline ML demonstrations. It does not reconstruct a continuous asynchronous four-board session, simulate valid new quaternions/accelerations, detect repetition boundaries live, establish diagnoses or validate clinical severity. All numerical simulation intervals are engineering choices; no clinical authority is claimed for them.

## Suggested project-report wording

Because the number of collected participants was insufficient for a broad training set, we generated reproducible synthetic session variants from observed exercise templates. A common preprocessing and sensor-rendering pipeline produced baseline and functional-limitation scenarios. Exercise-specific transformations changed movement excursion, timing and dwell for heel slides and seated knee extensions. Sit-to-stand was retained for exercise recognition but excluded from severity grading. We evaluated real exercise recognition and held-out-donor synthetic scenario recognition separately, including simple feature-ablation baselines. The synthetic sessions increase scenario coverage, not the number of independently observed participants; real impairment validity remains unestablished.
