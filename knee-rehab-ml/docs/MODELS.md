# The models: what each one does, what it sees, how it is used, how it scored

A model-by-model guide to the modelling in this folder. All models are our own NumPy code in
[`src/kneeml/scratch.py`](../src/kneeml/scratch.py); scikit-learn is used only as a check (every model is refitted
with the same settings in scikit-learn, and both scores are reported). Numbers come from the committed results in
[`reports/synthetic_study/`](../reports/synthetic_study/) and [`reports/app_model/`](../reports/app_model/). For the
deployed model's full method see [`APP_MODEL.md`](APP_MODEL.md).

**In one line:** 7 classifiers and 3 regressors were compared against simple baselines, each with two versions of the
features. A random forest on session-normalised features won exercise recognition, and the app runs two random
forests.

| | Models | Section |
|---|---|---|
| How the features reach each model | all of them | [3](#3-how-the-features-go-into-each-model) |
| Baselines | majority class, duration only, mean per exercise | [4](#4-baselines-the-scores-to-beat) |
| Classifiers | softmax regression, linear SVM, naive Bayes, PCA + naive Bayes, k-nearest neighbours, decision tree, random forest | [5](#5-the-seven-classifiers) |
| Regressors | ridge regression, decision tree, random forest | [6](#6-the-three-regressors-range-of-motion) |
| Safety check | unfamiliar-rep detector (Gaussian mixture) | [7](#7-the-unfamiliar-rep-detector) |
| Deployed | two random forests in the app | [8](#8-the-deployed-models) |

---

## 1. What every model sees: the 22 features

Each repetition is described by the same 22 numbers the web app computes (`FEATURES` in
[`scripts/run_synthetic_study.py`](../scripts/run_synthetic_study.py#L76-L78)). For each of the three textile sensors
(lateral, central, medial), from the signal z = 100 × (R/R0 − 1) inside the rep:

| Feature | Per | Meaning |
|---|---|---|
| `std` | sensor | How much the signal varies within the rep |
| `p10`, `p90` | sensor | The low and high level of the signal (10th and 90th percentile) |
| `range` | sensor | Peak minus trough |
| `mean_abs_slope` | sensor | How fast the signal changes on average |
| `end_minus_start` | sensor | Does the fabric come back to where it started? |
| `corr_lateral_central`, `corr_lateral_medial`, `corr_central_medial` | pair | Do two sensors move together? |
| `duration_s` | rep | How long the rep took |

### Two versions of the same features

Every classifier is trained twice: on the features as computed (**raw**), and on **session-normalised** features,
where each feature is z-scored within its own session ([`scratch.normalise_within_session`](../src/kneeml/scratch.py#L438-L453)):

```python
for s in np.unique(sessions):
    rows = sessions == s
    mean, sd = X[rows].mean(axis=0), X[rows].std(axis=0)
    X[rows] = (X[rows] - mean) / np.where(sd > 1e-12, sd, 1.0)
```

Why: every time the brace goes on it sits differently, and the sensors drift, so raw levels shift from session to
session. Scaling within the session removes that offset and keeps how the reps differ from each other. It needs no
labels, so the app can do the same on one upload (`within_upload_repetition_zscore_v1`,
[`deploy/knee-demo/knee_demo/forest.py`](../../deploy/knee-demo/knee_demo/forest.py#L116-L126)).

**Effect:** it helped every exercise classifier (section 5). It **hurt severity**, because a severe session is slower
all the way through and normalising erases exactly that; severity therefore uses raw features.

### Range of motion gets one more input

The range-of-motion regressors also get the exercise as three 0/1 columns, because the exercise is known (or predicted
by the classifier first) ([`task_range_of_motion`](../scripts/run_synthetic_study.py#L384-L387)):

```python
onehot = np.eye(len(EXERCISES))[X[:, -1].astype(int)]
X_model = np.column_stack([X[:, :-1], onehot])   # exercise is known (or predicted by task A)
```

## 2. How every model is used

All models follow the same `fit(X, y)` / `predict(X)` pattern, and classifiers also give class probabilities
(`predict_proba`). Each family is registered with its settings grid and its scikit-learn twin in
[`families()`](../scripts/run_synthetic_study.py#L84-L112), for example:

```python
"random forest": (lambda max_depth, min_samples_leaf, max_features: scratch.RandomForest(
                      n_estimators=100, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                      max_features=max_features, random_state=rs),
                  {"max_depth": [None], "min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.5]},
                  ...),
```

The same procedure for every model:

1. **Data.** Train: 300 simulated sessions (8,976 reps, donor groups P01–P06). Validation: 900 reps (donor group P07).
   Test: 930 reps (donor group P08). Validation and test share no source recording with training.
2. **Tuning on 7 held-out groups.** Every setting is scored by leaving one training donor group out at a time
   (6 rounds) plus once on validation; the 7 macro-F1 scores are averaged ("tuning macro-F1" below). One held-out
   group alone was too noisy: a first run tuned on validation only picked a forest that fell from 0.74 to 0.56 on test.
3. **Selection.** The model and feature version with the best tuning score is selected, before the test score is
   looked at ([`run_synthetic_study.py`](../scripts/run_synthetic_study.py#L315-L316)).
4. **Test once.** Test macro-F1 with a 95% interval from resampling whole test sessions.
5. **Check.** The same settings refitted in scikit-learn; the "sklearn twin" score should match ours.

**Macro-F1** averages the F1 score of each class, so every class counts equally; 1.0 is perfect. The three tasks:
exercise (heel slide / seated knee extension / sit-to-stand), severity per exercise (baseline / moderate / severe),
and range of motion in degrees.

## 3. How the features go into each model

The 22 features pass through up to three steps before a model uses them. Which steps apply, and what the model then
does with each feature, differs from model to model, and explains much of why the models score differently.

```text
one repetition's signal
  -> 22 features                    same definitions as the app (knee_demo.raw.extract_features)
  -> [step A] session normalisation  optional: z-score each feature within its own session (section 1)
  -> [step B] model's own scaling    inside some models: z-score with the TRAINING rows' mean and spread
  -> the model                       how each feature enters the maths: table below
```

### Step A and step B are different, and both are leak-free

| | Step A: session normalisation | Step B: the model's own scaling |
|---|---|---|
| Where | [`normalise_within_session`](../src/kneeml/scratch.py#L438-L453), before the model, chosen per experiment | [`_Standardiser`](../src/kneeml/scratch.py#L26-L36), inside `fit` of softmax, SVM, k-NN, ridge, PCA and the Gaussian mixture |
| Statistics from | each session's own reps (train, validation and test alike) | the training rows only, then reused unchanged on validation and test |
| Removes | each session's offset: brace fit, sensor drift, a person's way of moving | the different units of the features (a slope in %/s against a duration in s) |
| Uses labels? | no, so the app can do the same on one upload | no |

Step A uses the test sessions' own statistics; that is allowed because it needs no labels and the app does exactly the
same at upload time. Step B never looks at validation or test rows:

```python
class _Standardiser:                              # scratch.py, inside the scale-sensitive models
    def fit(self, X):
        self.mean_ = X.mean(axis=0)               # training rows only
        scale = X.std(axis=0)
        self.scale_ = np.where(scale > 1e-12, scale, 1.0)
    def transform(self, X):
        return (X - self.mean_) / self.scale_     # same numbers applied to new rows
```

After step A every feature already has mean 0 and spread 1 within each session, so step B changes little on
normalised features; it matters on raw features, where the units differ a lot.

### What each model does with the features

| Model | Columns it gets | Step B scaling | How a feature enters the maths | What that means here |
|---|---|---|---|---|
| Majority class | none (ignores X) | – | not at all | the floor |
| Duration only | `duration_s` only (`DURATION` index) | no | thresholds on one number (tree, depth ≤ 4) | how far rep length alone gets |
| Softmax regression | all 22 | yes | each class gets one weight per feature; score = w·z + b; probabilities by softmax | a feature can only push a class up or down in a straight line; "medium values mean heel slide" can't be expressed. The L2 penalty needs equal scales, hence step B |
| Linear SVM | all 22 | yes | one weight per feature per class (one-vs-rest); the largest score wins | same straight-line limit; only reps near the boundary shape the weights |
| Gaussian naive Bayes | all 22 | no (fits each feature's own spread) | per class, a bell curve for each feature; the 22 log-likelihoods are added | each feature votes on its own; correlated features (the three sensors' ranges rise together) are counted several times, which overstates confidence |
| PCA + naive Bayes | all 22, rotated | yes (PCA scales first) | PCA turns the 22 into uncorrelated components keeping 90–99% of the variation; naive Bayes runs on those | fixes the double counting, but the components mix sensors, so they are harder to interpret |
| k-nearest neighbours | all 22 | yes | Euclidean distance over all 22 features, each with equal weight | every feature counts equally, including ones that don't help, so noise features blur the distance; scaling decides which features dominate |
| Decision tree | all 22 | no (not needed) | each question uses ONE feature and a threshold (`value <= t`); the tree picks the features | ignores units, picks useful features itself, can use "between" ranges by asking twice |
| Random forest | all 22 | no | as the tree, but each question chooses from a random subset: √22 → 4 features (`"sqrt"`) or 11 (`0.5`) | the random subsets force different trees to use different features, so no single feature dominates every tree |
| Ridge regression (ROM) | 22 + 3 exercise columns = 25 | yes, the 0/1 columns too | one weight per column, solved exactly | the exercise columns act as a per-exercise starting value; the sensor weights adjust from there |
| Regression tree / forest (ROM) | 25 | no | as the classifier trees; leaves hold mean ROM; forest uses 0.5 → 12 of 25 per question | can split on the exercise first, then on the signal |
| Unfamiliar-rep detector | all 22, raw (no step A) | yes | a mixture of full-covariance bell curves over all 22 at once | looks at the features jointly, so it catches odd combinations (one sensor halved) rather than one odd value |

### Which features the winning forest relies on

Permutation importance on validation: shuffle one feature and see how much macro-F1 drops
([`feature_importances`](../src/kneeml/scratch.py#L262-L273); `exercise_feature_importance.csv`,
`fig_exercise_feature_importance.png`). Top six for the selected forest (session-normalised features):

| Feature | Macro-F1 lost when shuffled |
|---|---|
| `medial_p90` | 0.129 |
| `medial_end_minus_start` | 0.041 |
| `central_range` | 0.023 |
| `central_end_minus_start` | 0.021 |
| `corr_central_medial` | 0.019 |
| `duration_s` | 0.015 |

How to read it: after session normalisation, `medial_p90` means "how high the medial sensor goes in this rep
*compared with the session's other reps*", not its absolute level, which is why a level feature can be safe here. About
half of the features have an importance near zero or slightly negative: the forest does not need them, and shuffling
them changes nothing beyond noise. Importance is shared between correlated features, so a low score does not prove a
feature is useless.

### In the deployed app

The app computes the same 22 features in a fixed order (`knee_demo.schemas.FEATURES`) and feeds the two forests
differently ([`predict_batch`](../../deploy/knee-demo/knee_demo/forest.py#L129-L175)):

- **Classifier:** gets step A, done per upload: each feature z-scored with the mean and spread of that upload's
  repetition candidates (rest and walking windows are scaled with the same numbers)
  ([`normalise_within_upload`](../../deploy/knee-demo/knee_demo/forest.py#L116-L126)).
- **Regressor:** gets the raw features, and only when all 22 lie inside the range seen in healthy training plus 5% of
  that range on each side (`regression_feature_ranges`); otherwise no bend value is given.
- **Both:** walk each tree with one rule, then average the trees
  ([`forest_mean`](../../deploy/knee-demo/knee_demo/forest.py#L80-L101)):

```python
feature = tree["feature_index"][index]
if feature == -1:                                   # a leaf: add its value
    output[row] += tree["leaf_value"][index]
    break
branch = "children_left" if values[feature] <= tree["threshold"][index] else "children_right"
index = tree[branch][index]
...
output /= len(head["trees"])                        # mean over trees
```

This is the same `<=` rule as our `DecisionTree` in `scratch.py`, so a forest trained there runs unchanged in the app.

## 4. Baselines: the scores to beat

| Baseline | What it does | Code | Exercise test macro-F1 |
|---|---|---|---|
| Majority class | Always predicts the most common training class | [`MajorityClass`](../src/kneeml/scratch.py#L50-L59) | 0.18 |
| Duration only | A small decision tree (depth 1–4) on rep duration alone | [`families()`](../scripts/run_synthetic_study.py#L89-L91) | 0.52 |
| Mean per exercise | Regression: the training mean range of motion of that exercise | [`MeanByGroup`](../src/kneeml/scratch.py#L62-L84) | MAE 13.7° (ROM) |

Duration only is the important one: it shows how much the textile *signal* adds beyond "how long did the rep take".

## 5. The seven classifiers

Each entry: what the model does in plain words, the core of the code, the settings searched, and its scores.
Scores are test macro-F1, with the tuning score (mean of 7 held-out groups, the one used for selection) in brackets.
**Bold** = selected for that task.

### 5.1 Softmax regression (multinomial logistic regression)

**What it does.** Gives every class a weighted sum of the features, turns the sums into probabilities with the
softmax function, and learns the weights by gradient descent on the cross-entropy loss, with an L2 penalty that keeps
weights small. A linear model: it draws straight boundaries between the classes.

[`SoftmaxRegression.fit`](../src/kneeml/scratch.py#L294-L303):

```python
for self.n_iter_ in range(1, self.epochs + 1):
    P = self._softmax(Z @ self.W_ + self.b_)
    loss = -np.mean(np.log(P[np.arange(n), codes] + 1e-15)) + 0.5 * self.l2 * np.sum(self.W_ ** 2)
    error = (P - target) / n
    self.W_ -= self.learning_rate * (Z.T @ error + self.l2 * self.W_)
    self.b_ -= self.learning_rate * error.sum(axis=0)
```

**Settings searched:** penalty `l2` in {0.0001, 0.001, 0.01, 0.1}. Features are standardised inside the model.

| Task | Raw | Session-normalised |
|---|---|---|
| Exercise | 0.73 (0.62) | 0.76 (0.74) |
| Severity, heel slide | 0.72 (0.63) | 0.63 (0.60) |
| Severity, seated knee extension | **0.62 (0.76)** | 0.55 (0.66) |

**Takeaway:** a strong, simple model. Selected for seated-knee-extension severity, where it had the best tuning
score, though on test it fell below duration only (0.67): for that exercise the sensors add little over rep speed.
Its training loss curve is in `fig_loss_curves.png`.

### 5.2 Linear SVM (hinge loss)

**What it does.** Also draws straight boundaries, but instead of probabilities it looks for the boundary with the
widest margin: only points close to or on the wrong side of the boundary push it (the hinge loss). One boundary per
class against the rest; the class with the highest score wins.

[`LinearSVM.fit`](../src/kneeml/scratch.py#L358-L368):

```python
margin = T * (Z @ W + b)
objective = 0.5 * self.l2 * np.sum(W ** 2, axis=0) + np.mean(np.maximum(0, 1 - margin), axis=0)
active = (margin < 1) * T                               # only points inside the margin push
grad_W = self.l2 * W - Z.T @ active / n
grad_b = -active.sum(axis=0) / n
rate = self.learning_rate / np.sqrt(step)
W, b = W - rate * grad_W, b - rate * grad_b
```

**Settings searched:** `l2` in {0.001, 0.01, 0.1}.

| Task | Raw | Session-normalised |
|---|---|---|
| Exercise | 0.60 (0.61) | 0.75 (0.73) |
| Severity, heel slide | 0.70 (0.55) | 0.53 (0.56) |
| Severity, seated knee extension | 0.51 (0.70) | 0.45 (0.58) |

**Takeaway:** close to softmax regression once features are normalised; weaker on raw features.

### 5.3 Gaussian naive Bayes

**What it does.** Learns, for each class, the average and spread of every feature, as a bell curve. For a new rep it
asks "how likely are these feature values under each class's bell curves?" and picks the most likely class. "Naive"
because it treats the features as independent of each other, which they are not (the three sensors move together).

[`GaussianNaiveBayes`](../src/kneeml/scratch.py#L602-L614):

```python
self.mean_ = np.array([X[codes == c].mean(axis=0) for c in range(len(self.classes_))])
self.var_ = np.array([X[codes == c].var(axis=0) for c in range(len(self.classes_))]) + epsilon
self.log_prior_ = np.log(np.bincount(codes) / len(codes))
# score of class c = log prior - 0.5 * sum(log(2*pi*var)) - 0.5 * sum((x - mean)^2 / var)
```

**Settings searched:** none (nothing to tune).

| Task | Raw | Session-normalised |
|---|---|---|
| Exercise | 0.74 (0.61) | 0.75 (0.73) |
| Severity, heel slide | 0.64 (0.55) | 0.65 (0.64) |
| Severity, seated knee extension | 0.54 (0.66) | 0.64 (0.61) |

**Takeaway:** fast and surprisingly competitive given its simple assumption.

### 5.4 PCA + naive Bayes

**What it does.** First compresses the 22 features with principal component analysis (PCA): it finds new
combinations of the features that capture most of the variation, and keeps only enough of them to explain 90–99% of
it. This also removes the correlation between features that naive Bayes ignores. Then naive Bayes runs on those
components. PCA is fitted on the training rows only.

[`PCA.fit`](../src/kneeml/scratch.py#L393-L410) and [`WithPCA.fit`](../src/kneeml/scratch.py#L425-L429):

```python
_, S, Vt = np.linalg.svd((X - self.mean_) / self.scale_, full_matrices=False)
ratio = S ** 2 / np.sum(S ** 2)                              # share of variance per component
k = int(np.searchsorted(np.cumsum(ratio), k) + 1)            # e.g. k = 0.95 -> enough for 95%
...
self.pca_ = PCA(self.n_components).fit(X)
self.model.fit(self.pca_.transform(X), y)
```

**Settings searched:** share of variance kept, `n_components` in {0.90, 0.95, 0.99}.

| Task | Raw | Session-normalised |
|---|---|---|
| Exercise | 0.79 (0.58) | 0.75 (0.71) |
| Severity, heel slide | 0.64 (0.58) | 0.62 (0.57) |
| Severity, seated knee extension | 0.52 (0.64) | 0.54 (0.59) |

**Takeaway:** the raw exercise test score (0.79) looks good, but its tuning score was the lowest of the real models
(0.58) with a wide spread: a lucky test group, not a reliable model. This is why selection uses the tuning score.

### 5.5 k-nearest neighbours

**What it does.** Keeps every training rep. For a new rep it finds the k most similar training reps (shortest
distance on standardised features) and lets them vote. No training step; all the work happens at prediction.

[`KNearestNeighbours.predict_proba`](../src/kneeml/scratch.py#L634-L643):

```python
d = (part ** 2).sum(1)[:, None] - 2 * part @ self.Z_.T + (self.Z_ ** 2).sum(1)[None, :]  # squared distances
nearest = np.argsort(d, axis=1, kind="stable")[:, :self.k]
for c in range(len(self.classes_)):
    out[start:start + chunk, c] = np.mean(self.codes_[nearest] == c, axis=1)            # share of votes
```

**Settings searched:** `k` in {1, 5, 15, 31}.

| Task | Raw | Session-normalised |
|---|---|---|
| Exercise | 0.57 (0.61) | 0.83 (0.66) |
| Severity, heel slide | 0.58 (0.60) | 0.47 (0.57) |
| Severity, seated knee extension | 0.60 (0.64) | 0.54 (0.59) |

**Takeaway:** like PCA + naive Bayes, a test score (0.83) much higher than its tuning score (0.66): it depends
strongly on which group is tested. It always chose the largest k (31), a sign that smoothing over many neighbours helps.

### 5.6 Decision tree (CART)

**What it does.** Asks a series of yes/no questions about the features ("is central_range ≤ 12.3?"), each one chosen
to split the reps into groups that are as pure as possible (lowest Gini impurity). A leaf holds the class shares of the
training reps that reached it. Easy to explain, but a single tree is unstable: small data changes give a different tree.

[`DecisionTree._grow`](../src/kneeml/scratch.py#L144-L156), with the split search in
[`_best_split`](../src/kneeml/scratch.py#L158-L191):

```python
node = self._new_node(self._leaf_value(y[rows]))
if (self.max_depth is not None and depth >= self.max_depth) or len(rows) < 2 * self.min_samples_leaf:
    return node
feature, threshold = self._best_split(X[rows], y[rows])    # lowest Gini impurity over features and thresholds
goes_left = X[rows, feature] <= threshold
self.left_[node] = self._grow(X, y, rows[goes_left], depth + 1)
self.right_[node] = self._grow(X, y, rows[~goes_left], depth + 1)
```

**Settings searched:** `max_depth` in {3, 5, 8, 12, none} × `min_samples_leaf` in {1, 5, 20}.

| Task | Raw | Session-normalised |
|---|---|---|
| Exercise | 0.66 (0.65) | 0.69 (0.69) |
| Severity, heel slide | 0.63 (0.64) | 0.56 (0.58) |
| Severity, seated knee extension | 0.67 (0.72) | 0.39 (0.64) |

**Takeaway:** a middling score alone, but it is the building block of the random forest. The same class also does
regression (section 6).

### 5.7 Random forest — selected for exercise and heel-slide severity

**What it does.** Grows 100 decision trees, each on a different random resample of the training reps (bootstrap) and
each looking at only a random subset of features at every question. The trees make different mistakes, so averaging
their class probabilities cancels much of the noise a single tree has. Handles curved, non-linear boundaries and
features on any scale.

[`RandomForest.fit`](../src/kneeml/scratch.py#L241-L252) and [`predict_proba`](../src/kneeml/scratch.py#L254-L255):

```python
for _ in range(self.n_estimators):
    rows = rng.integers(0, len(X), len(X))                          # bootstrap sample of reps
    tree = DecisionTree(self.task, self.max_depth, self.min_samples_leaf, self.max_features,
                        random_state=int(rng.integers(2 ** 31)))    # random feature subset per split
    tree.fit(X[rows], codes[rows])
    self.trees_.append(tree)
...
return np.mean([tree.predict_proba(X) for tree in self.trees_], axis=0)   # average the trees' votes
```

**Settings searched:** 100 trees, no depth limit, `min_samples_leaf` in {1, 5} × `max_features` in {"sqrt", 0.5}.

| Task | Raw | Session-normalised |
|---|---|---|
| Exercise | 0.53 (0.64) | **0.87 (0.76)**, 95% interval 0.85–0.89 |
| Severity, heel slide | **0.74 (0.65)** | 0.55 (0.65) |
| Severity, seated knee extension | 0.68 (0.71) | 0.53 (0.67) |

**Takeaway:** the best tuning score for exercise recognition and the best test score. The difference between raw
(0.53) and normalised (0.87) is the clearest evidence for session normalisation. Exercise test result per class: heel
slide 95% right, seated knee extension 90%, sit-to-stand 76% (23% called heel slide; `fig_exercise_confusion.png`).
Which features it relies on: `fig_exercise_feature_importance.png` (permutation importance:
[`feature_importances`](../src/kneeml/scratch.py#L262-L273)).

### Classifier summary

Test macro-F1 with the selected feature version per task (README table):

| Task | Selected | Test | Duration only | Majority |
|---|---|---|---|---|
| Exercise (3 classes) | Random forest, session-normalised | **0.87** | 0.52 | 0.18 |
| Severity, heel slide | Random forest, raw | **0.74** | 0.67 | 0.25 |
| Severity, seated knee extension | Softmax regression, raw | 0.62 | **0.67** | 0.25 |

## 6. The three regressors (range of motion)

Target: the simulated range of motion of each rep, in degrees. Inputs: the 22 raw features plus the exercise as
three 0/1 columns. Evaluation: leave one donor group out (6 rounds); inside each round, settings are chosen on one
further held-out group. Score: mean absolute error (MAE), lower is better
([`rom_candidates`](../scripts/run_synthetic_study.py#L405-L415); results in `rom_summary.csv`).

| Model | What it does | Settings searched | MAE (mean of 6 groups) |
|---|---|---|---|
| Mean per exercise (baseline) | The average ROM of that exercise | none | 13.7° |
| **Ridge regression** | A weighted sum of the features, weights kept small by an L2 penalty; solved exactly | `alpha` in {0.1, 1, 10, 100} | **9.2°** |
| Decision tree (regression) | Yes/no questions; each leaf predicts the mean ROM of its reps; splits minimise squared error | `max_depth` in {4, 8, 12}, leaf ≥ 5 | 12.0° |
| Random forest (regression) | 60 regression trees on bootstrap samples, half the features per split; predictions averaged | `min_samples_leaf` in {2, 10} | 10.3° |

[`RidgeRegression.fit`](../src/kneeml/scratch.py#L324-L330), the selected regressor:

```python
Z = self.scaler_.transform(_as_2d(X))                  # standardised features
self.intercept_ = y.mean()
self.coef_ = np.linalg.solve(Z.T @ Z + self.alpha * np.eye(Z.shape[1]), Z.T @ (y - self.intercept_))
```

**Takeaway:** the simplest model won: once the exercise is known, a penalised straight-line fit carried over to a new
donor group better than the trees did. It chose the strongest penalty (`alpha` = 100) in all 6 rounds; since that is
the edge of the grid, a larger value might do slightly better. The regression trees use the same `DecisionTree` class with `task="regression"`, whose leaves
hold means instead of class shares ([`_leaf_value`](../src/kneeml/scratch.py#L133-L136)).

## 7. The unfamiliar-rep detector

Not a competitor but a safety check: it flags reps that look unlike anything in training, so the system can say
"not sure" rather than guess. A Gaussian mixture (several bell curves in 22 dimensions, fitted with the EM algorithm)
models what normal reps look like; a rep whose likelihood is below what 99% of reps from *new* donor groups score is
flagged ([`UnfamiliarRepDetector.fit`](../src/kneeml/scratch.py#L567-L584)):

```python
scores = np.concatenate([self._gmm(k).fit(X[groups != g]).score_samples(X[groups == g])
                         for g in np.unique(groups)])         # how likely each held-out group looks
...
self.threshold_ = float(np.percentile(reference, self.percentile))   # 1st percentile
```

| Scenario (simulated) | Share flagged |
|---|---|
| Normal test reps | 4% |
| Sensor level +10% or +25% | 4% |
| Loose brace (central signal halved) | **38%** |
| A movement it never saw (sit-to-stand left out of training) | 0% |

On flagged test reps the exercise model is right only 6% of the time, against 81% on the rest, so the flag does mark
reps worth distrusting. It misses a whole unseen movement, which is the one failed logic check in `logic_checks.csv`.
Level drift is not flagged because session normalisation already absorbs it.

`scratch.py` also contains k-means clustering ([`KMeans`](../src/kneeml/scratch.py#L457-L482)). It is implemented and
tested against scikit-learn but not used in the study.

## 8. The deployed models

The app runs two of our random forests, built by [`scripts/build_app_model.py`](../scripts/build_app_model.py) on whole
recordings through the app's own rep finder and feature code ([`APP_MODEL.md`](APP_MODEL.md)):

| | Classifier | Regressor |
|---|---|---|
| Predicts | heel slide, seated knee extension, sit-to-stand, or "no exercise" (rest, walking, transitions) | lowest knee angle and range of motion → peak flexion = lowest + max(0, ROM) |
| Features | 22, scaled within the upload (the study's winning step) | 22, raw |
| Trained on | 21,532 segments (13,160 of them "no exercise") | healthy (baseline) sessions only |
| Settings searched | leaf size {8, 15} × features per split {sqrt, 0.5}, on validation | leaf size {3, 10} × features per split {0.5, all}, on validation |
| Chosen | 50 trees, leaf 15, half the features | 50 trees, leaf 3, all features |
| Extra rule | answer only if the top probability ≥ 0.55 and ≥ 0.2 above the next; else "uncertain" | only for confident exercise reps inside the training feature ranges |
| Test (30 unseen recordings) | macro-F1 **0.84** on the 91% answered (accuracy 0.93); majority 0.19 | MAE **14.9°** vs 10.7° for the per-exercise average |

The classifier settings grid is [`CLASSIFIER_GRID`](../scripts/build_app_model.py#L89) and the regressor's is
[`REGRESSOR_GRID`](../scripts/build_app_model.py#L90). Trees are capped at depth 30 to stay inside the app's limits.
Within-upload scaling raised validation macro-F1 from 0.73 to 0.86. The regressor does not beat the per-exercise
average on new donor groups (it overestimates sit-to-stand by about 18°), which `APP_MODEL.md` reports as a limitation.

## 9. Why the random forest won, in short

- **Non-linear:** the textile response is not a straight-line function of the movement; trees follow curved
  boundaries that linear models (softmax, SVM) cannot.
- **Stable:** averaging 100 trees fixes the single tree's instability (0.69 → 0.87 on the same features).
- **Consistent:** with session-normalised features it had the best tuning score over all 7 held-out groups, not just
  one lucky test group (unlike PCA + naive Bayes or k-NN).
- **Deployable:** a forest is plain lists of thresholds and leaf values, which is the format the app admits.
