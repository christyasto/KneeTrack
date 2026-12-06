"""Our own machine-learning models and metrics, written from scratch in NumPy.

These are the project's main models. scikit-learn is used only to check them
(tests/test_scratch.py and scripts/run_synthetic_study.py compare every model with
its scikit-learn twin).

Classifiers: MajorityClass, DecisionTree, RandomForest, SoftmaxRegression, LinearSVM,
GaussianNaiveBayes, KNearestNeighbours.  Regressors: MeanByGroup, RidgeRegression,
DecisionTree(task="regression"), RandomForest(task="regression").
Feature steps: PCA (via SVD), WithPCA (PCA in front of any model), normalise_within_session.
Unsupervised: KMeans, GaussianMixture (EM), UnfamiliarRepDetector (GMM log-likelihood threshold).
Uncertainty: bootstrap_interval (resamples whole sessions).
All follow the familiar fit(X, y) / predict(X) pattern; classifiers also have predict_proba
(LinearSVM has decision_function instead).
"""
import numpy as np


# ----------------------------------------------------------------------------- helpers

def _as_2d(X):
    X = np.asarray(X, dtype=float)
    return X.reshape(-1, 1) if X.ndim == 1 else X


class _Standardiser:
    """Scale every feature to mean 0, standard deviation 1 (constant features are left at 0)."""

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        scale = X.std(axis=0)
        self.scale_ = np.where(scale > 1e-12, scale, 1.0)
        return self

    def transform(self, X):
        return (X - self.mean_) / self.scale_


class _Classifier:
    def _encode(self, y):
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        return codes

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# ----------------------------------------------------------------------------- baselines

class MajorityClass(_Classifier):
    """Always predicts the most common training class (the floor every model must beat)."""

    def fit(self, X, y):
        codes = self._encode(y)
        self.prior_ = np.bincount(codes, minlength=len(self.classes_)) / len(codes)
        return self

    def predict_proba(self, X):
        return np.tile(self.prior_, (len(_as_2d(X)), 1))


class MeanByGroup:
    """Regression baseline: the training mean of the target within each group (e.g. each exercise).

    `group_column` is the index of a column of X holding the group code; None = one global mean.
    """

    def __init__(self, group_column=None):
        self.group_column = group_column

    def fit(self, X, y):
        X, y = _as_2d(X), np.asarray(y, float)
        self.global_ = float(y.mean())
        self.means_ = {}
        if self.group_column is not None:
            for g in np.unique(X[:, self.group_column]):
                self.means_[g] = float(y[X[:, self.group_column] == g].mean())
        return self

    def predict(self, X):
        X = _as_2d(X)
        if self.group_column is None:
            return np.full(len(X), self.global_)
        return np.array([self.means_.get(g, self.global_) for g in X[:, self.group_column]])


# ----------------------------------------------------------------------------- decision tree (CART)

class DecisionTree(_Classifier):
    """CART decision tree. Classification splits minimise Gini impurity; regression splits minimise
    squared error. Each candidate threshold is the midpoint between two neighbouring sorted values.

    max_features: None (all), an int, a float fraction, or "sqrt" (random subset per node, used by forests).
    """

    def __init__(self, task="classification", max_depth=None, min_samples_leaf=1, max_features=None,
                 random_state=None):
        self.task, self.max_depth, self.min_samples_leaf = task, max_depth, min_samples_leaf
        self.max_features, self.random_state = max_features, random_state

    def _n_features_per_split(self, d):
        m = self.max_features
        if m is None:
            return d
        if m == "sqrt":
            return max(1, int(np.sqrt(d)))
        if isinstance(m, float):
            return max(1, int(round(m * d)))
        return min(d, int(m))

    def fit(self, X, y):
        X = _as_2d(X)
        if self.task == "classification":
            y = self._encode(y)
            self.n_classes_ = len(self.classes_)
        else:
            # Regression may have several targets (y of shape n x m); a split then minimises the summed
            # squared error over all targets and each leaf holds the mean of every target.
            y = np.asarray(y, float)
            self.n_outputs_ = 1 if y.ndim == 1 else y.shape[1]
            y = y.reshape(len(y), -1)
        self._rng = np.random.default_rng(self.random_state)
        self.n_features_in_ = X.shape[1]
        self._k = self._n_features_per_split(X.shape[1])
        # Flat arrays, like scikit-learn's tree_: children, split feature/threshold, leaf value.
        self.left_, self.right_, self.feature_, self.threshold_, self.value_ = [], [], [], [], []
        self._grow(X, y, np.arange(len(y)), depth=0)
        for name in ["left_", "right_", "feature_", "threshold_"]:
            setattr(self, name, np.array(getattr(self, name)))
        self.value_ = np.array(self.value_)
        return self

    def _leaf_value(self, y):
        if self.task == "classification":
            return np.bincount(y, minlength=self.n_classes_) / len(y)
        return y.mean(axis=0)

    def _new_node(self, value):
        for name, v in [("left_", -1), ("right_", -1), ("feature_", -1), ("threshold_", np.nan)]:
            getattr(self, name).append(v)
        self.value_.append(value)
        return len(self.value_) - 1

    def _grow(self, X, y, rows, depth):
        node = self._new_node(self._leaf_value(y[rows]))
        if (self.max_depth is not None and depth >= self.max_depth) or len(rows) < 2 * self.min_samples_leaf:
            return node
        split = self._best_split(X[rows], y[rows])
        if split is None:
            return node
        feature, threshold = split
        goes_left = X[rows, feature] <= threshold
        self.feature_[node], self.threshold_[node] = feature, threshold
        self.left_[node] = self._grow(X, y, rows[goes_left], depth + 1)
        self.right_[node] = self._grow(X, y, rows[~goes_left], depth + 1)
        return node

    def _best_split(self, X, y):
        n, leaf = len(y), self.min_samples_leaf
        features = self._rng.permutation(X.shape[1])[:self._k] if self._k < X.shape[1] else range(X.shape[1])
        if self.task == "classification":
            onehot = np.eye(self.n_classes_)[y]
            parent = n * (1 - np.sum((onehot.sum(0) / n) ** 2))
        else:
            parent = np.sum((y - y.mean()) ** 2)
        best_gain, best = 1e-12, None
        for f in features:
            order = np.argsort(X[:, f], kind="stable")
            xs = X[order, f]
            # A split after position i puts rows 0..i on the left; only where the value changes.
            valid = np.flatnonzero(xs[:-1] < xs[1:])
            valid = valid[(valid + 1 >= leaf) & (n - valid - 1 >= leaf)]
            if not len(valid):
                continue
            n_left = valid + 1.0
            n_right = n - n_left
            if self.task == "classification":
                counts = np.cumsum(onehot[order], axis=0)[valid]
                right = onehot.sum(0) - counts
                impurity = (n_left - np.sum(counts ** 2, axis=1) / n_left) + (n_right - np.sum(right ** 2, axis=1) / n_right)
            else:
                ys = y[order]
                s, s2 = np.cumsum(ys, axis=0)[valid], np.cumsum(ys ** 2, axis=0)[valid]
                ts, ts2 = ys.sum(axis=0), (ys ** 2).sum(axis=0)
                impurity = ((s2 - s ** 2 / n_left[:, None]) +
                            ((ts2 - s2) - (ts - s) ** 2 / n_right[:, None])).sum(axis=1)
            i = int(np.argmin(impurity))
            gain = parent - impurity[i]
            if gain > best_gain:
                best_gain, best = gain, (int(f), float((xs[valid[i]] + xs[valid[i] + 1]) / 2))
        return best

    def _leaves(self, X):
        X = _as_2d(X)
        node = np.zeros(len(X), dtype=int)
        active = self.left_[node] >= 0
        while active.any():
            idx = np.flatnonzero(active)
            go_left = X[idx, self.feature_[node[idx]]] <= self.threshold_[node[idx]]
            node[idx] = np.where(go_left, self.left_[node[idx]], self.right_[node[idx]])
            active = self.left_[node] >= 0
        return node

    def predict_proba(self, X):
        return self.value_[self._leaves(X)]

    def predict(self, X):
        if self.task == "classification":
            return super().predict(X)
        values = self.value_[self._leaves(X)]
        return values[:, 0] if self.n_outputs_ == 1 else values

    @property
    def depth_(self):
        depth = np.zeros(len(self.left_), dtype=int)
        for node in range(len(self.left_)):
            for child in (self.left_[node], self.right_[node]):
                if child >= 0:
                    depth[child] = depth[node] + 1
        return int(depth.max())


# ----------------------------------------------------------------------------- random forest

class RandomForest(_Classifier):
    """Bagged CART trees: each tree sees a bootstrap sample of rows and a random subset of features at
    every split. Classification averages the trees' class probabilities; regression averages predictions."""

    def __init__(self, task="classification", n_estimators=100, max_depth=None, min_samples_leaf=1,
                 max_features="sqrt", random_state=0):
        self.task, self.n_estimators, self.max_depth = task, n_estimators, max_depth
        self.min_samples_leaf, self.max_features, self.random_state = min_samples_leaf, max_features, random_state

    def fit(self, X, y):
        X = _as_2d(X)
        rng = np.random.default_rng(self.random_state)
        if self.task == "classification":
            codes = self._encode(y)
        else:
            codes = np.asarray(y, float)
        self.trees_ = []
        for _ in range(self.n_estimators):
            rows = rng.integers(0, len(X), len(X))
            tree = DecisionTree(self.task, self.max_depth, self.min_samples_leaf, self.max_features,
                                random_state=int(rng.integers(2 ** 31)))
            tree.fit(X[rows], codes[rows])
            if self.task == "classification":   # align classes missing from a bootstrap sample
                full = np.zeros((tree.value_.shape[0], len(self.classes_)))
                full[:, tree.classes_.astype(int)] = tree.value_
                tree.value_, tree.classes_ = full, np.arange(len(self.classes_))
            self.trees_.append(tree)
        return self

    def predict_proba(self, X):
        return np.mean([tree.predict_proba(X) for tree in self.trees_], axis=0)

    def predict(self, X):
        if self.task == "classification":
            return super().predict(X)
        return np.mean([tree.predict(X) for tree in self.trees_], axis=0)

    def feature_importances(self, X, y, metric, n_repeats=3, random_state=0):
        """Permutation importance: how much the score drops when one feature is shuffled."""
        X = _as_2d(X)
        rng = np.random.default_rng(random_state)
        base = metric(y, self.predict(X))
        drops = np.zeros(X.shape[1])
        for f in range(X.shape[1]):
            for _ in range(n_repeats):
                shuffled = X.copy()
                shuffled[:, f] = rng.permutation(shuffled[:, f])
                drops[f] += (base - metric(y, self.predict(shuffled))) / n_repeats
        return drops


# ----------------------------------------------------------------------------- linear models

class SoftmaxRegression(_Classifier):
    """Multinomial logistic regression trained by full-batch gradient descent on standardised features.
    Loss = mean cross-entropy + (l2 / 2) * ||W||^2 (the bias is not penalised)."""

    def __init__(self, l2=0.01, learning_rate=0.5, epochs=2000, tol=1e-7):
        self.l2, self.learning_rate, self.epochs, self.tol = l2, learning_rate, epochs, tol

    def fit(self, X, y):
        codes = self._encode(y)
        self.scaler_ = _Standardiser().fit(_as_2d(X))
        Z = self.scaler_.transform(_as_2d(X))
        n, k = len(Z), len(self.classes_)
        target = np.eye(k)[codes]
        self.W_, self.b_ = np.zeros((Z.shape[1], k)), np.zeros(k)
        previous = np.inf
        self.loss_history_ = []                      # training loss at every step (for the loss curve)
        for self.n_iter_ in range(1, self.epochs + 1):
            P = self._softmax(Z @ self.W_ + self.b_)
            loss = -np.mean(np.log(P[np.arange(n), codes] + 1e-15)) + 0.5 * self.l2 * np.sum(self.W_ ** 2)
            self.loss_history_.append(float(loss))
            error = (P - target) / n
            self.W_ -= self.learning_rate * (Z.T @ error + self.l2 * self.W_)
            self.b_ -= self.learning_rate * error.sum(axis=0)
            if previous - loss < self.tol:
                break
            previous = loss
        self.loss_ = loss
        return self

    @staticmethod
    def _softmax(scores):
        scores = scores - scores.max(axis=1, keepdims=True)
        e = np.exp(scores)
        return e / e.sum(axis=1, keepdims=True)

    def predict_proba(self, X):
        return self._softmax(self.scaler_.transform(_as_2d(X)) @ self.W_ + self.b_)


class RidgeRegression:
    """Linear regression with an L2 penalty, solved exactly: w = (Z'Z + alpha I)^-1 Z'y on standardised
    features (the intercept is the training mean and is not penalised)."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.scaler_ = _Standardiser().fit(_as_2d(X))
        Z = self.scaler_.transform(_as_2d(X))
        y = np.asarray(y, float)
        self.intercept_ = y.mean()
        self.coef_ = np.linalg.solve(Z.T @ Z + self.alpha * np.eye(Z.shape[1]), Z.T @ (y - self.intercept_))
        return self

    def predict(self, X):
        return self.scaler_.transform(_as_2d(X)) @ self.coef_ + self.intercept_


class LinearSVM(_Classifier):
    """Linear support vector machine with the hinge loss, one-vs-rest for several classes.

    For each class c, with labels t = +1 (class c) or -1 (any other class), it minimises
        (l2 / 2) * ||w||^2 + mean(max(0, 1 - t * (w.x + b)))
    by full-batch subgradient descent with a decaying step (learning_rate / sqrt(step)) on standardised
    features. The iterate with the lowest objective is kept, because subgradient steps do not always go
    down. The bias is not penalised. Prediction = the class with the largest score w.x + b.
    """

    def __init__(self, l2=0.01, learning_rate=2.0, epochs=5000):
        self.l2, self.learning_rate, self.epochs = l2, learning_rate, epochs

    def fit(self, X, y):
        codes = self._encode(y)
        self.scaler_ = _Standardiser().fit(_as_2d(X))
        Z = self.scaler_.transform(_as_2d(X))
        n, k = Z.shape[0], len(self.classes_)
        T = np.where(np.eye(k)[codes] > 0, 1.0, -1.0)            # n x k targets in {-1, +1}
        W, b = np.zeros((Z.shape[1], k)), np.zeros(k)
        self.W_, self.b_, best = W.copy(), b.copy(), np.full(k, np.inf)
        self.loss_history_ = []                      # summed one-vs-rest objective at every step
        for step in range(1, self.epochs + 1):
            margin = T * (Z @ W + b)
            objective = 0.5 * self.l2 * np.sum(W ** 2, axis=0) + np.mean(np.maximum(0, 1 - margin), axis=0)
            self.loss_history_.append(float(objective.sum()))
            better = objective < best
            self.W_[:, better], self.b_[better], best[better] = W[:, better], b[better], objective[better]
            active = (margin < 1) * T                               # only points inside the margin push
            grad_W = self.l2 * W - Z.T @ active / n
            grad_b = -active.sum(axis=0) / n
            rate = self.learning_rate / np.sqrt(step)
            W, b = W - rate * grad_W, b - rate * grad_b
        self.objective_ = best
        return self

    def decision_function(self, X):
        return self.scaler_.transform(_as_2d(X)) @ self.W_ + self.b_

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


# ----------------------------------------------------------------------------- dimensionality reduction

class PCA:
    """Principal component analysis via the singular value decomposition.

    Features are centred (and, by default, scaled to unit variance, because our features have very
    different units). With Z = U S V^T, the principal directions are the rows of V^T and the variance
    explained by component i is S_i^2 / sum(S^2). n_components: an int, or a float in (0, 1) meaning
    "keep enough components to explain this share of the variance".
    """

    def __init__(self, n_components=None, scale=True):
        self.n_components, self.scale = n_components, scale

    def fit(self, X):
        X = _as_2d(X)
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0) if self.scale else np.ones(X.shape[1])
        self.scale_ = np.where(sd > 1e-12, sd, 1.0)
        _, S, Vt = np.linalg.svd((X - self.mean_) / self.scale_, full_matrices=False)
        ratio = S ** 2 / np.sum(S ** 2)
        k = self.n_components
        if k is None:
            k = len(S)
        elif isinstance(k, float) and 0 < k < 1:
            k = int(np.searchsorted(np.cumsum(ratio), k) + 1)
        # Sign convention (as scikit-learn): the largest-magnitude loading of each component is positive.
        signs = np.sign(Vt[np.arange(len(Vt)), np.argmax(np.abs(Vt), axis=1)])
        self.components_ = (Vt * signs[:, None])[:k]
        self.explained_variance_ratio_ = ratio[:k]
        self.n_components_ = k
        return self

    def transform(self, X):
        return ((_as_2d(X) - self.mean_) / self.scale_) @ self.components_.T

    def inverse_transform(self, Z):
        return (np.asarray(Z) @ self.components_) * self.scale_ + self.mean_


class WithPCA(_Classifier):
    """PCA fitted on the training rows only, then any model on the component scores."""

    def __init__(self, model, n_components=0.95):
        self.model, self.n_components = model, n_components

    def fit(self, X, y):
        self.pca_ = PCA(self.n_components).fit(X)
        self.model.fit(self.pca_.transform(X), y)
        self.classes_ = getattr(self.model, "classes_", None)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self.pca_.transform(X))

    def predict(self, X):
        return self.model.predict(self.pca_.transform(X))


def normalise_within_session(X, sessions):
    """Feature engineering: z-score every feature within its own recording session.

    Each person (and each fitting of the brace) shifts the textile features in their own way; scaling
    within the session removes that personal offset and keeps how reps differ from each other. It needs no
    labels and no other sessions, so the app can do the same on one uploaded session. It assumes a session
    contains a mix of movements (true for our protocol); a session of a single exercise would lose its
    signal. A feature that is constant within a session becomes 0."""
    X = _as_2d(X).copy()
    sessions = np.asarray(sessions)
    for s in np.unique(sessions):
        rows = sessions == s
        mean, sd = X[rows].mean(axis=0), X[rows].std(axis=0)
        X[rows] = (X[rows] - mean) / np.where(sd > 1e-12, sd, 1.0)
    return X


# ----------------------------------------------------------------------------- clustering and mixture models

class KMeans:
    """k-means clustering with k-means++ starting centres. Used here to start the mixture model."""

    def __init__(self, k=3, n_iter=100, random_state=0):
        self.k, self.n_iter, self.random_state = k, n_iter, random_state

    def fit(self, X):
        X = _as_2d(X)
        rng = np.random.default_rng(self.random_state)
        centres = [X[rng.integers(len(X))]]
        for _ in range(1, self.k):                      # k-means++: far-away points are likelier next centres
            d2 = np.min(((X[:, None, :] - np.array(centres)[None]) ** 2).sum(axis=2), axis=1)
            centres.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        self.centres_ = np.array(centres)
        for _ in range(self.n_iter):
            self.labels_ = self.predict(X)
            new = np.array([X[self.labels_ == j].mean(axis=0) if np.any(self.labels_ == j) else self.centres_[j]
                            for j in range(self.k)])
            if np.allclose(new, self.centres_):
                break
            self.centres_ = new
        self.inertia_ = float(((X - self.centres_[self.labels_]) ** 2).sum())
        return self

    def predict(self, X):
        return np.argmin(((_as_2d(X)[:, None, :] - self.centres_[None]) ** 2).sum(axis=2), axis=1)


class GaussianMixture:
    """Gaussian mixture model with full covariances, fitted by the EM algorithm.

    E-step: responsibility r_ij = pi_j N(x_i | mu_j, S_j) / sum_l pi_l N(x_i | mu_l, S_l), in log space.
    M-step: pi_j = mean_i r_ij; mu_j = weighted mean; S_j = weighted covariance + reg_covar * I.
    Stops when the mean log-likelihood improves by less than tol. Features are standardised first.
    """

    def __init__(self, n_components=3, n_iter=200, tol=1e-4, reg_covar=1e-4, random_state=0):
        self.n_components, self.n_iter, self.tol = n_components, n_iter, tol
        self.reg_covar, self.random_state = reg_covar, random_state

    def _component_log_density(self, Z):
        out = np.empty((len(Z), self.n_components))
        d = Z.shape[1]
        for j in range(self.n_components):
            L = np.linalg.cholesky(self.covariances_[j])
            solved = np.linalg.solve(L, (Z - self.means_[j]).T)          # Mahalanobis distance via Cholesky
            out[:, j] = (-0.5 * np.sum(solved ** 2, axis=0) - np.sum(np.log(np.diag(L)))
                         - 0.5 * d * np.log(2 * np.pi) + np.log(self.weights_[j]))
        return out

    @staticmethod
    def _logsumexp(a):
        top = a.max(axis=1, keepdims=True)
        return (top + np.log(np.exp(a - top).sum(axis=1, keepdims=True)))[:, 0]

    def fit(self, X):
        self.scaler_ = _Standardiser().fit(_as_2d(X))
        Z = self.scaler_.transform(_as_2d(X))
        n, d = Z.shape
        labels = KMeans(self.n_components, random_state=self.random_state).fit(Z).labels_
        R = np.eye(self.n_components)[labels]                            # start from the k-means clusters
        previous = -np.inf
        self.log_likelihood_history_ = []
        for self.n_iter_ in range(1, self.n_iter + 1):
            # M-step
            nk = R.sum(axis=0) + 1e-10
            self.weights_ = nk / n
            self.means_ = (R.T @ Z) / nk[:, None]
            self.covariances_ = np.array([((R[:, j, None] * (Z - self.means_[j])).T @ (Z - self.means_[j])) / nk[j]
                                          + self.reg_covar * np.eye(d) for j in range(self.n_components)])
            # E-step
            log_dens = self._component_log_density(Z)
            total = self._logsumexp(log_dens)
            R = np.exp(log_dens - total[:, None])
            mean_ll = float(total.mean())
            self.log_likelihood_history_.append(mean_ll)
            if mean_ll - previous < self.tol:
                break
            previous = mean_ll
        self.n_samples_, self.n_features_ = n, d
        return self

    def score_samples(self, X):
        """Log-likelihood of every row under the fitted mixture (higher = more typical)."""
        return self._logsumexp(self._component_log_density(self.scaler_.transform(_as_2d(X))))

    def bic(self, X):
        """Bayesian information criterion: -2 log L + (number of parameters) log n. Lower is better."""
        k, d = self.n_components, self.n_features_
        n_params = (k - 1) + k * d + k * d * (d + 1) / 2
        return float(-2 * self.score_samples(X).sum() + n_params * np.log(len(_as_2d(X))))


class UnfamiliarRepDetector:
    """Flags reps that do not look like the training data, so the system can say "not sure" instead of guessing.

    With `groups` (e.g. donor groups), the number of mixture components is chosen by cross-validation: fit
    without one group, score that group, and keep the k with the highest mean held-out log-likelihood. The
    threshold is the `percentile`-th lowest of those held-out scores, i.e. calibrated on how unusual a NEW
    person looks. (BIC on the training rows tends to pick many components that memorise the training people,
    so then almost every new person looks unfamiliar.) Without `groups`, BIC on the training rows is used.
    `bic_` and `cv_log_likelihood_` keep the scores of every candidate for the report."""

    def __init__(self, components=(1, 2, 3, 4), percentile=1.0, reg_covar=1e-2, random_state=0):
        self.components, self.percentile = components, percentile
        self.reg_covar, self.random_state = reg_covar, random_state

    def _gmm(self, k):
        return GaussianMixture(n_components=k, reg_covar=self.reg_covar, random_state=self.random_state)

    def fit(self, X, groups=None):
        X = _as_2d(X)
        self.bic_, self.cv_log_likelihood_, held_out = {}, {}, {}
        for k in self.components:
            self.bic_[k] = self._gmm(k).fit(X).bic(X)
            if groups is not None:
                groups = np.asarray(groups)
                scores = np.concatenate([self._gmm(k).fit(X[groups != g]).score_samples(X[groups == g])
                                         for g in np.unique(groups)])
                self.cv_log_likelihood_[k], held_out[k] = float(scores.mean()), scores
        if groups is not None:
            k = max(self.cv_log_likelihood_, key=self.cv_log_likelihood_.get)
        else:
            k = min(self.bic_, key=self.bic_.get)
        self.gmm_ = self._gmm(k).fit(X)
        reference = held_out[k] if groups is not None else self.gmm_.score_samples(X)
        self.threshold_ = float(np.percentile(reference, self.percentile))
        return self

    def score(self, X):
        return self.gmm_.score_samples(X)

    def is_unfamiliar(self, X):
        return self.score(X) < self.threshold_


# ----------------------------------------------------------------------------- probabilistic / distance models

class GaussianNaiveBayes(_Classifier):
    """Each feature is modelled as an independent normal distribution per class.
    var_smoothing adds a small fraction of the largest feature variance, as scikit-learn does."""

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        X, codes = _as_2d(X), self._encode(y)
        epsilon = self.var_smoothing * X.var(axis=0).max()
        self.mean_ = np.array([X[codes == c].mean(axis=0) for c in range(len(self.classes_))])
        self.var_ = np.array([X[codes == c].var(axis=0) for c in range(len(self.classes_))]) + epsilon
        self.log_prior_ = np.log(np.bincount(codes) / len(codes))
        return self

    def _joint_log_likelihood(self, X):
        X = _as_2d(X)
        return np.stack([self.log_prior_[c] - 0.5 * np.sum(np.log(2 * np.pi * self.var_[c]))
                         - 0.5 * np.sum((X - self.mean_[c]) ** 2 / self.var_[c], axis=1)
                         for c in range(len(self.classes_))], axis=1)

    def predict_proba(self, X):
        jll = self._joint_log_likelihood(X)
        jll -= jll.max(axis=1, keepdims=True)
        p = np.exp(jll)
        return p / p.sum(axis=1, keepdims=True)


class KNearestNeighbours(_Classifier):
    """Majority vote of the k closest training rows (Euclidean distance on standardised features)."""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.scaler_ = _Standardiser().fit(_as_2d(X))
        self.Z_, self.codes_ = self.scaler_.transform(_as_2d(X)), self._encode(y)
        return self

    def predict_proba(self, X, chunk=2000):
        Z = self.scaler_.transform(_as_2d(X))
        out = np.zeros((len(Z), len(self.classes_)))
        for start in range(0, len(Z), chunk):
            part = Z[start:start + chunk]
            d = (part ** 2).sum(1)[:, None] - 2 * part @ self.Z_.T + (self.Z_ ** 2).sum(1)[None, :]
            nearest = np.argsort(d, axis=1, kind="stable")[:, :self.k]
            for c in range(len(self.classes_)):
                out[start:start + chunk, c] = np.mean(self.codes_[nearest] == c, axis=1)
        return out


# ----------------------------------------------------------------------------- metrics

def confusion_matrix(y_true, y_pred, labels):
    index = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        matrix[index[t], index[p]] += 1
    return matrix


def classification_report(y_true, y_pred, labels):
    """Accuracy plus precision, recall and F1 for every class and their macro average.
    A class that is never predicted gets precision 0 (not undefined), as with zero_division=0."""
    m = confusion_matrix(y_true, y_pred, labels)
    tp = np.diag(m).astype(float)
    predicted, actual = m.sum(axis=0), m.sum(axis=1)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    report = {"accuracy": float(tp.sum() / m.sum()), "macro_precision": float(precision.mean()),
              "macro_recall": float(recall.mean()), "macro_f1": float(f1.mean()), "support": int(m.sum())}
    for i, label in enumerate(labels):
        report[f"{label}_precision"], report[f"{label}_recall"], report[f"{label}_f1"] = precision[i], recall[i], f1[i]
    return report


def macro_f1(y_true, y_pred, labels=None):
    labels = list(np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))) if labels is None else labels
    return classification_report(y_true, y_pred, labels)["macro_f1"]


def bootstrap_interval(y_true, y_pred, groups, metric, n_boot=1000, level=0.95, random_state=0):
    """Confidence interval for any score by resampling whole sessions (groups) with replacement.

    Reps from one session are alike, so resampling single reps would make the interval too narrow.
    Returns (low, high) percentiles of the score over n_boot resamples."""
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups)
    rng = np.random.default_rng(random_state)
    names = np.unique(groups)
    rows_of = {g: np.flatnonzero(groups == g) for g in names}
    scores = []
    for _ in range(n_boot):
        rows = np.concatenate([rows_of[g] for g in rng.choice(names, len(names), replace=True)])
        scores.append(metric(y_true[rows], y_pred[rows]))
    tail = (1 - level) / 2 * 100
    return float(np.percentile(scores, tail)), float(np.percentile(scores, 100 - tail))


def regression_report(y_true, y_pred):
    error = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2))),
            "bias": float(np.mean(error)), "n": int(len(error))}
