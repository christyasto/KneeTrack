"""Our from-scratch NumPy models must agree with their scikit-learn twins (the reference layer)."""
import numpy as np
import pytest
from sklearn import metrics as skm
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from kneeml import scratch


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=900, n_features=10, n_informative=6, n_classes=3, random_state=0)
    labels = np.array(["a", "b", "c"])[y]
    return X[:600], labels[:600], X[600:], labels[600:]


@pytest.fixture(scope="module")
def reg_data():
    X, y = make_regression(n_samples=600, n_features=8, n_informative=5, noise=10, random_state=0)
    return X[:400], y[:400], X[400:], y[400:]


def test_metrics_match_sklearn(data):
    rng = np.random.default_rng(1)
    y = data[1]
    pred = np.where(rng.random(len(y)) < 0.3, rng.choice(["a", "b", "c"], len(y)), y)
    labels = ["a", "b", "c"]
    report = scratch.classification_report(y, pred, labels)
    assert report["accuracy"] == pytest.approx(skm.accuracy_score(y, pred))
    assert report["macro_f1"] == pytest.approx(skm.f1_score(y, pred, average="macro"))
    assert report["macro_precision"] == pytest.approx(skm.precision_score(y, pred, average="macro"))
    assert report["macro_recall"] == pytest.approx(skm.recall_score(y, pred, average="macro"))
    assert (scratch.confusion_matrix(y, pred, labels) == skm.confusion_matrix(y, pred, labels=labels)).all()
    # A class that is never predicted: precision 0, as sklearn with zero_division=0.
    never = scratch.classification_report(["a", "b", "c"], ["a", "a", "a"], labels)
    assert never["macro_f1"] == pytest.approx(skm.f1_score(["a", "b", "c"], ["a", "a", "a"], average="macro", zero_division=0))
    t, p = np.array([1.0, 2.0, 4.0]), np.array([2.0, 2.0, 1.0])
    r = scratch.regression_report(t, p)
    assert r["mae"] == pytest.approx(skm.mean_absolute_error(t, p)) and r["rmse"] == pytest.approx(skm.root_mean_squared_error(t, p))


def test_decision_tree_is_identical_to_sklearn(data):
    Xtr, ytr, Xte, _ = data
    for depth, leaf in [(3, 1), (6, 5)]:
        ours = scratch.DecisionTree(max_depth=depth, min_samples_leaf=leaf).fit(Xtr, ytr)
        ref = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(Xtr, ytr)
        # Same greedy Gini CART: same tree size and identical predictions. (In a few tiny nodes two
        # features give exactly the same gain; the trees may pick different ones without changing results.)
        assert len(ours.value_) == ref.tree_.node_count
        assert ours.feature_[0] == ref.tree_.feature[0] and np.isclose(ours.threshold_[0], ref.tree_.threshold[0])
        assert (ours.predict(Xte) == ref.predict(Xte)).all()
        assert ours.depth_ == ref.get_depth()
    # Fully grown trees meet ties between equally good splits deep down; sklearn breaks them in random
    # feature order, so only the overall result is compared.
    ours = scratch.DecisionTree().fit(Xtr, ytr)
    ref = DecisionTreeClassifier(random_state=0).fit(Xtr, ytr)
    assert abs(np.mean(ours.predict(Xte) == data[3]) - np.mean(ref.predict(Xte) == data[3])) < 0.04


def test_regression_tree_is_identical_to_sklearn(reg_data):
    Xtr, ytr, Xte, _ = reg_data
    ours = scratch.DecisionTree(task="regression", max_depth=5, min_samples_leaf=3).fit(Xtr, ytr)
    ref = DecisionTreeRegressor(max_depth=5, min_samples_leaf=3, random_state=0).fit(Xtr, ytr)
    assert np.allclose(ours.predict(Xte), ref.predict(Xte))


def test_random_forest_matches_sklearn_quality(data, reg_data):
    Xtr, ytr, Xte, yte = data
    ours = scratch.RandomForest(n_estimators=60, random_state=0).fit(Xtr, ytr)
    ref = RandomForestClassifier(n_estimators=60, random_state=0).fit(Xtr, ytr)
    assert abs(skm.accuracy_score(yte, ours.predict(Xte)) - skm.accuracy_score(yte, ref.predict(Xte))) < 0.04
    assert np.allclose(ours.predict_proba(Xte).sum(axis=1), 1)
    Xtr, ytr, Xte, yte = reg_data
    ours = scratch.RandomForest(task="regression", n_estimators=60, max_features=1.0).fit(Xtr, ytr)
    ref = RandomForestRegressor(n_estimators=60, random_state=0).fit(Xtr, ytr)
    ours_mae = skm.mean_absolute_error(yte, ours.predict(Xte))
    assert ours_mae < 1.15 * skm.mean_absolute_error(yte, ref.predict(Xte))


def test_softmax_matches_logistic_regression(data):
    Xtr, ytr, Xte, _ = data
    ours = scratch.SoftmaxRegression(l2=0.01, epochs=5000).fit(Xtr, ytr)
    # sklearn's C is 1 / (n * l2) for the same mean-loss penalty.
    ref = make_pipeline(StandardScaler(), LogisticRegression(C=1 / (len(Xtr) * 0.01), max_iter=5000)).fit(Xtr, ytr)
    assert np.mean(ours.predict(Xte) == ref.predict(Xte)) > 0.97
    assert np.abs(ours.predict_proba(Xte) - ref.predict_proba(Xte)).max() < 0.05


def test_naive_bayes_and_knn_match_sklearn(data):
    Xtr, ytr, Xte, _ = data
    ours = scratch.GaussianNaiveBayes().fit(Xtr, ytr)
    ref = GaussianNB().fit(Xtr, ytr)
    assert np.allclose(ours.predict_proba(Xte), ref.predict_proba(Xte), atol=1e-8)
    ours = scratch.KNearestNeighbours(k=7).fit(Xtr, ytr)
    ref = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)).fit(Xtr, ytr)
    assert np.mean(ours.predict(Xte) == ref.predict(Xte)) > 0.98


def test_ridge_and_baselines(reg_data, data):
    Xtr, ytr, Xte, _ = reg_data
    ours = scratch.RidgeRegression(alpha=5.0).fit(Xtr, ytr)
    ref = make_pipeline(StandardScaler(), Ridge(alpha=5.0)).fit(Xtr, ytr)
    assert np.allclose(ours.predict(Xte), ref.predict(Xte))
    groups = np.array([[0], [0], [1], [1]])
    baseline = scratch.MeanByGroup(group_column=0).fit(groups, [1.0, 3.0, 10.0, 20.0])
    assert list(baseline.predict([[0], [1], [2]])) == [2.0, 15.0, 8.5]
    Xtr, ytr, Xte, _ = data
    majority = scratch.MajorityClass().fit(Xtr, ytr)
    assert set(majority.predict(Xte)) == {max(set(ytr), key=list(ytr).count)}


def test_permutation_importance_finds_the_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = np.where(X[:, 1] > 0, "up", "down")
    forest = scratch.RandomForest(n_estimators=20, max_features=None).fit(X, y)
    drops = forest.feature_importances(X, y, lambda t, p: np.mean(t == p))
    assert np.argmax(drops) == 1 and drops[1] > 0.3


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_linear_svm_matches_sklearn(data):
    from sklearn.svm import LinearSVC
    Xtr, ytr, Xte, yte = data
    l2 = 0.01
    ours = scratch.LinearSVM(l2=l2, epochs=2000).fit(Xtr, ytr)
    # Same objective: C * sum(hinge) + ||w||^2 / 2  ==  n * C * [mean(hinge) + (1 / (2 n C)) ||w||^2]
    twin = make_pipeline(StandardScaler(), LinearSVC(C=1 / (len(Xtr) * l2), loss="hinge", dual=True,
                                                     max_iter=100000, intercept_scaling=100, random_state=0)).fit(Xtr, ytr)
    agree = np.mean(ours.predict(Xte) == twin.predict(Xte))
    assert agree > 0.95
    assert skm.accuracy_score(yte, ours.predict(Xte)) == pytest.approx(skm.accuracy_score(yte, twin.predict(Xte)), abs=0.03)
    # our optimiser should reach (almost) the twin's objective on every one-vs-rest problem
    svc = twin[-1]
    Z = twin[0].transform(Xtr)
    T = np.where(np.eye(3)[np.unique(ytr, return_inverse=True)[1]] > 0, 1.0, -1.0)
    theirs = 0.5 * l2 * np.sum(svc.coef_.T ** 2, axis=0) + np.mean(np.maximum(0, 1 - T * (Z @ svc.coef_.T + svc.intercept_)), axis=0)
    assert np.all(ours.objective_ <= theirs * 1.02 + 1e-3)


def test_pca_matches_sklearn():
    from sklearn.decomposition import PCA as SkPCA
    X, _ = make_classification(n_samples=300, n_features=8, random_state=2)
    ours = scratch.PCA(n_components=4).fit(X)
    Xs = StandardScaler().fit_transform(X)
    theirs = SkPCA(n_components=4).fit(Xs)
    assert np.allclose(ours.explained_variance_ratio_, theirs.explained_variance_ratio_)
    # components agree up to sign
    for a, b in zip(ours.components_, theirs.components_):
        assert np.allclose(np.abs(a @ b), 1, atol=1e-6)
    assert scratch.PCA(n_components=0.9).fit(X).explained_variance_ratio_.sum() >= 0.9
    full = scratch.PCA().fit(X)
    assert np.allclose(full.inverse_transform(full.transform(X)), X)


def test_with_pca_and_session_normalisation(data):
    Xtr, ytr, Xte, yte = data
    model = scratch.WithPCA(scratch.GaussianNaiveBayes(), n_components=0.95).fit(Xtr, ytr)
    assert skm.accuracy_score(yte, model.predict(Xte)) > 0.6
    sessions = np.repeat(np.arange(6), 100)
    shifted = Xtr + sessions[:, None] * 5.0                  # a per-session offset ...
    Z = scratch.normalise_within_session(shifted, sessions)
    assert np.allclose(Z, scratch.normalise_within_session(Xtr, sessions))   # ... is removed completely
    assert np.allclose(Z[sessions == 0].mean(axis=0), 0) and np.allclose(Z[sessions == 0].std(axis=0), 1)


def test_bootstrap_interval_contains_the_score():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    pred = np.where(rng.random(500) < 0.8, y, 1 - y)
    groups = np.repeat(np.arange(50), 10)
    low, high = scratch.bootstrap_interval(y, pred, groups, lambda a, b: np.mean(a == b), n_boot=300)
    assert low < np.mean(y == pred) < high and high - low < 0.2


def test_loss_histories_go_down(data):
    Xtr, ytr, _, _ = data
    soft = scratch.SoftmaxRegression(l2=1e-3).fit(Xtr, ytr)
    assert soft.loss_history_[-1] < soft.loss_history_[0] and len(soft.loss_history_) == soft.n_iter_
    svm = scratch.LinearSVM(l2=1e-2, epochs=300).fit(Xtr, ytr)
    assert min(svm.loss_history_) < svm.loss_history_[0] and len(svm.loss_history_) == 300


def test_kmeans_and_gaussian_mixture_match_sklearn():
    from sklearn.cluster import KMeans as SkKMeans
    from sklearn.datasets import make_blobs
    from sklearn.mixture import GaussianMixture as SkGMM
    X, truth = make_blobs(n_samples=600, centers=3, n_features=4, cluster_std=[1.0, 2.0, 0.5], random_state=3)
    km = scratch.KMeans(3).fit(X)
    sk = SkKMeans(3, n_init=10, random_state=0).fit(X)
    assert km.inertia_ == pytest.approx(sk.inertia_, rel=1e-3)
    ours = scratch.GaussianMixture(3, tol=1e-8).fit(X)
    Z = StandardScaler().fit_transform(X)
    theirs = SkGMM(3, covariance_type="full", reg_covar=1e-4, tol=1e-8, n_init=5, random_state=0).fit(Z)
    # same mean log-likelihood on the standardised data (ours reports it in the same space)
    assert ours.log_likelihood_history_[-1] == pytest.approx(theirs.score(Z), abs=1e-3)
    assert np.all(np.diff(ours.log_likelihood_history_) > -1e-9)            # EM never decreases the likelihood
    assert ours.bic(X) < scratch.GaussianMixture(1).fit(X).bic(X)           # 3 clusters beat 1 on BIC


def test_unfamiliar_rep_detector_flags_outliers():
    rng = np.random.default_rng(0)
    normal = rng.normal(size=(2000, 5))
    detector = scratch.UnfamiliarRepDetector(components=(1, 2, 3), percentile=1.0).fit(normal)
    assert np.mean(detector.is_unfamiliar(rng.normal(size=(2000, 5)))) < 0.03     # new normal data: ~1% flagged
    assert np.mean(detector.is_unfamiliar(rng.normal(size=(500, 5)) + 4)) > 0.95  # shifted data: almost all flagged
    # with groups: k chosen by held-out log-likelihood, threshold calibrated on held-out groups
    grouped = scratch.UnfamiliarRepDetector(components=(1, 2), percentile=1.0).fit(normal, groups=np.repeat(np.arange(4), 500))
    assert set(grouped.cv_log_likelihood_) == {1, 2} and grouped.gmm_.n_components in (1, 2)
    assert np.mean(grouped.is_unfamiliar(rng.normal(size=(2000, 5)))) < 0.03
