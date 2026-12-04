import numpy as np
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

BASELINES = ("pca", "gmm", "isolation_forest", "kmeans")
PCA_VARIANCE = 0.90
GMM_COMPONENTS = (1, 2, 4, 6, 8)
KMEANS_CLUSTERS = range(2, 11)
MIN_CONTEXT_SIZE = 50


def finite(scores):
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite anomaly scores.")
    return scores


def fit_baseline(name, train, seed=42):
    scaler = StandardScaler().fit(train)
    x = scaler.transform(train)
    if name == "pca":
        cumulative = np.cumsum(PCA(random_state=seed).fit(x).explained_variance_ratio_)
        n_components = min(int(np.searchsorted(cumulative, PCA_VARIANCE) + 1), x.shape[1] - 1)
        model = PCA(n_components=n_components, random_state=seed).fit(x)
        score = lambda z: ((z - model.inverse_transform(model.transform(z))) ** 2).sum(axis=1)
        info = {"n_components": n_components, "explained_variance": float(model.explained_variance_ratio_.sum())}
    elif name == "gmm":
        candidates = [k for k in GMM_COMPONENTS if k < len(x) // 10] or [1]
        fits = [GaussianMixture(k, covariance_type="full", reg_covar=1e-3, n_init=2, random_state=seed).fit(x) for k in candidates]
        bic = [model.bic(x) for model in fits]
        model = fits[int(np.argmin(bic))]
        score = lambda z: -model.score_samples(z)
        info = {"n_components": model.n_components, "bic": dict(zip(map(str, candidates), map(float, bic)))}
    elif name == "isolation_forest":
        model = IsolationForest(n_estimators=300, max_samples=min(256, len(x)), random_state=seed, n_jobs=-1).fit(x)
        score = lambda z: -model.score_samples(z)
        info = {"n_estimators": 300, "max_samples": min(256, len(x))}
    elif name == "kmeans":
        sample = x[np.random.default_rng(seed).choice(len(x), min(len(x), 3000), replace=False)]
        fits = {k: KMeans(k, n_init=10, random_state=seed).fit(x) for k in KMEANS_CLUSTERS if k < len(np.unique(sample, axis=0))}
        silhouettes = {k: float(silhouette_score(sample, model.predict(sample))) for k, model in fits.items()}
        n_clusters = max(silhouettes, key=silhouettes.get)
        model = fits[n_clusters]
        score = lambda z: model.transform(z).min(axis=1)
        info = {"n_clusters": n_clusters, "silhouette": {str(k): value for k, value in silhouettes.items()}}
    else:
        raise ValueError(name)
    return lambda features: finite(score(scaler.transform(features))), info


def fit_embedding_scorer(train_embeddings, validation_embeddings):
    covariance = LedoitWolf().fit(train_embeddings)
    raw = lambda embeddings: np.log(covariance.mahalanobis(embeddings) + 1e-12)
    reference = raw(validation_embeddings)
    mean, scale = reference.mean(), reference.std() + 1e-12
    return lambda embeddings: finite((raw(embeddings) - mean) / scale), float(covariance.shrinkage_)


def context_scores(train_embeddings, train_contexts, validation_embeddings, validation_contexts, embeddings, contexts):
    train_contexts, validation_contexts, contexts = map(np.asarray, (train_contexts, validation_contexts, contexts))
    global_scorer, _ = fit_embedding_scorer(train_embeddings, validation_embeddings)
    scores, info = global_scorer(embeddings), {}
    for context in sorted(set(contexts)):
        train_rows, validation_rows, rows = train_contexts == context, validation_contexts == context, contexts == context
        if train_rows.sum() < MIN_CONTEXT_SIZE or validation_rows.sum() < MIN_CONTEXT_SIZE // 5:
            info[str(context)] = {"n_train": int(train_rows.sum()), "fallback": "global"}
            continue
        scorer, shrinkage = fit_embedding_scorer(train_embeddings[train_rows], validation_embeddings[validation_rows])
        scores[rows] = scorer(embeddings[rows])
        info[str(context)] = {"n_train": int(train_rows.sum()), "ledoit_wolf_shrinkage": shrinkage}
    return scores, info


def evaluate(labels, scores, threshold):
    y = np.asarray(labels, dtype=int)
    s = finite(scores)
    flagged = s >= threshold
    tp, fp = int((flagged & (y == 1)).sum()), int((flagged & (y == 0)).sum())
    fn, tn = int((~flagged & (y == 1)).sum()), int((~flagged & (y == 0)).sum())
    both_classes = 0 < y.sum() < len(y)
    return {
        "n": int(len(y)),
        "n_failures": int(y.sum()),
        "failure_prevalence": float(y.mean()) if len(y) else None,
        "average_precision": float(average_precision_score(y, s)) if both_classes else None,
        "auroc": float(roc_auc_score(y, s)) if both_classes else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "flagged_rate": float(flagged.mean()) if len(y) else None,
        "threshold": float(threshold),
    }


def grouped_bootstrap(labels, groups, score_sets, reference, n_resamples=1000, seed=42):
    labels = np.asarray(labels, dtype=int)
    groups = np.asarray(groups)
    members = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    rng = np.random.default_rng(seed)
    draws = {name: {"average_precision": [], "auroc": [], "ap_minus_reference": []} for name in score_sets}
    for _ in range(n_resamples):
        rows = np.concatenate([members[index] for index in rng.integers(len(members), size=len(members))])
        y = labels[rows]
        if y.min() == y.max():
            continue
        reference_ap = average_precision_score(y, reference[rows])
        for name, scores in score_sets.items():
            ap = average_precision_score(y, scores[rows])
            draws[name]["average_precision"].append(ap)
            draws[name]["auroc"].append(roc_auc_score(y, scores[rows]))
            draws[name]["ap_minus_reference"].append(ap - reference_ap)
    return {
        name: {f"{metric}_ci": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if values else None for metric, values in metrics.items()}
        | {"ap_minus_reference_mean": float(np.mean(metrics["ap_minus_reference"])) if metrics["ap_minus_reference"] else None, "valid_resamples": len(metrics["auroc"])}
        for name, metrics in draws.items()
    }
