"""Random Forest trust model, plain Python (standard library only).

A node's recent behaviour is summarised as a feature vector (FEATURES below). The forest gives the probability
that the node is compromised; the node's trust is 1 minus that probability.

    model = train(X, y, n_trees=60, max_depth=10, seed=1)
    p = predict(model, x)                    # probability of 'compromised' for one feature vector
    save(model, path) / load(path)
    average_precision(y, scores)             # PR-AUC (average precision)
"""
import json
import math
import random

FEATURES = ["fail_last10", "fail_last50", "wrong_last50", "drop_last50", "switches_last50", "longest_fail_run",
            "fail_rate_last_hour", "time_since_fail", "ewma"]


def _bins(values, n_bins):
    """Candidate thresholds: up to n_bins quantile cut points of one feature."""
    v = sorted(set(values))
    if len(v) <= n_bins:
        return [(a + b) / 2.0 for a, b in zip(v, v[1:])]
    s = sorted(values)
    cuts = sorted({s[int(len(s) * k / n_bins)] for k in range(1, n_bins)})
    return cuts


def _gini(pos, tot):
    if tot == 0:
        return 0.0
    p = pos / tot
    return 2.0 * p * (1.0 - p)


def _build(X, y, idx, cuts, depth, max_depth, min_leaf, mtry, rng):
    pos = sum(y[i] for i in idx)
    n = len(idx)
    if depth >= max_depth or n < 2 * min_leaf or pos == 0 or pos == n:
        return pos / n
    best = None
    parent = _gini(pos, n) * n
    for f in rng.sample(range(len(cuts)), mtry):
        cf = cuts[f]
        if not cf:
            continue
        k = len(cf)
        cnt, cpos = [0] * (k + 1), [0] * (k + 1)
        for i in idx:                                   # histogram of this feature over the node's rows
            v = X[i][f]
            lo, hi = 0, k
            while lo < hi:                              # bin = number of cut points <= v
                mid = (lo + hi) // 2
                if cf[mid] <= v:
                    lo = mid + 1
                else:
                    hi = mid
            cnt[lo] += 1
            cpos[lo] += y[i]
        ln = lp = 0
        for b in range(k):                              # split: value < cf[b] goes left
            ln += cnt[b]
            lp += cpos[b]
            rn, rp = n - ln, pos - lp
            if ln < min_leaf or rn < min_leaf:
                continue
            g = _gini(lp, ln) * ln + _gini(rp, rn) * rn
            if best is None or g < best[0]:
                best = (g, f, cf[b])
    if best is None or best[0] >= parent - 1e-12:
        return pos / n
    _, f, thr = best
    left = [i for i in idx if X[i][f] < thr]
    right = [i for i in idx if X[i][f] >= thr]
    return [f, thr, _build(X, y, left, cuts, depth + 1, max_depth, min_leaf, mtry, rng),
            _build(X, y, right, cuts, depth + 1, max_depth, min_leaf, mtry, rng)]


def train(X, y, n_trees=60, max_depth=10, min_leaf=5, mtry=None, n_bins=32, seed=1):
    """Bootstrap samples, a random subset of features at every split (Gini), quantile thresholds."""
    rng = random.Random(seed)
    nf = len(X[0])
    mtry = mtry or max(1, int(round(math.sqrt(nf))))
    cuts = [_bins([x[f] for x in X], n_bins) for f in range(nf)]
    trees = []
    n = len(X)
    for _ in range(n_trees):
        idx = [rng.randrange(n) for _ in range(n)]
        trees.append(_build(X, y, idx, cuts, 0, max_depth, min_leaf, mtry, rng))
    return {"features": FEATURES[:nf], "n_trees": n_trees, "max_depth": max_depth, "min_leaf": min_leaf,
            "mtry": mtry, "trees": trees}


def _tree_predict(t, x):
    while isinstance(t, list):
        t = t[2] if x[t[0]] < t[1] else t[3]
    return t


def predict(model, x):
    trees = model["trees"]
    return sum(_tree_predict(t, x) for t in trees) / len(trees)


def importance(model):
    """How often each feature is used for a split (a simple importance measure)."""
    c = [0] * len(model["features"])

    def walk(t):
        if isinstance(t, list):
            c[t[0]] += 1
            walk(t[2])
            walk(t[3])
    for t in model["trees"]:
        walk(t)
    tot = sum(c) or 1
    return {f: c[i] / tot for i, f in enumerate(model["features"])}


def save(model, path):
    with open(path, "w") as f:
        json.dump(model, f)


def load(path):
    with open(path) as f:
        return json.load(f)


def average_precision(y, scores):
    """PR-AUC as average precision: the mean of the precision at the rank of every positive example.
       Tied scores are taken together."""
    pairs = sorted(zip(scores, y), key=lambda p: -p[0])
    n_pos = sum(y)
    if n_pos == 0:
        return float("nan")
    ap, tp, fp, i = 0.0, 0, 0, 0
    while i < len(pairs):
        j = i
        tp_new = 0
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            tp_new += pairs[j][1]
            j += 1
        fp += (j - i) - tp_new
        tp += tp_new
        ap += tp_new * (tp / (tp + fp))
        i = j
    return ap / n_pos


def confusion(y, scores, thr):
    """Recall, precision and false-positive rate when a score >= thr is called 'compromised'."""
    tp = sum(1 for a, s in zip(y, scores) if a and s >= thr)
    fp = sum(1 for a, s in zip(y, scores) if not a and s >= thr)
    fn = sum(1 for a, s in zip(y, scores) if a and s < thr)
    tn = len(y) - tp - fp - fn
    return {"recall": tp / (tp + fn) if tp + fn else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "fpr": fp / (fp + tn) if fp + tn else float("nan"), "tp": tp, "fp": fp, "fn": fn, "tn": tn}
