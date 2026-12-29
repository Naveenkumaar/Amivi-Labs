"""Metrics for the ML tools the assistant calls (late-payment score, cash-flow forecast, anomaly detector).
Each has a known-answer test in test_model_metrics.py. In production they run in MLflow evaluation on a time-based
holdout, per company, and are logged against the registered model version. No result here is a performance claim."""
import numpy as np

def auc(y, score):                       # chance that a random late payer scores above a random on-time payer
    s, y = np.asarray(score, float), np.asarray(y)
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))

def brier(y, p): return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))

def calibration_gap(y, p, bins=5):       # when it says 70%, do about 70% pay late? (expected calibration error)
    y, p = np.asarray(y, float), np.asarray(p, float); idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))

def wape(actual, forecast):              # forecast error as a share of what happened
    a, f = np.asarray(actual, float), np.asarray(forecast, float); return float(np.abs(a - f).sum() / np.abs(a).sum())

def bias(actual, forecast):              # positive = over-forecast
    a, f = np.asarray(actual, float), np.asarray(forecast, float); return float((f - a).sum() / a.sum())

def forecast_value_added(actual, forecast, naive):   # above 0: beats "same as last period" on weeks it has never seen
    return float(1 - wape(actual, forecast) / wape(actual, naive))

def interval_coverage(actual, lo, hi):   # a P10 to P90 band should hold the outcome about 80% of the time
    a = np.asarray(actual, float); return float(np.mean((a >= np.asarray(lo)) & (a <= np.asarray(hi))))

def precision_at_k(y, score, k):         # of the k items an accountant reviews, how many are real anomalies
    return float(np.asarray(y)[np.argsort(-np.asarray(score, float), kind="stable")[:k]].mean())

def recall_at_k(y, score, k):            # of all real anomalies, how many are in that review list
    y = np.asarray(y); return float(y[np.argsort(-np.asarray(score, float), kind="stable")[:k]].sum() / y.sum())

def psi(expected, actual, bins=10):      # input drift: above 0.25 means the model is seeing a different world
    e, a = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1))); edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e) + 1e-6; pa = np.histogram(a, edges)[0] / len(a) + 1e-6
    return float(np.sum((pa - pe) * np.log(pa / pe)))
