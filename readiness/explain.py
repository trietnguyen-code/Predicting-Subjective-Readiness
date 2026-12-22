"""Track 2: do feature rankings identify what the model relies on?"""
import time

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from .models import make_model


class Explainers:
    """Five global rankings of one fitted tree model, computed on the test rows."""

    def __init__(self, data, settings):
        self.data, self.cfg = data, settings

    def _predict(self, model):
        columns = self.data.X_test.columns
        return lambda Z: model.predict(pd.DataFrame(Z, columns=columns))

    def _sample(self, n):
        X = self.data.X_test
        return X.sample(min(n, len(X)), random_state=0)

    def tree_mdi(self, model):
        return model.feature_importances_

    def tree_shap(self, model):
        values = shap.TreeExplainer(model).shap_values(self._sample(self.cfg["treeshap_rows"]))
        return np.abs(values).mean(axis=0)

    def kernel_shap(self, model):
        background = shap.kmeans(self.data.X_train, self.cfg["kernelshap_background"])
        np.random.seed(0)                      # KernelExplainer samples coalitions from the global generator
        explainer = shap.KernelExplainer(self._predict(model), background)
        values = explainer.shap_values(self._sample(self.cfg["local_rows"]),
                                       nsamples=self.cfg["kernelshap_samples"], silent=True)
        return np.abs(values).mean(axis=0)

    def lime(self, model):
        """LIME for tabular data (Ribeiro et al., 2016): locally weighted ridge surrogate."""
        rng, predict = np.random.RandomState(0), self._predict(model)
        scale = self.data.X_train.std().to_numpy() + 1e-9
        rows = self._sample(self.cfg["local_rows"]).to_numpy()
        width, weight = 0.75 * np.sqrt(rows.shape[1]), np.zeros(rows.shape[1])
        for row in rows:
            noise = rng.randn(self.cfg["lime_perturbations"], len(row))
            kernel = np.exp(-(noise ** 2).sum(axis=1) / width ** 2)
            surrogate = Ridge(alpha=1.0).fit(noise, predict(row + noise * scale), sample_weight=kernel)
            weight += np.abs(surrogate.coef_)
        return weight / len(rows)

    def permutation(self, model):
        result = permutation_importance(model, self.data.X_test, self.data.y_test, random_state=0,
                                        n_repeats=self.cfg["permutation_repeats"],
                                        scoring="neg_mean_absolute_error")
        return result.importances_mean

    def rank(self, model):
        methods = {"Tree MDI": self.tree_mdi, "KernelSHAP": self.kernel_shap, "LIME": self.lime,
                   "Permutation": self.permutation, "TreeSHAP": self.tree_shap}
        scores, seconds = {}, {}
        for name, method in methods.items():
            start = time.perf_counter()
            scores[name] = pd.Series(method(model), index=self.data.X_test.columns)
            seconds[name] = time.perf_counter() - start
        return pd.DataFrame(scores), seconds


def deletion_curves(model, orders, data, settings):
    """Test MAE after replacing the k top-ranked features by their training-set medians.

    `orders` maps a name to a feature ranking. All deletions are predicted in one batch.
    """
    neutral, batches = data.X_train.median(), []
    steps = range(1, settings["deletion_steps"] + 1)
    for order in orders.values():
        for k in steps:
            X = data.X_test.copy()
            X[order[:k]] = neutral[order[:k]].to_numpy()
            batches.append(X)
    predicted = model.predict(pd.concat(batches, ignore_index=True))
    error = np.abs(predicted.reshape(len(batches), -1) - data.y_test.to_numpy()).mean(axis=1)
    return pd.DataFrame(error.reshape(len(orders), -1).T, index=pd.Index(steps, name="k"), columns=list(orders))


def random_order(columns, seed):
    draw = pd.Series(np.random.RandomState(seed).rand(len(columns)), index=columns)
    return draw.sort_values(ascending=False).index


def run(data, cfg):
    """Return (method table, deletion curves, importance scores)."""
    settings = cfg["explain"]
    model = make_model(settings["model"], cfg["models"][settings["model"]], 0).fit(data.X_train, data.y_train)
    scores, seconds = Explainers(data, settings).rank(model)
    curves = deletion_curves(model, {m: scores[m].sort_values(ascending=False).index for m in scores}, data, settings)
    shuffled = {i: random_order(scores.index, i) for i in range(settings["random_rankings"])}
    curves["Random deletion"] = deletion_curves(model, shuffled, data, settings).mean(axis=1)
    table = pd.DataFrame({"MAE_after_top5": curves.loc[5], "deletion_area": curves.mean(), "seconds": seconds})
    table = table.loc[[*scores.columns, "Random deletion"]]
    table.loc["Full model", "MAE_after_top5"] = mean_absolute_error(data.y_test, model.predict(data.X_test))
    return table, curves, scores
