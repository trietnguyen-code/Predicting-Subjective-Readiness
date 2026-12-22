"""The ten regressors. Hyperparameters come from config.yaml."""
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

# name: (class, standardise inputs, accepts random_state, extra arguments)
REGISTRY = {
    "Ridge": (Ridge, True, False, {}),
    "Elastic Net": (ElasticNet, True, True, {}),
    "k-NN": (KNeighborsRegressor, True, False, {}),
    "Decision Tree": (DecisionTreeRegressor, False, True, {}),
    "Random Forest": (RandomForestRegressor, False, True, {"n_jobs": -1}),
    "Extra Trees": (ExtraTreesRegressor, False, True, {"n_jobs": -1}),
    "HistGB": (HistGradientBoostingRegressor, False, True, {}),
    "LightGBM": (LGBMRegressor, False, True, {"verbose": -1}),
    "XGBoost": (XGBRegressor, False, True, {}),
    "Small MLP": (MLPRegressor, True, True, {}),
}


def make_model(name, params, seed):
    cls, scale, seeded, extra = REGISTRY[name]
    settings = {**params, **extra}
    if seeded:
        settings["random_state"] = seed
    model = cls(**settings)
    return make_pipeline(StandardScaler(), model) if scale else model
