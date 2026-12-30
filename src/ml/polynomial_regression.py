import pandas as pd
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from utils import ask_area, ask_choice, ask_degrees, evaluate, load_train, save_model

# n_jobs = trainings done at the same time, kept low because degree 3 takes a lot of memory
MODELS = {
    "ridge": {
        "model": Ridge(),
        "grid": {"poly__degree": [2, 3], "model__alpha": [1, 10, 100, 1000]},
        "n_jobs": 1,
    },
    # Much slower than ridge, so degree 2 only
    "elasticnet": {
        "model": ElasticNet(max_iter=5000),
        "grid": {"poly__degree": [2], "model__alpha": [0.0001, 0.001, 0.01], "model__l1_ratio": [0.2, 0.5, 1]},
        "n_jobs": 4,
    },
}


def train_model(name, area, degrees, X, y, year):
    settings = MODELS[name]

    # Scaling before the polynomial makes the training easier, scaling after puts all the new columns on the same level
    pipeline = Pipeline([
        ("scaler_before", StandardScaler()),
        ("poly", PolynomialFeatures(include_bias=False)),
        ("scaler_after", StandardScaler()),
        ("model", settings["model"]),
    ])

    print(f"\nPolynomial regression, {name} - {area}: looking for the best settings ...")
    search = GridSearchCV(pipeline, settings["grid"], cv=LeaveOneGroupOut(),
                          scoring="neg_mean_absolute_error", n_jobs=settings["n_jobs"])
    search.fit(X, y, groups=year)

    tested = pd.DataFrame(search.cv_results_["params"]).assign(MAE=-search.cv_results_["mean_test_score"])
    print(tested.sort_values("MAE").round(5).to_string(index=False))

    # Best model, already trained again on all the years by GridSearchCV
    best = search.best_estimator_
    print(f"\nBest settings: {search.best_params_}\n")
    print(evaluate(best, X, y, year, degrees).round(4))

    coefs = pd.Series(best["model"].coef_, index=best[:-1].get_feature_names_out())
    print(f"\n{(coefs != 0).sum()} columns used out of {len(coefs)}, the 10 strongest:")
    print(coefs.sort_values(key=abs, ascending=False).head(10).round(4).to_string())

    save_model(best, f"polynomial_{name}", area)


def main():
    choice = ask_choice("Which model do you want to train?", [*MODELS, "both"])
    area = ask_area()
    degrees = ask_degrees()
    X, y, year = load_train(area)

    for name in MODELS if choice == "both" else [choice]:
        train_model(name, area, degrees, X, y, year)


if __name__ == "__main__":
    main()
