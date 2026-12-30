import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import LeaveOneGroupOut, RandomizedSearchCV
from xgboost import XGBRegressor

from utils import ask_area, ask_choice, ask_degrees, evaluate, load_train, save_model

# n_iter = number of combinations tried, picked at random in the grid
MODELS = {
    # Slower than the two others, so fewer trials and each tree only sees half of the data
    "random_forest": {
        "model": RandomForestRegressor(n_estimators=100, max_samples=0.5, n_jobs=-1, random_state=0),
        "grid": {"min_samples_leaf": [5, 10, 20, 50], "max_features": [0.3, 0.5, 0.8]},
        "n_iter": 6,
    },
    "hist_gradient_boosting": {
        "model": HistGradientBoostingRegressor(early_stopping=False, random_state=0),
        "grid": {"max_iter": [200, 400], "learning_rate": [0.03, 0.05, 0.1],
                 "max_leaf_nodes": [15, 31, 63], "min_samples_leaf": [20, 100, 500]},
        "n_iter": 10,
    },
    "xgboost": {
        "model": XGBRegressor(n_jobs=-1, random_state=0),
        "grid": {"n_estimators": [200, 400], "learning_rate": [0.03, 0.05, 0.1],
                 "max_depth": [4, 6, 8], "min_child_weight": [1, 20, 100], "subsample": [0.7, 1]},
        "n_iter": 10,
    },
}


def train_model(name, area, degrees, X, y, year):
    settings = MODELS[name]

    print(f"\n{name} - {area}: looking for the best settings ...")
    search = RandomizedSearchCV(settings["model"], settings["grid"], n_iter=settings["n_iter"],
                                cv=LeaveOneGroupOut(), scoring="neg_mean_absolute_error", random_state=0)
    search.fit(X, y, groups=year)

    tested = pd.DataFrame(search.cv_results_["params"]).assign(MAE=-search.cv_results_["mean_test_score"])
    print(tested.sort_values("MAE").round(5).to_string(index=False))

    # Best model, already trained again on all the years by RandomizedSearchCV
    best = search.best_estimator_
    print(f"\nBest settings: {search.best_params_}\n")
    print(evaluate(best, X, y, year, degrees).round(4))

    # Trees have no coefficients: we shuffle one column at a time and see how much the error grows
    sample = X.sample(min(20000, len(X)), random_state=0)
    importance = permutation_importance(best, sample, y[sample.index], n_repeats=3, random_state=0,
                                        scoring="neg_mean_absolute_error")
    importance = pd.Series(importance.importances_mean, index=X.columns).sort_values(ascending=False)
    print("\nImportance (extra error when the column is shuffled)")
    print(importance.round(4).to_string())

    save_model(best, name, area)


def main():
    choice = ask_choice("Which model do you want to train?", [*MODELS, "all"])
    area = ask_area()
    degrees = ask_degrees()
    X, y, year = load_train(area)

    for name in MODELS if choice == "all" else [choice]:
        train_model(name, area, degrees, X, y, year)


if __name__ == "__main__":
    main()
