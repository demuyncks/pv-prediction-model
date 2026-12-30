from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, cross_validate

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"

AREAS = ["provinces", "regions", "country"]
TARGET = "load_factor"
NOT_FEATURES = ["datetime", "region", "year", TARGET]


def ask_choice(question, options):
    print(question)
    for i, name in enumerate(options, start=1):
        print(f"  {i}. {name}")

    choices = [str(i) for i in range(1, len(options) + 1)]
    while (answer := input(f"Your choice ({'/'.join(choices)}): ").strip()) not in choices:
        print("Please type one of the numbers")
    return options[int(answer) - 1]


def ask_area():
    return ask_choice("Which areas do you want?", AREAS)


def ask_degrees():
    while True:
        try:
            return float(input("Temperature change to test, in °C (e.g. 1, 2.5 or -3): "))
        except ValueError:
            print("Please type a number")


def load_train(area):
    # The test year is not used here, we keep it for the final model
    file = ROOT / f"data/ml/{area}_train.parquet"
    if not file.exists():
        raise SystemExit(f"{file} is missing: run src/data_wrangling/data_ml_prep.py first")

    train = pd.read_parquet(file)
    return train.drop(columns=NOT_FEATURES), train[TARGET], train["year"]


def temperature_effect(model, X, degrees):
    # Same weather, only the temperature changes: how much does the production change, in %?
    before = model.predict(X).mean()
    after = model.predict(X.assign(temperature_2m=X["temperature_2m"] + degrees)).mean()
    return 100 * (after - before) / before


def evaluate(model, X, y, year, degrees):
    # Each year is used once for validation, the model is trained on the others
    scores = cross_validate(model, X, y, groups=year, cv=LeaveOneGroupOut(),
                            scoring=["neg_mean_absolute_error", "r2"], return_estimator=True)

    results = pd.DataFrame({
        "MAE": -scores["test_neg_mean_absolute_error"],
        "R2": scores["test_r2"],
        f"effect of {degrees:+g}°C (%)": [temperature_effect(m, X, degrees) for m in scores["estimator"]],
    }, index=pd.Index(sorted(year.unique()), name="validation year"))
    results.loc["mean"] = results.mean()
    return results


def save_model(model, model_name, area):
    # A model trained twice on the same day replaces the first one
    MODELS_DIR.mkdir(exist_ok=True)
    file = MODELS_DIR / f"{model_name}_{area}_{datetime.now():%d-%m-%y}.joblib"
    joblib.dump(model, file, compress=3)
    print(f"\nModel saved in {file}")
