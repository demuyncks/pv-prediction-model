import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import ask_area, ask_degrees, evaluate, load_train, save_model


def main():
    area = ask_area()
    degrees = ask_degrees()
    X, y, year = load_train(area)

    model = make_pipeline(StandardScaler(), LinearRegression())

    results = evaluate(model, X, y, year, degrees)
    print(f"\nLinear regression - {area}\n")
    print(results.round(4))

    # Final training on all the years, this is the model we save
    model.fit(X, y)

    # Thanks to the scaler, the coefficients can be compared with each other
    coefs = pd.Series(model[-1].coef_, index=X.columns).sort_values(key=abs, ascending=False)
    print("\nCoefficients (effect of one standard deviation)")
    print(coefs.round(4).to_string())

    save_model(model, "linear_regression", area)


if __name__ == "__main__":
    main()
