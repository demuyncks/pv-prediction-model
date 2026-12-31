from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlp_model import TorchMLP
from utils import ask_area, ask_degrees, evaluate, load_train, save_model


def main():
    area = ask_area()
    degrees = ask_degrees()
    X, y, year = load_train(area)

    # Best settings found in notebooks/mlp.ipynb (on the provinces)
    network = TorchMLP(epochs=50, batch_size=1024, lr=0.01, layers=(64, 32))
    model = make_pipeline(StandardScaler(), network)

    print(f"\nMLP - {area}: training ...\n")
    print(evaluate(model, X, y, year, degrees).round(4))

    # Final training on all the years, the scaler is saved with the network
    model.fit(X, y)
    save_model(model, "mlp", area)


if __name__ == "__main__":
    main()
