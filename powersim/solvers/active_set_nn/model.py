"""Khazaei–Zhao's two hidden layers of 810 ReLU units each."""


def fit(x, y, *, seed=2026, epochs=200):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = MLPClassifier(hidden_layer_sizes=(810, 810), max_iter=epochs, random_state=seed)
    return make_pipeline(StandardScaler(), model).fit(x, y)
