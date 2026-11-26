"""One-vs-one linear SVM with pairwise probability calibration."""


def fit(x, y, *, seed=2026, epochs=200):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    svm = SVC(kernel="linear", probability=True, random_state=seed)
    return make_pipeline(StandardScaler(), svm).fit(x, y)
