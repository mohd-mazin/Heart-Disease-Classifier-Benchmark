from sklearn.datasets import fetch_openml


def load_heart_disease_dataset():
    """Load the Cleveland UCI heart disease dataset from OpenML."""
    data = fetch_openml(name="heart-disease-uci", version=1, as_frame=True)
    X = data.data
    y = data.target.astype(int)

    # In this dataset, 0 means no disease and 1-4 means disease presence.
    # Convert it into a binary target: 0 = no disease, 1 = disease.
    y = (y > 0).astype(int)

    print("Loaded dataset with {} samples and {} features.".format(X.shape[0], X.shape[1]))
    return X, y
