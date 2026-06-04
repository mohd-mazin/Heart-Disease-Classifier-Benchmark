from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


def create_models():
    """Return the list of models to compare."""
    return [
        ("Logistic Regression", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ("K-Nearest Neighbours", KNeighborsClassifier(n_neighbors=7)),
        ("Decision Tree", DecisionTreeClassifier(max_depth=5, random_state=42)),
    ]
