"""Tinh chỉnh Decision Tree, Random Forest và HistGradientBoosting (CV chỉ trên Train)."""
import time
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from .evaluate import SEED

SPACES = {
    "DecisionTree": (
        DecisionTreeClassifier(random_state=SEED),
        {"max_depth": [4, 6, 8, 10, 12], "min_samples_leaf": [20, 50, 100, 200, 500],
         "criterion": ["gini", "entropy"], "class_weight": [None, "balanced"]},
        20,
    ),
    "RandomForest": (
        RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
        {"max_depth": [8, 12, 16, None], "min_samples_leaf": [20, 50, 100, 200],
         "max_features": ["sqrt", 0.3, 0.5], "class_weight": [None, "balanced"]},
        8,
    ),
    "HistGradientBoosting": (
        HistGradientBoostingClassifier(random_state=SEED, early_stopping=True),
        {"learning_rate": [0.02, 0.05, 0.1], "max_leaf_nodes": [15, 31, 63],
         "min_samples_leaf": [20, 100, 300], "l2_regularization": [0, 0.1, 1.0],
         "max_iter": [300, 600], "class_weight": [None, "balanced"]},
        20,
    ),
}


def tune(name, X, y, n_iter=None):
    """Trả về (mô hình đã fit trên toàn Train, đối tượng search, số giây)."""
    model, space, default_iter = SPACES[name]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(model, space, n_iter=n_iter or default_iter, cv=cv,
                                scoring="average_precision", random_state=SEED, verbose=1)
    start = time.time()
    search.fit(X, y)
    return search.best_estimator_, search, time.time() - start