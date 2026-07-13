import time
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class HyperparameterTuner:
    def __init__(self, random_state=42, cv=5):
        self.random_state = random_state
        self.cv = cv
        self.tuned_models = {}
        self.results = {}

    def _run_search(self, name, estimator, param_grid, X_train, y_train):
        gs = GridSearchCV(estimator, param_grid, cv=self.cv,
                          scoring="accuracy", n_jobs=-1, refit=True)
        t0 = time.time()
        gs.fit(X_train, y_train)
        elapsed = round(time.time() - t0, 2)
        self.tuned_models[name] = gs.best_estimator_
        self.results[name] = {
            "best_score": gs.best_score_,
            "best_params": gs.best_params_,
            "tuning_time_s": elapsed,
        }

    def tune_all(self, X_train, y_train):
        self._run_search(
            "Random Forest",
            RandomForestClassifier(random_state=self.random_state),
            {
                "n_estimators": [100, 200],
                "max_depth": [6, 8, 10],
                "min_samples_split": [5, 8],
                "max_features": ["sqrt", "log2"],
            },
            X_train, y_train,
        )

        self._run_search(
            "Decision Tree",
            DecisionTreeClassifier(random_state=self.random_state),
            {
                "max_depth": [4, 6, 8],
                "min_samples_split": [5, 10],
                "min_samples_leaf": [2, 4],
                "criterion": ["gini", "entropy"],
            },
            X_train, y_train,
        )

        knn_pipe = Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())])
        self._run_search(
            "KNN",
            knn_pipe,
            {
                "clf__n_neighbors": [5, 7, 9, 11],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["euclidean", "manhattan"],
            },
            X_train, y_train,
        )
        return self

    def get_results_df(self):
        rows = [
            {
                "Model": name,
                "Best CV Score": f"{info['best_score']:.4f}",
                "Tuning Time (s)": info["tuning_time_s"],
                "Best Params": str(info["best_params"]),
            }
            for name, info in self.results.items()
        ]
        return (
            pd.DataFrame(rows)
            .sort_values("Best CV Score", ascending=False)
            .reset_index(drop=True)
        )
