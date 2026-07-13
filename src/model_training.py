import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


class ModelTrainer:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.best_model_name = None
        self.best_model = None
        self.scaler = StandardScaler()
        self._build_models()

    def _build_models(self):
        self.models = {
            "Logistic Regression": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=self.random_state)),
            ]),
            "KNN": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=7)),
            ]),
            "Decision Tree": DecisionTreeClassifier(
                max_depth=6,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=self.random_state,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_split=8,
                min_samples_leaf=4,
                max_features="sqrt",
                random_state=self.random_state,
            ),
        }

    def split_data(self, X, y, test_size=0.2):
        return train_test_split(X, y, test_size=test_size, random_state=self.random_state, stratify=y)

    def train_all(self, X_train, y_train):
        for name, model in self.models.items():
            model.fit(X_train, y_train)
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
            self.results[name] = {
                "model": model,
                "cv_mean": cv_scores.mean(),
                "cv_std": cv_scores.std(),
            }

        linear_model = LinearRegression()
        linear_model.fit(X_train, y_train)
        raw_preds = linear_model.predict(X_train)
        clipped = np.clip(np.round(raw_preds), 0, 1).astype(int)
        from sklearn.metrics import accuracy_score
        linear_acc = accuracy_score(y_train, clipped)
        self.results["Linear Regression*"] = {
            "model": linear_model,
            "cv_mean": linear_acc,
            "cv_std": 0.0,
        }
        self.models["Linear Regression*"] = linear_model

    def select_best_model(self):
        classifier_results = {k: v for k, v in self.results.items() if k != "Linear Regression*"}
        self.best_model_name = max(classifier_results, key=lambda k: classifier_results[k]["cv_mean"])
        self.best_model = self.results[self.best_model_name]["model"]
        return self.best_model_name, self.best_model

    def get_comparison_table(self):
        rows = []
        for name, info in self.results.items():
            rows.append({
                "Model": name,
                "CV Accuracy (Mean)": f"{info['cv_mean']:.4f}",
                "CV Accuracy (Std)": f"{info['cv_std']:.4f}",
            })
        df = pd.DataFrame(rows)
        df = df.sort_values("CV Accuracy (Mean)", ascending=False).reset_index(drop=True)
        return df

    def print_comparison_table(self):
        table = self.get_comparison_table()
        print(f"\n{'='*60}")
        print(f"  Model Comparison Table")
        print(f"{'='*60}")
        print(f"  {'Model':<28} {'CV Mean':>12} {'CV Std':>10}")
        print(f"  {'-'*28} {'-'*12} {'-'*10}")
        for _, row in table.iterrows():
            marker = " ◄ BEST" if row["Model"] == self.best_model_name else ""
            print(f"  {row['Model']:<28} {row['CV Accuracy (Mean)']:>12} {row['CV Accuracy (Std)']:>10}{marker}")
        print(f"{'='*60}")
