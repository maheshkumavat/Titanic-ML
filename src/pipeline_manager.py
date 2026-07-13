import os
import time
import numpy as np
import pandas as pd
import joblib

from .preprocessing import DataPreprocessor
from .feature_engineering import FeatureEngineer
from .model_training import ModelTrainer
from .evaluation import ModelEvaluator

PIPELINE_PATH = "models/pipeline.pkl"


class PipelineManager:
    def __init__(self):
        self.preprocessor = None
        self.engineer = None
        self.best_model = None
        self.best_model_name = None
        self.feature_cols = None
        self.metrics = {}
        self.all_model_metrics = {}
        self.comparison_table = None
        self.X_train = None
        self.y_train = None
        self.X_val = None
        self.y_val = None
        self.train_shape = None
        self.test_shape = None
        self.execution_time = None

    def is_trained(self):
        return os.path.isfile(PIPELINE_PATH)

    def train(self, train_path="data/train.csv", test_path="data/test.csv"):
        t_start = time.time()

        self.preprocessor = DataPreprocessor()
        train_raw, test_raw = self.preprocessor.load_data(train_path, test_path)
        self.train_shape = train_raw.shape
        self.test_shape = test_raw.shape

        train_clean = self.preprocessor.fit_transform(train_raw.copy())
        test_clean = self.preprocessor.transform(test_raw.copy())

        self.engineer = FeatureEngineer()
        train_engineered = self.engineer.fit_transform(train_clean.copy())

        test_engineered = self.engineer.transform(test_clean.copy())
        if "PassengerId" in test_engineered.columns:
            test_engineered = test_engineered.drop(columns=["PassengerId"])

        self.feature_cols = [c for c in train_engineered.columns if c != "Survived"]
        X = train_engineered[self.feature_cols].values
        y = train_engineered["Survived"].values

        trainer = ModelTrainer(random_state=42)
        X_train, X_val, y_train, y_val = trainer.split_data(X, y, test_size=0.2)
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val

        trainer.train_all(X_train, y_train)
        self.best_model_name, self.best_model = trainer.select_best_model()
        self.comparison_table = trainer.get_comparison_table()

        best_ev = ModelEvaluator()
        best_ev.evaluate(self.best_model, X_val, y_val)
        self.metrics = best_ev.metrics

        self.all_model_metrics = {}
        for name, info in trainer.results.items():
            if name == "Linear Regression*":
                continue
            ev = ModelEvaluator()
            t0 = time.time()
            ev.evaluate(info["model"], X_val, y_val)
            pred_ms = round((time.time() - t0) * 1000, 3)

            t1 = time.time()
            info["model"].fit(X_train, y_train)
            train_sec = round(time.time() - t1, 3)

            self.all_model_metrics[name] = {
                **ev.metrics,
                "CV Mean": round(info["cv_mean"], 4),
                "CV Std": round(info["cv_std"], 4),
                "Prediction Time (ms)": pred_ms,
                "Training Time (s)": train_sec,
                "Feature Count": len(self.feature_cols),
            }

        self.execution_time = round(time.time() - t_start, 2)
        self.save()
        return self

    def save(self):
        os.makedirs("models", exist_ok=True)
        state = {
            "preprocessor": self.preprocessor,
            "engineer": self.engineer,
            "best_model": self.best_model,
            "best_model_name": self.best_model_name,
            "feature_cols": self.feature_cols,
            "metrics": self.metrics,
            "all_model_metrics": self.all_model_metrics,
            "comparison_table": self.comparison_table,
            "X_train": self.X_train,
            "y_train": self.y_train,
            "X_val": self.X_val,
            "y_val": self.y_val,
            "train_shape": self.train_shape,
            "test_shape": self.test_shape,
            "execution_time": self.execution_time,
        }
        joblib.dump(state, PIPELINE_PATH)

    def load(self):
        state = joblib.load(PIPELINE_PATH)
        self.preprocessor = state["preprocessor"]
        self.engineer = state["engineer"]
        self.best_model = state["best_model"]
        self.best_model_name = state["best_model_name"]
        self.feature_cols = state["feature_cols"]
        self.metrics = state["metrics"]
        self.all_model_metrics = state.get("all_model_metrics", {})
        self.comparison_table = state.get("comparison_table")
        self.X_train = state.get("X_train")
        self.y_train = state.get("y_train")
        self.X_val = state.get("X_val")
        self.y_val = state.get("y_val")
        self.train_shape = state.get("train_shape")
        self.test_shape = state.get("test_shape")
        self.execution_time = state.get("execution_time")
        return self

    def get_or_train(self, train_path="data/train.csv", test_path="data/test.csv"):
        if self.is_trained():
            return self.load()
        return self.train(train_path, test_path)

    def _prepare_single_X(self, pclass, name, sex, age, sibsp, parch, ticket, fare, embarked):
        raw = pd.DataFrame([{
            "PassengerId": 0,
            "Pclass": int(pclass),
            "Name": str(name),
            "Sex": str(sex).lower(),
            "Age": float(age),
            "SibSp": int(sibsp),
            "Parch": int(parch),
            "Ticket": str(ticket),
            "Fare": float(fare),
            "Embarked": str(embarked).upper(),
        }])
        df_clean = self.preprocessor.transform(raw.copy())
        df_eng = self.engineer.transform(df_clean.copy())
        for col in ["PassengerId", "Survived"]:
            if col in df_eng.columns:
                df_eng = df_eng.drop(columns=[col])
        return df_eng[self.feature_cols].values

    def predict_single(self, pclass, name, sex, age, sibsp, parch, ticket, fare, embarked):
        X = self._prepare_single_X(pclass, name, sex, age, sibsp, parch, ticket, fare, embarked)
        raw_pred = self.best_model.predict(X)[0]
        pred = int(np.clip(np.round(raw_pred), 0, 1))
        if hasattr(self.best_model, "predict_proba"):
            prob = float(self.best_model.predict_proba(X)[0][1])
        else:
            prob = float(np.clip(raw_pred, 0, 1))
        return pred, prob, X

    def predict_batch(self, df_raw):
        passenger_ids = df_raw["PassengerId"].values if "PassengerId" in df_raw.columns else None

        df_clean = self.preprocessor.transform(df_raw.copy())
        df_eng = self.engineer.transform(df_clean.copy())
        for col in ["PassengerId", "Survived"]:
            if col in df_eng.columns:
                df_eng = df_eng.drop(columns=[col])

        available = [c for c in self.feature_cols if c in df_eng.columns]
        X = df_eng[available].values

        preds = np.clip(np.round(self.best_model.predict(X)), 0, 1).astype(int)
        if hasattr(self.best_model, "predict_proba"):
            probs = self.best_model.predict_proba(X)[:, 1]
        else:
            probs = np.clip(self.best_model.predict(X), 0, 1)

        out = pd.DataFrame()
        out["PassengerId"] = passenger_ids if passenger_ids is not None else range(1, len(preds) + 1)
        out["Survived"] = preds
        out["Probability"] = probs.round(4)
        out["Confidence (%)"] = out["Probability"].apply(lambda p: round(max(p, 1 - p) * 100, 1))
        return out
