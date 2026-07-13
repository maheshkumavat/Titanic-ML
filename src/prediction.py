import os
import numpy as np
import pandas as pd
import joblib


class PredictionEngine:
    def __init__(self, model_path="models/trained_model.pkl"):
        self.model_path = model_path
        self.model = None

    def save_model(self, model):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump(model, self.model_path)

    def load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at: {self.model_path}")
        self.model = joblib.load(self.model_path)
        return self.model

    def predict(self, X):
        if self.model is None:
            self.load_model()
        raw = self.model.predict(X)
        return np.clip(np.round(raw), 0, 1).astype(int)

    def generate_submission(self, passenger_ids, X, output_path="outputs/submission.csv"):
        predictions = self.predict(X)
        submission = pd.DataFrame({
            "PassengerId": passenger_ids,
            "Survived": predictions,
        })
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        submission.to_csv(output_path, index=False)
        return submission
