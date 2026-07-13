import pandas as pd
import numpy as np


class DataPreprocessor:
    def __init__(self):
        self.age_median = None
        self.fare_median = None
        self.embarked_mode = None
        self.age_bounds = None
        self.fare_bounds = None

    def load_data(self, train_path, test_path):
        train = pd.read_csv(train_path)
        test = pd.read_csv(test_path)
        return train, test

    def display_info(self, df, name="Dataset"):
        print(f"\n{'='*50}")
        print(f"  {name} Info")
        print(f"{'='*50}")
        print(f"  Shape       : {df.shape}")
        print(f"  Columns     : {list(df.columns)}")
        print(f"\n  Data Types:")
        for col, dtype in df.dtypes.items():
            print(f"    {col:<20} {dtype}")
        print(f"\n  Missing Values:")
        missing = df.isnull().sum()
        missing_pct = (missing / len(df)) * 100
        for col in df.columns:
            if missing[col] > 0:
                print(f"    {col:<20} {missing[col]:>5}  ({missing_pct[col]:.1f}%)")

    def remove_duplicates(self, df):
        before = len(df)
        df = df.drop_duplicates()
        removed = before - len(df)
        if removed > 0:
            print(f"  Removed {removed} duplicate records.")
        return df.reset_index(drop=True)

    def _compute_iqr_bounds(self, series):
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        return lower, upper

    def fit(self, train_df):
        self.age_median = train_df["Age"].median()
        self.fare_median = train_df["Fare"].median()
        self.embarked_mode = train_df["Embarked"].mode()[0]

        clean_age = train_df["Age"].dropna()
        self.age_bounds = self._compute_iqr_bounds(clean_age)

        clean_fare = train_df["Fare"].dropna()
        self.fare_bounds = self._compute_iqr_bounds(clean_fare)

    def _fill_missing(self, df):
        df = df.copy()
        df["Age"] = df["Age"].fillna(self.age_median)
        df["Fare"] = df["Fare"].fillna(self.fare_median)
        df["Embarked"] = df["Embarked"].fillna(self.embarked_mode)
        return df

    def _drop_cabin(self, df):
        if "Cabin" in df.columns:
            df = df.drop(columns=["Cabin"])
        return df

    def _handle_outliers(self, df):
        df = df.copy()
        age_lower, age_upper = self.age_bounds
        fare_lower, fare_upper = self.fare_bounds
        df["Age"] = df["Age"].clip(lower=age_lower, upper=age_upper)
        df["Fare"] = df["Fare"].clip(lower=fare_lower, upper=fare_upper)
        return df

    def _encode_categoricals(self, df):
        df = df.copy()
        df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
        df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})
        return df

    def transform(self, df):
        df = self._fill_missing(df)
        df = self._drop_cabin(df)
        df = self._handle_outliers(df)
        df = self._encode_categoricals(df)
        return df

    def fit_transform(self, train_df):
        self.fit(train_df)
        train_df = self.remove_duplicates(train_df)
        return self.transform(train_df)

    def get_outlier_report(self, df):
        report = {}
        for col, bounds in [("Age", self.age_bounds), ("Fare", self.fare_bounds)]:
            if col in df.columns:
                lower, upper = bounds
                outliers = df[(df[col] < lower) | (df[col] > upper)]
                report[col] = {
                    "count": len(outliers),
                    "lower_bound": round(lower, 2),
                    "upper_bound": round(upper, 2),
                }
        return report
