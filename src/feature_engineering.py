import pandas as pd
import numpy as np
import re


class FeatureEngineer:
    def __init__(self):
        self.title_map = {
            "Mr": "Mr",
            "Miss": "Miss",
            "Mrs": "Mrs",
            "Master": "Master",
            "Dr": "Officer",
            "Rev": "Officer",
            "Col": "Officer",
            "Major": "Officer",
            "Mlle": "Miss",
            "Countess": "Royalty",
            "Ms": "Miss",
            "Lady": "Royalty",
            "Jonkheer": "Royalty",
            "Don": "Royalty",
            "Dona": "Royalty",
            "Mme": "Mrs",
            "Capt": "Officer",
            "Sir": "Royalty",
        }
        self.title_encoding = None
        self.fare_per_ticket = None

    def _extract_title(self, name):
        match = re.search(r",\s*([^.]+)\.", str(name))
        if match:
            title = match.group(1).strip()
            return self.title_map.get(title, "Other")
        return "Other"

    def _build_ticket_groups(self, df):
        return df.groupby("Ticket")["Ticket"].transform("count")

    def _encode_title(self, series, fit=False):
        if fit:
            unique_titles = series.unique().tolist()
            self.title_encoding = {title: idx for idx, title in enumerate(sorted(unique_titles))}
        return series.map(self.title_encoding).fillna(len(self.title_encoding))

    def fit_transform(self, df):
        df = df.copy()
        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
        df["Title"] = df["Name"].apply(self._extract_title)
        df["Title"] = self._encode_title(df["Title"], fit=True)
        ticket_counts = self._build_ticket_groups(df)
        df["TicketGroup"] = ticket_counts
        df["FarePerPerson"] = df["Fare"] / df["TicketGroup"].replace(0, 1)
        df = df.drop(columns=["Name", "Ticket"])
        if "PassengerId" in df.columns:
            df = df.drop(columns=["PassengerId"])
        return df

    def transform(self, df, passenger_ids=None):
        df = df.copy()
        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
        df["Title"] = df["Name"].apply(self._extract_title)
        df["Title"] = self._encode_title(df["Title"], fit=False)
        ticket_counts = df.groupby("Ticket")["Ticket"].transform("count")
        df["TicketGroup"] = ticket_counts
        df["FarePerPerson"] = df["Fare"] / df["TicketGroup"].replace(0, 1)
        df = df.drop(columns=["Name", "Ticket"])
        if "PassengerId" in df.columns and passenger_ids is None:
            df = df.drop(columns=["PassengerId"])
        return df

    def get_feature_names(self, df):
        return list(df.columns)
