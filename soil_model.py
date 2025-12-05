import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


class SoilFertilityPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_map = {0: "Low", 1: "Medium", 2: "High"}
        self.reverse_label_map = {v: k for k, v in self.label_map.items()}
        self.feature_names = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

    # ----------------------------------------------------
    # TRAIN MODEL
    # ----------------------------------------------------
    def train(self, df):
        df = df.copy()
        df["label"] = df["label"].map(self.reverse_label_map)

        X = df[self.feature_names]
        y = df["label"]

        X = self.scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42
        )

        self.model.fit(X_train, y_train)

        preds = self.model.predict(X_test)
        acc = accuracy_score(y_test, preds)

        print(f"Model Accuracy: {acc * 100:.2f}%")
        print(classification_report(y_test, preds))

    # ----------------------------------------------------
    # SAVE MODEL
    # ----------------------------------------------------
    def save_model(self):
        joblib.dump((self.model, self.scaler), "soil_model.pkl")

    # ----------------------------------------------------
    # LOAD MODEL
    # ----------------------------------------------------
    def load_model(self):
        self.model, self.scaler = joblib.load("soil_model.pkl")

    # ----------------------------------------------------
    # PREDICT
    # ----------------------------------------------------
    def predict(self, input_data):
        ordered = np.array([input_data[f] for f in self.feature_names]).reshape(1, -1)
        ordered = self.scaler.transform(ordered)

        label_index = self.model.predict(ordered)[0]
        label_text = self.label_map[label_index]

        proba = self.model.predict_proba(ordered)[0]

        proba_dict = {
            name: round(float(prob), 3)
            for name, prob in zip(["Low", "Medium", "High"], proba)
        }

        return label_text, proba_dict

    # ----------------------------------------------------
    # RECOMMENDATIONS
    # ----------------------------------------------------
    def get_recommendation(self, label):
        if label == "Low":
            return (
                "Soil fertility is LOW.\n"
                "• Increase organic matter.\n"
                "• Apply nitrogen-rich fertilizers.\n"
                "• Improve irrigation.\n"
                "• Add compost/green manure."
            )
        if label == "Medium":
            return (
                "Soil fertility is MEDIUM.\n"
                "• Maintain nutrient balance.\n"
                "• Add moderate compost.\n"
                "• Ensure proper drainage."
            )
        if label == "High":
            return (
                "Soil fertility is HIGH.\n"
                "• Maintain with light organic fertilizer.\n"
                "• Avoid over-fertilizing.\n"
                "• Monitor soil pH regularly."
            )
        return "No recommendation available."

    # ----------------------------------------------------
    # FEATURE IMPORTANCE PLOT
    # ----------------------------------------------------
    def plot_feature_importance(self):
        importances = self.model.feature_importances_
        plt.figure(figsize=(7, 5))
        plt.bar(self.feature_names, importances)
        plt.title("Feature Importance")
        plt.ylabel("Importance")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig("feature_importance.png")
        return "feature_importance.png"

    # ----------------------------------------------------
    # PROBABILITY BAR CHART
    # ----------------------------------------------------
    def plot_probability(self, proba_dict):
        labels = list(proba_dict.keys())
        values = list(proba_dict.values())

        plt.figure(figsize=(6, 4))
        plt.bar(labels, values)
        plt.title("Prediction Probability")
        plt.ylabel("Probability")
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.savefig("probability_plot.png")
        return "probability_plot.png"
