import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


class ModelBenchmark:

    def __init__(self):
        self.models = {}
        self.results = {}

    def create_models(self):

        self.models = {
            "KNN (k=3)": KNeighborsClassifier(
                n_neighbors=3
            ),

            "KNN (k=5)": KNeighborsClassifier(
                n_neighbors=5
            ),

            "Decision Tree": DecisionTreeClassifier(
                max_depth=10,
                random_state=42
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=50,
                max_depth=10,
                random_state=42,
                n_jobs=1
            )
        }

    def evaluate_model(self, model, X, y):

        predictions = model.predict(X)

        return {
            "Accuracy": accuracy_score(y, predictions),

            "Precision": precision_score(
                y, predictions,
                average="weighted",
                zero_division=0
            ),

            "Recall": recall_score(
                y, predictions,
                average="weighted",
                zero_division=0
            ),

            "F1 Score": f1_score(
                y, predictions,
                average="weighted",
                zero_division=0
            ),
            "Macro Recall": recall_score(y, predictions, average="macro", zero_division=0),
            "Macro F1": f1_score(y, predictions, average="macro", zero_division=0),
            "Confusion Matrix": confusion_matrix(y, predictions)
        }

    def display_results(self, model_name, train_result, test_result):

        print("\n", model_name)

        print("Training Accuracy:",
              round(train_result["Accuracy"], 4))

        print("Testing Accuracy:",
              round(test_result["Accuracy"], 4))

        print("Testing Precision:",
              round(test_result["Precision"], 4))

        print("Testing Recall:",
              round(test_result["Recall"], 4))

        print("Testing F1 Score:",
              round(test_result["F1 Score"], 4))

        print("Testing Confusion Matrix:")
        print(test_result["Confusion Matrix"])

    def train_and_evaluate(
        self,
        X_train,
        X_test,
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        dataset_name
    ):

        print("\nTraining models for", dataset_name)

        self.results[dataset_name] = {}

        # Logistic Regression without scaling
        logistic_unscaled = LogisticRegression(
            max_iter=1000,
            random_state=42
        )

        print("\nTraining Logistic Regression without scaling")

        # Fill missing values using training data medians
        medians = X_train.median()

        X_train_unscaled = X_train.fillna(medians)
        X_test_unscaled = X_test.fillna(medians)

        logistic_unscaled.fit(X_train_unscaled, y_train)

        train_result = self.evaluate_model(
            logistic_unscaled,
            X_train_unscaled,
            y_train
        )

        test_result = self.evaluate_model(
            logistic_unscaled,
            X_test_unscaled,
            y_test
        )

        self.results[dataset_name]["Logistic Regression (Unscaled)"] = {
            "Training": train_result,
            "Testing": test_result
        }

        self.display_results(
            "Logistic Regression (Unscaled)",
            train_result,
            test_result
        )

        # Logistic Regression with scaling
        logistic_scaled = LogisticRegression(
            max_iter=1000,
            random_state=42
        )

        print("\nTraining Logistic Regression with scaling")

        logistic_scaled.fit(X_train_scaled, y_train)

        train_result = self.evaluate_model(
            logistic_scaled,
            X_train_scaled,
            y_train
        )

        test_result = self.evaluate_model(
            logistic_scaled,
            X_test_scaled,
            y_test
        )

        self.results[dataset_name]["Logistic Regression (Scaled)"] = {
            "Training": train_result,
            "Testing": test_result
        }

        self.display_results(
            "Logistic Regression (Scaled)",
            train_result,
            test_result
        )

        # Train remaining classifiers
        self.create_models()

        for model_name, model in self.models.items():

            print("\nTraining:", model_name)

            model.fit(X_train_scaled, y_train)

            train_result = self.evaluate_model(
                model,
                X_train_scaled,
                y_train
            )

            test_result = self.evaluate_model(
                model,
                X_test_scaled,
                y_test
            )

            self.results[dataset_name][model_name] = {
                "Training": train_result,
                "Testing": test_result
            }

            self.display_results(
                model_name,
                train_result,
                test_result
            )

        return self.results[dataset_name]
    def depth_analysis(self, X_train, y_train, depths=(2, 4, 6, 10, 15, None)):
        """Train vs validation accuracy per tree depth (test set untouched)."""
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_train, y_train, test_size=0.25, stratify=y_train, random_state=42)
        rows = []
        for depth in depths:
            tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
            tree.fit(X_fit, y_fit)
            rows.append((str(depth), tree.score(X_fit, y_fit), tree.score(X_val, y_val)))
        return pd.DataFrame(rows, columns=["max_depth", "Train", "Validation"])
