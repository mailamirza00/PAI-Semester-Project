
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


class DataSetManager:

    def __init__(self, data_folder="data"):
        self.data_folder = data_folder

        self.dataset_info = {
            "network": {
                "file": "network_intrusion.csv",
                "target": "Label"
            },
            "phishing": {
                "file": "phishing.csv",
                "target": "status"
            },
            "android": {
                "file": "android_malware.csv",
                "target": "class"
            }
        }

    def load_dataset(self, dataset_name):

        if dataset_name not in self.dataset_info:
            raise ValueError("Unknown dataset name: " + dataset_name)

        file_name = self.dataset_info[dataset_name]["file"]
        target_column = self.dataset_info[dataset_name]["target"]

        file_path = self.data_folder + "/" + file_name

        print("\nLoading", dataset_name, "dataset...")

        df = pd.read_csv(file_path, low_memory=False)

        print("Original shape:", df.shape)

        # Remove rows without a target label
        df = df.dropna(subset=[target_column]).copy()

        # Replace infinite values with missing values
        df = df.replace([np.inf, -np.inf], np.nan)

        # Prepare network intrusion labels
        if dataset_name == "network":

            df[target_column] = df[target_column].replace({
                "FTP-BruteForce": "Malicious",
                "SSH-Bruteforce": "Malicious",
                "Benign": "Benign"
            })

            # Remove timestamp because it is not a numeric feature
            df = df.drop(columns=["Timestamp"], errors="ignore")

        # Prepare phishing features
        elif dataset_name == "phishing":

            # Raw URLs are not used as model features
            df = df.drop(columns=["url"], errors="ignore")

        # Prepare Android features
        elif dataset_name == "android":

            # Convert unknown values into missing values
            df = df.replace("?", np.nan)

            # Convert the feature column to numeric
            feature_column = "TelephonyManager.getSimCountryIso"

            df[feature_column] = pd.to_numeric(
                df[feature_column],
                errors="coerce"
            )

            # Convert target labels into readable names
            df[target_column] = df[target_column].replace({
                "B": "Benign",
                "S": "Malware"
            })

        print("Shape after basic cleaning:", df.shape)
        print("\nClass distribution:")
        print(df[target_column].value_counts())

        print("\nTotal missing values:", df.isnull().sum().sum())

        X = df.drop(columns=[target_column])
        y = df[target_column]

        return X, y

    def split_data(self, X, y, test_size=0.2, random_state=42):

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

        print("\nTraining records:", len(X_train))
        print("Testing records:", len(X_test))

        return X_train, X_test, y_train, y_test

    def preprocess_data(self, X_train, X_test):

        numeric_columns = X_train.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_columns = X_train.select_dtypes(
            exclude=["number"]
        ).columns.tolist()

        # Prepare numerical features
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        # Prepare categorical features
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        # Combine both preprocessing pipelines
        preprocessor = ColumnTransformer([
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns)
        ])

        # Learn preprocessing rules from training data only
        X_train_processed = preprocessor.fit_transform(X_train)

        # Apply the same rules to testing data
        X_test_processed = preprocessor.transform(X_test)

        print("\nPreprocessing completed.")
        print("Training feature shape:", X_train_processed.shape)
        print("Testing feature shape:", X_test_processed.shape)

        return X_train_processed, X_test_processed, preprocessor
