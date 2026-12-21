
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split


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
        df = df.dropna(subset=[target_column])

        # Prepare network intrusion labels
        if dataset_name == "network":

            df[target_column] = df[target_column].replace({
                "FTP-BruteForce": "Malicious",
                "SSH-Bruteforce": "Malicious",
                "Benign": "Benign"
            })

            # Remove timestamp because it is not a model feature
            df = df.drop(columns=["Timestamp"], errors="ignore")

            # Select 1% of records from each class
            df = df.groupby(
                target_column,
                group_keys=False
            ).sample(
                frac=0.01,
                random_state=42
            ).reset_index(drop=True)

            print("Shape after sampling:", df.shape)

        # Prepare phishing features
        elif dataset_name == "phishing":

            # Raw URLs are not used as model features
            df = df.drop(columns=["url"], errors="ignore")

        # Prepare Android features
        elif dataset_name == "android":

            feature_column = "TelephonyManager.getSimCountryIso"

            # Replace unknown values with missing values
            if feature_column in df.columns:
                df[feature_column] = df[feature_column].replace(
                    "?", np.nan
                )

            # Convert target labels into readable names
            df[target_column] = df[target_column].replace({
                "B": "Benign",
                "S": "Malware"
            })

        # Separate target from input features
        y = df[target_column].copy()
        df = df.drop(columns=[target_column])

        # Convert all input features to float32
        # This reduces memory usage
        for column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            ).astype(np.float32)

            # Replace infinite values with missing values
            df[column] = df[column].replace(
                [np.inf, -np.inf],
                np.nan
            )

        X = df

        print("Shape after basic cleaning:", X.shape)

        print("\nClass distribution:")
        print(y.value_counts())

        print("\nTotal missing feature values:", X.isnull().sum().sum())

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

        # Convert DataFrames into smaller numerical arrays
        X_train_processed = X_train.to_numpy(
            dtype=np.float32,
            copy=True
        )

        X_test_processed = X_test.to_numpy(
            dtype=np.float32,
            copy=True
        )

        numeric_columns = X_train.columns.tolist()

        medians = []

        # Handle missing values one column at a time
        for index in range(len(numeric_columns)):

            median_value = np.nanmedian(
                X_train_processed[:, index]
            )

            # Handle columns containing only missing values
            if np.isnan(median_value):
                median_value = 0.0

            medians.append(median_value)

            # Fill missing values using training median
            np.nan_to_num(
                X_train_processed[:, index],
                copy=False,
                nan=median_value
            )

            np.nan_to_num(
                X_test_processed[:, index],
                copy=False,
                nan=median_value
            )

        # Calculate scaling values from training data only
        means = X_train_processed.mean(
            axis=0,
            dtype=np.float64
        ).astype(np.float32)

        standard_deviations = X_train_processed.std(
            axis=0,
            dtype=np.float64
        ).astype(np.float32)

        # Avoid division by zero for constant features
        standard_deviations[standard_deviations == 0] = 1.0

        # Standardize training and testing features
        X_train_processed -= means
        X_train_processed /= standard_deviations

        X_test_processed -= means
        X_test_processed /= standard_deviations

        print("\nPreprocessing completed.")
        print("Training feature shape:", X_train_processed.shape)
        print("Testing feature shape:", X_test_processed.shape)

        # Store preprocessing information
        preprocessor = {
            "columns": numeric_columns,
            "medians": medians,
            "means": means,
            "standard_deviations": standard_deviations
        }

        return X_train_processed, X_test_processed, preprocessor
