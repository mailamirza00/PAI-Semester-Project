import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class DataSetManager:
    """Loads, inspects, cleans, splits and preprocesses the three datasets"""

    INFO = {
        "network": ("network_intrusion.csv", "Label"),
        "phishing": ("phishing.csv", "status"),
        "android": ("android_malware.csv", "class"),
    }

    def __init__(self, data_folder="data", network_sample=20000):
        self.data_folder = data_folder
        self.network_sample = network_sample

    def load_dataset(self, name):
        """Return cleaned features X and labels y."""
        if name not in self.INFO:
            raise ValueError("Unknown dataset name: " + name)
        file_name, target = self.INFO[name]
        df = pd.read_csv(f"{self.data_folder}/{file_name}", low_memory=False)
        print(f"\n{name}: original shape {df.shape}")
        print("Missing values:", df.isna().sum().sum(), "| Duplicate rows:", df.duplicated().sum())
        df = df.dropna(subset=[target])

        if name == "network":
            # Corrupted rows: wrong capture date or negative duration
            df = df[df["Timestamp"].str[:10].str.endswith("2018", na=False)]
            df = df[df["Flow Duration"] >= 0]
            # Dst Port gives the answer away (FTP=21, SSH=22): target leakage
            df = df.drop(columns=["Timestamp", "Dst Port"])
            df[target] = np.where(df[target] == "Benign", "Benign", "Malicious")
        elif name == "phishing":
            df = df.drop(columns=["url"])
        else:
            df[target] = df[target].map({"B": "Benign", "S": "Malware"})

        y = df[target]
        X = df.drop(columns=target).apply(pd.to_numeric, errors="coerce")
        X = X.astype(np.float32).replace([np.inf, -np.inf], np.nan)

        # Identical rows must not end up in both train and test
        keep = ~X.assign(_y=y).duplicated()
        X, y = X[keep], y[keep]
        print("Rows after removing duplicates:", len(X))

        self.report_outliers(X)

        if name == "network" and len(X) > self.network_sample:
            X, _, y, _ = train_test_split(X, y, train_size=self.network_sample, stratify=y, random_state=42)

        print("Final shape:", X.shape)
        print(y.value_counts())
        return X, y

    def report_outliers(self, X):
        """Print how many values fall outside 1.5 * IQR (non-binary columns).

        Outliers are reported but kept: extreme flows or URLs may be attacks.
        """
        numeric = X.loc[:, X.nunique() > 2]
        if numeric.shape[1] == 0:
            print("Outliers: not applicable (all features are binary)")
            return
        q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
        spread = q3 - q1
        outside = (numeric < q1 - 1.5 * spread) | (numeric > q3 + 1.5 * spread)
        print(f"Outliers (IQR rule): {outside.to_numpy().mean():.1%} of values")

    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Stratified train/test split with a fixed seed."""
        return train_test_split(X, y, test_size=test_size,random_state=random_state, stratify=y)

    def preprocess_data(self, X_train, X_test):
        """Median imputation and standard scaling, fitted on training data only"""
        preprocessor = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ])
        return (preprocessor.fit_transform(X_train), preprocessor.transform(X_test), preprocessor)
    