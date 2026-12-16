
import pandas as pd
import matplotlib.pyplot as plt


class Visualizer:

    def __init__(self, output_folder="outputs/figures"):
        self.output_folder = output_folder

    def plot_class_distribution(self, y, dataset_name):

        class_counts = y.value_counts()

        plt.figure(figsize=(8, 5))

        plt.bar(
            class_counts.index.astype(str),
            class_counts.values
        )

        plt.title(dataset_name + " Class Distribution")
        plt.xlabel("Class")
        plt.ylabel("Number of Records")
        plt.xticks(rotation=15)

        plt.tight_layout()

        file_path = self.output_folder + "/" + dataset_name + "_class_distribution.png"

        plt.savefig(file_path)
        plt.close()

        print("Saved:", file_path)

    def plot_feature_distributions(self, X, dataset_name):

        # Use a sample to reduce memory usage
        sample = X.sample(
            n=min(10000, len(X)),
            random_state=42
        )

        # Select numerical features
        numeric_columns = sample.select_dtypes(
            include=["number"]
        ).columns.tolist()

        if len(numeric_columns) == 0:
            print("No numerical features available.")
            return

        # Select up to six features with highest variance
        selected_columns = sample[numeric_columns].var().nlargest(
            min(6, len(numeric_columns))
        ).index.tolist()

        plt.figure(figsize=(12, 8))

        for index, column in enumerate(selected_columns):

            plt.subplot(2, 3, index + 1)

            plt.hist(
                sample[column].dropna(),
                bins=30
            )

            plt.title(column)
            plt.xlabel("Feature Value")
            plt.ylabel("Frequency")

        plt.suptitle(dataset_name + " Feature Distributions")

        plt.tight_layout()

        file_path = self.output_folder + "/" + dataset_name + "_feature_distributions.png"

        plt.savefig(file_path)
        plt.close()

        print("Saved:", file_path)

    def plot_correlation_heatmap(self, X, dataset_name):

        # Use a sample to reduce memory usage
        sample = X.sample(
            n=min(10000, len(X)),
            random_state=42
        )

        numeric_data = sample.select_dtypes(
            include=["number"]
        )

        if numeric_data.shape[1] == 0:
            print("No numerical features available.")
            return

        # Select up to 15 features with highest variance
        selected_columns = numeric_data.var().nlargest(
            min(15, numeric_data.shape[1])
        ).index.tolist()

        correlation = numeric_data[selected_columns].corr()

        plt.figure(figsize=(12, 9))

        plt.imshow(
            correlation,
            cmap="coolwarm",
            vmin=-1,
            vmax=1
        )

        plt.colorbar(label="Correlation")

        plt.xticks(
            range(len(selected_columns)),
            selected_columns,
            rotation=90
        )

        plt.yticks(
            range(len(selected_columns)),
            selected_columns
        )

        plt.title(dataset_name + " Feature Correlation")

        plt.tight_layout()

        file_path = self.output_folder + "/" + dataset_name + "_correlation_heatmap.png"

        plt.savefig(file_path)
        plt.close()

        print("Saved:", file_path)

    def create_visualizations(self, X, y, dataset_name):

        print("\nCreating visualizations for", dataset_name)

        self.plot_class_distribution(y, dataset_name)

        self.plot_feature_distributions(X, dataset_name)

        self.plot_correlation_heatmap(X, dataset_name)

        print("All visualizations completed.")
