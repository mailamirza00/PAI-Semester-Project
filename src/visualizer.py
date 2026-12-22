import os
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt


class Visualizer:

    def __init__(self, output_folder="outputs/figures"):       
        os.makedirs(output_folder, exist_ok=True)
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

    def plot_model_comparison(self, results, dataset_name):

        model_names = []
        accuracy = []
        precision = []
        recall = []
        f1_scores = []

        # Collect testing metrics
        for model_name, model_results in results.items():

            test_result = model_results["Testing"]

            model_names.append(model_name)
            accuracy.append(test_result["Accuracy"])
            precision.append(test_result["Precision"])
            recall.append(test_result["Recall"])
            f1_scores.append(test_result["F1 Score"])

        results_df = pd.DataFrame({
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1_scores
        }, index=model_names)

        # Create comparison chart
        results_df.plot(
            kind="bar",
            figsize=(13, 7)
        )

        plt.title(dataset_name + " Model Performance Comparison")
        plt.xlabel("Models")
        plt.ylabel("Score")
        plt.ylim(0, 1.05)
        plt.xticks(rotation=25, ha="right")
        plt.legend(loc="lower right")
        plt.tight_layout()

        file_path = self.output_folder + "/" + dataset_name + "_model_comparison.png"

        plt.savefig(file_path)
        plt.close()

        print("Saved:", file_path)

    def plot_confusion_matrices(self, results, dataset_name, class_names):

        model_names = list(results.keys())

        plt.figure(figsize=(15, 10))

        for index, model_name in enumerate(model_names):

            confusion = results[model_name]["Testing"]["Confusion Matrix"]

            plt.subplot(2, 3, index + 1)

            plt.imshow(
                confusion,
                cmap="Blues"
            )

            plt.title(model_name)
            plt.xlabel("Predicted Class")
            plt.ylabel("Actual Class")

            plt.xticks(
                range(len(class_names)),
                class_names
            )

            plt.yticks(
                range(len(class_names)),
                class_names
            )

            for row in range(len(class_names)):
                for column in range(len(class_names)):

                    plt.text(
                        column,
                        row,
                        confusion[row, column],
                        ha="center",
                        va="center"
                    )

        plt.suptitle(dataset_name + " Confusion Matrices")
        plt.tight_layout()

        file_path = self.output_folder + "/" + dataset_name + "_confusion_matrices.png"

        plt.savefig(file_path)
        plt.close()

        print("Saved:", file_path)

    def create_visualizations(self, X, y, dataset_name):

        print("\nCreating visualizations for", dataset_name)

        self.plot_class_distribution(y, dataset_name)

        self.plot_feature_distributions(X, dataset_name)

        self.plot_features_by_class(X, y, dataset_name)
        
        self.plot_correlation_heatmap(X, dataset_name)

        print("EDA visualizations completed.")

    def create_model_visualizations(self, results, dataset_name, class_names):

        print("\nCreating model visualizations for", dataset_name)

        self.plot_model_comparison(results, dataset_name)

        self.plot_confusion_matrices(
            results,
            dataset_name,
            class_names
        )

        print("Model visualizations completed.")
    def plot_features_by_class(self, X, y, dataset_name):
        """Plots of the six features most correlated with the class."""
        codes = pd.Series(pd.factorize(y)[0], index=X.index)
        top = X.loc[:, X.nunique() > 1].corrwith(codes).abs().nlargest(6).index

        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        for axis, column in zip(axes.flat, top):
            if X[column].nunique() <= 2:
                sns.barplot(x=y, y=X[column], ax=axis, errorbar=None)
            else:
                sns.boxplot(x=y, y=X[column], ax=axis, showfliers=False)

        fig.suptitle(dataset_name + " Features by Class")
        fig.tight_layout()
        fig.savefig(f"{self.output_folder}/{dataset_name}_features_by_class.png")
        plt.close(fig)
