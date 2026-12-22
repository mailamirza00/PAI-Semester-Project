
import pandas as pd

from src.data_manager import DataSetManager
from src.model_benchmark import ModelBenchmark
from src.visualizer import Visualizer


def main():

    manager = DataSetManager()
    visualizer = Visualizer()
    benchmark = ModelBenchmark()

    dataset_names = [
        "network",
        "phishing",
        "android"
    ]

    all_results = []

    for dataset_name in dataset_names:

        print("\n====================================")
        print("PROCESSING", dataset_name.upper(), "DATASET")
        print("====================================")

        # Load dataset
        X, y = manager.load_dataset(dataset_name)

        # Create EDA visualizations
        visualizer.create_visualizations(
            X,
            y,
            dataset_name
        )

        # Split dataset
        X_train, X_test, y_train, y_test = manager.split_data(
            X,
            y
        )

        # Preprocess dataset
        X_train_scaled, X_test_scaled, preprocessor = manager.preprocess_data(
            X_train,
            X_test
        )

        # Train and evaluate models
        results = benchmark.train_and_evaluate(
            X_train,
            X_test,
            X_train_scaled,
            X_test_scaled,
            y_train,
            y_test,
            dataset_name
        )

        # Create model visualizations
        visualizer.create_model_visualizations(
            results,
            dataset_name,
            sorted(y.unique())
        )

        # Collect results for the final CSV
        for model_name, model_results in results.items():

            train_result = model_results["Training"]
            test_result = model_results["Testing"]

            all_results.append({
                "Dataset": dataset_name,
                "Model": model_name,
                "Training Accuracy": train_result["Accuracy"],
                "Testing Accuracy": test_result["Accuracy"],
                "Precision": test_result["Precision"],
                "Recall": test_result["Recall"],
                "F1 Score": test_result["F1 Score"],
                "Macro Recall": test_result["Macro Recall"],
                "Macro F1": test_result["Macro F1"]
            })
        print("\nDecision Tree depth analysis:")
        print(benchmark.depth_analysis(X_train_scaled, y_train))
        print("\nCompleted:", dataset_name)

    # Save results from all datasets
    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        "outputs/model_results.csv",
        index=False
    )

    print("\n====================================")
    print("ALL DATASETS PROCESSED SUCCESSFULLY")
    print("====================================")

    print("\nFinal Model Results:")
    print(results_df)

    print("\nResults saved to outputs/model_results.csv")


if __name__ == "__main__":
    main()
