import sys
import os
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.spark_processor import (
    load_big_dataset,
    generate_spark_batches,
    spark_batch_to_pandas
)

from healing.healing_controller import healing_pipeline
import numpy as np


def simulate_drift():
    """
    Simulate drift severity for testing.
    """
    return np.random.uniform(0, 1)


def main():

    # Load dataset using Apache Spark
    df = load_big_dataset("data/creditcard.csv")

    # Generate Spark batches
    batches = generate_spark_batches(df)

    batch_id = 0

    for batch in batches:

        batch_id += 1
        print(f"\nProcessing Spark Batch {batch_id}")

        start_time = time.time()

        # Convert Spark batch to pandas
        batch_pd = spark_batch_to_pandas(batch)

        # Separate features and label
        X = batch_pd.drop("Class", axis=1).values
        y = batch_pd["Class"].values

        # Simulate drift
        drift_score = simulate_drift()

        # Run healing pipeline
        result = healing_pipeline(X, y, drift_score)

        end_time = time.time()

        print("Healing result:", result)
        print("Batch size:", len(batch_pd))
        print("Processing time:", round(end_time - start_time, 3), "sec")


if __name__ == "__main__":
    main()