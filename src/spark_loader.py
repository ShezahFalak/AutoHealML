from src.spark_session import spark


def load_dataset(path):
    """
    Load dataset using Spark DataFrame
    """

    df = spark.read.csv(
        path,
        header=True,
        inferSchema=True
    )

    print("Dataset Loaded with Spark")

    df.show(5)
    df.printSchema()

    return df

def spark_to_ml(df):
    """
    Convert Spark DataFrame to ML features and labels
    """

    pandas_df = df.toPandas()

    X = pandas_df.drop("Class", axis=1).values
    y = pandas_df["Class"].values

    return X, y

def generate_batches(df, num_batches=10):
    """
    Create Spark batches for streaming simulation
    """

    weights = [1.0 / num_batches] * num_batches

    batches = df.randomSplit(weights)

    return batches