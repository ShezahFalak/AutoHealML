from pyspark.sql import SparkSession


def create_spark_session():
    
    spark = SparkSession.builder \
        .appName("AutoHealML") \
        .getOrCreate()

    return spark


def load_big_dataset(path):

    spark = create_spark_session()

    df = spark.read.csv(
        path,
        header=True,
        inferSchema=True
    )

    print("Dataset loaded using Spark")

    df.show(5)

    return df

def spark_to_training_data(df):

    pandas_df = df.toPandas()

    X = pandas_df.drop("Class", axis=1).values
    y = pandas_df["Class"].values

    return X, y

def preprocess_spark_data(df):
    """
    Clean Spark DataFrame and separate features + label
    """

    # Drop rows with null values
    df = df.dropna()

    # Separate label column
    label_df = df.select("Class")

    # Features = everything except label
    features_df = df.drop("Class")

    return features_df, label_df


def spark_batch_to_pandas(batch):
    """
    Convert Spark batch to pandas DataFrame
    """

    return batch.toPandas()


def generate_spark_batches(df, num_batches=10):
    """
    Split Spark DataFrame into batches
    """

    weights = [1.0 / num_batches] * num_batches

    batches = df.randomSplit(weights)

    return batches