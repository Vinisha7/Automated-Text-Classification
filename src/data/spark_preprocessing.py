import os
import shutil
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    length,
    lower,
    regexp_replace,
    trim,
    when,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_TRAIN_FILE = PROJECT_ROOT / "data" / "raw" / "ag_news_train.csv"
RAW_TEST_FILE = PROJECT_ROOT / "data" / "raw" / "ag_news_test.csv"

SPARK_OUTPUT_DIR = PROJECT_ROOT / "data" / "spark_processed"

TRAIN_OUTPUT_DIR = SPARK_OUTPUT_DIR / "train"
TEST_OUTPUT_DIR = SPARK_OUTPUT_DIR / "test"


def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder
        .appName("AutomatedTextClassificationPreprocessing")
        .master("local[2]")
        .config("spark.driver.memory", "512m")
        .config("spark.executor.memory", "512m")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.default.parallelism", "2")
        .getOrCreate()
    )


def clean_dataframe(dataframe):
    return (
        dataframe
        .dropna(subset=["text", "label"])
        .dropDuplicates(["text"])
        .withColumn("text", trim(col("text")))
        .withColumn("clean_text", lower(col("text")))
        .withColumn(
            "clean_text",
            regexp_replace(col("clean_text"), r"[^a-zA-Z0-9\s]", " "),
        )
        .withColumn(
            "clean_text",
            regexp_replace(col("clean_text"), r"\s+", " "),
        )
        .withColumn("clean_text", trim(col("clean_text")))
        .withColumn("text_length", length(col("clean_text")))
        .withColumn(
            "category",
            when(col("label") == 0, "World")
            .when(col("label") == 1, "Sports")
            .when(col("label") == 2, "Business")
            .when(col("label") == 3, "Sci/Tech")
            .otherwise("Unknown"),
        )
        .filter(col("text_length") > 0)
        .select(
            "text",
            "clean_text",
            col("label").cast("integer"),
            "category",
            "text_length",
        )
    )


def write_dataframe(dataframe, output_directory: Path) -> None:
    if output_directory.exists():
        shutil.rmtree(output_directory)

    (
        dataframe
        .coalesce(1)
        .write
        .mode("overwrite")
        .option("header", True)
        .csv(str(output_directory))
    )


def main() -> None:
    if not RAW_TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training file was not found: {RAW_TRAIN_FILE}"
        )

    if not RAW_TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test file was not found: {RAW_TEST_FILE}"
        )

    os.makedirs(SPARK_OUTPUT_DIR, exist_ok=True)

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    try:
        print("Reading raw datasets with Spark...")

        train_dataframe = (
            spark.read
            .option("header", True)
            .option("inferSchema", False)
            .csv(str(RAW_TRAIN_FILE))
            .limit(2000)
        )

        test_dataframe = (
            spark.read
            .option("header", True)
            .option("inferSchema", False)
            .csv(str(RAW_TEST_FILE))
            .limit(500)
        )
        train_dataframe = train_dataframe.withColumn(
            "label", col("label").try_cast("integer")
        ).filter(col("label").isNotNull())

        test_dataframe = test_dataframe.withColumn(
            "label", col("label").try_cast("integer")
        ).filter(col("label").isNotNull())

        print("Cleaning training dataset...")
        clean_train_dataframe = clean_dataframe(train_dataframe)

        print("Cleaning test dataset...")
        clean_test_dataframe = clean_dataframe(test_dataframe)

        # print("Raw training rows:", train_dataframe.count())
        # print("Clean training rows:", clean_train_dataframe.count())

        # print("Raw test rows:", test_dataframe.count())
        # print("Clean test rows:", clean_test_dataframe.count())

        # print("\nTraining category distribution:")
        # clean_train_dataframe.groupBy("category").count().orderBy(
        #     "category"
        # ).show()

        # print("\nSample processed records:")
        # clean_train_dataframe.select(
        #     "clean_text",
        #     "category",
        #     "text_length",
        # ).show(5, truncate=70)

        print("Saving Spark-processed datasets...")

        write_dataframe(clean_train_dataframe, TRAIN_OUTPUT_DIR)
        write_dataframe(clean_test_dataframe, TEST_OUTPUT_DIR)

        print("\nSpark preprocessing completed successfully.")
        print(f"Training output: {TRAIN_OUTPUT_DIR}")
        print(f"Testing output: {TEST_OUTPUT_DIR}")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()