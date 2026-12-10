from src.data_analysis import (
    prepare_data,
    run_regression,
    run_classification,
    save_results
)
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark import StorageLevel
from src.reader import read_tsv
from src.schemas import TITLE_BASICS_SCHEMA, TITLE_RATINGS_SCHEMA
from src.cleaning import clean_title_basics, clean_title_ratings


project_dir = Path(__file__).resolve().parent
data_dir = project_dir.parent / "data" / "imdb"

spark = (
    SparkSession.builder
    .appName("IMDB_Data_Analysis")
    .master("local[4]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

basics = read_tsv(
    spark,
    data_dir / "title.basics.tsv.gz",
    TITLE_BASICS_SCHEMA
)

ratings = read_tsv(
    spark,
    data_dir / "title.ratings.tsv.gz",
    TITLE_RATINGS_SCHEMA
)

basics = clean_title_basics(basics)
ratings = clean_title_ratings(ratings)

data = (
    basics
    .filter(F.col("titleType") == "movie")
    .filter(F.col("isAdult") == 0)
    .join(ratings, "tconst", "inner")
    .select(
        "tconst",
        "primaryTitle",
        "startYear",
        "runtimeMinutes",
        "genres",
        "averageRating",
        "numVotes"
    )
    .persist(StorageLevel.MEMORY_AND_DISK)
)

print("\n=== DATASET OVERVIEW ===")
print("Number of rows:", data.count())
print("Number of columns:", len(data.columns))
data.printSchema()
data.show(10, truncate=False)

prepared = prepare_data(data).persist(
    StorageLevel.MEMORY_AND_DISK
)

print("\n=== PREPARED DATASET ===")
print("Number of rows:", prepared.count())

prepared.select(
    "startYear",
    "runtimeMinutes",
    "genres",
    "averageRating",
    "label",
    "features"
).show(10, truncate=False)

print("\n=== NUMERIC STATISTICS ===")
prepared.select(
    "startYear",
    "runtimeMinutes",
    "averageRating",
    "numVotes"
).describe().show()

print("\n=== CLASS DISTRIBUTION ===")
prepared.groupBy("label").agg(
    F.count("*").alias("count"),
    F.round(F.avg("averageRating"), 3).alias("mean_rating")
).orderBy("label").show()

print("\n=== TRAIN TEST SPLIT ===")

train, test = prepared.select(
    "primaryTitle",
    "features",
    "averageRating",
    "label"
).randomSplit([0.8, 0.2], seed=42)

train = train.cache()
test = test.cache()

print("Training records:", train.count())
print("Testing records:", test.count())

print("\nTraining class distribution:")
train.groupBy("label").count().orderBy("label").show()

print("\nTesting class distribution:")
test.groupBy("label").count().orderBy("label").show()

prepared.unpersist()
data.unpersist()

output_dir = project_dir / "outputs" / "analysis_results"
output_dir.mkdir(parents=True, exist_ok=True)

print("\n=== REGRESSION MODELS ===")

regression_results = run_regression(train, test)

save_results(
    regression_results,
    output_dir / "regression_metrics.csv"
)

print("\n=== REGRESSION COMPARISON ===")
spark.createDataFrame(regression_results).select(
    "model",
    "train_rmse",
    "rmse",
    "r2",
    "training_time"
).show(truncate=False)

print("\n=== CLASSIFICATION MODELS ===")

classification_results = run_classification(train, test)

save_results(
    classification_results,
    output_dir / "classification_metrics.csv"
)

print("\n=== CLASSIFICATION COMPARISON ===")
spark.createDataFrame(classification_results).select(
    "model",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "train_f1",
    "training_time"
).show(truncate=False)

train.unpersist()
test.unpersist()

print("\n=== ANALYSIS COMPLETED ===")
print(f"Results saved to: {output_dir}")

spark.stop()