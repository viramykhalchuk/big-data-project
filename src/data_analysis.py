from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
import csv
import time
from pyspark.ml.regression import (
    LinearRegression,
    RandomForestRegressor,
    GBTRegressor
)
from pyspark.ml.classification import (
    LogisticRegression,
    RandomForestClassifier,
    GBTClassifier
)
from pyspark.ml.evaluation import RegressionEvaluator

GENRES = [
    "Action", "Adventure", "Animation", "Biography",
    "Comedy", "Crime", "Documentary", "Drama",
    "Family", "Fantasy", "Film-Noir", "History",
    "Horror", "Music", "Musical", "Mystery",
    "Romance", "Sci-Fi", "Sport", "Thriller",
    "War", "Western"
]

def prepare_data(df):
    prepared = (
        df.filter(F.col("startYear").between(1900, 2026))
        .filter(F.col("runtimeMinutes").between(40, 300))
        .filter(F.col("averageRating").between(1, 10))
        .filter(F.col("numVotes") >= 100)
        .filter(F.col("genres") != "Unknown")
        .withColumn(
            "label",
            F.when(F.col("averageRating") >= 7.0, 1.0)
            .otherwise(0.0)
        )
    )
    genre_columns = []
    for genre in GENRES:
        column_name = "genre_" + genre.replace("-", "_")
        prepared = prepared.withColumn(
            column_name,
            F.array_contains(
                F.split(F.col("genres"), ","),
                genre
            ).cast("double")
        )
        genre_columns.append(column_name)
    feature_columns = [
        "startYear",
        "runtimeMinutes"
    ] + genre_columns
    assembler = VectorAssembler(
        inputCols=feature_columns,
        outputCol="features"
    )
    return assembler.transform(prepared)

def run_regression(train, test):
    models = [
        (
            "Linear Regression",
            LinearRegression(
                featuresCol="features",
                labelCol="averageRating",
                maxIter=50
            )
        ),
        (
            "Random Forest Regressor",
            RandomForestRegressor(
                featuresCol="features",
                labelCol="averageRating",
                numTrees=30,
                maxDepth=8,
                seed=42
            )
        ),
        (
            "GBT Regressor",
            GBTRegressor(
                featuresCol="features",
                labelCol="averageRating",
                maxIter=30,
                maxDepth=5,
                seed=42
            )
        )
    ]
    rmse_evaluator = RegressionEvaluator(
        labelCol="averageRating",
        predictionCol="prediction",
        metricName="rmse"
    )
    r2_evaluator = RegressionEvaluator(
        labelCol="averageRating",
        predictionCol="prediction",
        metricName="r2"
    )
    results = []
    mean_rating = train.agg(
        F.avg("averageRating")
    ).first()[0]
    baseline = test.withColumn(
        "prediction",
        F.lit(mean_rating)
    )
    print("\n=== REGRESSION BASELINE ===")
    print("Baseline RMSE:", rmse_evaluator.evaluate(baseline))
    print("Baseline R2:", r2_evaluator.evaluate(baseline))
    for name, estimator in models:
        print(f"\nTraining {name}...", flush=True)
        start = time.perf_counter()
        model = estimator.fit(train)
        training_time = time.perf_counter() - start
        predictions = model.transform(test).cache()
        train_rmse = rmse_evaluator.evaluate(
            model.transform(train)
        )
        rmse = rmse_evaluator.evaluate(predictions)
        r2 = r2_evaluator.evaluate(predictions)
        results.append({
            "model": name,
            "train_rmse": round(train_rmse, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
            "training_time": round(training_time, 2)
        })
        print(f"Train RMSE: {train_rmse:.4f}")
        print(f"Test RMSE: {rmse:.4f}")
        print(f"R2: {r2:.4f}")
        print(f"Training time: {training_time:.2f} seconds")
        predictions.select(
            "primaryTitle",
            "averageRating",
            "prediction"
        ).show(5, truncate=30)
        predictions.unpersist()
    return results

def classification_metrics(predictions):
    row = predictions.agg(
        F.sum(F.when(
            (F.col("label") == 1) &
            (F.col("prediction") == 1), 1
        ).otherwise(0)).alias("tp"),
        F.sum(F.when(
            (F.col("label") == 0) &
            (F.col("prediction") == 0), 1
        ).otherwise(0)).alias("tn"),
        F.sum(F.when(
            (F.col("label") == 0) &
            (F.col("prediction") == 1), 1
        ).otherwise(0)).alias("fp"),
        F.sum(F.when(
            (F.col("label") == 1) &
            (F.col("prediction") == 0), 1
        ).otherwise(0)).alias("fn")
    ).first()
    tp, tn, fp, fn = row["tp"], row["tn"], row["fp"], row["fn"]
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn
    }


def run_classification(train, test):
    counts = {
        row["label"]: row["count"]
        for row in train.groupBy("label").count().collect()
    }
    total = sum(counts.values())
    weight_0 = total / (2 * counts[0.0])
    weight_1 = total / (2 * counts[1.0])
    weighted_train = train.withColumn(
        "classWeight",
        F.when(F.col("label") == 1, weight_1)
        .otherwise(weight_0)
    ).cache()
    weighted_train.count()
    print("\n=== CLASS WEIGHTS ===")
    print(f"Class 0 weight: {weight_0:.4f}")
    print(f"Class 1 weight: {weight_1:.4f}")
    baseline = test.withColumn("prediction", F.lit(0.0))
    print("\n=== CLASSIFICATION BASELINE ===")
    print(classification_metrics(baseline))
    models = [
        (
            "Logistic Regression",
            LogisticRegression(
                featuresCol="features",
                labelCol="label",
                weightCol="classWeight",
                maxIter=50
            )
        ),
        (
            "Random Forest Classifier",
            RandomForestClassifier(
                featuresCol="features",
                labelCol="label",
                weightCol="classWeight",
                numTrees=30,
                maxDepth=8,
                seed=42
            )
        ),
        (
            "GBT Classifier",
            GBTClassifier(
                featuresCol="features",
                labelCol="label",
                weightCol="classWeight",
                maxIter=30,
                maxDepth=5,
                seed=42
            )
        )
    ]
    results = []
    for name, estimator in models:
        print(f"\nTraining {name}...", flush=True)
        start = time.perf_counter()
        model = estimator.fit(weighted_train)
        training_time = time.perf_counter() - start
        predictions = model.transform(test).cache()
        metrics = classification_metrics(predictions)
        train_metrics = classification_metrics(
            model.transform(train)
        )
        result = {
            "model": name,
            **metrics,
            "train_f1": train_metrics["f1"],
            "training_time": round(training_time, 2)
        }
        results.append(result)
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-score: {metrics['f1']:.4f}")
        print(f"Train F1-score: {train_metrics['f1']:.4f}")
        print(f"Training time: {training_time:.2f} seconds")
        print("Confusion matrix:")
        predictions.groupBy(
            "label", "prediction"
        ).count().orderBy(
            "label", "prediction"
        ).show()
        predictions.unpersist()
    weighted_train.unpersist()
    return results

def save_results(results, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)