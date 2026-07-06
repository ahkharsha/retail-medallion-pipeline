# Databricks notebook source

# MAGIC %md
# MAGIC # Stage 4: ML Layer — K-Means Clustering + Anomaly Detection
# MAGIC 
# MAGIC **Source:** `default.silver_products` (row-level clean data)  
# MAGIC **Target:** `default.gold_ml_segments` (products with cluster labels and anomaly flags)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: DDL — ML Output Table

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE TABLE IF NOT EXISTS default.gold_ml_segments (
# MAGIC     product_title       STRING      COMMENT 'Product name',
# MAGIC     price               DOUBLE      COMMENT 'Product price',
# MAGIC     star_rating         DOUBLE      COMMENT 'Product star rating',
# MAGIC     price_tier          STRING      COMMENT 'Rule-based tier from Silver layer',
# MAGIC     ml_cluster          INT         COMMENT 'K-Means cluster assignment (0, 1, or 2)',
# MAGIC     cluster_label       STRING      COMMENT 'Human-readable cluster label',
# MAGIC     is_price_anomaly    BOOLEAN     COMMENT 'TRUE if price deviates >2 std devs from tier mean',
# MAGIC     anomaly_reason      STRING      COMMENT 'Explanation of anomaly flag',
# MAGIC     model_run_at        TIMESTAMP   COMMENT 'Timestamp of ML model execution'
# MAGIC )
# MAGIC USING DELTA
# MAGIC COMMENT 'Gold ML layer: Product segments from K-Means with anomaly detection';

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Load Silver Data

# COMMAND ----------

silver_df = spark.table("default.silver_products")
pdf = silver_df.select("product_title", "price", "star_rating", "price_tier").toPandas()

print(f"Loaded {len(pdf)} records from Silver")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: K-Means Clustering

# COMMAND ----------

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np

# Feature matrix
features = pdf[["price", "star_rating"]].values

# Standardize features (K-Means is distance-based)
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# Fit K-Means
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
pdf["ml_cluster"] = kmeans.fit_predict(features_scaled)

# Cluster centroids (original scale)
centroids = scaler.inverse_transform(kmeans.cluster_centers_)
print("Cluster Centroids (Price, Star Rating):")
for i, c in enumerate(centroids):
    print(f"  Cluster {i}: Avg Price = {c[0]:.2f}, Avg Rating = {c[1]:.1f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Cluster Labels

# COMMAND ----------

# Map clusters to readable labels based on centroid price
centroid_prices = centroids[:, 0]
sorted_indices = np.argsort(centroid_prices)

label_map = {}
labels = ["Value Picks", "Core Collection", "Premium Selection"]
for rank, cluster_id in enumerate(sorted_indices):
    label_map[cluster_id] = labels[rank]

pdf["cluster_label"] = pdf["ml_cluster"].map(label_map)

print("Cluster Mapping:")
for cluster_id, label in sorted(label_map.items()):
    count = (pdf["ml_cluster"] == cluster_id).sum()
    print(f"  Cluster {cluster_id} -> '{label}' ({count} products)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Anomaly Detection

# COMMAND ----------

# Flag products where price deviates >2 std devs from tier mean
tier_stats = pdf.groupby("price_tier")["price"].agg(["mean", "std"]).reset_index()
tier_stats.columns = ["price_tier", "tier_mean", "tier_std"]

print("Tier Statistics:")
for _, row in tier_stats.iterrows():
    print(f"  {row['price_tier']}: Mean = {row['tier_mean']:.2f}, Std = {row['tier_std']:.2f}")
    print(f"    Normal range: {row['tier_mean'] - 2*row['tier_std']:.2f} — {row['tier_mean'] + 2*row['tier_std']:.2f}")

pdf = pdf.merge(tier_stats, on="price_tier", how="left")

pdf["is_price_anomaly"] = (
    (pdf["price"] > pdf["tier_mean"] + 2 * pdf["tier_std"]) |
    (pdf["price"] < pdf["tier_mean"] - 2 * pdf["tier_std"])
)

pdf["anomaly_reason"] = pdf.apply(
    lambda row: (
        f"Price {row['price']:.2f} is {abs(row['price'] - row['tier_mean']) / row['tier_std']:.1f} "
        f"std devs from {row['price_tier']} tier mean ({row['tier_mean']:.2f})"
        if row["is_price_anomaly"] else "Within normal range"
    ),
    axis=1
)

anomaly_count = pdf["is_price_anomaly"].sum()
print(f"\nAnomalies detected: {anomaly_count} / {len(pdf)} ({anomaly_count/len(pdf)*100:.1f}%)")

if anomaly_count > 0:
    print("\nAnomalous Products:")
    for _, row in pdf[pdf["is_price_anomaly"]].iterrows():
        print(f"  '{row['product_title'][:40]}' — {row['anomaly_reason']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Visualization

# COMMAND ----------

import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Cluster plot
sns.scatterplot(
    data=pdf, x="price", y="star_rating", hue="cluster_label",
    palette="viridis", s=100, alpha=0.7, ax=axes[0]
)
axes[0].set_title("K-Means Product Segmentation", fontsize=14)
axes[0].set_xlabel("Price")
axes[0].set_ylabel("Star Rating")

# Anomaly plot
colors = ["red" if a else "steelblue" for a in pdf["is_price_anomaly"]]
axes[1].scatter(pdf["price"], pdf["star_rating"], c=colors, s=100, alpha=0.7)
axes[1].set_title("Pricing Anomaly Detection (Red = Anomaly)", fontsize=14)
axes[1].set_xlabel("Price")
axes[1].set_ylabel("Star Rating")

plt.tight_layout()
display(plt)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: Write to Gold ML Table

# COMMAND ----------

from pyspark.sql.functions import current_timestamp

ml_output = pdf[["product_title", "price", "star_rating", "price_tier", 
                  "ml_cluster", "cluster_label", "is_price_anomaly", "anomaly_reason"]]

ml_spark_df = spark.createDataFrame(ml_output)
ml_spark_df = ml_spark_df.withColumn("model_run_at", current_timestamp())

ml_spark_df.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable("default.gold_ml_segments")

ml_count = spark.table("default.gold_ml_segments").count()
print(f"Gold ML table loaded: {ml_count} records, 3 clusters, {anomaly_count} anomalies")

# COMMAND ----------

dbutils.notebook.exit(f"ML complete: {ml_count} records, 3 clusters, {anomaly_count} anomalies")
