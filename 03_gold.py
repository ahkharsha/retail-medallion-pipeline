# Databricks notebook source

# MAGIC %md
# MAGIC # Stage 3: Gold Layer — Aggregation, ML, Quality, and Insights
# MAGIC 
# MAGIC **Source:** `default.silver_products`  
# MAGIC **Target:** `default.gold_products` (row-level enriched), `default.gold_tier_summary` (aggregations)  
# MAGIC **Approach:** Enrich every row with ML features + aggregation context. Gold table is self-contained — stakeholders need only this table.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: DDL — Gold Tables

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE TABLE IF NOT EXISTS default.gold_products (
# MAGIC     product_id              STRING      COMMENT 'Surrogate key (UUID) — FK to Bronze and Silver',
# MAGIC     product_title           STRING      COMMENT 'Product name',
# MAGIC     price                   DOUBLE      COMMENT 'Product price',
# MAGIC     star_rating             DOUBLE      COMMENT 'Star rating (1-5)',
# MAGIC     stock_status            STRING      COMMENT 'Availability status',
# MAGIC     price_tier              STRING      COMMENT 'Rule-based tier: Budget, Mid-Range, Premium',
# MAGIC     ml_cluster              INT         COMMENT 'K-Means cluster ID (0, 1, or 2)',
# MAGIC     cluster_label           STRING      COMMENT 'Readable cluster label',
# MAGIC     is_price_anomaly        BOOLEAN     COMMENT 'TRUE if price >2 std devs from tier mean',
# MAGIC     anomaly_reason          STRING      COMMENT 'Explanation of anomaly flag',
# MAGIC     tier_avg_price          DOUBLE      COMMENT 'Average price of this product tier',
# MAGIC     tier_product_count      INT         COMMENT 'Total products in this tier',
# MAGIC     rank_in_tier            INT         COMMENT 'Price rank within tier (1 = most expensive)',
# MAGIC     deviation_from_tier_avg DOUBLE      COMMENT 'Price minus tier average',
# MAGIC     source_url              STRING      COMMENT 'Original scrape URL (backtrack to Bronze)',
# MAGIC     ingested_at             TIMESTAMP   COMMENT 'Original ingestion timestamp (backtrack to Bronze)',
# MAGIC     gold_processed_at       TIMESTAMP   COMMENT 'When this Gold record was created'
# MAGIC )
# MAGIC USING DELTA
# MAGIC COMMENT 'Gold layer: Fully enriched product data. product_id is the FK to trace back to Bronze/Silver.';

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE TABLE IF NOT EXISTS default.gold_tier_summary (
# MAGIC     price_tier          STRING      COMMENT 'Pricing tier',
# MAGIC     product_count       INT         COMMENT 'Products in tier',
# MAGIC     avg_price           DOUBLE      COMMENT 'Average price',
# MAGIC     min_price           DOUBLE      COMMENT 'Minimum price',
# MAGIC     max_price           DOUBLE      COMMENT 'Maximum price',
# MAGIC     price_stddev        DOUBLE      COMMENT 'Price standard deviation',
# MAGIC     avg_star_rating     DOUBLE      COMMENT 'Average star rating',
# MAGIC     anomaly_count       INT         COMMENT 'Anomalies flagged in this tier',
# MAGIC     report_generated_at TIMESTAMP   COMMENT 'Report timestamp'
# MAGIC )
# MAGIC USING DELTA
# MAGIC COMMENT 'Gold summary: Tier-level aggregations for dashboards and reporting';

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Load Silver Data

# COMMAND ----------

silver_df = spark.table("default.silver_products")
pdf = silver_df.toPandas()
silver_count = len(pdf)
print(f"Loaded {silver_count} records from Silver")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: K-Means Clustering

# COMMAND ----------

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np

features = pdf[["price", "star_rating"]].values

scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
pdf["ml_cluster"] = kmeans.fit_predict(features_scaled)

centroids = scaler.inverse_transform(kmeans.cluster_centers_)
centroid_prices = centroids[:, 0]
sorted_indices = np.argsort(centroid_prices)

label_map = {}
labels = ["Value Picks", "Core Collection", "Premium Selection"]
for rank, cluster_id in enumerate(sorted_indices):
    label_map[cluster_id] = labels[rank]

pdf["cluster_label"] = pdf["ml_cluster"].map(label_map)

print("K-Means clustering complete:")
for cid, label in sorted(label_map.items()):
    count = (pdf["ml_cluster"] == cid).sum()
    avg_p = centroids[cid][0]
    print(f"  Cluster {cid} -> '{label}' ({count} products, avg price {avg_p:.2f})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Anomaly Detection (2-Sigma)

# COMMAND ----------

tier_stats = pdf.groupby("price_tier")["price"].agg(["mean", "std"]).reset_index()
tier_stats.columns = ["price_tier", "tier_mean", "tier_std"]

pdf = pdf.merge(tier_stats, on="price_tier", how="left")

pdf["is_price_anomaly"] = (
    (pdf["price"] > pdf["tier_mean"] + 2 * pdf["tier_std"]) |
    (pdf["price"] < pdf["tier_mean"] - 2 * pdf["tier_std"])
)

pdf["anomaly_reason"] = pdf.apply(
    lambda row: (
        f"Price {row['price']:.2f} is {abs(row['price'] - row['tier_mean']) / row['tier_std']:.1f} "
        f"std devs from {row['price_tier']} mean ({row['tier_mean']:.2f})"
        if row["is_price_anomaly"] else "Within normal range"
    ),
    axis=1
)

anomaly_count = pdf["is_price_anomaly"].sum()
print(f"Anomalies: {anomaly_count} / {silver_count} ({anomaly_count/silver_count*100:.1f}%)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Tier Aggregation Context (Window Functions)

# COMMAND ----------

from pyspark.sql.functions import (
    col, avg as spark_avg, count as spark_count, 
    rank as spark_rank, round as spark_round, current_timestamp
)
from pyspark.sql.window import Window

# Convert back to Spark for window functions
gold_columns = [
    "product_id", "product_title", "price", "star_rating", "stock_status", "price_tier",
    "ml_cluster", "cluster_label", "is_price_anomaly", "anomaly_reason",
    "source_url", "ingested_at"
]
gold_spark_df = spark.createDataFrame(pdf[gold_columns])

# Window spec: partition by price_tier
tier_window = Window.partitionBy("price_tier")
tier_rank_window = Window.partitionBy("price_tier").orderBy(col("price").desc())

# Add tier-level context to every row
gold_enriched = gold_spark_df \
    .withColumn("tier_avg_price", spark_round(spark_avg("price").over(tier_window), 2)) \
    .withColumn("tier_product_count", spark_count("*").over(tier_window).cast("int")) \
    .withColumn("rank_in_tier", spark_rank().over(tier_rank_window).cast("int")) \
    .withColumn("deviation_from_tier_avg", spark_round(col("price") - spark_avg("price").over(tier_window), 2)) \
    .withColumn("gold_processed_at", current_timestamp())

print("Enriched with tier context: avg price, product count, rank, deviation")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Write Gold Products Table

# COMMAND ----------

gold_enriched.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable("default.gold_products")

gold_count = spark.table("default.gold_products").count()
print(f"Gold products table: {gold_count} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: Write Gold Tier Summary

# COMMAND ----------

# MAGIC %sql
# MAGIC INSERT OVERWRITE TABLE default.gold_tier_summary
# MAGIC SELECT
# MAGIC     price_tier,
# MAGIC     COUNT(*)                        AS product_count,
# MAGIC     ROUND(AVG(price), 2)            AS avg_price,
# MAGIC     ROUND(MIN(price), 2)            AS min_price,
# MAGIC     ROUND(MAX(price), 2)            AS max_price,
# MAGIC     ROUND(STDDEV(price), 2)         AS price_stddev,
# MAGIC     ROUND(AVG(star_rating), 2)      AS avg_star_rating,
# MAGIC     SUM(CASE WHEN is_price_anomaly = true THEN 1 ELSE 0 END) AS anomaly_count,
# MAGIC     current_timestamp()             AS report_generated_at
# MAGIC FROM default.gold_products
# MAGIC GROUP BY price_tier
# MAGIC ORDER BY price_tier;

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8: Visualization

# COMMAND ----------

import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Gold Layer Dashboard", fontsize=18, fontweight="bold", y=0.98)

# 1. Cluster scatter
sns.scatterplot(
    data=pdf, x="price", y="star_rating", hue="cluster_label",
    palette="viridis", s=100, alpha=0.7, ax=axes[0][0]
)
axes[0][0].set_title("K-Means Product Segmentation", fontsize=13)
axes[0][0].set_xlabel("Price")
axes[0][0].set_ylabel("Star Rating")

# 2. Anomaly scatter
colors = ["red" if a else "steelblue" for a in pdf["is_price_anomaly"]]
axes[0][1].scatter(pdf["price"], pdf["star_rating"], c=colors, s=100, alpha=0.7)
axes[0][1].set_title("Anomaly Detection (Red = Anomaly)", fontsize=13)
axes[0][1].set_xlabel("Price")
axes[0][1].set_ylabel("Star Rating")

# 3. Tier breakdown bar chart
tier_order = ["Budget", "Mid-Range", "Premium"]
tier_colors = ["#4CAF50", "#FF9800", "#9C27B0"]
tier_counts = pdf.groupby("price_tier").size().reindex(tier_order).fillna(0)
tier_avg_prices = pdf.groupby("price_tier")["price"].mean().reindex(tier_order).fillna(0)

bars = axes[1][0].bar(tier_order, tier_counts.values, color=tier_colors, edgecolor="#333", linewidth=1.2)
axes[1][0].set_title("Product Count by Price Tier", fontsize=13)
axes[1][0].set_ylabel("Count")
for bar, count, avg in zip(bars, tier_counts.values, tier_avg_prices.values):
    axes[1][0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{int(count)}\navg £{avg:.0f}", ha="center", fontsize=9, fontweight="bold")

# 4. Cluster distribution pie
cluster_counts = pdf["cluster_label"].value_counts()
axes[1][1].pie(
    cluster_counts.values, labels=cluster_counts.index, autopct="%1.0f%%",
    colors=["#81C784", "#64B5F6", "#FFB74D"], startangle=90,
    textprops={"fontsize": 10, "fontweight": "bold"},
    wedgeprops={"edgecolor": "#333", "linewidth": 1}
)
axes[1][1].set_title("ML Cluster Distribution", fontsize=13)

plt.tight_layout(rect=[0, 0, 1, 0.96])
display(plt)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 9: Data Quality Checks

# COMMAND ----------

quality_results = []

def check(name, passed, detail=""):
    status = "PASS" if passed else "FAIL"
    quality_results.append({"check": name, "passed": passed})
    print(f"  [{status}]  {name} — {detail}")

# Bronze checks
bronze_df = spark.table("default.bronze_products")
bronze_count = bronze_df.count()
check("Bronze: Row count > 0", bronze_count > 0, f"{bronze_count} rows")
check("Bronze: No null titles", bronze_df.filter(col("product_title").isNull()).count() == 0)

# Silver checks  
silver_spark = spark.table("default.silver_products")
silver_db_count = silver_spark.count()
check("Silver: Row count > 0", silver_db_count > 0, f"{silver_db_count} rows")
check("Silver: All 3 tiers exist", silver_spark.select("price_tier").distinct().count() == 3)
check("Silver: No null prices", silver_spark.filter(col("price").isNull()).count() == 0)

# Gold checks
gold_df = spark.table("default.gold_products")
check("Gold: Row count matches Silver", gold_df.count() == silver_db_count, f"Gold={gold_df.count()}, Silver={silver_db_count}")
check("Gold: 3 clusters present", gold_df.select("ml_cluster").distinct().count() == 3)
check("Gold: All have cluster labels", gold_df.filter(col("cluster_label").isNull()).count() == 0)
check("Gold: Anomaly ratio < 20%", anomaly_count / silver_count * 100 < 20, f"{anomaly_count/silver_count*100:.1f}%")
check("Gold: FK source_url populated", gold_df.filter(col("source_url").isNull()).count() == 0)

# Tier summary check
tier_sum = spark.table("default.gold_tier_summary")
tier_total = tier_sum.agg({"product_count": "sum"}).collect()[0][0]
check("Tier Summary: Counts match Gold", tier_total == gold_df.count(), f"Summary={tier_total}, Gold={gold_df.count()}")

total = len(quality_results)
passed = sum(1 for r in quality_results if r["passed"])
failed = total - passed

print(f"\nQuality: {passed}/{total} passed")
if failed > 0:
    raise Exception(f"{failed} quality checks failed")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 10: Executive Summary

# COMMAND ----------

from datetime import datetime

tier_rows = spark.table("default.gold_tier_summary").collect()
tiers = {r["price_tier"]: r for r in tier_rows}

lines = []
lines.append(f"Executive Summary — {gold_count} products across 3 tiers")
lines.append(f"{'='*55}")

for name in ["Budget", "Mid-Range", "Premium"]:
    if name in tiers:
        t = tiers[name]
        pct = round(t["product_count"] / gold_count * 100, 1)
        lines.append(f"  {name}: {t['product_count']} products ({pct}%) | Avg: {t['avg_price']} | Rating: {t['avg_star_rating']}")

lines.append(f"")
lines.append(f"ML Segmentation: 3 clusters (K-Means)")
for label, cid in sorted(label_map.items(), key=lambda x: x[1]):
    cnt = (pdf["ml_cluster"] == label).sum()
    if cnt > 0:
        lines.append(f"  {label_map.get(label, label)}: {cnt} products")

lines.append(f"")
if anomaly_count == 0:
    lines.append(f"Anomalies: None detected")
else:
    lines.append(f"Anomalies: {anomaly_count} products flagged ({anomaly_count/silver_count*100:.1f}%)")

lines.append(f"")
lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

summary = "\n".join(lines)
print(summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Preview

# COMMAND ----------

print("Gold Products (sample):")
display(spark.table("default.gold_products").limit(10))

# COMMAND ----------

print("Tier Summary:")
display(spark.table("default.gold_tier_summary"))

# COMMAND ----------

dbutils.notebook.exit(f"Gold complete: {gold_count} products, 3 clusters, {anomaly_count} anomalies, {passed}/{total} quality checks passed")
