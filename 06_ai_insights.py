# Databricks notebook source

# MAGIC %md
# MAGIC # Stage 6: Insight Generation
# MAGIC 
# MAGIC **Purpose:** Generate a natural language summary of pipeline results.  
# MAGIC **Output:** Persisted to `default.gold_ai_insights` for historical tracking.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: DDL — Insights Table

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE TABLE IF NOT EXISTS default.gold_ai_insights (
# MAGIC     run_id              STRING      COMMENT 'Unique identifier for this pipeline run',
# MAGIC     insight_type        STRING      COMMENT 'Category: executive_summary, anomaly_alert, trend_analysis',
# MAGIC     insight_text        STRING      COMMENT 'Generated insight text',
# MAGIC     generated_at        TIMESTAMP   COMMENT 'Timestamp of generation',
# MAGIC     data_snapshot       STRING      COMMENT 'JSON snapshot of source data'
# MAGIC )
# MAGIC USING DELTA
# MAGIC COMMENT 'Generated insights from pipeline results';

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Gather Pipeline Metrics

# COMMAND ----------

import json
from datetime import datetime
from pyspark.sql.functions import current_timestamp, lit

run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")

# Tier insights
tier_rows = spark.table("default.gold_product_insights").collect()
tier_data = []
for row in tier_rows:
    tier_data.append({
        "tier": row["price_tier"],
        "count": row["product_count"],
        "avg_price": round(row["avg_price"], 2),
        "min_price": round(row["min_price"], 2),
        "max_price": round(row["max_price"], 2),
        "price_spread": round(row["price_stddev"], 2) if row["price_stddev"] else 0,
        "avg_rating": round(row["avg_star_rating"], 2)
    })

# ML segments
ml_df = spark.table("default.gold_ml_segments")
total_products = ml_df.count()
anomaly_count = ml_df.filter("is_price_anomaly = true").count()
anomaly_pct = round(anomaly_count / total_products * 100, 1) if total_products > 0 else 0

cluster_summary = ml_df.groupBy("cluster_label").count().collect()
cluster_data = {row["cluster_label"]: row["count"] for row in cluster_summary}

anomalies = ml_df.filter("is_price_anomaly = true").select("product_title", "price", "price_tier", "anomaly_reason").collect()
anomaly_details = [{"title": r["product_title"][:50], "price": r["price"], "tier": r["price_tier"], "reason": r["anomaly_reason"]} for r in anomalies[:5]]

data_snapshot = {
    "total_products": total_products,
    "tiers": tier_data,
    "clusters": cluster_data,
    "anomaly_count": anomaly_count,
    "anomaly_pct": anomaly_pct,
    "top_anomalies": anomaly_details
}

print(f"Data snapshot for run: {run_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Generate Summary

# COMMAND ----------

def generate_executive_summary(data):
    tiers = {t["tier"]: t for t in data["tiers"]}
    total = data["total_products"]
    clusters = data["clusters"]
    anomaly_pct = data["anomaly_pct"]
    
    lines = []
    lines.append(f"Executive Summary — Retail Product Analytics")
    lines.append(f"{'='*55}")
    lines.append(f"")
    lines.append(f"Pipeline processed {total} products across 3 pricing tiers.")
    lines.append(f"")
    
    lines.append(f"Tier Breakdown:")
    for tier_name in ["Budget", "Mid-Range", "Premium"]:
        if tier_name in tiers:
            t = tiers[tier_name]
            pct = round(t["count"] / total * 100, 1)
            lines.append(
                f"  {tier_name}: {t['count']} products ({pct}%) | "
                f"Range: {t['min_price']} - {t['max_price']} | "
                f"Avg: {t['avg_price']} | Rating: {t['avg_rating']}"
            )
    
    lines.append(f"")
    lines.append(f"ML Segmentation (K-Means, 3 clusters):")
    for label, count in sorted(clusters.items(), key=lambda x: x[1], reverse=True):
        pct = round(count / total * 100, 1)
        lines.append(f"  {label}: {count} products ({pct}%)")
    
    lines.append(f"")
    lines.append(f"Anomaly Detection:")
    if anomaly_pct == 0:
        lines.append(f"  No pricing anomalies detected.")
    elif anomaly_pct < 5:
        lines.append(f"  {data['anomaly_count']} anomalies ({anomaly_pct}%) — within threshold.")
    elif anomaly_pct < 15:
        lines.append(f"  {data['anomaly_count']} anomalies ({anomaly_pct}%) — review recommended.")
    else:
        lines.append(f"  {data['anomaly_count']} anomalies ({anomaly_pct}%) — immediate review required.")
    
    if data["top_anomalies"]:
        for a in data["top_anomalies"]:
            lines.append(f"    '{a['title']}' ({a['price']}, {a['tier']}) — {a['reason']}")
    
    lines.append(f"")
    lines.append(f"Recommendations:")
    
    if "Budget" in tiers and "Premium" in tiers:
        budget_pct = tiers["Budget"]["count"] / total * 100
        premium_pct = tiers["Premium"]["count"] / total * 100
        if budget_pct > 50:
            lines.append(f"  1. Portfolio skewed toward Budget ({budget_pct:.0f}%). Consider expanding Mid-Range/Premium.")
        elif premium_pct > 40:
            lines.append(f"  1. Strong Premium presence ({premium_pct:.0f}%). Validate competitive pricing.")
        else:
            lines.append(f"  1. Healthy tier distribution. Monitor for seasonal demand shifts.")
    
    if "Budget" in tiers and "Premium" in tiers:
        budget_rating = tiers["Budget"]["avg_rating"]
        premium_rating = tiers["Premium"]["avg_rating"]
        if budget_rating > premium_rating:
            lines.append(f"  2. Budget products have higher ratings ({budget_rating}) than Premium ({premium_rating}). Investigate value-price alignment.")
        else:
            lines.append(f"  2. Price-quality alignment is healthy (Premium: {premium_rating}, Budget: {budget_rating}).")
    
    if anomaly_pct > 0:
        lines.append(f"  3. Review {data['anomaly_count']} flagged anomalies for potential mispricing.")
    else:
        lines.append(f"  3. No anomalies — pricing data is stable and well-governed.")
    
    lines.append(f"")
    lines.append(f"{'='*55}")
    lines.append(f"Generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return "\n".join(lines)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Display and Persist

# COMMAND ----------

executive_summary = generate_executive_summary(data_snapshot)
print(executive_summary)

# COMMAND ----------

from pyspark.sql import Row

insights_to_save = [
    Row(
        run_id=run_id,
        insight_type="executive_summary",
        insight_text=executive_summary,
        generated_at=datetime.now(),
        data_snapshot=json.dumps(data_snapshot)
    )
]

insights_df = spark.createDataFrame(insights_to_save)

insights_df.write \
    .format("delta") \
    .mode("append") \
    .saveAsTable("default.gold_ai_insights")

insight_count = spark.table("default.gold_ai_insights").count()
print(f"Insight saved ({insight_count} total in log)")

# COMMAND ----------

dbutils.notebook.exit(f"Insights generated for run: {run_id}")
