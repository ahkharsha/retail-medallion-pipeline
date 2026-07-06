# Databricks notebook source

# MAGIC %md
# MAGIC # Stage 5: Data Quality Checks
# MAGIC 
# MAGIC **Scope:** Validates data integrity across Bronze, Silver, Gold, and Gold ML layers.  
# MAGIC **Behavior:** Raises an error if any critical check fails, halting the pipeline.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Quality Check Framework

# COMMAND ----------

from pyspark.sql.functions import col, count, when, abs as spark_abs

quality_results = []

def run_check(layer, check_name, passed, detail=""):
    status = "PASS" if passed else "FAIL"
    quality_results.append({
        "layer": layer, "check": check_name,
        "status": status, "passed": passed, "detail": detail
    })
    print(f"  [{status}]  [{layer}] {check_name} — {detail}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Bronze Checks

# COMMAND ----------

print("=" * 60)
print("  BRONZE LAYER")
print("=" * 60)

bronze_df = spark.table("default.bronze_products")
bronze_count = bronze_df.count()

run_check("Bronze", "Row Count > 0", bronze_count > 0, f"{bronze_count} rows")

null_titles = bronze_df.filter(col("product_title").isNull()).count()
run_check("Bronze", "No Null Titles", null_titles == 0, f"{null_titles} nulls")

null_prices = bronze_df.filter(col("raw_price").isNull()).count()
run_check("Bronze", "No Null Prices", null_prices == 0, f"{null_prices} nulls")

null_ts = bronze_df.filter(col("ingested_at").isNull()).count()
run_check("Bronze", "Timestamps Present", null_ts == 0, f"{null_ts} missing")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver Checks

# COMMAND ----------

print("=" * 60)
print("  SILVER LAYER")
print("=" * 60)

silver_df = spark.table("default.silver_products")
silver_count = silver_df.count()

run_check("Silver", "Row Count > 0", silver_count > 0, f"{silver_count} rows")

invalid_prices = silver_df.filter(col("price") <= 0).count()
run_check("Silver", "All Prices > 0", invalid_prices == 0, f"{invalid_prices} invalid")

bad_ratings = silver_df.filter((col("star_rating") < 1) | (col("star_rating") > 5)).count()
run_check("Silver", "Ratings in [1, 5]", bad_ratings == 0, f"{bad_ratings} out of range")

tier_count = silver_df.select("price_tier").distinct().count()
run_check("Silver", "All 3 Tiers Exist", tier_count == 3, f"{tier_count}/3 tiers")

total = silver_df.count()
distinct = silver_df.select("product_title").distinct().count()
duplicates = total - distinct
run_check("Silver", "No Duplicates", duplicates == 0, f"{duplicates} duplicates")

for c in silver_df.columns:
    null_count = silver_df.filter(col(c).isNull()).count()
    run_check("Silver", f"No Nulls in '{c}'", null_count == 0, f"{null_count} nulls")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold Checks

# COMMAND ----------

print("=" * 60)
print("  GOLD LAYER")
print("=" * 60)

gold_df = spark.table("default.gold_product_insights")
gold_top_df = spark.table("default.gold_top_products")

gold_count = gold_df.count()
run_check("Gold", "Tier Insights: 3 Rows", gold_count == 3, f"{gold_count} rows")

gold_product_sum = gold_df.agg({"product_count": "sum"}).collect()[0][0]
run_check("Gold", "Count Matches Silver", gold_product_sum == silver_count, 
          f"Gold sum={gold_product_sum}, Silver={silver_count}")

top_count = gold_top_df.count()
run_check("Gold", "Top Products <= 15 Rows", top_count <= 15, f"{top_count} rows")

zero_avg = gold_df.filter(col("avg_price") <= 0).count()
run_check("Gold", "All Avg Prices > 0", zero_avg == 0, f"{zero_avg} invalid")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold ML Checks

# COMMAND ----------

print("=" * 60)
print("  GOLD ML LAYER")
print("=" * 60)

ml_df = spark.table("default.gold_ml_segments")

ml_count = ml_df.count()
run_check("Gold ML", "Count Matches Silver", ml_count == silver_count, f"ML={ml_count}, Silver={silver_count}")

cluster_count = ml_df.select("ml_cluster").distinct().count()
run_check("Gold ML", "3 Clusters Present", cluster_count == 3, f"{cluster_count}/3")

null_labels = ml_df.filter(col("cluster_label").isNull()).count()
run_check("Gold ML", "All Labels Assigned", null_labels == 0, f"{null_labels} missing")

anomaly_count = ml_df.filter(col("is_price_anomaly") == True).count()
anomaly_pct = (anomaly_count / ml_count * 100) if ml_count > 0 else 0
run_check("Gold ML", "Anomaly Ratio < 20%", anomaly_pct < 20, f"{anomaly_pct:.1f}%")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Quality Report

# COMMAND ----------

total_checks = len(quality_results)
passed_checks = sum(1 for r in quality_results if r["passed"])
failed_checks = total_checks - passed_checks

print(f"\nData Quality Report")
print(f"{'='*60}")
print(f"  Bronze:   {sum(1 for r in quality_results if r['layer']=='Bronze' and r['passed'])}/{sum(1 for r in quality_results if r['layer']=='Bronze')} passed")
print(f"  Silver:   {sum(1 for r in quality_results if r['layer']=='Silver' and r['passed'])}/{sum(1 for r in quality_results if r['layer']=='Silver')} passed")
print(f"  Gold:     {sum(1 for r in quality_results if r['layer']=='Gold' and r['passed'])}/{sum(1 for r in quality_results if r['layer']=='Gold')} passed")
print(f"  Gold ML:  {sum(1 for r in quality_results if r['layer']=='Gold ML' and r['passed'])}/{sum(1 for r in quality_results if r['layer']=='Gold ML')} passed")
print(f"{'='*60}")
print(f"  Total: {passed_checks}/{total_checks} passed")
print(f"  Status: {'ALL PASSED' if failed_checks == 0 else 'SOME FAILED'}")

if failed_checks > 0:
    failed_details = [f"[{r['layer']}] {r['check']}: {r['detail']}" for r in quality_results if not r['passed']]
    error_msg = f"{failed_checks} quality checks failed:\n" + "\n".join(failed_details)
    raise Exception(error_msg)

dbutils.notebook.exit(f"All {total_checks} quality checks passed")
