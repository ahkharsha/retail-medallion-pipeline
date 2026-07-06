# Databricks notebook source

# MAGIC %md
# MAGIC # Stage 3: Aggregation — Silver to Gold
# MAGIC 
# MAGIC **Source:** `default.silver_products` (clean, validated data)  
# MAGIC **Target:** `default.gold_product_insights`, `default.gold_top_products`  
# MAGIC **Approach:** Tier-level aggregations and ranked product analysis using Spark SQL.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: DDL — Gold Tier Insights Table

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE TABLE IF NOT EXISTS default.gold_product_insights (
# MAGIC     price_tier          STRING      COMMENT 'Product pricing tier: Budget, Mid-Range, or Premium',
# MAGIC     product_count       INT         COMMENT 'Total number of products in this tier',
# MAGIC     avg_price           DOUBLE      COMMENT 'Average price within the tier',
# MAGIC     min_price           DOUBLE      COMMENT 'Minimum price in the tier',
# MAGIC     max_price           DOUBLE      COMMENT 'Maximum price in the tier',
# MAGIC     price_stddev        DOUBLE      COMMENT 'Standard deviation of prices',
# MAGIC     avg_star_rating     DOUBLE      COMMENT 'Average star rating in the tier',
# MAGIC     min_star_rating     DOUBLE      COMMENT 'Lowest star rating in the tier',
# MAGIC     max_star_rating     DOUBLE      COMMENT 'Highest star rating in the tier',
# MAGIC     report_generated_at TIMESTAMP   COMMENT 'Timestamp of aggregation'
# MAGIC )
# MAGIC USING DELTA
# MAGIC COMMENT 'Gold layer: Aggregated tier-level product insights';

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1b: DDL — Gold Top Products Table

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE TABLE IF NOT EXISTS default.gold_top_products (
# MAGIC     product_title               STRING      COMMENT 'Product name',
# MAGIC     price                       DOUBLE      COMMENT 'Product price',
# MAGIC     star_rating                 DOUBLE      COMMENT 'Product star rating',
# MAGIC     price_tier                  STRING      COMMENT 'Pricing tier',
# MAGIC     tier_avg_price              DOUBLE      COMMENT 'Average price across this tier',
# MAGIC     rank_in_tier                INT         COMMENT 'Rank by price within tier (1 = most expensive)',
# MAGIC     deviation_from_tier_avg     DOUBLE      COMMENT 'Price deviation from tier average',
# MAGIC     report_generated_at         TIMESTAMP   COMMENT 'Timestamp of report generation'
# MAGIC )
# MAGIC USING DELTA
# MAGIC COMMENT 'Gold layer: Top 5 products per tier with deviation analysis';

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Register Silver as SQL View

# COMMAND ----------

silver_df = spark.table("default.silver_products")
silver_df.createOrReplaceTempView("silver_catalog")
silver_count = silver_df.count()
print(f"Read {silver_count} records from Silver")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Tier-Level Aggregations

# COMMAND ----------

# MAGIC %sql
# MAGIC INSERT OVERWRITE TABLE default.gold_product_insights
# MAGIC SELECT
# MAGIC     price_tier,
# MAGIC     COUNT(*)                    AS product_count,
# MAGIC     ROUND(AVG(price), 2)        AS avg_price,
# MAGIC     ROUND(MIN(price), 2)        AS min_price,
# MAGIC     ROUND(MAX(price), 2)        AS max_price,
# MAGIC     ROUND(STDDEV(price), 2)     AS price_stddev,
# MAGIC     ROUND(AVG(star_rating), 2)  AS avg_star_rating,
# MAGIC     MIN(star_rating)            AS min_star_rating,
# MAGIC     MAX(star_rating)            AS max_star_rating,
# MAGIC     current_timestamp()         AS report_generated_at
# MAGIC FROM silver_catalog
# MAGIC GROUP BY price_tier
# MAGIC ORDER BY price_tier;

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: CTE + Window Functions — Top Products per Tier

# COMMAND ----------

# MAGIC %sql
# MAGIC INSERT OVERWRITE TABLE default.gold_top_products
# MAGIC WITH ProductRanking AS (
# MAGIC     SELECT
# MAGIC         product_title,
# MAGIC         price,
# MAGIC         star_rating,
# MAGIC         price_tier,
# MAGIC         ROUND(AVG(price) OVER(PARTITION BY price_tier), 2)              AS tier_avg_price,
# MAGIC         RANK() OVER(PARTITION BY price_tier ORDER BY price DESC)         AS rank_in_tier
# MAGIC     FROM silver_catalog
# MAGIC )
# MAGIC SELECT
# MAGIC     product_title,
# MAGIC     price,
# MAGIC     star_rating,
# MAGIC     price_tier,
# MAGIC     tier_avg_price,
# MAGIC     rank_in_tier,
# MAGIC     ROUND(price - tier_avg_price, 2) AS deviation_from_tier_avg,
# MAGIC     current_timestamp()              AS report_generated_at
# MAGIC FROM ProductRanking
# MAGIC WHERE rank_in_tier <= 5
# MAGIC ORDER BY price_tier, rank_in_tier;

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Preview

# COMMAND ----------

print("Tier Insights:")
display(spark.table("default.gold_product_insights"))

# COMMAND ----------

print("Top Products per Tier:")
display(spark.table("default.gold_top_products"))

# COMMAND ----------

gold_insights_count = spark.table("default.gold_product_insights").count()
gold_top_count = spark.table("default.gold_top_products").count()

dbutils.notebook.exit(f"Gold complete: {gold_insights_count} tier summaries, {gold_top_count} top products")
