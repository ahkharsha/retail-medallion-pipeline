# Databricks notebook source

# MAGIC %md
# MAGIC # Stage 2: Transformation — Bronze to Silver
# MAGIC 
# MAGIC **Source:** `default.bronze_products` (raw scraped data)  
# MAGIC **Target:** `default.silver_products` (cleaned, typed, enriched)  
# MAGIC **Approach:** Clean data types, validate records, and engineer features.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: DDL — Silver Table Schema

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE TABLE IF NOT EXISTS default.silver_products (
# MAGIC     product_id      STRING      COMMENT 'Surrogate key from Bronze (UUID)',
# MAGIC     product_title   STRING      COMMENT 'Cleaned product title',
# MAGIC     price           DOUBLE      COMMENT 'Numeric price after stripping currency symbols',
# MAGIC     stock_status    STRING      COMMENT 'Cleaned stock availability status',
# MAGIC     star_rating     DOUBLE      COMMENT 'Numeric star rating (1.0 to 5.0)',
# MAGIC     price_tier      STRING      COMMENT 'Derived: Budget (<20), Mid-Range (20-40), Premium (>40)',
# MAGIC     is_valid        BOOLEAN     COMMENT 'Quality flag: TRUE if record passes validation',
# MAGIC     source_url      STRING      COMMENT 'Original source URL from Bronze layer',
# MAGIC     ingested_at     TIMESTAMP   COMMENT 'Original ingestion timestamp from Bronze',
# MAGIC     processed_at    TIMESTAMP   COMMENT 'Timestamp when processed into Silver'
# MAGIC )
# MAGIC USING DELTA
# MAGIC COMMENT 'Silver layer: Cleaned and enriched product data with proper types and derived features';

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Read Bronze Data

# COMMAND ----------

bronze_df = spark.table("default.bronze_products")
bronze_count = bronze_df.count()
print(f"Read {bronze_count} records from Bronze")
display(bronze_df.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Data Cleaning and Type Casting

# COMMAND ----------

from pyspark.sql.functions import (
    col, regexp_replace, when, lit, current_timestamp, trim, lower
)

# 1. Clean price: strip non-numeric characters, cast to DOUBLE
clean_df = bronze_df.withColumn(
    "price",
    regexp_replace(col("raw_price"), "[^0-9.]", "").cast("double")
)

# 2. Convert star rating text to numeric
clean_df = clean_df.withColumn(
    "star_rating_numeric",
    when(col("star_rating") == "One", 1.0)
    .when(col("star_rating") == "Two", 2.0)
    .when(col("star_rating") == "Three", 3.0)
    .when(col("star_rating") == "Four", 4.0)
    .when(col("star_rating") == "Five", 5.0)
    .otherwise(None)
)

# 3. Trim whitespace from stock status
clean_df = clean_df.withColumn("stock_status", trim(col("stock_status")))

print("Price cleaned, star ratings converted, stock status trimmed")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Feature Engineering + Validation

# COMMAND ----------

# 4. Price tier classification
enriched_df = clean_df.withColumn(
    "price_tier",
    when(col("price") < 20.0, "Budget")
    .when((col("price") >= 20.0) & (col("price") <= 40.0), "Mid-Range")
    .otherwise("Premium")
)

# 5. Validation flag
enriched_df = enriched_df.withColumn(
    "is_valid",
    when(
        (col("price").isNotNull()) & 
        (col("price") > 0) & 
        (col("product_title").isNotNull()) & 
        (col("product_title") != "") &
        (col("star_rating_numeric").isNotNull()),
        lit(True)
    ).otherwise(lit(False))
)

# 6. Processing timestamp
enriched_df = enriched_df.withColumn("processed_at", current_timestamp())

valid_count = enriched_df.filter(col("is_valid") == True).count()
invalid_count = enriched_df.filter(col("is_valid") == False).count()
print(f"Validation: {valid_count} valid, {invalid_count} invalid")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Write to Silver (Valid Records Only)

# COMMAND ----------

silver_df = enriched_df.filter(col("is_valid") == True).select(
    col("product_id"),
    col("product_title"),
    col("price"),
    col("stock_status"),
    col("star_rating_numeric").alias("star_rating"),
    col("price_tier"),
    col("is_valid"),
    col("source_url"),
    col("ingested_at"),
    col("processed_at")
)

silver_df.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable("default.silver_products")

silver_count = spark.table("default.silver_products").count()
print(f"Silver table loaded: {silver_count} records (filtered {bronze_count - silver_count} invalid)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Preview + Statistics

# COMMAND ----------

display(spark.table("default.silver_products").limit(10))

# COMMAND ----------

print("Silver Table Statistics:")
spark.table("default.silver_products").select("price", "star_rating").summary().show()

print("Price Tier Distribution:")
spark.table("default.silver_products").groupBy("price_tier").count().orderBy("price_tier").show()

# COMMAND ----------

dbutils.notebook.exit(f"Silver complete: {silver_count} valid records (filtered {invalid_count} invalid)")
