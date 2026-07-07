# Databricks notebook source

# MAGIC %md
# MAGIC # Stage 1: Data Ingestion — Web Scraping to Bronze
# MAGIC 
# MAGIC **Source:** books.toscrape.com (public retail catalog)  
# MAGIC **Target:** `default.bronze_products` (Delta Table)  
# MAGIC **Approach:** Data lands as-is with no transformations applied at this layer.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 0: Install Dependencies

# COMMAND ----------

# MAGIC %pip install beautifulsoup4 requests --quiet

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: DDL — Bronze Table Schema

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE TABLE IF NOT EXISTS default.bronze_products (
# MAGIC     product_id      STRING      COMMENT 'Surrogate key (UUID) — unique per product, flows through all layers',
# MAGIC     product_title   STRING      COMMENT 'Raw product title as scraped from HTML',
# MAGIC     raw_price       STRING      COMMENT 'Raw price string including currency symbols',
# MAGIC     stock_status    STRING      COMMENT 'Raw stock availability text',
# MAGIC     star_rating     STRING      COMMENT 'Raw star rating as text (e.g., Three, Four)',
# MAGIC     source_url      STRING      COMMENT 'URL of the page this record was scraped from',
# MAGIC     ingested_at     TIMESTAMP   COMMENT 'Timestamp of when this record was ingested'
# MAGIC ) 
# MAGIC USING DELTA
# MAGIC COMMENT 'Bronze layer: Raw product data scraped from books.toscrape.com';

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Web Scraping

# COMMAND ----------

import requests
from bs4 import BeautifulSoup
from datetime import datetime
import uuid

BASE_URL = "https://books.toscrape.com/catalogue/page-{}.html"
PAGES_TO_SCRAPE = 5
INGESTION_TIMESTAMP = datetime.now()

print(f"Starting web scrape — {PAGES_TO_SCRAPE} pages from books.toscrape.com")

all_products = []

for page in range(1, PAGES_TO_SCRAPE + 1):
    url = BASE_URL.format(page)
    response = requests.get(url)
    
    if response.status_code != 200:
        print(f"  Page {page}: HTTP {response.status_code} — skipping")
        continue
    
    soup = BeautifulSoup(response.text, "html.parser")
    
    for product in soup.select("article.product_pod"):
        all_products.append({
            "product_id": str(uuid.uuid4()),
            "product_title": product.select_one("h3 a")["title"],
            "raw_price": product.select_one("p.price_color").text,
            "stock_status": product.select_one("p.instock.availability").text.strip(),
            "star_rating": product.select_one("p")["class"][1],
            "source_url": url,
            "ingested_at": str(INGESTION_TIMESTAMP)
        })
    
    print(f"  Page {page}: {len(soup.select('article.product_pod'))} products scraped")

print(f"Total records scraped: {len(all_products)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Write to Bronze Delta Table

# COMMAND ----------

from pyspark.sql.types import StructType, StructField, StringType, TimestampType
from pyspark.sql.functions import current_timestamp

bronze_schema = StructType([
    StructField("product_id", StringType(), True),
    StructField("product_title", StringType(), True),
    StructField("raw_price", StringType(), True),
    StructField("stock_status", StringType(), True),
    StructField("star_rating", StringType(), True),
    StructField("source_url", StringType(), True),
    StructField("ingested_at", StringType(), True),
])

bronze_df = spark.createDataFrame(all_products, schema=bronze_schema)
bronze_df = bronze_df.withColumn("ingested_at", current_timestamp())

bronze_df.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable("default.bronze_products")

row_count = spark.table("default.bronze_products").count()
print(f"Bronze table loaded: {row_count} records → default.bronze_products")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Preview

# COMMAND ----------

display(spark.table("default.bronze_products").limit(10))

# COMMAND ----------

dbutils.notebook.exit(f"Bronze ingestion complete: {row_count} records")
