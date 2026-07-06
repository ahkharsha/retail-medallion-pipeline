# Databricks notebook source

# MAGIC %md
# MAGIC # Stage 7: Delta Lake Time-Travel and Audit
# MAGIC 
# MAGIC **Purpose:** Demonstrate Delta Lake versioning, audit trail, and schema tracking.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Version History

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE HISTORY default.bronze_products;

# COMMAND ----------

# MAGIC %md
# MAGIC ## Query Previous Versions

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 'Current Version' AS version_label, COUNT(*) AS row_count 
# MAGIC FROM default.bronze_products
# MAGIC 
# MAGIC UNION ALL
# MAGIC 
# MAGIC SELECT 'Version 0 (First Write)' AS version_label, COUNT(*) AS row_count 
# MAGIC FROM default.bronze_products VERSION AS OF 0;

# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver Table Change History

# COMMAND ----------

display(spark.sql("DESCRIBE HISTORY default.silver_products"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Table Schemas

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE TABLE EXTENDED default.bronze_products;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE TABLE EXTENDED default.silver_products;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE TABLE EXTENDED default.gold_product_insights;

# COMMAND ----------

# MAGIC %md
# MAGIC ## Storage Metrics

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE DETAIL default.bronze_products;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE DETAIL default.silver_products;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE DETAIL default.gold_product_insights;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE DETAIL default.gold_ml_segments;

# COMMAND ----------

print("Time-travel and audit demonstration complete.")
print("")
print("Features demonstrated:")
print("  - Version history (DESCRIBE HISTORY)")
print("  - Point-in-time queries (VERSION AS OF)")
print("  - Schema inspection (DESCRIBE TABLE EXTENDED)")
print("  - Storage-level detail (DESCRIBE DETAIL)")

dbutils.notebook.exit("Time-travel demonstration complete")
