# Databricks notebook source

# MAGIC %md
# MAGIC # Pipeline Orchestrator — Medallion Architecture
# MAGIC 
# MAGIC **Author:** A Harsha Kumar  
# MAGIC **Purpose:** Orchestrates the Bronze, Silver, Gold, ML, and Quality pipeline stages sequentially.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pipeline Configuration

# COMMAND ----------

from datetime import datetime

PIPELINE_NAME = "Retail Product Analytics — Medallion Pipeline"
PIPELINE_VERSION = "1.0"
PIPELINE_START = datetime.now()

print(f"Pipeline: {PIPELINE_NAME} v{PIPELINE_VERSION}")
print(f"Started: {PIPELINE_START.strftime('%Y-%m-%d %H:%M:%S')}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sequential Notebook Execution

# COMMAND ----------

# Define the pipeline stages in execution order
pipeline_stages = [
    {"notebook": "01_ingest",        "description": "Web Scraping → Bronze Delta Table"},
    {"notebook": "02_transform",     "description": "Bronze → Silver (Cleaning + Enrichment)"},
    {"notebook": "03_gold",          "description": "Silver → Gold (Aggregations + Analytics)"},
    {"notebook": "04_ai_layer",      "description": "K-Means Clustering + Anomaly Detection"},
    {"notebook": "05_data_quality",  "description": "Quality Checks (All Layers)"},
    {"notebook": "06_ai_insights",   "description": "Insight Generation"},
    {"notebook": "07_time_travel",   "description": "Delta Lake Versioning + Audit"},
]

# Track results
results = []

for i, stage in enumerate(pipeline_stages, 1):
    notebook = stage["notebook"]
    description = stage["description"]
    
    print(f"\n{'='*60}")
    print(f"  Stage {i}/{len(pipeline_stages)}: {notebook}")
    print(f"  {description}")
    print(f"{'='*60}")
    
    stage_start = datetime.now()
    
    try:
        result = dbutils.notebook.run(f"./{notebook}", timeout_seconds=600)
        stage_end = datetime.now()
        duration = (stage_end - stage_start).total_seconds()
        
        print(f"  PASSED — {duration:.1f}s")
        print(f"  Result: {result}")
        results.append({"stage": notebook, "status": "PASSED", "duration": f"{duration:.1f}s", "detail": result})
        
    except Exception as e:
        stage_end = datetime.now()
        duration = (stage_end - stage_start).total_seconds()
        
        print(f"  FAILED — {str(e)[:100]}")
        results.append({"stage": notebook, "status": "FAILED", "duration": f"{duration:.1f}s", "detail": str(e)[:100]})
        
        raise Exception(f"Pipeline halted at stage: {notebook}. Error: {str(e)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pipeline Summary

# COMMAND ----------

PIPELINE_END = datetime.now()
total_duration = (PIPELINE_END - PIPELINE_START).total_seconds()

print(f"\nPipeline Execution Summary")
print(f"{'='*60}")
for r in results:
    print(f"  [{r['status']}]  {r['stage']:<20s}  ({r['duration']})")
print(f"{'='*60}")
print(f"  Total Duration: {total_duration:.1f}s")
print(f"  Finished: {PIPELINE_END.strftime('%Y-%m-%d %H:%M:%S')}")

dbutils.notebook.exit(f"Pipeline completed in {total_duration:.1f}s")
