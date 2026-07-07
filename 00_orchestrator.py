# Databricks notebook source

# MAGIC %md
# MAGIC # Pipeline Orchestrator
# MAGIC 
# MAGIC **Author:** A Harsha Kumar  
# MAGIC **Purpose:** Runs the full Bronze → Silver → Gold pipeline sequentially.

# COMMAND ----------

from datetime import datetime

PIPELINE_START = datetime.now()
print(f"Pipeline started: {PIPELINE_START.strftime('%Y-%m-%d %H:%M:%S')}")

# COMMAND ----------

pipeline_stages = [
    {"notebook": "01_ingest",    "description": "Web Scraping → Bronze"},
    {"notebook": "02_transform", "description": "Bronze → Silver"},
    {"notebook": "03_gold",      "description": "Silver → Gold (Aggregation + ML + Quality)"},
]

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
        duration = (datetime.now() - stage_start).total_seconds()
        
        print(f"  PASSED — {duration:.1f}s")
        print(f"  Result: {result}")
        results.append({"stage": notebook, "status": "PASSED", "duration": f"{duration:.1f}s"})
        
    except Exception as e:
        duration = (datetime.now() - stage_start).total_seconds()
        print(f"  FAILED — {str(e)[:100]}")
        results.append({"stage": notebook, "status": "FAILED", "duration": f"{duration:.1f}s"})
        raise Exception(f"Pipeline halted at {notebook}: {str(e)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

total_duration = (datetime.now() - PIPELINE_START).total_seconds()

print(f"\nPipeline Summary")
print(f"{'='*60}")
for r in results:
    print(f"  [{r['status']}]  {r['stage']:<20s}  ({r['duration']})")
print(f"{'='*60}")
print(f"  Total: {total_duration:.1f}s")

dbutils.notebook.exit(f"Pipeline completed in {total_duration:.1f}s")
