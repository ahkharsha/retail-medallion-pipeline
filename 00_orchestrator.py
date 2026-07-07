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

# COMMAND ----------

# MAGIC %md
# MAGIC ## Data Lineage

# COMMAND ----------

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Get row counts from each layer
bronze_count = spark.table("default.bronze_products").count()
silver_count = spark.table("default.silver_products").count()
gold_count = spark.table("default.gold_products").count()
tier_count = spark.table("default.gold_tier_summary").count()
filtered = bronze_count - silver_count

fig, ax = plt.subplots(figsize=(16, 5))
ax.set_xlim(0, 10)
ax.set_ylim(0, 3)
ax.axis("off")
ax.set_title("Data Lineage — Pipeline Flow", fontsize=16, fontweight="bold", pad=20)

# Boxes
boxes = [
    {"label": "Web Scraper\n(Source)", "x": 0.3, "color": "#90CAF9"},
    {"label": f"BRONZE\nbronze_products\n{bronze_count} rows", "x": 2.5, "color": "#FFCC80"},
    {"label": f"SILVER\nsilver_products\n{silver_count} rows", "x": 5.0, "color": "#A5D6A7"},
    {"label": f"GOLD\ngold_products\n{gold_count} rows", "x": 7.5, "color": "#CE93D8"},
]

for box in boxes:
    rect = mpatches.FancyBboxPatch(
        (box["x"], 0.8), 1.8, 1.4,
        boxstyle="round,pad=0.15", facecolor=box["color"],
        edgecolor="#333333", linewidth=2
    )
    ax.add_patch(rect)
    ax.text(box["x"] + 0.9, 1.5, box["label"], ha="center", va="center", fontsize=10, fontweight="bold")

# Arrows
arrow_props = dict(arrowstyle="->", color="#333333", lw=2.5)
ax.annotate("", xy=(2.5, 1.5), xytext=(2.1, 1.5), arrowprops=arrow_props)
ax.annotate("", xy=(5.0, 1.5), xytext=(4.3, 1.5), arrowprops=arrow_props)
ax.annotate("", xy=(7.5, 1.5), xytext=(6.8, 1.5), arrowprops=arrow_props)

# Labels on arrows
ax.text(3.65, 2.35, f"Clean + Validate\n({filtered} filtered)", ha="center", fontsize=8, style="italic", color="#555")
ax.text(6.15, 2.35, f"ML + Aggregate\n+ Quality Checks", ha="center", fontsize=8, style="italic", color="#555")

# Tier summary branch
rect2 = mpatches.FancyBboxPatch(
    (7.5, -0.1), 1.8, 0.7,
    boxstyle="round,pad=0.1", facecolor="#FFF59D",
    edgecolor="#333333", linewidth=1.5
)
ax.add_patch(rect2)
ax.text(8.4, 0.25, f"gold_tier_summary\n{tier_count} rows", ha="center", va="center", fontsize=8, fontweight="bold")
ax.annotate("", xy=(8.4, 0.6), xytext=(8.4, 0.8), arrowprops=dict(arrowstyle="->", color="#333", lw=1.5))

plt.tight_layout()
display(plt)

# COMMAND ----------

dbutils.notebook.exit(f"Pipeline completed in {total_duration:.1f}s")
