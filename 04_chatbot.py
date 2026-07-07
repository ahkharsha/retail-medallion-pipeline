# Databricks notebook source

# MAGIC %md
# MAGIC # Text-to-SQL Chatbot
# MAGIC 
# MAGIC Interactive query tool for the Gold layer. Type a question → SQL runs → results displayed.  
# MAGIC Queries only `gold_products` and `gold_tier_summary` — no Silver/Bronze access needed.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

dbutils.widgets.text("user_question", "What is the average price for each price tier?", "Ask a question")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Schema Context

# COMMAND ----------

def get_gold_schemas():
    tables = ["default.gold_products", "default.gold_tier_summary"]
    context = []
    for table in tables:
        try:
            df = spark.table(table)
            cols = [f"  - {f.name} ({f.dataType.simpleString()})" for f in df.schema.fields]
            context.append(f"TABLE: {table}\n" + "\n".join(cols))
            context.append(f"Sample:\n{df.limit(3).toPandas().to_string(index=False)}\n")
        except:
            pass
    return "\n\n".join(context)

schema_info = get_gold_schemas()
print("Gold layer schema loaded.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Query Engine

# COMMAND ----------

QUERY_PATTERNS = [
    {
        "keywords": ["average price", "avg price", "mean price", "tier"],
        "sql": "SELECT price_tier, avg_price, product_count, avg_star_rating FROM default.gold_tier_summary ORDER BY avg_price"
    },
    {
        "keywords": ["most expensive", "highest price", "top price"],
        "sql": "SELECT product_title, price, star_rating, price_tier, rank_in_tier FROM default.gold_products ORDER BY price DESC LIMIT 10"
    },
    {
        "keywords": ["cheapest", "lowest price", "budget"],
        "sql": "SELECT product_title, price, star_rating, cluster_label FROM default.gold_products WHERE price_tier = 'Budget' ORDER BY price ASC LIMIT 10"
    },
    {
        "keywords": ["premium"],
        "sql": "SELECT product_title, price, star_rating, cluster_label FROM default.gold_products WHERE price_tier = 'Premium' ORDER BY price DESC LIMIT 10"
    },
    {
        "keywords": ["anomal", "outlier", "flagged", "unusual"],
        "sql": "SELECT product_title, price, price_tier, anomaly_reason FROM default.gold_products WHERE is_price_anomaly = true ORDER BY price DESC"
    },
    {
        "keywords": ["cluster", "segment", "group", "k-means"],
        "sql": "SELECT cluster_label, COUNT(*) AS count, ROUND(AVG(price), 2) AS avg_price, ROUND(AVG(star_rating), 2) AS avg_rating FROM default.gold_products GROUP BY cluster_label ORDER BY avg_price"
    },
    {
        "keywords": ["5 star", "five star", "best rated", "highest rated", "top rated"],
        "sql": "SELECT product_title, price, price_tier, cluster_label FROM default.gold_products WHERE star_rating = 5.0 ORDER BY price DESC LIMIT 10"
    },
    {
        "keywords": ["count", "how many", "total"],
        "sql": "SELECT price_tier, product_count, anomaly_count FROM default.gold_tier_summary ORDER BY product_count DESC"
    },
    {
        "keywords": ["top 5", "top five", "rank"],
        "sql": "SELECT product_title, price, price_tier, rank_in_tier, ROUND(deviation_from_tier_avg, 2) AS deviation FROM default.gold_products WHERE rank_in_tier <= 5 ORDER BY price_tier, rank_in_tier"
    },
    {
        "keywords": ["deviation", "above average", "below average"],
        "sql": "SELECT product_title, price, price_tier, tier_avg_price, ROUND(deviation_from_tier_avg, 2) AS deviation FROM default.gold_products ORDER BY deviation_from_tier_avg DESC LIMIT 10"
    },
    {
        "keywords": ["price range", "spread", "distribution", "min max"],
        "sql": "SELECT price_tier, min_price, max_price, price_stddev FROM default.gold_tier_summary ORDER BY min_price"
    },
    {
        "keywords": ["all products", "show all", "everything", "list"],
        "sql": "SELECT product_title, price, star_rating, price_tier, cluster_label, is_price_anomaly FROM default.gold_products ORDER BY price DESC LIMIT 20"
    },
    {
        "keywords": ["backtrack", "source", "origin", "where from"],
        "sql": "SELECT product_title, price, price_tier, source_url, ingested_at FROM default.gold_products LIMIT 10"
    },
]


def match_query(question):
    question_lower = question.lower()
    best_match = None
    best_score = 0
    
    for pattern in QUERY_PATTERNS:
        score = sum(1 for kw in pattern["keywords"] if kw in question_lower)
        if score > best_score:
            best_score = score
            best_match = pattern
    
    if best_match and best_score > 0:
        return best_match["sql"]
    
    return "SELECT price_tier, product_count, avg_price, avg_star_rating, anomaly_count FROM default.gold_tier_summary ORDER BY avg_price"


def execute_and_display(question):
    print(f"Question: {question}")
    print(f"{'─' * 60}")
    
    sql_query = match_query(question)
    print(f"SQL:\n{sql_query}")
    print(f"{'─' * 60}")
    
    try:
        result_df = spark.sql(sql_query)
        print(f"Returned {result_df.count()} rows\n")
        display(result_df)
    except Exception as e:
        print(f"SQL error: {str(e)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Ask Your Data
# MAGIC 
# MAGIC Change the question in the widget above, then re-run this cell.
# MAGIC 
# MAGIC Examples:
# MAGIC - "What is the average price for each tier?"
# MAGIC - "Show me all Premium products"
# MAGIC - "Which products were flagged as anomalies?"
# MAGIC - "How many products are in each cluster?"
# MAGIC - "Show me the top 5 ranked products"
# MAGIC - "Where did this data come from?" (backtracking demo)

# COMMAND ----------

user_question = dbutils.widgets.get("user_question")
execute_and_display(user_question)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Demo Mode

# COMMAND ----------

demo_questions = [
    "What is the average price for each tier?",
    "Show me the most expensive products",
    "Which products were flagged as anomalies?",
    "How many products are in each cluster?",
    "Show me the top 5 ranked products per tier",
    "Where did this data come from?",
]

for i, q in enumerate(demo_questions, 1):
    print(f"\n{'='*70}")
    print(f"  Question {i}/{len(demo_questions)}")
    print(f"{'='*70}\n")
    execute_and_display(q)

# COMMAND ----------

dbutils.notebook.exit("Chatbot session complete")
