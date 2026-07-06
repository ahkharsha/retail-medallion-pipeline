# Databricks notebook source

# MAGIC %md
# MAGIC # Text-to-SQL Chatbot — Natural Language Data Queries
# MAGIC 
# MAGIC Type a question in English → SQL is generated → Spark executes it → Results displayed.  
# MAGIC Works with or without an API key.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

dbutils.widgets.text("user_question", "What is the average price for each price tier?", "Ask a question")
dbutils.widgets.text("openai_api_key", "", "OpenAI API Key (optional)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Table Schemas

# COMMAND ----------

def get_table_schemas():
    tables = [
        "default.bronze_products",
        "default.silver_products", 
        "default.gold_product_insights",
        "default.gold_top_products",
        "default.gold_ml_segments",
    ]
    
    schema_context = []
    
    for table_name in tables:
        try:
            df = spark.table(table_name)
            columns = []
            for field in df.schema.fields:
                comment = field.metadata.get("comment", "") if field.metadata else ""
                columns.append(f"    - {field.name} ({field.dataType.simpleString()}): {comment}")
            
            schema_context.append(f"TABLE: {table_name}\nColumns:\n" + "\n".join(columns))
            sample = df.limit(3).toPandas().to_string(index=False)
            schema_context.append(f"Sample (3 rows):\n{sample}\n")
        except:
            pass
    
    return "\n\n".join(schema_context)

schema_info = get_table_schemas()
print("Schema context loaded.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## SQL Generation Engine
# MAGIC 
# MAGIC Uses OpenAI if API key is provided. Otherwise, falls back to a built-in keyword-to-SQL mapper.

# COMMAND ----------

import re

# --- Built-in keyword-to-SQL mapper (no API needed) ---
QUERY_PATTERNS = [
    # Tier-level queries
    {
        "keywords": ["average price", "avg price", "mean price", "price tier", "tier"],
        "sql": "SELECT price_tier, ROUND(avg_price, 2) AS avg_price, product_count, ROUND(avg_star_rating, 2) AS avg_rating FROM default.gold_product_insights ORDER BY avg_price",
        "description": "Tier-level price and rating summary"
    },
    {
        "keywords": ["most expensive", "highest price", "top price", "costliest"],
        "sql": "SELECT product_title, price, star_rating, price_tier FROM default.silver_products ORDER BY price DESC LIMIT 10",
        "description": "Most expensive products"
    },
    {
        "keywords": ["cheapest", "lowest price", "least expensive", "budget"],
        "sql": "SELECT product_title, price, star_rating, price_tier FROM default.silver_products WHERE price_tier = 'Budget' ORDER BY price ASC LIMIT 10",
        "description": "Cheapest / Budget products"
    },
    {
        "keywords": ["premium"],
        "sql": "SELECT product_title, price, star_rating FROM default.silver_products WHERE price_tier = 'Premium' ORDER BY price DESC LIMIT 10",
        "description": "Premium tier products"
    },
    {
        "keywords": ["anomal", "outlier", "flagged", "unusual"],
        "sql": "SELECT product_title, price, price_tier, anomaly_reason FROM default.gold_ml_segments WHERE is_price_anomaly = true ORDER BY price DESC",
        "description": "Pricing anomalies"
    },
    {
        "keywords": ["cluster", "segment", "group", "k-means", "kmeans"],
        "sql": "SELECT cluster_label, COUNT(*) AS product_count, ROUND(AVG(price), 2) AS avg_price, ROUND(AVG(star_rating), 2) AS avg_rating FROM default.gold_ml_segments GROUP BY cluster_label ORDER BY avg_price",
        "description": "ML cluster summary"
    },
    {
        "keywords": ["5 star", "five star", "best rated", "highest rated", "top rated"],
        "sql": "SELECT product_title, price, star_rating, price_tier FROM default.silver_products WHERE star_rating = 5.0 ORDER BY price DESC LIMIT 10",
        "description": "Top rated products (5 stars)"
    },
    {
        "keywords": ["1 star", "one star", "worst rated", "lowest rated", "low rating"],
        "sql": "SELECT product_title, price, star_rating, price_tier FROM default.silver_products WHERE star_rating = 1.0 ORDER BY price DESC LIMIT 10",
        "description": "Lowest rated products (1 star)"
    },
    {
        "keywords": ["count", "how many", "total", "number of"],
        "sql": "SELECT price_tier, COUNT(*) AS product_count FROM default.silver_products GROUP BY price_tier ORDER BY product_count DESC",
        "description": "Product count by tier"
    },
    {
        "keywords": ["price range", "min max", "spread", "distribution"],
        "sql": "SELECT price_tier, ROUND(min_price, 2) AS min_price, ROUND(max_price, 2) AS max_price, ROUND(price_stddev, 2) AS price_stddev FROM default.gold_product_insights ORDER BY min_price",
        "description": "Price range and distribution by tier"
    },
    {
        "keywords": ["top 5", "top five", "top products", "rank"],
        "sql": "SELECT product_title, price, star_rating, price_tier, rank_in_tier, ROUND(deviation_from_tier_avg, 2) AS deviation FROM default.gold_top_products ORDER BY price_tier, rank_in_tier",
        "description": "Top 5 products per tier"
    },
    {
        "keywords": ["deviation", "above average", "below average", "compared to average"],
        "sql": "SELECT product_title, price, price_tier, tier_avg_price, ROUND(deviation_from_tier_avg, 2) AS deviation FROM default.gold_top_products ORDER BY deviation_from_tier_avg DESC LIMIT 10",
        "description": "Price deviation from tier average"
    },
    {
        "keywords": ["all products", "show all", "everything", "list all", "show me all"],
        "sql": "SELECT product_title, price, star_rating, price_tier FROM default.silver_products ORDER BY price DESC LIMIT 20",
        "description": "All products"
    },
    {
        "keywords": ["rating", "star", "review"],
        "sql": "SELECT price_tier, ROUND(AVG(star_rating), 2) AS avg_rating, MIN(star_rating) AS min_rating, MAX(star_rating) AS max_rating, COUNT(*) AS count FROM default.silver_products GROUP BY price_tier ORDER BY avg_rating DESC",
        "description": "Star rating analysis by tier"
    },
]


def match_query(question):
    """Match a natural language question to a pre-built SQL query"""
    question_lower = question.lower()
    
    best_match = None
    best_score = 0
    
    for pattern in QUERY_PATTERNS:
        score = sum(1 for kw in pattern["keywords"] if kw in question_lower)
        if score > best_score:
            best_score = score
            best_match = pattern
    
    if best_match and best_score > 0:
        return best_match["sql"], best_match["description"]
    
    # Default fallback
    return "SELECT price_tier, product_count, ROUND(avg_price, 2) AS avg_price, ROUND(avg_star_rating, 2) AS avg_rating FROM default.gold_product_insights ORDER BY avg_price", "Default: tier summary"


def ask_data_openai(question, api_key):
    """Use OpenAI API for free-form SQL generation"""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": f"""Convert the user's question to a Spark SQL query. Return ONLY the SQL, nothing else.
Rules: Use exact table/column names. LIMIT to 20. Round to 2 decimals. Prefer Silver/Gold tables.
Tables:\n{schema_info}"""},
                {"role": "user", "content": question}
            ],
            temperature=0
        )
        sql = response.choices[0].message.content.strip()
        sql = sql.replace("```sql", "").replace("```", "").strip()
        return sql, "OpenAI generated"
    except Exception as e:
        return None, f"OpenAI error: {str(e)}"


def execute_and_display(question, api_key=""):
    print(f"Question: {question}")
    print(f"{'─' * 60}")
    
    # Try OpenAI first if key provided, fallback to keyword matcher
    if api_key:
        sql_query, info = ask_data_openai(question, api_key)
        if sql_query is None:
            print(f"  {info}")
            print(f"  Falling back to built-in engine...")
            sql_query, info = match_query(question)
        mode = "OpenAI"
    else:
        sql_query, info = match_query(question)
        mode = "Built-in"
    
    print(f"Mode: {mode} ({info})")
    print(f"SQL:\n{sql_query}")
    print(f"{'─' * 60}")
    
    try:
        result_df = spark.sql(sql_query)
        row_count = result_df.count()
        print(f"Returned {row_count} rows\n")
        display(result_df)
    except Exception as e:
        print(f"SQL error: {str(e)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Ask Your Data
# MAGIC 
# MAGIC Type your question in the widget at the top, then run this cell.
# MAGIC 
# MAGIC Example questions:
# MAGIC - "What is the average price for each price tier?"
# MAGIC - "Show me all Premium products sorted by price"
# MAGIC - "Which products were flagged as pricing anomalies?"
# MAGIC - "How many products are in each ML cluster?"
# MAGIC - "What's the most expensive Budget product?"
# MAGIC - "Show me the top 5 products per tier"
# MAGIC - "What are the 5 star rated products?"

# COMMAND ----------

user_question = dbutils.widgets.get("user_question")
api_key = dbutils.widgets.get("openai_api_key")

execute_and_display(user_question, api_key)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Demo Mode — Multiple Questions

# COMMAND ----------

demo_questions = [
    "What is the average price for each price tier?",
    "Show me the most expensive products",
    "Which products were flagged as anomalies?",
    "How many products are in each ML cluster?",
    "What are the top 5 products in each tier?",
    "Show me the 5 star rated products",
    "What is the price range for each tier?",
]

api_key = dbutils.widgets.get("openai_api_key")

for i, q in enumerate(demo_questions, 1):
    print(f"\n{'='*70}")
    print(f"  Question {i}/{len(demo_questions)}")
    print(f"{'='*70}\n")
    execute_and_display(q, api_key)

# COMMAND ----------

dbutils.notebook.exit("Chatbot session complete")
