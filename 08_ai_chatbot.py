# Databricks notebook source

# MAGIC %md
# MAGIC # Text-to-SQL Chatbot — Natural Language Data Queries
# MAGIC 
# MAGIC **How it works:** Type a question in English → OpenAI converts it to SQL → Spark executes it → Results displayed.  
# MAGIC **Powered by:** OpenAI API + Spark SQL + Delta Lake

# COMMAND ----------

# MAGIC %md
# MAGIC ## Install Dependencies

# COMMAND ----------

# MAGIC %pip install openai --quiet

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration
# MAGIC 
# MAGIC Get your OpenAI API key from: https://platform.openai.com/api-keys

# COMMAND ----------

from openai import OpenAI

dbutils.widgets.text("openai_api_key", "", "OpenAI API Key")
dbutils.widgets.text("user_question", "What is the average price for each price tier?", "Ask a question")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Build Table Schema Context

# COMMAND ----------

def get_table_schemas():
    tables = [
        "default.bronze_products",
        "default.silver_products", 
        "default.gold_product_insights",
        "default.gold_top_products",
        "default.gold_ml_segments",
        "default.gold_ai_insights"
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
            schema_context.append(f"Sample data (first 3 rows):\n{sample}\n")
            
        except Exception as e:
            schema_context.append(f"TABLE: {table_name} — Could not read: {str(e)[:50]}")
    
    return "\n\n".join(schema_context)

schema_info = get_table_schemas()
print("Schema context loaded.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Text-to-SQL Engine

# COMMAND ----------

def ask_data(question, api_key):
    if not api_key:
        return "Enter your OpenAI API key in the widget above.", None
    
    client = OpenAI(api_key=api_key)
    
    system_prompt = f"""You are a SQL expert. Convert the user's question into a valid Spark SQL query.

RULES:
1. Return ONLY the SQL query — no explanations, no markdown, no code fences.
2. Use the exact table and column names from the schemas below.
3. Use Spark SQL syntax.
4. Prefer Silver or Gold tables for clean data.
5. For anomalies/clusters, use gold_ml_segments.
6. For tier stats, use gold_product_insights.
7. LIMIT results to 20 rows unless specified otherwise.
8. Round numeric outputs to 2 decimal places.

TABLE SCHEMAS:
{schema_info}"""
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question}
            ],
            temperature=0
        )
        sql_query = response.choices[0].message.content.strip()
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
        return sql_query, None
    except Exception as e:
        return None, f"OpenAI API error: {str(e)}"


def execute_and_display(question, api_key):
    print(f"Question: {question}")
    print(f"{'─' * 60}")
    
    sql_query, error = ask_data(question, api_key)
    
    if error:
        print(error)
        return
    
    print(f"Generated SQL:\n{sql_query}")
    print(f"{'─' * 60}")
    
    try:
        result_df = spark.sql(sql_query)
        row_count = result_df.count()
        print(f"Returned {row_count} rows\n")
        display(result_df)
    except Exception as e:
        print(f"SQL execution error: {str(e)}")
        print(f"\nGenerated SQL:\n{sql_query}")
        print(f"\nTry rephrasing your question.")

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

# COMMAND ----------

user_question = dbutils.widgets.get("user_question")
api_key = dbutils.widgets.get("openai_api_key")

execute_and_display(user_question, api_key)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Demo Mode — Multiple Questions

# COMMAND ----------

demo_questions = [
    "What is the average price and average star rating for each price tier?",
    "Show me the top 5 most expensive products with their cluster labels",
    "How many products were flagged as pricing anomalies in each tier?",
    "Which ML cluster has the highest average price?",
    "What is the price range for products rated 5 stars?",
]

api_key = dbutils.widgets.get("openai_api_key")

if api_key:
    for i, q in enumerate(demo_questions, 1):
        print(f"\n{'='*70}")
        print(f"  Question {i}/{len(demo_questions)}")
        print(f"{'='*70}\n")
        execute_and_display(q, api_key)
else:
    print("Enter your OpenAI API key in the widget above to run the demo.")
    print("Get a key from: https://platform.openai.com/api-keys")

# COMMAND ----------

dbutils.notebook.exit("Chatbot session complete")
