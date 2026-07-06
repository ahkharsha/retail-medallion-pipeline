# Retail Medallion Pipeline

Fully automated Bronze → Silver → Gold data pipeline on Databricks with ML-powered product segmentation, anomaly detection, and a natural language chatbot.

## Architecture

```
Web Scraping → Bronze (Raw) → Silver (Clean) → Gold (Aggregated) → ML (K-Means + Anomalies) → Insights
```

## Notebooks

| Notebook | Stage | Description |
|----------|-------|-------------|
| `00_orchestrator` | Orchestrator | Runs all stages sequentially via `dbutils.notebook.run()` |
| `01_ingest` | Bronze | Scrapes books.toscrape.com, writes raw data to Delta table |
| `02_transform` | Silver | Cleans types, validates records, engineers price_tier feature |
| `03_gold` | Gold | Spark SQL with CTEs and window functions for tier analytics |
| `04_ai_layer` | ML | K-Means clustering + statistical anomaly detection |
| `05_data_quality` | Quality | 18+ automated checks across all layers |
| `06_ai_insights` | Insights | Generates executive summary from pipeline results |
| `07_time_travel` | Audit | Delta Lake versioning and schema tracking demo |
| `08_ai_chatbot` | Chatbot | Text-to-SQL using Gemini API for natural language queries |

## Tables Created

- `default.bronze_products` — Raw scraped data
- `default.silver_products` — Cleaned and enriched
- `default.gold_product_insights` — Tier-level aggregations
- `default.gold_top_products` — Top 5 per tier with deviation analysis
- `default.gold_ml_segments` — ML clusters + anomaly flags
- `default.gold_ai_insights` — Generated insight logs

## Tech Stack

- **Compute:** Databricks, Apache Spark, PySpark
- **Storage:** Delta Lake (Medallion Architecture)
- **ML:** scikit-learn (K-Means, StandardScaler)
- **Visualization:** matplotlib, seaborn
- **AI:** Google Gemini API (Text-to-SQL)
- **Ingestion:** requests, BeautifulSoup (web scraping)
- **Schema:** Explicit DDL for all tables

## Author

A Harsha Kumar
