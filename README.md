# Retail Medallion Pipeline

Bronze → Silver → Gold data pipeline on Databricks using PySpark and Delta Lake over catalog data from `books.toscrape.com`, with K-Means segmentation and 2-sigma anomaly checks.

## Architecture

```
Web Scraping → Bronze (Raw) → Silver (Clean) → Gold (Enriched + ML + Quality)
```

## Notebooks

| Notebook | Stage | Description |
|----------|-------|-------------|
| `00_orchestrator` | Orchestrator | Runs 01 → 02 → 03 sequentially via `dbutils.notebook.run()` |
| `01_ingest` | Bronze | Scrapes books.toscrape.com, writes raw data to Delta |
| `02_transform` | Silver | Cleans types, validates records, engineers price_tier |
| `03_gold` | Gold | Aggregations + K-Means + anomaly detection + quality checks + insights |
| `04_chatbot` | Utility | Keyword-matched NL-to-SQL query notebook for Gold tables |

## Gold Table Design

`gold_products` is the single source of truth for stakeholders. Every row contains:
- Product data (title, price, rating, tier)
- ML features (cluster ID, cluster label)
- Anomaly flags (is_anomaly, reason)
- Tier context (avg price, rank, deviation)
- FK columns (`source_url`, `ingested_at`) for backtracking to Bronze/Silver

`gold_tier_summary` provides tier-level aggregations for dashboards.

## Tables

| Table | Layer | Rows |
|-------|-------|------|
| `default.bronze_products` | Bronze | ~100 |
| `default.silver_products` | Silver | ~100 |
| `default.gold_products` | Gold | ~100 |
| `default.gold_tier_summary` | Gold | 3 |

## Tech Stack

- **Compute:** Databricks, Apache Spark, PySpark
- **Storage:** Delta Lake (Medallion Architecture)
- **ML:** scikit-learn (K-Means, StandardScaler)
- **Visualization:** matplotlib, seaborn
- **Ingestion:** requests, BeautifulSoup
- **Schema:** Explicit DDL at every layer

## Author

A Harsha Kumar
