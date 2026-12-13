# FieldWise

## Architecture

![architecture](docs/architecture.svg)

## Quick Start

```bash
pip install -r requirements.txt

cp config.example.yaml config.yaml
cp .env.example .env          # set LLM_API_KEY and PG_PASSWORD

python entry.py               # executes the task in input.json
```

PostgreSQL with the `pgvector` extension is required; create three databases:

| Database | Purpose |
|---|---|
| `postgres` | short-term memory (checkpoint) |
| `long_memory` | long-term memory (vector store) |
| `review_references` | reference documents for the review agent |

After the first successful run, create the vector indexes:

```sql
CREATE INDEX IF NOT EXISTS embedding_hnsw
ON langchain_pg_embedding USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS ix_cmetadata_gin
ON langchain_pg_embedding USING gin (cmetadata jsonb_path_ops);
```
