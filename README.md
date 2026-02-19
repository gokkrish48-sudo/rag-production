# rag-production

**Production-grade Retrieval-Augmented Generation (RAG) system** built for enterprise BI at scale.  
Processes 10M+ documents with sub-200ms p99 retrieval latency across hybrid search, cross-encoder re-ranking, and LLM generation.

> Built and battle-tested at CVS Health — serving 500+ internal users across 4 business units with zero P0 incidents since launch.

---

## Results

| Metric | Before | After |
|--------|--------|-------|
| Retrieval precision@5 | 0.61 | 0.87 |
| BI query latency (p95) | 4.2s | 1.4s |
| Hallucination rate | 31% | 9% |
| Manual analyst review time | baseline | −60% |
| Corpus size supported | 500K docs | 10M+ docs |

---

## Architecture

```
                        ┌─────────────────────────────────┐
                        │           USER QUERY             │
                        └────────────────┬────────────────┘
                                         │
                        ┌────────────────▼────────────────┐
                        │       QUERY DECOMPOSITION        │
                        │   (LLM breaks complex queries    │
                        │    into targeted sub-queries)    │
                        └──────┬─────────────┬────────────┘
                               │             │
               ┌───────────────▼──┐    ┌─────▼──────────────┐
               │   BM25 RETRIEVAL │    │   DENSE RETRIEVAL   │
               │  (sparse, exact  │    │  (embeddings,       │
               │   keyword match) │    │   semantic search)  │
               └───────────────┬──┘    └─────┬──────────────┘
                               │             │
                        ┌──────▼─────────────▼────────────┐
                        │      RECIPROCAL RANK FUSION      │
                        │   (merges BM25 + dense scores,   │
                        │    deduplicates, top-k=50)        │
                        └────────────────┬────────────────┘
                                         │
                        ┌────────────────▼────────────────┐
                        │      CROSS-ENCODER RE-RANKING    │
                        │  (pairwise margin loss tuning,   │
                        │   calibrated thresholds,         │
                        │   top-k=50 → top-k=5)            │
                        └────────────────┬────────────────┘
                                         │
                        ┌────────────────▼────────────────┐
                        │       CONTEXT ASSEMBLY           │
                        │  (deduplication, truncation,     │
                        │   source tagging, citation map)  │
                        └────────────────┬────────────────┘
                                         │
                        ┌────────────────▼────────────────┐
                        │       LLM GENERATION             │
                        │   GPT-4o via AWS Bedrock         │
                        │   + faithfulness scoring         │
                        │   + hallucination detection      │
                        └────────────────┬────────────────┘
                                         │
                        ┌────────────────▼────────────────┐
                        │      RESPONSE + CITATIONS        │
                        └─────────────────────────────────┘
```

---

## Ablation Study

We ran controlled ablations to justify every pipeline stage:

| Configuration | precision@5 | recall@5 | latency p95 | hallucination rate |
|---------------|-------------|----------|-------------|-------------------|
| Dense only | 0.61 | 0.74 | 210ms | 28% |
| BM25 only | 0.54 | 0.68 | 45ms | 31% |
| Hybrid (RRF) | 0.74 | 0.81 | 220ms | 22% |
| Hybrid + Re-ranking | 0.82 | 0.79 | 400ms | 14% |
| Hybrid + Re-ranking + Query Decomp | **0.87** | **0.84** | 580ms | **9%** |

**Key insight:** Re-ranking gave the largest precision jump per ms of added latency.  
Query decomposition helped most on multi-hop queries (e.g. *"Compare formulary coverage for patients with diabetes AND hypertension"*).

---

## Key Design Decisions

### Why Hybrid Search over Pure Dense?
BM25 catches exact matches — drug codes, patient IDs, policy numbers — that dense retrieval misses entirely. Dense retrieval handles semantic similarity. Neither alone is sufficient for enterprise documents.

### Why Cross-Encoder Re-ranking?
Bi-encoder retrieval (dense) optimizes for recall — it retrieves broadly. Cross-encoder re-ranking optimizes for precision — it scores query-document pairs jointly. You need both: retrieve with recall, rank with precision.

### Why Query Decomposition?
Single complex queries return noisy top-k results. Decomposing into targeted sub-queries retrieves focused chunks per sub-question, then merges — dramatically reducing hallucination on multi-hop reasoning.

### The Chunking Problem
Initial chunk size: 512 tokens. Clinical notes with multi-paragraph reasoning got split mid-argument.  
Tried 1024 tokens — hallucination rate increased because LLM got confused by irrelevant context.  
**Solution:** Semantic chunking using sentence boundary detection + paragraph coherence scoring. No universal chunk size — it's domain-specific.

---

## Evaluation Framework

### Offline Metrics (computed on 500-query golden dataset)
```python
{
    "precision_at_k": 0.87,      # were top-k chunks relevant?
    "recall_at_k": 0.84,         # did we retrieve all relevant chunks?
    "mrr": 0.81,                 # Mean Reciprocal Rank
    "context_precision": 0.89,   # was retrieved context actually used by LLM?
    "faithfulness": 0.94,        # did LLM answer stay grounded in context?
    "answer_relevance": 0.91     # did the answer address the question asked?
}
```

### Online Metrics (production monitoring)
- User thumbs up/down on generated answers
- Query abandonment rate (proxy for answer quality)
- Latency p50 / p95 / p99 per pipeline stage
- Cost per query (embedding API + LLM tokens)
- Drift detection on embedding distribution (weekly)

---

## Production Lessons

### 1. Embedding Model Drift
Upgraded embedding model for better semantic quality. Precision@5 dropped 12% overnight — old chunks indexed with v1 embeddings, new queries encoded with v2.  
**Fix:** Version the embedding model in chunk metadata. Trigger full re-index on model change. Treat embedding model as a versioned dependency.

### 2. Latency Spikes at Peak Load
Cross-encoder re-ranker is a transformer — doesn't scale horizontally like a stateless API.  
At 5K QPS peak, p99 latency spiked from 400ms to 2.8s.  
**Fix:** Async batch inference, request queue with priority tiers, fallback to BM25-only for non-critical queries.

### 3. Context Window Poisoning
When multiple retrieved chunks shared overlapping content, the LLM over-weighted the repeated information.  
**Fix:** Cosine similarity deduplication at context assembly stage — any chunk with similarity >0.85 to an already-selected chunk is dropped.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Embeddings | `text-embedding-3-large` (OpenAI) |
| Sparse retrieval | BM25 (rank-bm25) |
| Vector store | Pinecone (production) / FAISS (local dev) |
| Re-ranker | Cross-encoder (`ms-marco-MiniLM-L-12-v2`) |
| LLM | GPT-4o via AWS Bedrock |
| Orchestration | LangChain + LangGraph |
| Serving | FastAPI + AWS Lambda |
| Monitoring | MLflow + CloudWatch |
| Evaluation | RAGAS framework (custom extensions) |

---

## Project Structure

```
rag-production/
├── ingestion/
│   ├── chunker.py           # semantic chunking with boundary detection
│   ├── embedder.py          # batch embedding with versioning
│   └── indexer.py           # Pinecone + FAISS dual-index management
├── retrieval/
│   ├── bm25_retriever.py    # sparse retrieval
│   ├── dense_retriever.py   # embedding-based retrieval
│   ├── hybrid_fusion.py     # Reciprocal Rank Fusion
│   └── reranker.py          # cross-encoder with pairwise margin loss
├── generation/
│   ├── query_decomposer.py  # LLM-based query decomposition
│   ├── context_assembler.py # dedup, truncation, citation mapping
│   └── generator.py         # LLM generation + faithfulness scoring
├── evaluation/
│   ├── offline_eval.py      # precision@k, recall@k, MRR, faithfulness
│   ├── online_eval.py       # production metric collection
│   └── ablation.py          # ablation study runner
├── serving/
│   └── api.py               # FastAPI endpoints
└── tests/
    ├── test_retrieval.py
    ├── test_reranking.py
    └── adversarial_queries.json   # 200+ edge case test queries
```

---

## Quickstart

```bash
git clone https://github.com/gokkrish48-sudo/rag-production
cd rag-production
pip install -r requirements.txt

# Set environment variables
export OPENAI_API_KEY=...
export PINECONE_API_KEY=...
export AWS_REGION=us-east-1

# Index documents
python ingestion/indexer.py --source ./data/documents --chunk-strategy semantic

# Run evaluation
python evaluation/offline_eval.py --golden-set ./data/golden_queries.json

# Start API server
uvicorn serving.api:app --host 0.0.0.0 --port 8000
```

---

## Related Writing
- [Building a Production RAG System That Actually Works](https://medium.com/@gokulkrish48) — lessons from 10M+ documents
