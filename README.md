# Adaptive Neural Retrieval & MLOps

A hybrid neural table retrieval system combining probabilistic
retrieval, graph-enhanced features, learning-to-rank, adaptive
LLM inference and Kubernetes-based model deployment.

## Key Achievements

| Metric | Result |
|---|---:|
| Indexed tables | 169,898 |
| Independent test queries | 919 distinct texts |
| Recall@1 | 55.62% |
| Recall@10 | 93.14% |
| nDCG@10 | 75.84% |
| MRR@10 | 70.44% |
| Remote requests avoided | 50.99% |
| REST ranking parity | 16/16 |
| Median reranking latency | 95.53 ms |

## Machine Learning

- Structural and probabilistic retrieval
- Dense semantic embeddings
- PPMI graph-enhanced ranking
- Histogram Gradient Boosting
- Neural listwise learning-to-rank
- Hybrid rank fusion
- Learned confidence-based routing

## LLM Engineering

- Adaptive long-context reranking
- Context-aware candidate selection
- Token-aware concurrent scheduling
- Streaming structured inference
- Persistent execution journaling
- Automatic local fallback

## Inference Optimization

Across 208 matched successful development queries:

- 75.02% reduction in input-token consumption
- 2.54x mean response speedup
- Recall@10 decreased by 0.96 percentage points

## Independent Evaluation

Evaluated using the official NQTables test split.

- 919 distinct query texts
- 959 unique query IDs
- 966 original relevance records
- Zero detected query-ID or normalized-text overlap
- Rankings frozen before test relevance scoring
- All queries retained, including local fallback cases

Compared with the frozen local V5 system:

| Metric | Improvement | 95% Confidence Interval |
|---|---:|---:|
| Recall@1 | +10.92 pp | [8.38, 13.66] |
| Recall@10 | +6.71 pp | [4.86, 8.80] |
| nDCG@10 | +9.98 pp | [8.15, 11.99] |
| MRR@10 | +10.82 pp | [8.73, 13.12] |

Confidence intervals calculated using 2,000 paired bootstrap resamples.

## MLOps

- MLflow experiment tracking and model registry
- MLflow PyFunc model packaging
- Docker containerization
- Kubernetes deployments and services
- Automated model registration jobs
- Champion model versioning
- FastAPI REST inference
- Namespace-scoped RBAC
- Persistent volume storage
- Health checks and input validation

## Deployment Verification

- Exact Top-10 ranking parity across 16 real query fixtures
- Successful model registration and deployment
- Invalid request schema rejection
- Unauthorized Kubernetes operations rejected
- Ranking correctness retained after container restarts

Latency refers to serial in-cluster HTTP candidate reranking,
not full-corpus retrieval or remote LLM inference.

## Technology Stack

Python, PyTorch, Scikit-learn, NumPy, SQLite, MLflow,
FastAPI, Docker and Kubernetes.

## Dataset

https://huggingface.co/datasets/ibm-research/NQTablesRetrieval

Dataset revision:
4962c33f5e651c82bc82c013893061202a47685e

## Repository Scope

This portfolio repository contains selected implementation
source code and verified achievements. Large datasets, trained
checkpoints, indices and raw experimental artifacts are
maintained separately and are required for full reproduction.
