---
phase: 03-clustering-analysis-agent
plan: 01
subsystem: clustering
tags: [sklearn, kmeans, tfidf, silhouette, ari, nmi, joblib, numpy]

# Dependency graph
requires:
  - phase: 02-fine-tuning-embedding-agent
    provides: L2-normalised embedding .npy arrays consumed by run_k_sweep and fit_and_save_kmeans

provides:
  - tools/clustering.py: run_k_sweep, fit_and_save_kmeans, compute_cluster_metrics
  - tools/topic_extraction.py: top_tfidf_terms_per_cluster, cluster_purity
  - tests/test_clustering.py: 18 passing unit tests for both modules

affects:
  - 03-clustering-analysis-agent (plans 02+): clustering_agent wraps these tools
  - 04-inference-orchestration: fit_and_save_kmeans output used for inference

# Tech tracking
tech-stack:
  added:
    - sklearn.cluster.KMeans (k-means++, n_init='auto')
    - sklearn.metrics.silhouette_score (sampled, sample_size=2000)
    - sklearn.metrics.adjusted_rand_score
    - sklearn.metrics.normalized_mutual_info_score
    - sklearn.feature_extraction.text.TfidfVectorizer (get_feature_names_out)
    - joblib.dump / joblib.load for KMeans persistence
  patterns:
    - Multi-metric K sweep: silhouette + ARI + NMI + inertia; optimal K by ARI not silhouette
    - TF-IDF post-hoc interpretation: vectorizer fitted on raw docs AFTER embedding-based clustering
    - Cluster purity via np.bincount per cluster with weighted overall average
    - Model + labels dual save: .pkl model + _labels.npy alongside it

key-files:
  created:
    - tools/clustering.py
    - tools/topic_extraction.py
    - tests/test_clustering.py
  modified: []

key-decisions:
  - "Optimal K selected by maximising ARI (external metric), not silhouette — silhouette is biased toward K=5-8 on 20 Newsgroups"
  - "TF-IDF vectorizer fitted on raw text docs after clustering; embedding arrays never passed to TfidfVectorizer"
  - "get_feature_names_out() used throughout (get_feature_names() removed in sklearn 1.2)"
  - "Cluster purity uses np.bincount with integer shift to handle negative-valued labels safely"
  - "fit_and_save_kmeans saves both joblib .pkl model and _labels.npy for inference decoupling"

patterns-established:
  - "Plain-function-core: all clustering logic in pure Python functions with no LangGraph/CrewAI imports"
  - "Dual save pattern: KMeans .pkl + cluster_labels .npy saved adjacent to each other"
  - "Sample-size guard in silhouette: min(2000, n_samples) to avoid OOM on small test data"

requirements-completed: [CLUST-01, CLUST-02, CLUST-03, CLUST-05]

# Metrics
duration: 2min
completed: 2026-03-03
---

# Phase 3 Plan 01: Clustering Toolkit Summary

**K-Means sweep (K=5..30) with ARI-based optimal K selection, joblib model persistence, and TF-IDF post-hoc topic labelling — all as pure Python functions independent of any agent framework**

## Performance

- **Duration:** 2 min
- **Started:** 2026-03-03T22:08:09Z
- **Completed:** 2026-03-03T22:10:41Z
- **Tasks:** 2
- **Files modified:** 3

## Accomplishments

- K-Means sweep over K=5..30 with silhouette, ARI, NMI, and inertia metrics; optimal K selected by maximising ARI (not silhouette, which is biased toward K=5-8)
- KMeans model persistence via joblib.dump (preserves cluster_centers_, labels_, inertia_) plus companion cluster_labels.npy for inference decoupling
- TF-IDF topic extraction from raw text strings post-clustering using get_feature_names_out() (sklearn 1.8 compliant)
- Cluster purity computation with per-cluster and weighted overall purity using np.bincount
- 18 unit tests covering all 5 public functions with synthetic data, covering edge cases (perfect labels, known purity values, topic separation)

## Task Commits

Each task was committed atomically:

1. **Task 1: K-Means sweep and model persistence** - `07e90b8` (feat)
2. **Task 2: TF-IDF topic extraction and cluster purity** - `b8c9794` (feat)

**Plan metadata:** (this docs commit)

## Files Created/Modified

- `tools/clustering.py` - run_k_sweep, fit_and_save_kmeans, compute_cluster_metrics
- `tools/topic_extraction.py` - top_tfidf_terms_per_cluster, cluster_purity
- `tests/test_clustering.py` - 18 passing unit tests for all 5 functions

## Decisions Made

- Selected ARI as the primary K-selection metric (not silhouette). Silhouette rewards compact clusters regardless of alignment with true categories; on 20 Newsgroups it picks K=5-8 instead of K≈20. ARI is the externally-valid signal when ground-truth labels are available.
- TF-IDF vectorizer operates on raw text strings only. Embedding arrays are never passed to TfidfVectorizer — TF-IDF is strictly post-hoc interpretation.
- Used get_feature_names_out() throughout; get_feature_names() was removed in sklearn 1.2.
- Cluster purity uses np.bincount with integer shift to handle label arrays that start at non-zero values safely.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

None.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- tools/clustering.py and tools/topic_extraction.py are ready to be wrapped as CrewAI @tool functions in Plan 03-02 (ClusteringAgent + AnalysisAgent)
- All 18 tests pass against synthetic data; real 20 Newsgroups embeddings from Phase 2 will be the integration test
- No blockers

---
*Phase: 03-clustering-analysis-agent*
*Completed: 2026-03-03*

## Self-Check: PASSED

- tools/clustering.py: FOUND
- tools/topic_extraction.py: FOUND
- tests/test_clustering.py: FOUND
- Commit 07e90b8: FOUND
- Commit b8c9794: FOUND
