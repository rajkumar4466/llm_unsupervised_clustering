---
phase: 03-clustering-analysis-agent
plan: 03
subsystem: clustering
tags: [sklearn, kmeans, pandas, numpy, umap, tsne, matplotlib, tfidf, comparison]

# Dependency graph
requires:
  - phase: 03-clustering-analysis-agent
    plan: 01
    provides: run_k_sweep, fit_and_save_kmeans, compute_cluster_metrics, top_tfidf_terms_per_cluster, cluster_purity
  - phase: 03-clustering-analysis-agent
    plan: 02
    provides: compute_projections, plot_cluster_grid, plot_cluster_histogram

provides:
  - tools/comparison.py: run_full_comparison, build_comparison_table, format_top_terms_table
  - tests/test_comparison.py: 3 integration and unit tests

affects:
  - 04-inference-orchestration: run_full_comparison is the integration entrypoint for the ClusteringAnalysisAgent

# Tech tracking
tech-stack:
  added:
    - pandas (DataFrame for comparison table, CSV save)
  patterns:
    - Independent K selection: each embedding type gets its own optimal K from its own K sweep — never forced to share K
    - Orchestration pipeline: run_full_comparison wires Plan 01 + Plan 02 tools into a single callable with artifact persistence
    - Artifact directory pattern: artifacts_dir/plots/ subdirectory created via os.makedirs(parents=True)

key-files:
  created:
    - tools/comparison.py
    - tests/test_comparison.py
  modified: []

key-decisions:
  - "Each model selects its own optimal K from its own K sweep — sharing K across models invalidates the comparison (Research Pitfall 7)"
  - "run_full_comparison saves all artifacts (CSV, pkl, npy, PNGs) to artifacts_dir with subdirectory plots/ for images"
  - "Integration test uses make_blobs + L2 normalize to simulate real embedding arrays; cluster-specific vocabulary for TF-IDF min_df=5 compatibility"

patterns-established:
  - "Single orchestration function (run_full_comparison) wires all Phase 3 tools — clean interface for ClusteringAnalysisAgent"
  - "Artifact paths returned in result dict under 'paths' key — caller always knows where outputs landed"

requirements-completed: [CLUST-04, VIS-04]

# Metrics
duration: 2min
completed: 2026-03-03
---

# Phase 3 Plan 03: Comparison Pipeline Summary

**Integration orchestration layer wiring Plan 01 (clustering) + Plan 02 (visualization) into `run_full_comparison` — independent K sweeps per model, metrics CSV, KMeans pkl, UMAP/t-SNE grid, and purity histogram in a single call**

## Performance

- **Duration:** 2 min
- **Started:** 2026-03-03T22:19:12Z
- **Completed:** 2026-03-03T22:21:03Z
- **Tasks:** 1
- **Files modified:** 2

## Accomplishments

- `build_comparison_table` selects optimal K independently for fine-tuned and base models by maximising ARI — Research Pitfall 7 addressed
- `run_full_comparison` orchestrates the full Phase 3 analysis: K sweeps, metrics CSV, KMeans pkl, cluster labels npy, UMAP + t-SNE projections, cluster grid PNG, TF-IDF top terms, and purity histogram PNG
- `format_top_terms_table` renders TF-IDF terms as a readable "Cluster N: term1, term2, ..." string for logging
- 3 tests (unit + integration) using make_blobs with cluster-specific vocabulary to exercise TF-IDF min_df=5 requirement

## Task Commits

Each task was committed atomically:

1. **Task 1: Create comparison pipeline and formatting functions** - `6247342` (feat)

**Plan metadata:** (this docs commit)

## Files Created/Modified

- `tools/comparison.py` - run_full_comparison, build_comparison_table, format_top_terms_table
- `tests/test_comparison.py` - 3 tests covering table structure, term formatting, and end-to-end integration

## Decisions Made

- Each model selects its own optimal K from its own K sweep — forcing them to share K would invalidate the comparison since fine-tuned embeddings may cluster optimally at a different K than base embeddings.
- `run_full_comparison` returns a `paths` dict alongside the data so callers always know where artifacts landed without having to reconstruct paths.
- Integration test uses cluster-specific vocabulary (10 domain words per cluster, sampled with replacement) to ensure enough term frequency for TF-IDF's `min_df=5` filter to pass without touching the existing vectorizer settings.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Fixed integration test TF-IDF vocabulary error**
- **Found during:** Task 1 (test_run_full_comparison_integration)
- **Issue:** Synthetic docs with generic text (`"cluster 0 document with topic words about subject 0"`) had too little term variety for TF-IDF `min_df=5` — `ValueError: After pruning, no terms remain`
- **Fix:** Replaced generic docs with cluster-specific vocabulary (10 domain words per cluster, 8 words sampled per document) so each term appears 5+ times across the cluster's ~33 documents
- **Files modified:** tests/test_comparison.py
- **Verification:** All 3 tests pass with `3 passed, 1 warning in 7.04s`
- **Committed in:** 6247342 (Task 1 commit)

---

**Total deviations:** 1 auto-fixed (1 bug in test design)
**Impact on plan:** Fix was limited to test synthetic data construction. No changes to production code. No scope creep.

## Issues Encountered

- TF-IDF `min_df=5` in the existing `top_tfidf_terms_per_cluster` function required realistic per-cluster vocabulary in integration tests — trivially fixed by enriching test docs.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- `tools/comparison.py` is ready to be wrapped as a CrewAI @tool in the ClusteringAnalysisAgent (Plan 03-04)
- All Phase 3 tools now exist: clustering.py, topic_extraction.py, visualization.py, comparison.py
- No blockers

---
*Phase: 03-clustering-analysis-agent*
*Completed: 2026-03-03*
