---
phase: 03-clustering-analysis-agent
plan: 02
subsystem: visualization
tags: [visualization, umap, tsne, matplotlib, sklearn]
dependency_graph:
  requires: []
  provides: [tools/visualization.py, tests/test_visualization.py]
  affects: [agents/clustering_agent.py, graph/nodes/clustering_node.py]
tech_stack:
  added: [umap-learn, matplotlib]
  patterns: [pure-function-core, headless-matplotlib-agg]
key_files:
  created:
    - tools/visualization.py
    - tests/test_visualization.py
  modified:
    - requirements.txt
decisions:
  - "UMAP uses metric='cosine' for L2-normalized embeddings — cosine distance is appropriate for normalized vectors"
  - "t-SNE uses PCA pre-reduction to min(50, n_dims) components — reduces noise and speeds up fitting"
  - "max_iter=1000 used (not n_iter) — n_iter removed in sklearn 1.8.0"
  - "matplotlib.use('Agg') set at test module level for headless rendering in pytest"
  - "umap-learn and matplotlib added to requirements.txt — were missing as explicit dependencies"
metrics:
  duration: "~2 min"
  completed: "2026-03-03"
  tasks_completed: 2
  files_created: 2
  files_modified: 1
requirements_satisfied: [VIS-01, VIS-02, VIS-03, VIS-05, VIS-06]
---

# Phase 3 Plan 02: Visualization Toolkit Summary

**One-liner:** UMAP (cosine metric) + t-SNE (PCA pre-reduction, max_iter) projections with 2x2 cluster grid, loss curve, and cluster histogram plots — all headless matplotlib.

## What Was Built

`tools/visualization.py` provides four pure-Python visualization functions:

1. **`compute_projections(embeddings)`** — Returns `(X_umap, X_tsne)` both shape `(n_samples, 2)`.
   - UMAP: `metric='cosine'`, `n_neighbors=15`, `min_dist=0.1`, `random_state=42`
   - t-SNE: PCA pre-reduction to 50 dims, then `TSNE(max_iter=1000, init='pca', learning_rate='auto')`

2. **`plot_cluster_grid(X_umap, X_tsne, cluster_labels, true_labels, save_path)`** — 2x2 matplotlib figure with UMAP/t-SNE rows and discovered/true-label columns. `cmap='tab20'`, `s=1`, `alpha=0.6`, saved at 150 dpi.

3. **`plot_loss_curve(loss_values, save_path, title)`** — Simple line plot with grid, x="Step", y="Loss", saved at 150 dpi.

4. **`plot_cluster_histogram(cluster_labels, per_cluster_purity, save_path)`** — Two side-by-side bar charts: document count per cluster (left) and purity per cluster (right).

`tests/test_visualization.py` has 4 unit tests, all using `matplotlib.use('Agg')` for headless rendering:
- `test_compute_projections_shapes` — verifies both outputs are `(50, 2)`
- `test_plot_cluster_grid_saves_file` — verifies PNG is written
- `test_plot_loss_curve_saves` — verifies PNG is written
- `test_plot_cluster_histogram_saves` — verifies PNG is written

## Verification Results

```
4 passed, 2 warnings in 7.63s
```

Import check passed:
```
from tools.visualization import compute_projections, plot_cluster_grid, plot_loss_curve, plot_cluster_histogram
viz OK
```

## Commits

| Hash | Message |
|------|---------|
| 34f2626 | feat(03-02): add UMAP/t-SNE projections and cluster grid plot functions |
| e2f68b2 | chore(03-02): add umap-learn and matplotlib to requirements |

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 2 - Missing Dependency] Added umap-learn and matplotlib to requirements.txt**
- **Found during:** Task 1
- **Issue:** `umap-learn` was not in requirements.txt; `matplotlib` was also missing as explicit dependency
- **Fix:** Installed `umap-learn` locally and added both to requirements.txt
- **Files modified:** requirements.txt
- **Commit:** e2f68b2

**2. [Implementation] Both task functions implemented in single file creation**
- Task 1 and Task 2 functions were written together in `tools/visualization.py` and tests in `tests/test_visualization.py` since they share module structure. Both were committed in the Task 1 commit (34f2626). Task 2's commit is the requirements update.

## Self-Check: PASSED

- FOUND: tools/visualization.py
- FOUND: tests/test_visualization.py
- FOUND: commit 34f2626
- FOUND: commit e2f68b2
