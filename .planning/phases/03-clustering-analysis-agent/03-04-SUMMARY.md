---
phase: 03-clustering-analysis-agent
plan: 04
subsystem: agents
tags: [crewai, langgraph, clustering, visualization, topic-extraction, artifact-validation]

# Dependency graph
requires:
  - phase: 03-clustering-analysis-agent
    plan: 01
    provides: run_k_sweep, fit_and_save_kmeans, top_tfidf_terms_per_cluster, cluster_purity
  - phase: 03-clustering-analysis-agent
    plan: 02
    provides: compute_projections, plot_cluster_grid, plot_cluster_histogram
  - phase: 03-clustering-analysis-agent
    plan: 03
    provides: run_full_comparison (integration reference)

provides:
  - agents/clustering_agent.py: create_clustering_agent, create_clustering_task, run_kmeans_sweep_tool, fit_final_kmeans_tool
  - agents/analysis_agent.py: create_analysis_agent, create_analysis_task, compute_projections_tool, plot_cluster_grid_tool, extract_topics_tool, plot_histogram_tool
  - graph/workflow.py: clustering_node, analysis_node (registered in StateGraph)
  - tests/test_agents_phase3.py: 13 tests for agent factories and node execution

affects:
  - 04-inference-orchestration: clustering_node and analysis_node are the LangGraph entry points for Phase 3 in the full pipeline

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Post-kickoff artifact validation: LangGraph nodes assert file existence AFTER Crew.kickoff() — not inside agent logic — to prevent CrewAI hallucination (Research Pitfall 5)"
    - "json_dict-then-raw fallback: result.tasks_output[-1].json_dict checked first; falls back to json.loads(result.raw) if None"
    - "Dummy API key in tests: os.environ.setdefault('OPENAI_API_KEY', 'test-placeholder-key') allows CrewAI Agent instantiation without live credentials"

key-files:
  created:
    - agents/clustering_agent.py
    - agents/analysis_agent.py
    - tests/test_agents_phase3.py
  modified:
    - graph/workflow.py
    - graph/state.py

key-decisions:
  - "Artifact validation in LangGraph node (not inside CrewAI agent) — prevents hallucination where agent reports success without calling tools (Research Pitfall 5)"
  - "json_dict-then-raw fallback parsing pattern: handles both structured and prose CrewAI outputs without crashing"
  - "os.environ.setdefault for test API key: avoids overriding real credentials in environments where OPENAI_API_KEY is set, while enabling agent instantiation in CI"

patterns-established:
  - "All Phase 3 @tool wrappers follow: load .npy inputs, call pure Python function, save outputs, return JSON string"
  - "LangGraph clustering_node -> analysis_node edge wired in build_graph(); full pipeline is START -> data_prep -> clustering -> analysis -> END"

requirements-completed: [AGENT-04, AGENT-05, VIS-03]

# Metrics
duration: 4min
completed: 2026-03-03
---

# Phase 3 Plan 04: CrewAI Agent Wrappers and LangGraph Nodes Summary

**ClusteringAgent and AnalysisAgent wired into LangGraph as clustering_node and analysis_node — @tool wrappers over pure Python Phase 3 tools, with post-kickoff artifact validation to prevent CrewAI hallucination**

## Performance

- **Duration:** 4 min
- **Started:** 2026-03-03T22:23:49Z
- **Completed:** 2026-03-03T22:27:33Z
- **Tasks:** 2
- **Files modified:** 5

## Accomplishments

- `ClusteringAgent` (agents/clustering_agent.py): `run_kmeans_sweep_tool` loads .npy arrays, calls `run_k_sweep`, selects optimal K by ARI maximisation; `fit_final_kmeans_tool` calls `fit_and_save_kmeans` and returns artifact paths
- `AnalysisAgent` (agents/analysis_agent.py): 4 @tool wrappers — `compute_projections_tool` (UMAP + t-SNE), `plot_cluster_grid_tool` (2x2 grid PNG), `extract_topics_tool` (TF-IDF per cluster), `plot_histogram_tool` (purity histogram)
- `clustering_node` and `analysis_node` in graph/workflow.py: each creates Crew, runs kickoff(), parses result with json_dict-then-raw fallback, then asserts artifact files exist on disk
- `PipelineState` updated with all Phase 3 fields: `kmeans_model_path`, `cluster_labels_path`, `optimal_k`, `metrics_table_path`, `plots_dir`, `top_terms`, `overall_purity`
- StateGraph updated: START -> data_prep -> clustering -> analysis -> END
- 13 tests in tests/test_agents_phase3.py: agent factory types, tool counts, task description content, node key returns, and AssertionError on missing artifacts — all passing with mocked Crew.kickoff()

## Task Commits

Each task was committed atomically:

1. **Task 1: Create ClusteringAgent and AnalysisAgent** - `74812c1` (feat)
2. **Task 2: LangGraph node wrappers with artifact validation** - `e3741a2` (feat)

**Plan metadata:** (this docs commit)

## Files Created/Modified

- `agents/clustering_agent.py` — ClusteringAgent with run_kmeans_sweep_tool and fit_final_kmeans_tool
- `agents/analysis_agent.py` — AnalysisAgent with compute_projections_tool, plot_cluster_grid_tool, extract_topics_tool, plot_histogram_tool
- `graph/workflow.py` — clustering_node, analysis_node, updated build_graph() with full edge chain
- `graph/state.py` — Added kmeans_model_path, cluster_labels_path, optimal_k, metrics_table_path, plots_dir, top_terms, overall_purity
- `tests/test_agents_phase3.py` — 13 tests (agent factories, node execution, artifact validation)

## Decisions Made

- Artifact validation happens in the LangGraph node after `Crew.kickoff()` returns, not inside the CrewAI agent. This is the correct architecture to prevent false positives — a CrewAI agent can return text claiming success without ever calling the underlying @tool functions (Research Pitfall 5). The node-level assertion is the ground truth.
- Result parsing uses json_dict-then-raw fallback: `result.tasks_output[-1].json_dict` is checked first (populated when CrewAI parses the output as JSON), then falls back to `json.loads(result.raw)` for prose outputs. This handles both strict-JSON and narrative agent responses without crashing.
- Tests set `os.environ.setdefault("OPENAI_API_KEY", "test-placeholder-key")` so CrewAI `Agent` can be instantiated in test environments without live credentials. `setdefault` preserves real keys in environments where they're already set.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Added OPENAI_API_KEY placeholder to test file**
- **Found during:** Task 2 (first pytest run)
- **Issue:** CrewAI Agent instantiation raises `ImportError: OPENAI_API_KEY is required` even in test environments — the Agent class validates provider credentials at construction time, not at LLM-call time
- **Fix:** Added `os.environ.setdefault("OPENAI_API_KEY", "test-placeholder-key")` at module level in test file, before any CrewAI imports. `setdefault` is used so real credentials in CI/prod environments are not overwritten.
- **Files modified:** tests/test_agents_phase3.py
- **Verification:** All 13 tests pass (5.08s)
- **Committed in:** e3741a2 (Task 2 commit)

---

**Total deviations:** 1 auto-fixed (1 environment setup issue in test file)
**Impact on plan:** Fix was limited to test infrastructure. No changes to production agent or node code. No scope creep.

## Issues Encountered

- CrewAI Agent constructor validates OPENAI_API_KEY at instantiation, not at LLM call time — this means even `with patch("crewai.Crew.kickoff", ...)` tests fail before reaching the patch if no API key is set. Using `os.environ.setdefault` in the test module is the minimal fix.

## User Setup Required

None — no external service configuration required for this plan.

## Next Phase Readiness

- Phase 3 is complete: all 4 plans executed (clustering toolkit, visualization, comparison pipeline, agent wrappers)
- Phase 4 (inference + orchestration) can begin — `clustering_node` and `analysis_node` are the integration entry points
- No blockers

---

## Self-Check: PASSED

Files verified:
- FOUND: agents/clustering_agent.py
- FOUND: agents/analysis_agent.py
- FOUND: graph/workflow.py
- FOUND: tests/test_agents_phase3.py

Commits verified:
- FOUND: 74812c1 (feat(03-04): create ClusteringAgent and AnalysisAgent)
- FOUND: e3741a2 (feat(03-04): add clustering_node and analysis_node)

---
*Phase: 03-clustering-analysis-agent*
*Completed: 2026-03-03*
