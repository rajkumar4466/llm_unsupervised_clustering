---
phase: 01-foundation-data-agent
plan: 02
subsystem: data
tags: [crewai, sklearn, numpy, pytest, 20newsgroups, contrastive-pairs, data-preprocessing]

# Dependency graph
requires: []
provides:
  - "tools/data_tools.py: 4 @tool-decorated functions wrapping private plain-Python cores"
  - "load_20newsgroups: fetch_20newsgroups with all metadata stripped (headers/footers/quotes)"
  - "filter_and_clean: whitespace normalization + min-word filter + max-word truncation"
  - "generate_contrastive_pairs: midpoint split with 10-word-per-half secondary filter, no labels in output"
  - "save_true_labels: label isolation to .npy for evaluation only"
  - "tests/test_data_tools.py: 11 fast unit tests + 1 slow test (pytest.mark.slow)"
affects: [01-03-PLAN.md, agents/data_prep_agent.py, Phase 2 embedding pipeline]

# Tech tracking
tech-stack:
  added:
    - "crewai 1.6.1 @tool decorator (wraps plain functions as agent-selectable tools)"
    - "scikit-learn 1.8.0 fetch_20newsgroups with remove=(headers, footers, quotes)"
    - "numpy 2.x np.save for integer label array persistence"
    - "pytest 8.3.5 with custom slow mark via pytest.ini"
  patterns:
    - "Plain-function-core pattern: _private functions hold logic, @tool wrappers call them — testable without CrewAI overhead"
    - "Secondary filter pattern: contrastive pair generation discards pairs with < 10 words per half"
    - "Label isolation pattern: true_labels.npy written to separate output dir with evaluation-only docstring"

key-files:
  created:
    - tools/__init__.py
    - tools/data_tools.py
    - tests/__init__.py
    - tests/test_data_tools.py
    - pytest.ini
  modified: []

key-decisions:
  - "Plain-function-core pattern: define _private functions with actual logic, @tool wrappers call them — tests call _private functions directly, avoiding CrewAI tool invocation complexity"
  - "Secondary 10-word-per-half filter applied in generate_contrastive_pairs to ensure semantic richness — pairs from near-minimum docs are discarded"
  - "pytest.ini added to register slow mark and eliminate PytestUnknownMarkWarning — prevents noise in CI output"

patterns-established:
  - "Plain-function-core: _load_20newsgroups / _filter_and_clean / _generate_contrastive_pairs / _save_true_labels are the testable units; @tool wrappers are thin delegators"
  - "All file writes use os.makedirs(output_dir, exist_ok=True) before opening any output path"
  - "True label isolation: save_true_labels docstring warns evaluation-only, labels never appear in contrastive_pairs.json"

requirements-completed: [DATA-01, DATA-02, DATA-03, DATA-04]

# Metrics
duration: 2min
completed: 2026-03-03
---

# Phase 1 Plan 02: Data Tools Summary

**Four CrewAI @tool-decorated data preprocessing functions with plain-function cores, 11 fast unit tests covering filtering, pairing, and label isolation, all passing with pytest.ini slow-mark registration**

## Performance

- **Duration:** 2 min
- **Started:** 2026-03-03T21:06:17Z
- **Completed:** 2026-03-03T21:08:30Z
- **Tasks:** 2
- **Files modified:** 5

## Accomplishments

- Implemented `_load_20newsgroups` using `fetch_20newsgroups(remove=("headers","footers","quotes"), shuffle=True, random_state=42)` — corpus saved as corpus.json with {text, label} schema
- Implemented `_filter_and_clean` with whitespace normalization via `.split()` + `" ".join()`, minimum-word filter, and word-count truncation
- Implemented `_generate_contrastive_pairs` with midpoint split and secondary 10-word-per-half filter — output contains ONLY anchor/positive, zero labels
- Implemented `_save_true_labels` that persists an int64 numpy array to true_labels.npy with evaluation-only docstring warning
- Wrapped all 4 functions with `@tool` decorator for CrewAI agent tool selection
- Created 11 fast unit tests + 1 slow test (marked `pytest.mark.slow`) covering all 4 functions; all 11 fast tests pass in under 2 seconds

## Task Commits

Each task was committed atomically:

1. **Task 1: Implement @tool-decorated data preprocessing functions** - `09dda11` (feat)
2. **Task 2: Create and run unit tests for data tools** - `ad78086` (test)

**Plan metadata:** (docs commit follows)

## Files Created/Modified

- `tools/__init__.py` - Empty package init for tools module
- `tools/data_tools.py` - 4 private plain functions + 4 @tool-decorated wrappers (177 lines)
- `tests/__init__.py` - Empty package init for tests module
- `tests/test_data_tools.py` - 12 tests (11 fast + 1 slow) for all 4 data tool functions
- `pytest.ini` - Registers `slow` marker to eliminate PytestUnknownMarkWarning

## Decisions Made

- **Plain-function-core pattern:** Plan recommended testing _private functions directly to avoid CrewAI tool invocation complexity. Applied exactly as specified — all tests import `_load_20newsgroups`, `_filter_and_clean`, `_generate_contrastive_pairs`, `_save_true_labels` rather than using `.run()` or `._run()`.
- **Secondary 10-word filter:** Applied in `_generate_contrastive_pairs` as required by plan — docs with midpoints producing < 10-word halves are discarded. Verified by `test_generate_contrastive_pairs_filters_short_halves`.
- **pytest.ini:** Added to register the `slow` mark and suppress `PytestUnknownMarkWarning`. Not in plan but required for clean test output.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 2 - Missing Critical] Added pytest.ini to register slow marker**
- **Found during:** Task 2 (running tests)
- **Issue:** `@pytest.mark.slow` produced `PytestUnknownMarkWarning` — unregistered marks emit noisy warnings that would appear in every CI run
- **Fix:** Created `pytest.ini` registering the `slow` mark with description
- **Files modified:** pytest.ini (new file)
- **Verification:** Re-ran `pytest -k "not slow"` — no warnings, 11 passed
- **Committed in:** `ad78086` (Task 2 commit)

---

**Total deviations:** 1 auto-fixed (Rule 2 — missing critical config)
**Impact on plan:** pytest.ini is required for clean test output and CI correctness. No scope creep.

## Issues Encountered

None — all functions implemented and tested on first attempt.

## User Setup Required

None - no external service configuration required. The slow test (`test_load_20newsgroups`) downloads 20 Newsgroups (~14MB) from sklearn's CDN — no credentials required, but network access is needed.

To run the slow test locally:
```bash
pytest tests/test_data_tools.py -m slow -v
```

## Next Phase Readiness

- `tools/data_tools.py` is ready to be imported by `agents/data_prep_agent.py` (Plan 01-03)
- The 4 `@tool`-decorated functions are the exact tools the CrewAI DataPrepAgent requires
- True label isolation is verified — `generate_contrastive_pairs` output provably contains no labels
- Metadata stripping is verified by the slow test against the real dataset

---
*Phase: 01-foundation-data-agent*
*Completed: 2026-03-03*

## Self-Check: PASSED

All expected files exist and commits verified:
- FOUND: tools/__init__.py
- FOUND: tools/data_tools.py
- FOUND: tests/__init__.py
- FOUND: tests/test_data_tools.py
- FOUND: pytest.ini
- FOUND: .planning/phases/01-foundation-data-agent/01-02-SUMMARY.md
- FOUND commit 09dda11 (Task 1: data tools implementation)
- FOUND commit ad78086 (Task 2: tests and pytest config)
