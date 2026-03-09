# Phase 3: Clustering + Analysis Agent - Research

**Researched:** 2026-03-03
**Domain:** K-Means clustering, cluster evaluation metrics, dimensionality reduction (UMAP + t-SNE), TF-IDF topic extraction, CrewAI agent definitions, LangGraph node wrappers
**Confidence:** HIGH (sklearn, UMAP, matplotlib all well-documented with official sources; CrewAI/LangGraph integration pattern MEDIUM)

---

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|-----------------|
| CLUST-01 | Run K-Means clustering on embeddings with k-means++ initialization | sklearn KMeans(init='k-means++') — HIGH confidence, official docs |
| CLUST-02 | Determine optimal K via silhouette score sweep over K=5..30 | sklearn silhouette_score loop — HIGH confidence; combined with elbow (inertia) + ARI to avoid silhouette bias |
| CLUST-03 | Evaluate with silhouette (internal), ARI and NMI (external, held-out labels) | sklearn.metrics.adjusted_rand_score + normalized_mutual_info_score — HIGH confidence, official docs |
| CLUST-04 | Compare fine-tuned vs base model clustering metrics in a summary table | Run identical clustering pipeline on both embedding arrays; display results in pandas DataFrame/print table |
| CLUST-05 | Save K-Means model (centroids) to disk for inference | joblib.dump(kmeans, path) — HIGH confidence; cluster_centers_ preserved on load |
| VIS-01 | Generate UMAP 2D projections of embeddings | umap.UMAP(n_components=2, metric='cosine').fit_transform(X) — HIGH confidence, official docs |
| VIS-02 | Generate t-SNE 2D projections of embeddings | sklearn.manifold.TSNE(n_components=2, metric='cosine', perplexity=40, max_iter=1000) — HIGH confidence (note: n_iter renamed to max_iter in 1.5) |
| VIS-03 | Side-by-side plots: discovered clusters vs true labels for both UMAP and t-SNE | matplotlib plt.subplots(2, 2) with scatter per subplot colored by labels — HIGH confidence |
| VIS-04 | Extract and display top-10 TF-IDF terms per cluster | TfidfVectorizer on raw docs; group by KMeans labels; vectorizer.get_feature_names_out() + argsort on centroids — HIGH confidence |
| VIS-05 | Plot training loss curve over steps | Load training loss log from Phase 2 artifact; matplotlib plot — standard pattern, HIGH confidence |
| VIS-06 | Per-cluster document count histogram and purity analysis | np.unique(labels, return_counts=True) for histogram; purity = fraction of most common true label per cluster — MEDIUM confidence (custom purity code needed, no sklearn built-in) |
| AGENT-04 | CrewAI ClusteringAgent runs K-Means, optimal-K selection, and evaluation | CrewAI Agent+Task+Tool pattern; tool wraps sklearn operations; Crew.kickoff() → parse raw → update LangGraph state — MEDIUM confidence |
| AGENT-05 | CrewAI AnalysisAgent produces visualizations and topic interpretation | Same CrewAI pattern; tools produce matplotlib figures; agent runs sequentially after ClusteringAgent — MEDIUM confidence |
</phase_requirements>

---

## Summary

Phase 3 implements the clustering pipeline and two CrewAI agents (ClusteringAgent and AnalysisAgent) that run as LangGraph nodes. All work in this phase is CPU-only — no GPU required — making it independently developable against placeholder embeddings while Phase 2 Colab notebooks are being built. The phase consumes two numpy arrays of L2-normalized embeddings (fine-tuned and base model) produced by Phase 2, and produces: optimal K-Means model, full metric comparison table, UMAP + t-SNE side-by-side visualizations, and TF-IDF topic interpretation.

The clustering stack is entirely within scikit-learn 1.8.0, with UMAP-learn 0.5.11 for UMAP projections and matplotlib 3.10.8 for all plots. The multi-metric K selection strategy (silhouette + elbow inertia + ARI sweep across K=5..30) is the most critical design decision: silhouette alone is biased toward fewer, larger clusters and will pick K=5-8 instead of the ground-truth K≈20 for 20 Newsgroups. The correct approach is to report all three metrics across the K range and select K that maximizes ARI against held-out true labels.

TF-IDF top terms per cluster uses a separate TfidfVectorizer fitted only on the raw documents — the LLM embeddings are used for clustering, not for TF-IDF. After KMeans assigns labels, group raw texts by cluster, fit a global TfidfVectorizer on all texts, then use cluster centroid weights in TF-IDF space (via a separate per-cluster aggregation) or use the approach of fitting TF-IDF on full corpus and sorting cluster-level TF-IDF mean per term. The CrewAI agent/LangGraph node wiring follows the established pattern from Phase 1/2: Crew.kickoff() executes the task, the raw output is parsed, and the node function returns a dict of state keys to update.

**Primary recommendation:** Use sklearn 1.8.0 for all clustering + evaluation; run the K=5..30 silhouette+ARI sweep before selecting K; keep TF-IDF vectorization separate from embedding-based clustering; wrap both agents as thin LangGraph nodes that verify artifact existence after execution.

---

## Standard Stack

### Core

| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| `scikit-learn` | 1.8.0 | KMeans, silhouette_score, adjusted_rand_score, normalized_mutual_info_score, TfidfVectorizer | Single library covers all clustering, evaluation, and topic extraction — no extra dependencies |
| `umap-learn` | 0.5.11 | UMAP 2D projection for visualization | Faster than t-SNE (10x on 18K docs), preserves global cluster structure, sklearn-compatible API |
| `matplotlib` | 3.10.8 | All static plots: scatter, histogram, loss curve | Colab-compatible, sufficient for all visualization requirements |
| `numpy` | 2.x | Embedding array operations, cluster centroid math | Required for all array manipulation on embedding .npy files |
| `joblib` | (bundled with sklearn) | Serialize/deserialize KMeans model to disk | The sklearn-recommended persistence mechanism; preserves cluster_centers_ attribute |

### Supporting

| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| `seaborn` | 0.13.x | Cleaner aesthetic for metric comparison tables/heatmaps | Use for any table-style metric comparison plot beyond basic scatter |
| `pandas` | 2.x | Tabular display of metric comparison (silhouette, ARI, NMI for base vs fine-tuned) | Use for the base vs fine-tuned comparison summary table |
| `scipy` | 1.14.x | Distance computations if needed for purity or custom nearest-neighbor work | Fallback if sklearn metric functions are insufficient |

### Alternatives Considered

| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| sklearn KMeans | FAISS KMeans | FAISS is for ANN search at millions-of-vectors scale; sklearn exact KMeans is sub-minute for 18K docs and simpler to serialize |
| sklearn TSNE | openTSNE | openTSNE is faster and supports approximate methods, but sklearn TSNE (barnes_hut) is sufficient for 18K samples and zero extra dependency |
| umap-learn | sklearn TSNE only | t-SNE distorts global structure; UMAP required for requirement VIS-01 (both projections must be produced) |
| joblib.dump | pickle | Equivalent for sklearn models; joblib preferred per sklearn docs and supports compression |
| Separate TF-IDF vectorizer | Using LLM centroid weights directly | LLM embedding space is not term-interpretable; TF-IDF on raw text is the only way to produce human-readable top terms |

**Installation:**

```bash
# All already in the project stack — no new packages
pip install scikit-learn==1.8.0 umap-learn==0.5.11 matplotlib==3.10.8 seaborn pandas numpy scipy joblib
```

---

## Architecture Patterns

### Recommended Project Structure

```
agents/
├── clustering_agent.py    # ClusteringAgent + ClusteringTask definitions
├── analysis_agent.py      # AnalysisAgent + AnalysisTask definitions
tools/
├── clustering.py          # run_kmeans(), sweep_k(), compute_metrics() — pure Python, no LangGraph/CrewAI imports
├── visualization.py       # plot_umap_tsne(), plot_loss_curve(), plot_cluster_histogram() — pure Python
├── topic_extraction.py    # extract_top_tfidf_terms() — pure Python
graph/
├── state.py               # PipelineState TypedDict (already defined in Phase 1)
├── workflow.py            # Add clustering_node and analysis_node to StateGraph
artifacts/
├── kmeans_model.pkl       # Saved KMeans model after Phase 3
├── cluster_labels.npy     # Cluster assignment array
├── metrics_table.json     # Serialized metric comparison results
├── plots/                 # All generated .png files
```

### Pattern 1: Multi-Metric K Selection Sweep

**What:** Loop over K=5..30, compute silhouette score AND record inertia (elbow), AND compute ARI against held-out true labels. Select optimal K as the one maximizing ARI — not silhouette.
**When to use:** Always — silhouette alone is biased toward K=5-8 for 20 Newsgroups; ARI is the ground-truth-aligned signal.

```python
# Source: https://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_silhouette_analysis.html
# + https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

def sweep_k(embeddings: np.ndarray, true_labels: np.ndarray, k_range: range = range(5, 31)):
    results = []
    for k in k_range:
        km = KMeans(n_clusters=k, init='k-means++', n_init='auto', random_state=42)
        predicted = km.fit_predict(embeddings)
        sil = silhouette_score(embeddings, predicted, sample_size=2000, random_state=42)
        ari = adjusted_rand_score(true_labels, predicted)
        nmi = normalized_mutual_info_score(true_labels, predicted)
        inertia = km.inertia_
        results.append({'k': k, 'silhouette': sil, 'ari': ari, 'nmi': nmi, 'inertia': inertia})
    return results

# Select K that maximizes ARI (external metric, most meaningful for evaluation)
optimal = max(results, key=lambda x: x['ari'])
optimal_k = optimal['k']
```

### Pattern 2: KMeans Fit and Save

**What:** Fit KMeans at optimal K; save model with joblib for inference in Phase 4.
**When to use:** After sweep selects optimal K.

```python
# Source: https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
import joblib

km = KMeans(n_clusters=optimal_k, init='k-means++', n_init='auto', random_state=42)
km.fit(embeddings)
cluster_labels = km.labels_  # shape: (n_samples,)
centroids = km.cluster_centers_  # shape: (k, embedding_dim)

# Save for inference
joblib.dump(km, 'artifacts/kmeans_model.pkl')
np.save('artifacts/cluster_labels.npy', cluster_labels)
```

### Pattern 3: UMAP 2D Projection

**What:** Reduce L2-normalized embeddings to 2D with cosine metric. Run on CPU.
**When to use:** For VIS-01 visualization; do NOT pass raw high-dim embeddings to t-SNE without PCA pre-reduction.

```python
# Source: https://umap-learn.readthedocs.io/en/latest/basic_usage.html
import umap

reducer = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    metric='cosine',    # L2-normalized embeddings use cosine distance
    random_state=42
)
X_umap = reducer.fit_transform(embeddings)  # shape: (n_samples, 2)
```

### Pattern 4: t-SNE 2D Projection

**What:** Alternative 2D projection using t-SNE. Use metric='cosine' for normalized embeddings.
**When to use:** For VIS-02; run on PCA-reduced embeddings (50 dims) first for speed on 18K samples.

```python
# Source: https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html
# NOTE: n_iter was renamed to max_iter in sklearn 1.5 — always use max_iter
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

# Pre-reduce with PCA first (t-SNE on 4096-dim is very slow)
pca = PCA(n_components=50, random_state=42)
X_pca = pca.fit_transform(embeddings)

tsne = TSNE(
    n_components=2,
    perplexity=40,          # Higher than default 30 for 18K samples
    max_iter=1000,          # Note: NOT n_iter (deprecated in 1.5+)
    init='pca',             # More globally stable than 'random'
    metric='euclidean',     # Use euclidean on PCA-reduced space
    learning_rate='auto',
    method='barnes_hut',    # O(N log N), required for large N
    random_state=42,
    n_jobs=-1
)
X_tsne = tsne.fit_transform(X_pca)  # shape: (n_samples, 2)
```

### Pattern 5: Side-by-Side 4-Panel Visualization

**What:** 2x2 grid: rows = UMAP / t-SNE, columns = discovered clusters / true labels. For VIS-03.
**When to use:** For the primary visualization output.

```python
# Source: https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html
import matplotlib.pyplot as plt

fig, axs = plt.subplots(2, 2, figsize=(16, 12))
titles = [
    ('UMAP — Discovered Clusters', X_umap, cluster_labels),
    ('UMAP — True Labels',         X_umap, true_labels),
    ('t-SNE — Discovered Clusters', X_tsne, cluster_labels),
    ('t-SNE — True Labels',         X_tsne, true_labels),
]
for ax, (title, coords, labels) in zip(axs.flat, titles):
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=labels,
                         cmap='tab20', s=1, alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel('Component 1')
    ax.set_ylabel('Component 2')
plt.tight_layout()
plt.savefig('artifacts/plots/cluster_visualization.png', dpi=150)
plt.close()
```

### Pattern 6: TF-IDF Top-10 Terms Per Cluster

**What:** Fit TfidfVectorizer on all raw docs; aggregate TF-IDF scores per cluster; rank top-10 terms.
**When to use:** For VIS-04; IMPORTANT — the TF-IDF vectorizer is fitted on raw texts AFTER clustering, not before. Clustering uses LLM embeddings.

```python
# Source: https://scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

def extract_top_tfidf_terms(raw_docs, cluster_labels, n_terms=10):
    """
    raw_docs: list of str (original preprocessed texts, NOT embeddings)
    cluster_labels: np.ndarray of int cluster assignments
    """
    vectorizer = TfidfVectorizer(
        max_df=0.5,
        min_df=5,
        stop_words='english',
        max_features=10000
    )
    X_tfidf = vectorizer.fit_transform(raw_docs)  # sparse matrix
    terms = vectorizer.get_feature_names_out()     # array of str

    n_clusters = len(np.unique(cluster_labels))
    top_terms = {}
    for cluster_id in range(n_clusters):
        # Get TF-IDF matrix rows for this cluster
        cluster_mask = cluster_labels == cluster_id
        cluster_tfidf = X_tfidf[cluster_mask]
        # Mean TF-IDF score per term across cluster documents
        mean_tfidf = np.asarray(cluster_tfidf.mean(axis=0)).flatten()
        top_indices = mean_tfidf.argsort()[::-1][:n_terms]
        top_terms[cluster_id] = [terms[i] for i in top_indices]
    return top_terms
```

### Pattern 7: Per-Cluster Purity and Histogram

**What:** Compute purity = fraction of most common true label in each cluster. Plot histogram of cluster document counts.
**When to use:** For VIS-06.

```python
# Source: Manual implementation — no sklearn built-in for purity
from scipy.stats import mode
import matplotlib.pyplot as plt

def cluster_purity(cluster_labels, true_labels):
    """Returns per-cluster purity and overall purity."""
    n_clusters = len(np.unique(cluster_labels))
    per_cluster_purity = {}
    for k in range(n_clusters):
        mask = cluster_labels == k
        if mask.sum() == 0:
            per_cluster_purity[k] = 0.0
            continue
        cluster_true = true_labels[mask]
        most_common_count = np.bincount(cluster_true).max()
        per_cluster_purity[k] = most_common_count / mask.sum()
    overall = sum(
        (cluster_labels == k).sum() * per_cluster_purity[k]
        for k in range(n_clusters)
    ) / len(cluster_labels)
    return per_cluster_purity, overall

# Document count histogram
cluster_ids, counts = np.unique(cluster_labels, return_counts=True)
plt.bar(cluster_ids, counts)
plt.xlabel('Cluster ID')
plt.ylabel('Document Count')
plt.title('Documents per Cluster')
plt.savefig('artifacts/plots/cluster_histogram.png', dpi=150)
plt.close()
```

### Pattern 8: LangGraph Node Wrapping CrewAI Agent

**What:** A LangGraph node function that instantiates a CrewAI Crew, calls kickoff(), and parses the output back into state dict.
**When to use:** For AGENT-04 (ClusteringAgent) and AGENT-05 (AnalysisAgent).

```python
# Source: LangGraph official docs + CrewAI Crews docs
# https://docs.langchain.com/oss/python/langgraph/use-graph-api
# https://docs.crewai.com/core-concepts/Crews/
from typing import TypedDict
from crewai import Agent, Task, Crew

class PipelineState(TypedDict):
    embeddings_finetuned_path: str
    embeddings_base_path: str
    raw_docs_path: str
    true_labels_path: str
    kmeans_model_path: str
    cluster_labels_path: str
    metrics_table_path: str
    plots_dir: str
    optimal_k: int
    # ... other fields

def clustering_node(state: PipelineState) -> dict:
    """LangGraph node that runs ClusteringAgent via CrewAI."""
    clustering_agent = Agent(
        role='Clustering Specialist',
        goal='Run K-Means clustering and select optimal K via multi-metric sweep',
        backstory='Expert in unsupervised learning and cluster quality evaluation.',
        tools=[run_kmeans_sweep_tool, fit_final_kmeans_tool],
        verbose=True,
        llm=None  # Tools are pure Python — no LLM needed for tool execution
    )
    task = Task(
        description=f"Load embeddings from {state['embeddings_finetuned_path']}, "
                    f"sweep K=5..30, select optimal K, fit final KMeans, save model to "
                    f"{state['kmeans_model_path']}. Return: optimal_k, silhouette, ari, nmi.",
        expected_output="JSON with keys: optimal_k, kmeans_model_path, cluster_labels_path, metrics",
        agent=clustering_agent,
        output_json=ClusteringResult  # Pydantic model for structured output
    )
    crew = Crew(agents=[clustering_agent], tasks=[task])
    result = crew.kickoff()

    # Parse CrewOutput — access via tasks_output[0].json_dict or result.json_dict
    parsed = result.tasks_output[0].json_dict
    # Verify artifact existence before updating state
    assert Path(parsed['kmeans_model_path']).exists(), "KMeans model not saved"

    return {
        'kmeans_model_path': parsed['kmeans_model_path'],
        'cluster_labels_path': parsed['cluster_labels_path'],
        'optimal_k': parsed['optimal_k'],
        'metrics_table_path': parsed.get('metrics_table_path', ''),
    }
```

### Anti-Patterns to Avoid

- **Silhouette-only K selection:** Silhouette is biased toward fewer, larger clusters. On 20 Newsgroups it selects K=5-8 instead of K≈20. Always include ARI in the sweep — it is the externally-valid signal.
- **Clustering on TF-IDF features:** This phase clusters on LLM embeddings (numpy arrays from Phase 2), not on TF-IDF. TF-IDF is used ONLY for post-hoc topic label extraction (VIS-04).
- **Running t-SNE on full 4096-dim embeddings:** TSNE with 4096-dimensional input and 18K samples will take very long. Pre-reduce with PCA to 50 dimensions before calling TSNE.
- **Passing raw tensor paths to LangGraph state:** State fields store file paths (strings), never numpy arrays. Large arrays are always written to .npy files.
- **Agent that validates its own output:** LangGraph node code (not the CrewAI agent) must validate artifact existence. The agent may claim success without actually writing files.
- **Using get_feature_names() (deprecated):** Use `vectorizer.get_feature_names_out()` in sklearn 1.8 — get_feature_names() was removed.

---

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| K-Means clustering | Custom centroid-update loop | `sklearn.cluster.KMeans` | Handles k-means++, multiple restarts (n_init), convergence, n_jobs parallelism |
| Silhouette score | Custom inter/intra-cluster distance formula | `sklearn.metrics.silhouette_score` | Handles edge cases, sample_size for large datasets |
| ARI calculation | Custom set intersection math | `sklearn.metrics.adjusted_rand_score` | Chance-adjusted; permutation-invariant; symmetric |
| NMI calculation | Custom mutual information formula | `sklearn.metrics.normalized_mutual_info_score` | Normalized to [0,1]; handles label permutations |
| UMAP | Custom manifold approximation | `umap.UMAP` | ~2000 lines of carefully tuned graph construction + spectral initialization |
| t-SNE | Custom KL-divergence optimization | `sklearn.manifold.TSNE` | Barnes-Hut approximation (O(N log N)); gradient computation is subtle |
| Model serialization | Custom JSON of centroids | `joblib.dump(kmeans, path)` | Preserves entire model state including n_iter, inertia; loadable with joblib.load() |
| Purity score | Complex match algorithm | Simple bincount/argmax per cluster | Purity is genuinely simple: fraction of dominant true label per cluster |

**Key insight:** sklearn is a complete toolkit for this entire phase — there is no ML algorithm in Phase 3 that requires a custom implementation.

---

## Common Pitfalls

### Pitfall 1: Silhouette-Only K Selection Picks Wrong K
**What goes wrong:** Silhouette score is maximized at K=5-8 for 20 Newsgroups instead of K≈20. The discovered clusters are too broad and mix multiple newsgroup categories.
**Why it happens:** Silhouette is an internal metric — it rewards compact, well-separated clusters regardless of whether they align with semantic categories. For heterogeneous text with many fine-grained categories, larger K is often correct but silhouette penalizes it.
**How to avoid:** Run the full K=5..30 sweep, report silhouette + inertia (elbow) + ARI + NMI for all K values. Select K that maximizes ARI (external metric against held-out true labels).
**Warning signs:** Silhouette picks K < 10; the chosen K produces NMI < 0.3.

### Pitfall 2: TF-IDF Terms Computed on Wrong Space
**What goes wrong:** TF-IDF vectorizer is fitted on the LLM embedding space (numeric arrays) instead of raw text strings, producing nonsensical or error output.
**Why it happens:** Confusion between the embedding pipeline (numpy arrays → KMeans) and the TF-IDF pipeline (raw strings → vocabulary).
**How to avoid:** Load the saved raw preprocessed texts (from Phase 1 artifact) and pass them as the input to TfidfVectorizer. The LLM embeddings are never passed to TfidfVectorizer.
**Warning signs:** TfidfVectorizer raises TypeError or produces zero terms.

### Pitfall 3: t-SNE OOM / Timeout on Full Embedding Dimensions
**What goes wrong:** TSNE(metric='cosine') on 18K x 4096 array runs for 30+ minutes or OOMs locally.
**Why it happens:** t-SNE's time complexity is O(N² log N) in the distance matrix; 4096 dimensions makes pairwise distance computation very expensive.
**How to avoid:** Pre-reduce with PCA(n_components=50) before calling TSNE. barnes_hut method (default) requires n_components=2. Set n_jobs=-1.
**Warning signs:** TSNE call has been running for >5 minutes on local CPU.

### Pitfall 4: Using Deprecated sklearn API
**What goes wrong:** `get_feature_names()` raises AttributeError in sklearn 1.8; `n_iter=` in TSNE raises TypeError.
**Why it happens:** sklearn 1.5+ renamed `n_iter` to `max_iter` for TSNE; `get_feature_names()` was removed in 1.2 in favor of `get_feature_names_out()`.
**How to avoid:** Use `max_iter=` for TSNE; use `get_feature_names_out()` for TfidfVectorizer.
**Warning signs:** AttributeError or unexpected TypeError during vectorization or TSNE.

### Pitfall 5: CrewAI Agent Hallucinating Task Completion
**What goes wrong:** Clustering or analysis agent reports success but no artifact files were written. Downstream LangGraph nodes fail with FileNotFoundError.
**Why it happens:** LLM-based agents can construct plausible-sounding task outputs without actually executing the tools. Confirmed pattern in CrewAI GitHub issue #3154.
**How to avoid:** In the LangGraph node function (not the agent), check that all expected artifact files exist before returning the state update. Assert on the file path. Use `output_json` with a Pydantic model on the Task to force structured output.
**Warning signs:** Agent completes in <2 seconds for a task that should involve sklearn computation; file path in output does not correspond to a real file.

### Pitfall 6: UMAP metric Mismatch for Normalized Embeddings
**What goes wrong:** UMAP uses Euclidean distance on L2-normalized embeddings, which partially negates the cosine similarity structure that clustering relied on.
**Why it happens:** UMAP default metric is 'euclidean'; embeddings from Phase 2 are L2-normalized (EMBED-03), so cosine distance is the correct metric.
**How to avoid:** Always set `metric='cosine'` in `umap.UMAP()` when working with L2-normalized embeddings.
**Warning signs:** UMAP projection looks very different from expected cluster structure; clusters do not visually correspond to high-ARI regions.

### Pitfall 7: Comparing Base vs Fine-Tuned Embeddings at Different K Values
**What goes wrong:** Base model uses optimal K selected from fine-tuned embeddings, or vice versa. Comparison is invalid.
**Why it happens:** The multi-metric sweep selects different optimal K for each embedding type because the embedding geometry differs.
**How to avoid:** Run the full K sweep independently for both base and fine-tuned embeddings. Report the optimal K for each separately. The comparison table should show metrics at each model's own optimal K, AND optionally at a fixed K=20 (ground truth) for direct comparison.
**Warning signs:** Comparison table shows identical K for both models despite very different silhouette curves.

---

## Code Examples

Verified patterns from official sources:

### Full K-Sweep with All Metrics

```python
# Source: scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html
#         scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_silhouette_analysis.html
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

def run_k_sweep(embeddings: np.ndarray, true_labels: np.ndarray,
                k_range=range(5, 31)) -> list[dict]:
    results = []
    for k in k_range:
        km = KMeans(n_clusters=k, init='k-means++', n_init='auto', random_state=42)
        pred = km.fit_predict(embeddings)
        results.append({
            'k': k,
            'silhouette': silhouette_score(embeddings, pred, sample_size=2000, random_state=42),
            'ari': adjusted_rand_score(true_labels, pred),
            'nmi': normalized_mutual_info_score(true_labels, pred),
            'inertia': km.inertia_,
        })
    return results
```

### Base vs Fine-Tuned Comparison Table

```python
# Source: standard pandas/print pattern
import pandas as pd

def build_comparison_table(ft_results: list[dict], base_results: list[dict]) -> pd.DataFrame:
    """Report metrics at each model's optimal K (by ARI)."""
    ft_best = max(ft_results, key=lambda x: x['ari'])
    base_best = max(base_results, key=lambda x: x['ari'])
    rows = [
        {'Model': 'Fine-Tuned', 'Optimal K': ft_best['k'],
         'Silhouette': ft_best['silhouette'], 'ARI': ft_best['ari'], 'NMI': ft_best['nmi']},
        {'Model': 'Base',       'Optimal K': base_best['k'],
         'Silhouette': base_best['silhouette'], 'ARI': base_best['ari'], 'NMI': base_best['nmi']},
    ]
    return pd.DataFrame(rows).set_index('Model')
```

### TF-IDF Top Terms Per Cluster (Correct Pattern)

```python
# Source: scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html
# IMPORTANT: Use get_feature_names_out() — get_feature_names() removed in 1.2
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

def top_tfidf_terms_per_cluster(raw_docs: list[str], cluster_labels: np.ndarray,
                                n_terms: int = 10) -> dict[int, list[str]]:
    vectorizer = TfidfVectorizer(
        max_df=0.5, min_df=5, stop_words='english', max_features=10000
    )
    X = vectorizer.fit_transform(raw_docs)         # (n_docs, vocab_size) sparse
    terms = vectorizer.get_feature_names_out()      # ndarray of str
    top = {}
    for k in np.unique(cluster_labels):
        mask = cluster_labels == k
        mean_tfidf = np.asarray(X[mask].mean(axis=0)).flatten()
        top[int(k)] = [terms[i] for i in mean_tfidf.argsort()[::-1][:n_terms]]
    return top
```

### UMAP + t-SNE Projection (Both Required)

```python
# Source: umap-learn.readthedocs.io/en/latest/basic_usage.html
#         scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html
import umap
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

def compute_projections(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # UMAP — run directly on normalized embeddings with cosine metric
    reducer = umap.UMAP(n_components=2, metric='cosine', n_neighbors=15,
                        min_dist=0.1, random_state=42)
    X_umap = reducer.fit_transform(embeddings)

    # t-SNE — pre-reduce to 50 dims with PCA first (speed)
    pca = PCA(n_components=min(50, embeddings.shape[1]), random_state=42)
    X_pca = pca.fit_transform(embeddings)
    tsne = TSNE(n_components=2, perplexity=40, max_iter=1000,  # max_iter NOT n_iter
                init='pca', learning_rate='auto', method='barnes_hut',
                random_state=42, n_jobs=-1)
    X_tsne = tsne.fit_transform(X_pca)

    return X_umap, X_tsne
```

### KMeans Fit + Save

```python
# Source: scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
import joblib
from sklearn.cluster import KMeans

def fit_and_save_kmeans(embeddings: np.ndarray, optimal_k: int,
                        save_path: str) -> KMeans:
    km = KMeans(n_clusters=optimal_k, init='k-means++', n_init='auto', random_state=42)
    km.fit(embeddings)
    joblib.dump(km, save_path)       # Preserves cluster_centers_, labels_, inertia_
    return km

# Load for inference
km_loaded = joblib.load('artifacts/kmeans_model.pkl')
new_label = km_loaded.predict(new_embedding.reshape(1, -1))
```

### CrewAI Tool Definition for Pure Python Clustering

```python
# Source: docs.crewai.com/core-concepts/Tools/ — @tool decorator pattern
from crewai import tool
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

@tool("Run KMeans Sweep")
def run_kmeans_sweep_tool(embeddings_path: str, true_labels_path: str,
                          k_min: int = 5, k_max: int = 30) -> dict:
    """
    Loads embeddings and true labels from disk, sweeps K values, returns metrics table.
    embeddings_path: path to .npy file of L2-normalized embeddings
    true_labels_path: path to .npy file of integer true labels
    Returns: dict with list of metric dicts keyed by k, and optimal_k by ARI
    """
    embeddings = np.load(embeddings_path)
    true_labels = np.load(true_labels_path)
    results = run_k_sweep(embeddings, true_labels, range(k_min, k_max + 1))
    optimal_k = max(results, key=lambda x: x['ari'])['k']
    return {'metrics': results, 'optimal_k': optimal_k}
```

---

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| `get_feature_names()` | `get_feature_names_out()` | sklearn 1.0 → removed 1.2 | TypeError if old API used with sklearn 1.8 |
| `n_iter=` in TSNE | `max_iter=` in TSNE | sklearn 1.5 | TypeError or deprecation warning with n_iter= |
| `init='random'` for TSNE | `init='pca'` (default since 1.2) | sklearn 1.2 | PCA init more globally stable; random init produces inconsistent layouts |
| Elbow method alone for K selection | Multi-metric sweep (silhouette + ARI + inertia) | Community consensus ~2023-2024 | Elbow is ambiguous; ARI is the only externally valid signal when true labels exist |
| TF-IDF clustering (cluster on TF-IDF) | Embedding-based clustering (LLM embeddings) + TF-IDF for interpretation | 2022-2024 | LLM embeddings capture semantics; TF-IDF is post-hoc interpretation only |
| TSNE only for visualization | UMAP primary + TSNE secondary | 2019-present | UMAP 10x faster, preserves global structure; TSNE still useful for local separation |

**Deprecated/outdated:**
- `sklearn.metrics.get_feature_names()`: Removed in 1.2; use `get_feature_names_out()`
- `TSNE(n_iter=...)`: Deprecated in 1.5, renamed to `max_iter`; old kwarg may silently be ignored in 1.8
- Elbow method as sole K selection criterion: Still used, but should always be combined with silhouette and external metrics when true labels are available

---

## Open Questions

1. **Agent LLM configuration for pure Python tools**
   - What we know: CrewAI agents use an LLM for decision-making even when tools are pure Python
   - What's unclear: Whether `llm=None` or a minimal LLM (e.g., a local model) is required when all agent tasks are deterministic Python tool calls with structured output
   - Recommendation: Test with `llm=None` first; if CrewAI raises error, use the smallest available LLM or replace with direct Python function calls and a thin agent wrapper. The tools themselves are testable without any LLM.

2. **CrewOutput.tasks_output[0].json_dict vs result.json_dict**
   - What we know: `Crew.kickoff()` returns `CrewOutput` with attributes: `raw`, `json_dict`, `pydantic`, `tasks_output`, `token_usage`. `tasks_output` is a list of `TaskOutput` objects.
   - What's unclear: Whether `result.json_dict` reflects the final task's output or the full crew output in CrewAI 1.9.3
   - Recommendation: Access via `result.tasks_output[-1].json_dict` to get the last task's structured output. Fall back to `result.raw` + JSON parsing if json_dict is None.

3. **UMAP fitting time on 18K x 4096 embeddings**
   - What we know: UMAP with cosine metric on high-dimensional data is CPU-bound; numba JIT compilation has cold start overhead
   - What's unclear: Exact wall-clock time on local CPU (no GPU acceleration for UMAP)
   - Recommendation: If UMAP takes >5 minutes, reduce dimensionality with PCA(n_components=100) before UMAP. This is acceptable — UMAP is for visualization, not for clustering.

4. **True labels availability format from Phase 1**
   - What we know: Phase 1 (DATA-04) holds out true labels for evaluation only
   - What's unclear: Exact file format (numpy array, JSON, or other) — depends on Phase 1 implementation
   - Recommendation: Standardize as `true_labels.npy` of integer category indices (0-19 for 20 Newsgroups). PipelineState should have a `true_labels_path` field.

---

## Sources

### Primary (HIGH confidence)
- [scikit-learn KMeans docs 1.8.0](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) — init, n_init, algorithm, labels_, cluster_centers_, inertia_
- [sklearn silhouette analysis example](https://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_silhouette_analysis.html) — K sweep loop pattern, silhouette_score API
- [sklearn document clustering example](https://scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html) — TfidfVectorizer, get_feature_names_out(), clustering metrics
- [sklearn adjusted_rand_score docs](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html) — API signature, range [-0.5, 1.0], permutation-invariant
- [sklearn normalized_mutual_info_score docs](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.normalized_mutual_info_score.html) — API, average_method parameter
- [sklearn TSNE docs 1.8.0](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html) — max_iter (not n_iter), perplexity, init='pca', barnes_hut
- [sklearn TfidfVectorizer docs](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) — max_df, min_df, get_feature_names_out()
- [UMAP basic usage docs](https://umap-learn.readthedocs.io/en/latest/basic_usage.html) — fit_transform(), metric='cosine', n_neighbors, min_dist
- [matplotlib subplots docs](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html) — 2x2 grid, axs.flat iteration
- [LangGraph graph API](https://docs.langchain.com/oss/python/langgraph/use-graph-api) — node returns dict partial state update, TypedDict schema

### Secondary (MEDIUM confidence)
- [CrewAI Crews documentation](https://docs.crewai.com/core-concepts/Crews/) — Crew.kickoff() returns CrewOutput; tasks_output list; raw, json_dict, pydantic attributes
- [Analytics Vidhya — CrewAI inputs/outputs](https://www.analyticsvidhya.com/blog/2024/10/structuring-inputs-and-outputs-in-multi-agent-systems/) — output_pydantic, output_json on Task; TaskOutput.json_dict access pattern
- [UMAP clustering docs](https://umap-learn.readthedocs.io/en/latest/clustering.html) — UMAP for cluster visualization; labels keyword for coloring
- [Towards Data Science — K-means method comparison](https://towardsdatascience.com/comparison-of-methods-to-inform-k-means-clustering-a830cdc8db50/) — silhouette vs elbow vs external metrics; silhouette bias toward fewer clusters (MEDIUM — confirmed finding)
- [CrewAI @tool decorator](https://medium.com/@scholarly360/writing-a-custom-agent-tool-using-crewai-aafdcc70a542) — @tool decorator syntax, pure Python tools without LLM
- SUMMARY.md / STACK.md (project research) — existing stack decisions, version pins, pitfall catalog

### Tertiary (LOW confidence)
- Community sources on silhouette score being biased toward fewer clusters — consistent claim across multiple tutorials; verified directionally by sklearn documentation noting silhouette rewards compact clusters, not aligned-with-true-categories clusters
- UMAP wall-clock time estimates on 18K samples — no benchmark from official docs; community reports suggest <5 minutes on modern CPU for 4096-dim; verify empirically

---

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — sklearn, UMAP, matplotlib all verified against official docs; versions match project's pinned stack from STACK.md
- Architecture: HIGH — sklearn API confirmed; LangGraph node pattern HIGH; CrewAI output parsing MEDIUM (access via tasks_output[-1].json_dict is pragmatic but version-specific)
- Pitfalls: HIGH — deprecated API patterns (n_iter→max_iter, get_feature_names→get_feature_names_out) verified against sklearn 1.8.0 docs; CrewAI hallucination is confirmed GitHub issue; silhouette bias is consistent community finding

**Research date:** 2026-03-03
**Valid until:** 2026-04-03 (sklearn/UMAP/matplotlib are stable; CrewAI 1.9.x patterns may shift with minor releases)
