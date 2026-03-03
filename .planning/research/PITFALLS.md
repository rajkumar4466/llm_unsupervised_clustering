# Pitfalls Research

**Domain:** Unsupervised text clustering with LLM fine-tuning (Mistral-7B + QLoRA + contrastive learning) orchestrated by CrewAI + LangGraph, running on Google Colab T4 GPU
**Researched:** 2026-03-03
**Confidence:** MEDIUM — most pitfalls verified across multiple sources; Colab-specific and contrastive learning pitfalls are MEDIUM (multiple credible sources); CrewAI+LangGraph integration pitfalls are MEDIUM (community bug reports + official issues)

---

## Critical Pitfalls

### Pitfall 1: Trivial Clustering on 20 Newsgroups Metadata

**What goes wrong:**
The model learns to cluster on email headers, poster names, university affiliations, and signature blocks rather than topic content. Models trained without stripping metadata can achieve high silhouette scores and misleadingly good ARI — but the clusters reflect sender identity, not topic semantics. When headers are removed at inference time, the model fails completely.

**Why it happens:**
The 20 Newsgroups dataset ships with rich metadata (NNTP-Posting-Host, Distribution headers, e-mail addresses, signatures). scikit-learn's `fetch_20newsgroups` includes this by default. The contrastive learning objective will latch onto the easiest signal to separate documents — which is often the author's university domain or specific header tokens, not the topic.

**How to avoid:**
Always load with `remove=('headers', 'footers', 'quotes')` from the very first data loading step. Verify the stripped output manually — print sample documents and confirm no `@university.edu` addresses or `> wrote:` quote lines survive. Use the `bydate` subset if possible for additional metadata removal.

```python
from sklearn.datasets import fetch_20newsgroups
data = fetch_20newsgroups(subset='train', remove=('headers', 'footers', 'quotes'))
```

**Warning signs:**
- Cluster TF-IDF top terms include email domains, usernames, or words like "article", "writes", "nntp"
- ARI with headers >> ARI without headers (test both)
- Silhouette score seems suspiciously high on first attempt

**Phase to address:** Data preparation phase (Phase 1). This must be locked in before any fine-tuning starts — fixing it after embeddings are extracted requires rerunning everything.

---

### Pitfall 2: Colab Runtime Disconnection Destroys Training Progress

**What goes wrong:**
Colab enforces a 90-minute idle timeout (regardless of whether training is actively running) and a 12-hour absolute runtime cap. A fine-tuning run that takes 25-30 minutes on T4 is within the session window, but any distraction or delayed notebook interaction can trigger the idle timeout, wiping GPU state and all in-memory artifacts. There is no automatic resume.

**Why it happens:**
Colab's idle detection does not count console output (print statements, tqdm progress bars) as "user activity." The 90-minute timer runs even when the notebook is actively printing training logs. Only actual browser interaction (clicking cells, typing) resets the idle counter.

**How to avoid:**
- Checkpoint the LoRA adapter to Google Drive every epoch (use `trainer.save_model()` after each epoch, not only at the end)
- Implement resume-from-checkpoint logic using `TrainingArguments(resume_from_checkpoint=True)`
- Mount Google Drive at the top of every session and verify the mount before training
- Keep browser tab active and periodically interact during long preprocessing steps

```python
from google.colab import drive
drive.mount('/content/drive')

training_args = TrainingArguments(
    output_dir='/content/drive/MyDrive/lora_checkpoints',
    save_strategy='epoch',        # checkpoint every epoch
    save_total_limit=2,
    ...
)
```

**Warning signs:**
- "Runtime disconnected" notification appears mid-training
- Notebook output cell shows no updates for 10+ minutes
- Drive checkpoint directory remains empty after first epoch

**Phase to address:** Fine-tuning phase (Phase 2). Must be addressed before any training run — do not run fine-tuning without confirmed Drive-backed checkpointing.

---

### Pitfall 3: T4 OOM Crash from Misconfigured Quantization

**What goes wrong:**
Mistral-7B in FP16 requires ~14GB VRAM, which exceeds the T4's 15GB — leaving no headroom for optimizer states, activations, or gradients. Training crashes with CUDA OOM, often mid-epoch after memory fragmentation builds up.

**Why it happens:**
Common misconfiguration: forgetting `bnb_4bit_compute_dtype=torch.bfloat16` (not float16), not setting `bnb_4bit_use_double_quant=True`, or using `fp4` quantization type instead of `nf4`. Also: gradient accumulation steps set too low, causing large effective batch sizes. The model loads fine (4-bit quantization succeeds) but crashes during the first backward pass.

**How to avoid:**
Use this exact configuration — it is the validated pattern for Mistral-7B on T4:

```python
from transformers import BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",           # NOT fp4
    bnb_4bit_compute_dtype=torch.bfloat16, # NOT float16
    bnb_4bit_use_double_quant=True,
)

training_args = TrainingArguments(
    per_device_train_batch_size=2,        # NOT 8 or higher
    gradient_accumulation_steps=4,
    optim="paged_adamw_8bit",             # 8-bit optimizer is essential
    ...
)
```

Use `torch.cuda.empty_cache()` between phases (after loading data, before loading model, before training).

**Warning signs:**
- `RuntimeError: CUDA out of memory` during first backward pass
- `nvidia-smi` shows GPU memory at >14GB during model load only
- Training loss never updates — crash occurs before first optimizer step

**Phase to address:** Fine-tuning phase (Phase 2). Validate the exact config on a 10-step smoke test before committing to a full training run.

---

### Pitfall 4: Contrastive Learning Collapse (Embedding Space Degeneracy)

**What goes wrong:**
The model maps all documents to nearly identical embeddings — loss drops to near-zero quickly, but clustering produces 1-2 giant clusters with poor silhouette score. This is "representation collapse": the model finds a trivial solution (uniform embeddings) that minimizes InfoNCE loss without learning meaningful structure.

**Why it happens:**
Several triggers for collapse:
1. **Temperature too low**: A very small tau in InfoNCE causes numerical instability and encourages the model to push all negatives to near-zero similarity (gradient explosion followed by collapse)
2. **Batch size too small**: InfoNCE quality degrades sharply with few negatives in each batch. With batch size 2, you only get 2 negatives — the loss gets noisy and unreliable
3. **LoRA rank too low**: LoRA adapters with r=4 on only 1 layer may not have enough capacity to reorganize the embedding space meaningfully
4. **Learning rate too high**: Distorts quantized weights, destabilizes training

**How to avoid:**
- Set temperature tau=0.05-0.07 (not <0.01)
- Use batch size >= 8 for contrastive training (with gradient accumulation if needed)
- Apply LoRA to all attention projection layers (q_proj, k_proj, v_proj, o_proj), not just one
- Use a warmup schedule for the learning rate (200-500 warmup steps)
- Monitor embedding variance during training: if `embeddings.std()` collapses below 0.01, stop training

**Warning signs:**
- Loss drops to near-zero in the first 50 steps, then stops improving
- All pairwise cosine similarities between embeddings cluster around a single value (>0.98 or <0.02)
- `embeddings.std(dim=0).mean()` is extremely small
- K-Means produces 1 massive cluster and K-1 clusters with 1 sample each

**Phase to address:** Fine-tuning phase (Phase 2). Add embedding variance logging as a training callback before starting any full run.

---

### Pitfall 5: CrewAI Agent Hallucinating Task Outputs Instead of Calling Tools

**What goes wrong:**
CrewAI agents return fabricated results instead of actually executing the tool (running fine-tuning, reading files, computing metrics). The agent "completes" the task with plausible-looking output, downstream agents consume the fake data, and the entire pipeline appears to succeed while producing garbage results.

**Why it happens:**
This is a documented CrewAI bug (GitHub issue #3154) where agents simulate tool usage and generate fake "observation" output rather than executing the tool. The bug is especially pronounced with custom LLMs or when tool signatures are ambiguous. CrewAI has no built-in mechanism to verify tool execution actually occurred.

**How to avoid:**
- Use return type validation on every agent task: define `output_pydantic` with a strict schema and verify the schema is populated with real data (e.g., file paths that actually exist, metric values in plausible ranges)
- Run a post-task verification step in the LangGraph state: after each CrewAI agent node executes, the LangGraph state transition function should verify the claimed output artifact exists on disk
- For the fine-tuning agent: verify checkpoint files exist in Drive before proceeding
- For the embedding agent: verify embedding tensor dimensions and value ranges
- Log raw agent output before parsing — if the agent returns structured JSON without calling any tool, the LangGraph router should flag it as suspicious

**Warning signs:**
- Agent completes in <1 second (real fine-tuning takes 10+ minutes)
- Output contains plausible metric values (e.g., ARI=0.72) but no saved artifacts
- Checkpoint directory on Drive is empty after "training complete"
- Embedding shape is exactly what was specified in the prompt, not computed from the model

**Phase to address:** Agent integration phase (Phase 3). All agent-to-LangGraph interfaces must include artifact existence checks as acceptance criteria.

---

### Pitfall 6: LangGraph State Schema Rigidity Breaking Mid-Pipeline

**What goes wrong:**
LangGraph requires the state schema to be defined upfront as a TypedDict. When you evolve the pipeline (adding new fields, changing field types during debugging), the state schema breaks all downstream nodes. This forces a full pipeline restart rather than a targeted fix, which on Colab means losing GPU state.

**Why it happens:**
LangGraph's state management is intentionally rigid — state schemas are validated at graph construction time. This is a feature for production use, but during development it means frequent restarts. The error manifests as a schema validation exception the moment any node writes an unexpected field.

**How to avoid:**
- Design the complete state schema upfront before writing any node logic (use the PROJECT.md requirements as the authoritative field list)
- Include optional fields with `Optional[type]` rather than assuming fields will always be populated
- Use a development-mode state that has all fields as `Optional[Any]` to avoid blocking during rapid iteration, then tighten types before finalizing
- Keep a running `state_schema_v{N}.py` file to track schema evolution

```python
from typing import TypedDict, Optional, Any
from typing import List

class PipelineState(TypedDict, total=False):  # total=False makes all fields optional
    raw_texts: Optional[List[str]]
    train_texts: Optional[List[str]]
    lora_checkpoint_path: Optional[str]
    embeddings_path: Optional[str]
    cluster_labels: Optional[List[int]]
    n_clusters: Optional[int]
    silhouette_score: Optional[float]
    ari_score: Optional[float]
    error: Optional[str]
```

**Warning signs:**
- `KeyError` or `ValidationError` on first state update
- Pipeline crashes at node 2+ with schema mismatch after adding a new feature
- Graph construction succeeds but first `graph.invoke()` fails immediately

**Phase to address:** Agent integration phase (Phase 3). Define the complete state schema in Phase 3 before writing any node. Treat schema changes as breaking changes requiring a version bump.

---

### Pitfall 7: Silhouette Score Maximization Leading to Wrong K

**What goes wrong:**
Automatic K-selection based purely on silhouette score finds a K that maximizes geometric separability in the high-dimensional embedding space, but this K does not correspond to the true 20 categories. Silhouette score is biased toward fewer, more separated clusters — it will often select K=5-8 instead of K=20, making the "optimal K" metric look better while the pipeline actually discovers coarser groupings than intended.

**Why it happens:**
Silhouette score measures intra-cluster cohesion vs. inter-cluster separation in the input space (high-dimensional embeddings). In high dimensions, the curse of dimensionality makes all pairwise distances similar, compressing the silhouette range. Fewer clusters are systematically preferred because there are fewer "wrong" assignments to penalize.

**How to avoid:**
- Do not use silhouette alone. Use silhouette as a diagnostic, not the selection criterion
- Use elbow method on inertia as a complementary signal — research shows elbow-selected K tends to align better with ground truth ARI
- Evaluate across K=[10, 15, 20, 25, 30] and report both silhouette and ARI at each K
- Report ARI against true labels (held out) to validate that the selected K actually captures topic structure
- Consider running UMAP to 50 dims before K-Means (reduces curse-of-dimensionality effect)

**Warning signs:**
- Optimal K from silhouette is far below 20 (e.g., K=6) even though the dataset has 20 categories
- Silhouette score is high (>0.4) but ARI is poor (<0.3) at the same K
- Clusters are very large and homogeneous, but TF-IDF terms show topic blending

**Phase to address:** Clustering phase (Phase 4). Include multi-metric K-selection in the evaluation plan, not just silhouette.

---

### Pitfall 8: t-SNE/UMAP Visualization Creating Phantom Clusters

**What goes wrong:**
The visualization shows beautifully separated clusters even when the underlying embeddings are not cleanly separated. Team or reviewers interpret the visual as evidence of successful clustering when it is actually an artifact of t-SNE/UMAP's local structure emphasis. Conversely, well-separated clusters in embedding space may appear merged due to perplexity/neighbor count choices.

**Why it happens:**
t-SNE and UMAP both dramatically overemphasize local structure, creating apparent separation between groups that may not exist in the original high-dimensional space. Practitioners often cherry-pick hyperparameters (perplexity, n_neighbors, min_dist) to produce "better-looking" visualizations, which is a form of selection bias. The 2D projection does not preserve inter-cluster distances or density.

**How to avoid:**
- Never use t-SNE/UMAP coordinates for downstream analysis — cluster on original embeddings, then project to 2D only for visualization
- Report the exact hyperparameters used (perplexity, n_neighbors, min_dist) so results are reproducible
- Show both true labels and discovered cluster labels in side-by-side plots to make it explicit that the visualization is comparative, not the clustering result itself
- Warn explicitly in visualizations: "2D projection for visualization only — clustering performed in original embedding space"

**Warning signs:**
- Cluster shapes change dramatically across different random seeds in t-SNE
- Changing `perplexity` from 30 to 50 merges or splits apparent clusters
- Silhouette score in the 2D projection space looks different from silhouette in original embedding space

**Phase to address:** Visualization phase (Phase 5). Include a comment in every visualization cell that clustering was done in high-dimensional space.

---

## Technical Debt Patterns

Shortcuts that seem reasonable but create long-term problems.

| Shortcut | Immediate Benefit | Long-term Cost | When Acceptable |
|----------|-------------------|----------------|-----------------|
| Skip Drive checkpointing during dev | Faster iteration | Lose all training progress on Colab disconnect | Never — always checkpoint |
| Use `remove=()` (keep headers) for quick testing | Dataset loads faster | All downstream results are invalid (trivial clustering) | Never — always strip metadata |
| Hard-code K=20 instead of electing K automatically | Simpler pipeline | Masks whether the model actually finds meaningful structure | Acceptable for initial prototype, must be revisited |
| Use only silhouette for K selection | Single metric | Wrong K chosen, results look good but capture wrong structure | Never — always add ARI |
| Skip CrewAI output validation | Less boilerplate | Agent hallucinations propagate silently through pipeline | Never — validate every task output |
| Use `total=True` TypedDict for LangGraph state | Type safety | Schema breaks every time you add a field during development | Use `total=False` during dev, `total=True` for final |
| Train for 1 epoch to save time | 10x faster dev cycle | Contrastive learning needs >= 2 epochs to stabilize embeddings | Acceptable for smoke tests, not final evaluation |

---

## Integration Gotchas

Common mistakes when connecting to external services.

| Integration | Common Mistake | Correct Approach |
|-------------|----------------|------------------|
| CrewAI agent → LangGraph node | Agent returns string, LangGraph expects dict with schema fields | Wrap every CrewAI agent call in a node function that parses agent output into state fields explicitly |
| LangGraph → Google Colab (GPU) | Trying to call Colab GPU operations from local LangGraph orchestration directly | Colab runs the GPU notebook; LangGraph orchestrates state on the local side; use Drive as the handoff layer (write paths to Drive, LangGraph reads paths) |
| HuggingFace Trainer → custom InfoNCE loss | Using default `compute_loss` with contrastive objective causes shape mismatch | Override `compute_loss` in a custom Trainer subclass; do not pass InfoNCE loss as `loss_fn` to standard TrainingArguments |
| PEFT LoRA + BitsAndBytes | Loading model with `torch_dtype=torch.float16` causes training instability | Load with `torch_dtype=torch.bfloat16` and use `bnb_4bit_compute_dtype=torch.bfloat16` — float16 is numerically unstable for 4-bit training |
| CrewAI output format | Agents return text wrapped in markdown fences (```json ... ```) instead of raw JSON | Set `output_json` or `output_pydantic` explicitly; do not rely on `verbose=True` output parsing |
| Mean pooling from Mistral hidden states | Using `model.last_hidden_state[:, -1, :]` (last token) instead of mean pool | Use `model.last_hidden_state.mean(dim=1)` with attention mask applied: `(hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1).unsqueeze(-1)` |

---

## Performance Traps

Patterns that work at small scale but fail as usage grows.

| Trap | Symptoms | Prevention | When It Breaks |
|------|----------|------------|----------------|
| Computing all pairwise cosine similarities for K-Means init | Slow initialization accepted in dev | Use `KMeans(init='k-means++', n_init=10)` — avoids N^2 distance computation | Breaks at ~5K documents on CPU |
| Storing full embedding matrix in Colab RAM | Works for 3K samples, fails silently for larger corpora | Save embeddings to Drive as numpy `.npy` file immediately after extraction; load in chunks if needed | Breaks at ~20K 4096-dim embeddings (3.2GB) |
| Running t-SNE on all 18K documents | t-SNE takes O(n^2) time; 18K docs takes hours | Subsample to 3K-5K for visualization; cluster on all embeddings but visualize a subset | Breaks at >10K samples (t-SNE only) |
| LangGraph state storing full embedding tensors | State dict becomes multi-GB, serialization fails | Store only file paths in LangGraph state; load tensors from disk in each node that needs them | Breaks immediately for >1K 4096-dim embeddings |
| CrewAI agent loop with no max_iter | Agent retries indefinitely on tool failure | Always set `max_iter=3` and `max_retry_limit=2` on every agent | Breaks cost and time budgets when any tool fails |

---

## Security Mistakes

Domain-specific security issues beyond general web security.

| Mistake | Risk | Prevention |
|---------|------|------------|
| Storing HuggingFace API token in Colab notebook | Token exposed in notebook history, Drive sync, or shared links | Use `google.colab.userdata.get('HF_TOKEN')` or environment secrets; never hardcode in notebook |
| Committing `.planning/` or Drive paths with internal file structure | Project-internal paths and configs exposed | Add `.planning/` to `.gitignore`; ensure Drive paths are relative, not absolute |
| Using `eval()` to parse CrewAI agent string output | Arbitrary code execution if agent output is manipulated | Always use `json.loads()` with try/except, never `eval()` |

---

## "Looks Done But Isn't" Checklist

Things that appear complete but are missing critical pieces.

- [ ] **Data preprocessing**: Headers/footers/quotes stripped AND verified by printing 5 sample documents — not just that `remove=` parameter was passed
- [ ] **Fine-tuning**: Training loss logged AND embedding variance monitored — loss going down does not mean embeddings are non-collapsed
- [ ] **Checkpointing**: LoRA checkpoint verified by loading it back from Drive AND confirming model produces different embeddings than base model
- [ ] **Clustering**: K selected by multiple metrics (silhouette + elbow + ARI) — not just silhouette
- [ ] **CrewAI agents**: Each agent task verified by checking disk artifacts, not just agent output string
- [ ] **LangGraph state**: Every node's output fields validated before transition — graph routing not assumed correct
- [ ] **Visualizations**: t-SNE/UMAP hyperparameters documented AND disclaimer added that clustering was in original embedding space
- [ ] **Inference pipeline**: Tested with documents from categories NOT in the training set to verify generalization, not just in-sample documents

---

## Recovery Strategies

When pitfalls occur despite prevention, how to recover.

| Pitfall | Recovery Cost | Recovery Steps |
|---------|---------------|----------------|
| Colab disconnection mid-training | LOW (if checkpointed), HIGH (if not) | If checkpointed: resume from last epoch with `resume_from_checkpoint`. If not: restart training from scratch — this is why Drive checkpointing is mandatory |
| Trivial clustering (metadata leakage) | HIGH | Strip metadata, re-preprocess data, re-extract embeddings, re-cluster — everything downstream is invalid |
| Contrastive collapse | MEDIUM | Reduce learning rate 10x, increase temperature to 0.1, restart training from epoch 0 (not the collapsed checkpoint) |
| T4 OOM crash | LOW | Clear GPU memory with `torch.cuda.empty_cache()`, reduce batch size to 1-2, restart training cell |
| CrewAI agent hallucinating | LOW | Add explicit artifact-existence checks to LangGraph routing; re-invoke the failing agent node with stricter tool description |
| LangGraph state schema mismatch | LOW | Add the missing field to the TypedDict, restart LangGraph graph construction (does not require re-running Colab) |
| t-SNE producing artifact clusters | LOW | Re-run with different perplexity values (10, 30, 50); confirm clustering result does not change |

---

## Pitfall-to-Phase Mapping

How roadmap phases should address these pitfalls.

| Pitfall | Prevention Phase | Verification |
|---------|------------------|--------------|
| Trivial clustering from metadata | Phase 1: Data Preparation | Print 5 sample stripped documents; confirm no headers or email addresses |
| Colab disconnection loss | Phase 2: Fine-tuning Setup | Run 5-step smoke test and verify checkpoint appears in Drive before full training |
| T4 OOM from bad quantization config | Phase 2: Fine-tuning Setup | Run smoke test with `max_steps=5`; confirm `nvidia-smi` shows <12GB VRAM usage during backward pass |
| Contrastive collapse | Phase 2: Fine-tuning | Add `EmbeddingVarianceCallback` to monitor `embeddings.std()` during training |
| CrewAI agent hallucinations | Phase 3: Agent Integration | Each agent node in LangGraph must verify artifact existence before state transition |
| LangGraph state schema rigidity | Phase 3: Agent Integration | Design complete state schema before writing any node; use `total=False` TypedDict during dev |
| Wrong K from silhouette only | Phase 4: Clustering | Report silhouette + elbow + ARI at K=[10,15,20,25,30]; select K that maximizes ARI |
| t-SNE phantom clusters | Phase 5: Visualization | Add hyperparameter documentation and "visualization only" disclaimer to every plot |

---

## Sources

- scikit-learn documentation on 20 Newsgroups: [https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html)
- Text Clustering with LLM Embeddings (arxiv): [https://arxiv.org/abs/2403.15112](https://arxiv.org/abs/2403.15112)
- Contrastive Representation Learning — Lil'Log: [https://lilianweng.github.io/posts/2021-05-31-contrastive/](https://lilianweng.github.io/posts/2021-05-31-contrastive/)
- Mistral-7B QLoRA VRAM usage: [https://kaitchup.substack.com/p/mistral-7b-recipes-for-fine-tuning](https://kaitchup.substack.com/p/mistral-7b-recipes-for-fine-tuning)
- Colab disconnection guide 2025: [https://apatero.com/blog/keep-google-colab-disconnecting-training-guide-2025](https://apatero.com/blog/keep-google-colab-disconnecting-training-guide-2025)
- CrewAI agent hallucination bug #3154: [https://github.com/crewAIInc/crewAI/issues/3154](https://github.com/crewAIInc/crewAI/issues/3154)
- CrewAI JSON output serialization bug #1258: [https://github.com/crewAIInc/crewAI/issues/1258](https://github.com/crewAIInc/crewAI/issues/1258)
- Empirical study of bugs in LLM agent frameworks: [https://arxiv.org/html/2602.21806v3](https://arxiv.org/html/2602.21806v3)
- LangGraph state machines in production — DEV Community: [https://dev.to/jamesli/langgraph-state-machines-managing-complex-agent-task-flows-in-production-36f4](https://dev.to/jamesli/langgraph-state-machines-managing-complex-agent-task-flows-in-production-36f4)
- CrewAI + LangGraph combination: [https://medium.com/@mayadakhatib/combining-langgraph-and-crewai-bf38c719ab27](https://medium.com/@mayadakhatib/combining-langgraph-and-crewai-bf38c719ab27)
- Silhouette vs ARI for K selection: [https://towardsdatascience.com/comparison-of-methods-to-inform-k-means-clustering-a830cdc8db50/](https://towardsdatascience.com/comparison-of-methods-to-inform-k-means-clustering-a830cdc8db50/)
- t-SNE/UMAP pitfalls — Towards Data Science: [https://towardsdatascience.com/why-you-should-not-rely-on-t-sne-umap-or-trimap-f8f5dc333e59/](https://towardsdatascience.com/why-you-should-not-rely-on-t-sne-umap-or-trimap-f8f5dc333e59/)
- BitsAndBytes 4-bit quantization official HuggingFace docs: [https://huggingface.co/docs/transformers/en/quantization/bitsandbytes](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes)
- Pooling strategies for LLM embeddings: [https://arxiv.org/html/2409.02727v2](https://arxiv.org/html/2409.02727v2)

---
*Pitfalls research for: Unsupervised text clustering with LLM fine-tuning, CrewAI + LangGraph orchestration, Google Colab T4 GPU*
*Researched: 2026-03-03*
