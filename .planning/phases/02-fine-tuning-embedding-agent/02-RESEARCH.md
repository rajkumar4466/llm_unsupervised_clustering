# Phase 2: Fine-Tuning + Embedding Agent (Colab) - Research

**Researched:** 2026-03-03
**Domain:** Mistral-7B QLoRA contrastive fine-tuning on Colab T4, InfoNCE custom Trainer, PEFT embedding extraction, CrewAI FineTuneAgent + EmbeddingAgent as LangGraph nodes
**Confidence:** MEDIUM (stack HIGH; InfoNCE Trainer subclass MEDIUM; CrewAI-LangGraph node integration MEDIUM)

---

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|-----------------|
| TUNE-01 | Load Mistral-7B with 4-bit NF4 quantization via BitsAndBytes to fit T4 16GB VRAM | BitsAndBytesConfig exact validated parameters documented in Code Examples; see Pitfall: T4 OOM |
| TUNE-02 | Apply LoRA adapters (r=16, alpha=32) targeting q_proj, v_proj, k_proj, o_proj layers | LoraConfig pattern documented; all 4 attention projections required to prevent collapse |
| TUNE-03 | Train with InfoNCE contrastive loss on document-half pairs (temperature=0.07) | Custom Trainer.compute_loss() override documented; DataCollator pattern for paired inputs |
| TUNE-04 | Fine-tune on ~3K samples for 2 epochs within 30 minutes on T4 GPU | TrainingArguments config with gradient_accumulation=4, batch_size=2, smoke test gate |
| TUNE-05 | Save LoRA adapter weights and training artifacts to disk/Drive after training | model.save_pretrained() to Drive; push_to_hub() to HF Hub; save_strategy='epoch' |
| EMBED-01 | Extract embeddings from fine-tuned model via mean-pooled last hidden states with attention masking | Mean-pool formula documented with attention mask application; output_hidden_states=True |
| EMBED-02 | Extract embeddings from base model (LoRA disabled) for comparison baseline | model.disable_adapter() context manager documented; same mean-pool code path |
| EMBED-03 | L2-normalize all embeddings for cosine-compatible clustering | torch.nn.functional.normalize(embeddings, p=2, dim=1) one-liner |
| EMBED-04 | Save embeddings as numpy arrays to disk for downstream consumption | np.save() to Drive; LangGraph state stores file paths only, never tensors |
| AGENT-02 | CrewAI FineTuneAgent manages model loading, LoRA setup, and contrastive training | CrewAI Agent + Task wrapping the Colab notebook execution; artifact-existence validation in LangGraph node |
| AGENT-03 | CrewAI EmbeddingAgent extracts embeddings from both base and fine-tuned models | CrewAI Agent + Task wrapping embedding extraction; output validated by checking .npy shape |
</phase_requirements>

---

## Summary

Phase 2 is the most technically novel and highest-risk phase in the project. It combines four non-trivial technical components: (1) loading Mistral-7B into T4 VRAM via 4-bit NF4 quantization, (2) contrastive training with a custom InfoNCE loss via a `Trainer.compute_loss()` override, (3) dual embedding extraction with and without LoRA adapters via PEFT's `disable_adapter()` context manager, and (4) wrapping the Colab GPU notebooks as CrewAI agents inside LangGraph nodes. The key architectural insight is that CrewAI agents in this phase are **artifact orchestrators**, not LLM reasoning loops — they validate that Colab notebook outputs (LoRA checkpoints, .npy files) exist at expected Drive paths before marking the LangGraph node complete.

The InfoNCE custom Trainer is the most novel implementation. The HuggingFace Transformers 5.2.0 `Trainer.compute_loss()` override signature is now confirmed from official docs: `compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None) -> torch.Tensor`. Crucially, TRL's `SFTTrainer` must NOT be used — it forces causal LM loss which is incompatible with InfoNCE. The correct base is either `transformers.Trainer` or `trl.Trainer` (both expose the same `compute_loss` override interface). The entire pipeline depends on the 10-step smoke test succeeding before any full training run is committed.

Colab runtime disconnection is the primary operational risk. The 90-minute idle timeout runs even during active notebook execution — only browser interaction resets it. Drive checkpointing after every epoch (`save_strategy='epoch'`) combined with `resume_from_checkpoint=True` is the only reliable mitigation. The LangGraph node for FineTuneAgent must poll for the completion sentinel file (not timeout on a fixed duration), since training duration on T4 is variable.

**Primary recommendation:** Build and validate the Colab notebook's 10-step smoke test before writing any LangGraph/CrewAI wrapper code. The notebook is the ground truth — the agent wrappers should be thin shells that validate artifact existence, not the other way around.

---

## Standard Stack

### Core (All pinned — mismatching versions causes silent failures)

| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| `torch` | 2.10.0 | GPU compute backbone | Required for all HuggingFace training; CUDA 12.x compatible on Colab T4 |
| `transformers` | 5.2.0 | Mistral-7B model + tokenizer + Trainer | Authoritative for Mistral-7B; Trainer.compute_loss() override confirmed in 5.2.0 docs |
| `peft` | 0.18.1 | LoRA adapter injection; disable_adapter() for base model extraction | Only production-grade LoRA + BitsAndBytes integration; disable_adapter() is a context manager in 0.18.x |
| `bitsandbytes` | 0.49.2 | 4-bit NF4 quantization (QLoRA) | Required to fit Mistral-7B in 16GB T4 VRAM; NF4 is strictly better than FP4 for fine-tuning |
| `accelerate` | 1.12.0 | Device placement; mixed precision; gradient accumulation | Required by PEFT and Trainer for GPU-aware training; handles device_map="auto" |
| `trl` | 0.29.0 | Alternative Trainer base with gradient checkpointing utilities | Use `trl.Trainer` (NOT `SFTTrainer`) as base class if needed; exposes same compute_loss interface |

### Agentic Orchestration (Local process, not in Colab)

| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| `langgraph` | 1.0.10 | State machine with TypedDict state; wraps CrewAI agents as nodes | LangGraph 1.0 stable since Oct 2025; node = Python function that receives state dict and returns state dict |
| `crewai` | 1.9.3 | Agent + Task definitions for FineTuneAgent and EmbeddingAgent | Role-based abstraction; in this phase agents are thin shells that validate artifacts, not LLM reasoning loops |

### Supporting

| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| `numpy` | 2.x | .npy file I/O for embeddings | All embedding arrays saved/loaded as numpy; np.save() / np.load() |
| `datasets` | 3.x | load_dataset() from HuggingFace Hub | Phase 2 Colab notebook loads preprocessed data from HF Hub (output of Phase 1 DATA-05) |

### Alternatives Considered

| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| `transformers.Trainer` subclass with `compute_loss` override | Raw PyTorch training loop | Raw loop requires manual gradient checkpointing, mixed precision, and eval. Trainer handles all this — only override compute_loss. |
| `trl.Trainer` as base | `SFTTrainer` | SFTTrainer FORCES causal LM loss — incompatible with InfoNCE. Never use SFTTrainer here. |
| `peft.PeftModel.disable_adapter()` context manager | Loading base model separately | Loading base model separately doubles VRAM usage (two full Mistral-7B models). disable_adapter() is zero-cost and uses same loaded weights. |
| `paged_adamw_8bit` optimizer | Standard AdamW | 8-bit paged optimizer reduces optimizer state memory by 75%; required to avoid OOM on T4 alongside 4-bit model weights. |

**Installation (Colab notebook cell):**
```bash
# Run at top of each Colab notebook
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu121
pip install transformers==5.2.0 peft==0.18.1 bitsandbytes==0.49.2 accelerate==1.12.0 trl==0.29.0
pip install datasets numpy

# Local orchestrator only (not Colab)
pip install langgraph==1.0.10 crewai==1.9.3
```

---

## Architecture Patterns

### Recommended Project Structure (Phase 2 additions)

```
notebooks/
├── fine_tuning.ipynb          # Colab T4: model load, LoRA setup, contrastive training
├── embedding_extraction.ipynb  # Colab T4: base + fine-tuned embedding extraction
agents/
├── fine_tune_agent.py          # CrewAI FineTuneAgent + Task definition (local)
├── embedding_agent.py          # CrewAI EmbeddingAgent + Task definition (local)
graph/
├── state.py                    # PipelineState TypedDict (add lora_checkpoint_path, embeddings_path fields)
├── nodes/
│   ├── fine_tune_node.py       # LangGraph node: triggers notebook, polls sentinel, validates artifacts
│   └── embedding_node.py      # LangGraph node: triggers notebook, validates .npy files
tools/
├── drive_io.py                 # Google Drive read/write helpers (independent of agents/graph)
├── embedding_utils.py         # mean_pool(), l2_normalize() — pure Python, testable without GPU
```

### Pattern 1: Custom Trainer for InfoNCE Contrastive Loss

**What:** Subclass `transformers.Trainer` and override `compute_loss()` to implement InfoNCE with in-batch negatives on mean-pooled hidden states.

**When to use:** Any time the loss function requires access to the full batch (in-batch negatives) rather than per-sample targets. InfoNCE needs at minimum N=8 effective negatives per anchor, requiring gradient accumulation.

**Confirmed API (Source: transformers 5.2.0 official docs):**

```python
# Source: https://huggingface.co/docs/transformers/v5.2.0/en/main_classes/trainer#transformers.Trainer.compute_loss
from transformers import Trainer, TrainingArguments
import torch
import torch.nn.functional as F

def mean_pool(hidden_states, attention_mask):
    """Mean pool last hidden states over non-padding tokens."""
    # hidden_states: [batch, seq_len, hidden_dim]
    # attention_mask: [batch, seq_len]
    mask_expanded = attention_mask.unsqueeze(-1).float()  # [batch, seq_len, 1]
    sum_hidden = (hidden_states * mask_expanded).sum(dim=1)  # [batch, hidden_dim]
    sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)     # [batch, 1]
    return sum_hidden / sum_mask                              # [batch, hidden_dim]

class InfoNCETrainer(Trainer):
    def __init__(self, *args, temperature=0.07, **kwargs):
        super().__init__(*args, **kwargs)
        self.temperature = temperature

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Signature confirmed from transformers 5.2.0 docs:
        compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None)

        inputs dict has keys: anchor_input_ids, anchor_attention_mask,
                               positive_input_ids, positive_attention_mask
        """
        # Forward pass for anchor and positive halves
        anchor_out = model(
            input_ids=inputs["anchor_input_ids"],
            attention_mask=inputs["anchor_attention_mask"],
            output_hidden_states=True,
        )
        positive_out = model(
            input_ids=inputs["positive_input_ids"],
            attention_mask=inputs["positive_attention_mask"],
            output_hidden_states=True,
        )

        # Mean pool last hidden state
        anchor_emb = mean_pool(
            anchor_out.hidden_states[-1], inputs["anchor_attention_mask"]
        )
        positive_emb = mean_pool(
            positive_out.hidden_states[-1], inputs["positive_attention_mask"]
        )

        # L2 normalize
        anchor_emb = F.normalize(anchor_emb, p=2, dim=1)
        positive_emb = F.normalize(positive_emb, p=2, dim=1)

        # InfoNCE: cosine similarity matrix, labels = diagonal
        sim_matrix = torch.matmul(anchor_emb, positive_emb.T) / self.temperature
        labels = torch.arange(sim_matrix.size(0), device=sim_matrix.device)
        loss = F.cross_entropy(sim_matrix, labels)

        return (loss, anchor_out) if return_outputs else loss
```

**Key note:** `num_items_in_batch` is a new parameter in Transformers 5.x. If not using it to scale loss, set `self.model_accepts_loss_kwargs = False` in `__init__` to prevent gradient accumulation inaccuracies (per official docs).

### Pattern 2: 4-Bit NF4 QLoRA Model Loading

**What:** Load Mistral-7B with BitsAndBytesConfig and apply LoRA via get_peft_model(). Exact config required — any deviation causes OOM or training instability.

**When to use:** Always. This is the only viable config for Mistral-7B on T4 16GB VRAM.

```python
# Source: https://huggingface.co/docs/transformers/en/quantization/bitsandbytes
# Verified against project PITFALLS.md and STACK.md
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",              # NOT fp4 — NF4 is information-theoretically optimal
    bnb_4bit_compute_dtype=torch.bfloat16,  # NOT float16 — float16 is numerically unstable for 4-bit
    bnb_4bit_use_double_quant=True,         # Saves additional ~0.4 bits per parameter
)

model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-7B-v0.1",
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)

# Required: prepare for k-bit training (casts layer norms, enables gradient checkpointing)
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # All 4 attention projections
    lora_dropout=0.05,
    bias="none",
    task_type="FEATURE_EXTRACTION",  # Not CAUSAL_LM — we want hidden states, not logits
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()  # Should show ~0.4% trainable
```

### Pattern 3: Base Model Embedding Extraction via disable_adapter()

**What:** Use PEFT's `model.disable_adapter()` context manager to temporarily switch from fine-tuned (LoRA on) to base model (LoRA off) within the same loaded model. Zero additional VRAM cost.

**Confirmed API (Source: PEFT 0.18.0 official docs — peft.PeftModel.disable_adapter):**

```python
# Source: https://huggingface.co/docs/peft/package_reference/peft_model#peft.PeftModel.disable_adapter
# disable_adapter() is a context manager — adapters re-enable after the with block

def extract_embeddings(model, tokenizer, texts, batch_size=16, use_lora=True):
    """Extract mean-pooled L2-normalized embeddings."""
    all_embeddings = []
    model.eval()

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        encoded = tokenizer(
            batch, padding=True, truncation=True,
            max_length=128, return_tensors="pt"
        ).to(model.device)

        context = torch.no_grad()
        if not use_lora:
            # Run inference on base model — zero VRAM cost, same loaded weights
            with model.disable_adapter():
                with torch.no_grad():
                    out = model(**encoded, output_hidden_states=True)
        else:
            with torch.no_grad():
                out = model(**encoded, output_hidden_states=True)

        emb = mean_pool(out.hidden_states[-1], encoded["attention_mask"])
        emb = F.normalize(emb, p=2, dim=1)
        all_embeddings.append(emb.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0)

# Usage
finetuned_embs = extract_embeddings(model, tokenizer, texts, use_lora=True)
base_embs = extract_embeddings(model, tokenizer, texts, use_lora=False)

# Save as .npy
import numpy as np
np.save("/content/drive/MyDrive/artifacts/finetuned_embeddings.npy", finetuned_embs)
np.save("/content/drive/MyDrive/artifacts/base_embeddings.npy", base_embs)
```

### Pattern 4: LangGraph Node Wrapping CrewAI Agent

**What:** A LangGraph node function receives `PipelineState`, calls `Crew.kickoff()`, validates output artifacts exist on disk, and returns state updates.

**Confirmed pattern (Source: verified with digitalthoughtdisruption.com 2025-08 article + PEFT docs):**

```python
# Source: LangGraph node = Python function that receives state dict, returns state dict updates
# CrewAI crew.kickoff(inputs={...}) returns CrewOutput; parse .raw for string result

from crewai import Agent, Task, Crew
from pathlib import Path

def fine_tune_node(state: PipelineState) -> dict:
    """LangGraph node: triggers fine-tuning and validates LoRA checkpoint exists."""
    # FineTuneAgent is an artifact-validation agent, not an LLM reasoning loop
    # The actual fine-tuning happens in the Colab notebook
    # This node: (1) communicates inputs to Colab, (2) polls for completion sentinel,
    # (3) validates checkpoint exists, (4) updates state

    lora_checkpoint_path = "/content/drive/MyDrive/artifacts/lora_checkpoint"
    sentinel_path = "/content/drive/MyDrive/artifacts/fine_tuning_complete.txt"

    # Define agent with artifact validation tool
    fine_tune_agent = Agent(
        role="Fine-Tuning Coordinator",
        goal="Validate that LoRA adapter weights are saved to Drive after Colab training completes",
        backstory="Monitors Colab notebook execution and verifies training artifacts",
        tools=[],  # No LLM tools needed — pure file system validation
        max_iter=3,
        verbose=True,
    )

    validation_task = Task(
        description=f"""
        Check that the fine-tuning notebook has completed by verifying:
        1. Sentinel file exists: {sentinel_path}
        2. LoRA checkpoint directory exists and contains adapter_config.json: {lora_checkpoint_path}
        3. Training loss was logged (loss_curve.json exists)
        Report the checkpoint path if all checks pass. Raise an error if any check fails.
        """,
        expected_output="Path to verified LoRA checkpoint directory",
        agent=fine_tune_agent,
    )

    crew = Crew(agents=[fine_tune_agent], tasks=[validation_task], verbose=False)
    result = crew.kickoff()

    # Verify artifact existence in LangGraph node (not trusting agent output string alone)
    checkpoint_exists = Path(lora_checkpoint_path).exists()
    if not checkpoint_exists:
        return {"error": f"LoRA checkpoint not found at {lora_checkpoint_path}"}

    return {
        "lora_checkpoint_path": lora_checkpoint_path,
        "fine_tuning_complete": True,
        "error": None,
    }
```

**Critical:** The LangGraph node ALWAYS verifies artifact existence independently of the agent's text output. An agent that "completes" in <1 second without a real checkpoint is hallucinating (documented CrewAI bug #3154).

### Pattern 5: TrainingArguments Config for T4

**What:** The exact TrainingArguments configuration validated to avoid OOM on T4 with Mistral-7B.

```python
# Source: verified against project PITFALLS.md Pitfall 3 (T4 OOM)
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="/content/drive/MyDrive/lora_checkpoints",
    num_train_epochs=2,
    per_device_train_batch_size=2,       # NOT higher — leaves room for activations
    gradient_accumulation_steps=4,       # Effective batch size = 8 (2 * 4)
    gradient_checkpointing=True,         # Trades compute for memory — required on T4
    optim="paged_adamw_8bit",            # 8-bit optimizer reduces optimizer state by 75%
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=50,                     # ~5% of 3K samples / batch_size / epochs
    save_strategy="epoch",               # Checkpoint to Drive after every epoch
    save_total_limit=2,
    logging_steps=10,
    fp16=False,                          # NOT fp16 — bfloat16 is more stable for 4-bit
    bf16=True,
    max_grad_norm=0.3,
    dataloader_num_workers=0,            # 0 on Colab to avoid multiprocessing issues
    report_to="none",                    # Set to "wandb" if WandB token available
)
```

### Pattern 6: Embedding Variance Monitoring Callback

**What:** A `TrainerCallback` that logs `embeddings.std()` during training to detect contrastive collapse early.

```python
# Source: HuggingFace Transformers TrainerCallback pattern
# Collapse detection: if std drops below 0.01, training should be stopped
from transformers import TrainerCallback
import torch

class EmbeddingVarianceCallback(TrainerCallback):
    def __init__(self, model, tokenizer, sample_texts, threshold=0.01):
        self.model = model
        self.tokenizer = tokenizer
        self.sample_texts = sample_texts[:32]  # Small sample for quick check
        self.threshold = threshold
        self.collapse_detected = False

    def on_epoch_end(self, args, state, control, **kwargs):
        """Check embedding variance at end of each epoch."""
        self.model.eval()
        with torch.no_grad():
            encoded = self.tokenizer(
                self.sample_texts, padding=True, truncation=True,
                max_length=64, return_tensors="pt"
            ).to(self.model.device)
            out = self.model(**encoded, output_hidden_states=True)
            embs = mean_pool(out.hidden_states[-1], encoded["attention_mask"])

        variance = embs.std().item()
        print(f"[Epoch {state.epoch}] Embedding variance (std): {variance:.4f}")

        if variance < self.threshold:
            print(f"WARNING: Embedding collapse detected (std={variance:.4f} < {self.threshold})")
            self.collapse_detected = True
            control.should_training_stop = True  # Stop training on collapse

        self.model.train()
```

### Pattern 7: Smoke Test Gate (10 steps)

**What:** Run training with `max_steps=10` before committing to a full training run. Validates VRAM headroom, loss computes, and checkpoint writes.

```python
# Smoke test — always run BEFORE full training
smoke_test_args = TrainingArguments(
    output_dir="/content/drive/MyDrive/smoke_test_checkpoint",
    max_steps=10,                    # Override epochs with max_steps
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    optim="paged_adamw_8bit",
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=1,
    save_steps=10,
    save_total_limit=1,
)
# After smoke test: check nvidia-smi shows < 14GB used
# Check that checkpoint appears in Drive
# Check that training loss is a finite number (not nan/inf)
```

### Anti-Patterns to Avoid

- **Using SFTTrainer:** Forces causal LM next-token loss. Incompatible with InfoNCE. Loss will compute without error but trains the wrong objective.
- **Using FP16 instead of BF16 for compute:** Numerical instability in 4-bit training. Always `bnb_4bit_compute_dtype=torch.bfloat16`.
- **Not calling `prepare_model_for_kbit_training()`:** Layer norms won't be cast to float32 for stable computation. Silently produces poor gradients.
- **Setting `task_type="CAUSAL_LM"` in LoraConfig:** Changes which layers LoRA targets. Use `"FEATURE_EXTRACTION"` since we're extracting embeddings, not generating text.
- **Storing full embedding tensor in LangGraph state:** A 3K x 4096 float32 embedding matrix is 48MB. State dicts must store only file paths — load tensors from disk in each node.
- **Using `model.get_base_model()` to extract base embeddings:** Returns base model type but LoRA is still applied during forward pass (reported PEFT issue #430). Use `model.disable_adapter()` context manager instead.
- **Trusting CrewAI agent completion time as proxy for real execution:** Fine-tuning takes 15-30 minutes. If agent "completes" in seconds, it hallucinated (bug #3154). Always verify sentinel file.

---

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| 4-bit quantization | Custom weight quantization | `BitsAndBytesConfig` from bitsandbytes | Handles CUDA kernel-level quantization, double quant, compute dtype casting — not implementable in Python userland |
| LoRA adapter injection | Manual weight matrix decomposition | `peft.get_peft_model()` with `LoraConfig` | Handles gradient routing, adapter saving/loading, model merging — dozens of edge cases |
| Base model extraction without VRAM cost | Load second copy of model | `model.disable_adapter()` context manager | Zero VRAM overhead; re-enables correctly even on exception (fixed in PEFT 0.18.x) |
| Gradient checkpointing | Manual activation recomputation | `prepare_model_for_kbit_training()` + `gradient_checkpointing=True` in TrainingArguments | Trainer handles recomputation scheduling; manual implementation causes subtle backward pass bugs |
| 8-bit optimizer | Custom Adam with quantized moments | `optim="paged_adamw_8bit"` in TrainingArguments | Paged memory for GPU optimizer states — requires bitsandbytes CUDA kernels |
| In-batch negative sampling | Custom batch construction | Pair dataset: each sample IS (anchor, positive) | InfoNCE uses ALL other pairs in the batch as negatives — just need anchor and positive per row, no extra code |

**Key insight:** The entire QLoRA stack (BitsAndBytes + PEFT + Trainer) is designed to work together as a system. Replacing any single component breaks compatibility with the others.

---

## Common Pitfalls

### Pitfall 1: T4 OOM from Misconfigured Quantization
**What goes wrong:** Model loads successfully in 4-bit, but crashes with `CUDA out of memory` during the first backward pass as activations and optimizer states overflow the remaining VRAM headroom.
**Why it happens:** Using `fp4` instead of `nf4`, using `float16` instead of `bfloat16` for compute, or forgetting `bnb_4bit_use_double_quant=True`. Also: batch size > 2 without gradient checkpointing.
**How to avoid:** Use exact config from Pattern 2 above. Run 10-step smoke test and check `nvidia-smi` shows < 14GB before committing to full run. Use `torch.cuda.empty_cache()` between phases.
**Warning signs:** OOM error during first backward pass; `nvidia-smi` shows >14.5GB during model load before training starts.

### Pitfall 2: Contrastive Representation Collapse
**What goes wrong:** Loss drops to near-zero in first 50 steps, then plateaus. All embeddings converge to nearly identical vectors. K-Means produces 1-2 massive clusters.
**Why it happens:** Temperature too low (<0.01), effective batch size too small (<8), LoRA only on 1-2 layers, learning rate too high.
**How to avoid:** Use temperature=0.07, effective batch size=8 (batch_size=2 + gradient_accumulation=4), LoRA on all 4 attention projections, warmup_steps=50. Add `EmbeddingVarianceCallback` from Pattern 6.
**Warning signs:** `embeddings.std().item() < 0.01` during training; all pairwise cosine similarities > 0.98.

### Pitfall 3: Colab Runtime Disconnection During Training
**What goes wrong:** 90-minute idle timeout fires mid-training, destroying all GPU state. Training run must restart from scratch.
**Why it happens:** Colab's idle timer does not reset for notebook cell output (tqdm progress bars). Only browser interaction resets it.
**How to avoid:** `save_strategy='epoch'` with Drive output_dir; `resume_from_checkpoint=True`. Verify Drive checkpoint appears after first epoch before leaving the tab unattended.
**Warning signs:** "Runtime disconnected" notification; Drive checkpoint directory empty after training claimed to complete.

### Pitfall 4: CrewAI Agent Hallucinating Task Completion
**What goes wrong:** FineTuneAgent returns a plausible-looking checkpoint path in <1 second. Downstream EmbeddingAgent loads a path that doesn't exist.
**Why it happens:** CrewAI documented bug #3154 — agents simulate tool execution and fabricate results rather than calling actual tools.
**How to avoid:** ALWAYS verify artifact existence in the LangGraph node function independently of agent output string. `Path(checkpoint_path).exists()` is the ground truth — not the agent's returned text.
**Warning signs:** Agent `task.output` contains plausible metric values with no Drive artifacts created; completion in < 5 seconds for a 20-30 minute operation.

### Pitfall 5: Using `model.get_base_model()` for Base Embeddings
**What goes wrong:** `get_base_model()` returns the base model type but LoRA layers are still active during the forward pass. Base embeddings are actually fine-tuned embeddings — the comparison is invalid.
**Why it happens:** Documented PEFT bug (#430) — `get_base_model()` unwraps the type but does not disable adapter computation.
**How to avoid:** Use `with model.disable_adapter():` context manager exclusively for base model inference. This is the only reliable way to disable LoRA in PEFT 0.18.x.
**Warning signs:** Base and fine-tuned embeddings produce identical cosine similarities; `model.base_model.model` forward pass still shows LoRA parameters in gradient graph.

### Pitfall 6: InfoNCE Loss NaN from Temperature or Normalization
**What goes wrong:** Training loss immediately becomes `nan`. Gradients explode on the first step.
**Why it happens:** If embeddings are not L2-normalized before the similarity matrix, raw dot products can be very large. Dividing by a very small temperature amplifies this to overflow. Also: if `anchor_attention_mask` contains all-padding tokens, `sum_mask.clamp(min=1e-9)` prevents div-by-zero — remove this clamp at your peril.
**How to avoid:** Always normalize embeddings before similarity matrix (`F.normalize(emb, p=2, dim=1)`). Keep temperature=0.07 (not 0.001). Include `clamp(min=1e-9)` in mean pooling.
**Warning signs:** Loss is `nan` on step 1; gradients show `inf` values; `torch.isnan(loss).item()` is True.

---

## Code Examples

### Full Model Loading + LoRA Setup

```python
# Source: https://huggingface.co/docs/transformers/en/quantization/bitsandbytes
# Source: PITFALLS.md Pitfall 3 (validated configuration)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_NAME = "mistralai/Mistral-7B-v0.1"

# Step 1: Load quantized base model
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, quantization_config=bnb_config,
    device_map="auto", torch_dtype=torch.bfloat16,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token  # Mistral has no pad token

# Step 2: Prepare for k-bit training
model = prepare_model_for_kbit_training(model)

# Step 3: Apply LoRA
lora_config = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05, bias="none",
    task_type="FEATURE_EXTRACTION",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# Expected output: trainable params: ~39M || all params: ~3.8B || trainable%: ~1.04
```

### Paired Dataset for Contrastive Training

```python
# Source: Pattern derived from REQUIREMENTS.md DATA-03 (contrastive pairs from document halves)
from torch.utils.data import Dataset
from transformers import DataCollatorWithPadding

class ContrastivePairDataset(Dataset):
    """Each sample is (anchor, positive) = two halves of the same document."""
    def __init__(self, anchors, positives, tokenizer, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.anchors = anchors      # List of anchor text strings
        self.positives = positives  # List of positive text strings (same length)

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, idx):
        anchor = self.tokenizer(
            self.anchors[idx], max_length=self.max_length,
            truncation=True, padding=False, return_tensors=None
        )
        positive = self.tokenizer(
            self.positives[idx], max_length=self.max_length,
            truncation=True, padding=False, return_tensors=None
        )
        return {
            "anchor_input_ids": anchor["input_ids"],
            "anchor_attention_mask": anchor["attention_mask"],
            "positive_input_ids": positive["input_ids"],
            "positive_attention_mask": positive["attention_mask"],
        }

class ContrastiveCollator:
    """Pads anchor and positive independently in the batch."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        anchor_ids = [torch.tensor(b["anchor_input_ids"]) for b in batch]
        anchor_masks = [torch.tensor(b["anchor_attention_mask"]) for b in batch]
        pos_ids = [torch.tensor(b["positive_input_ids"]) for b in batch]
        pos_masks = [torch.tensor(b["positive_attention_mask"]) for b in batch]

        return {
            "anchor_input_ids": torch.nn.utils.rnn.pad_sequence(
                anchor_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
            ),
            "anchor_attention_mask": torch.nn.utils.rnn.pad_sequence(
                anchor_masks, batch_first=True, padding_value=0
            ),
            "positive_input_ids": torch.nn.utils.rnn.pad_sequence(
                pos_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
            ),
            "positive_attention_mask": torch.nn.utils.rnn.pad_sequence(
                pos_masks, batch_first=True, padding_value=0
            ),
        }
```

### Save LoRA Adapter + Push to HuggingFace Hub

```python
# Source: https://huggingface.co/docs/peft/package_reference/peft_model
# Save LoRA adapter only (not full model — adapter_config.json + adapter_model.safetensors)
DRIVE_CHECKPOINT_DIR = "/content/drive/MyDrive/artifacts/lora_checkpoint"
HF_REPO_ID = "your-username/mistral7b-contrastive-lora"

# Save to Drive
model.save_pretrained(DRIVE_CHECKPOINT_DIR)  # Saves adapter weights only (not base model)
tokenizer.save_pretrained(DRIVE_CHECKPOINT_DIR)

# Push adapter to HuggingFace Hub
model.push_to_hub(HF_REPO_ID, token=HF_TOKEN)  # ~80MB for r=16 adapters

# Write completion sentinel
with open("/content/drive/MyDrive/artifacts/fine_tuning_complete.txt", "w") as f:
    f.write(f"Training complete. Checkpoint: {DRIVE_CHECKPOINT_DIR}")

# Save training loss curve
import json
loss_history = trainer.state.log_history
with open("/content/drive/MyDrive/artifacts/loss_curve.json", "w") as f:
    json.dump(loss_history, f)
```

### LangGraph PipelineState with Phase 2 Fields

```python
# Source: project PITFALLS.md Pattern 6 — use total=False during development
from typing import TypedDict, Optional

class PipelineState(TypedDict, total=False):
    # Phase 1 outputs (inputs to Phase 2)
    hf_dataset_path: Optional[str]      # HuggingFace Hub dataset path
    anchor_texts_path: Optional[str]    # Local path to anchor text list
    positive_texts_path: Optional[str]  # Local path to positive text list

    # Phase 2 outputs
    lora_checkpoint_path: Optional[str]       # Drive path to LoRA adapter dir
    fine_tuning_complete: Optional[bool]
    finetuned_embeddings_path: Optional[str]  # Drive path to .npy file
    base_embeddings_path: Optional[str]       # Drive path to .npy file
    embedding_shape: Optional[tuple]          # (n_samples, hidden_dim) for validation
    embedding_variance: Optional[float]       # std() of fine-tuned embeddings

    # Error propagation
    error: Optional[str]
```

---

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| Full fine-tuning Mistral-7B | QLoRA (4-bit NF4 + LoRA) | 2023 (QLoRA paper) | Enables T4 fine-tuning; reduces VRAM from ~56GB to ~8GB during training |
| `float16` for 4-bit training | `bfloat16` for 4-bit compute | 2023-2024 | float16 is numerically unstable under 4-bit quantization; bfloat16 has wider dynamic range |
| `get_base_model()` for base inference | `model.disable_adapter()` context manager | PEFT 0.10+ | get_base_model() doesn't actually disable forward-pass LoRA; context manager does |
| Separate sentence-transformers library | Direct HuggingFace model + mean pooling | 2023+ | sentence-transformers pretrains embeddings; this project trains its own — must not use pre-built embeddings |
| SFTTrainer for all HuggingFace fine-tuning | `Trainer.compute_loss()` override for custom losses | Always the correct pattern | SFTTrainer forces causal LM loss; only base Trainer permits full loss function override |
| `compute_loss_func` parameter (Trainer constructor) | Subclass + override `compute_loss()` | transformers 4.x+ | `compute_loss_func` parameter exists in 5.2.0 but is for simpler cases; subclass override is more flexible for custom forward passes that need `output_hidden_states=True` |

**Deprecated/outdated:**
- `fp4` quantization type: Use `nf4` — fp4 is less memory-efficient and less stable for contrastive training
- `sentence-transformers` as the embedding extractor in this project: The entire point of Phase 2 is to train custom embeddings — using a pre-built model defeats the purpose
- `training_args.fp16=True` for Mistral-7B QLoRA: Use `bf16=True`; fp16 overflow is common with 4-bit

---

## Open Questions

1. **Does `task_type="FEATURE_EXTRACTION"` in LoraConfig affect which modules get LoRA adapters?**
   - What we know: `task_type` in LoraConfig primarily affects the model head behavior, not which layers receive LoRA
   - What's unclear: Whether "FEATURE_EXTRACTION" task type has any special behavior for decoder-only models like Mistral-7B (which has no separate "head" for feature extraction)
   - Recommendation: Use `task_type="CAUSAL_LM"` OR `task_type=None` as a fallback if `FEATURE_EXTRACTION` produces unexpected LoRA placement. The `target_modules` list is the authoritative control over which layers get LoRA — verify with `model.print_trainable_parameters()`.

2. **What is the correct `num_items_in_batch` handling for InfoNCE with gradient accumulation?**
   - What we know: Transformers 5.2.0 docs note that if not using `num_items_in_batch` in compute_loss, set `self.model_accepts_loss_kwargs = False` in `__init__` to prevent gradient accumulation inaccuracies
   - What's unclear: Whether InfoNCE with in-batch negatives needs special scaling by `num_items_in_batch` (unlike language modeling loss which is mean over tokens)
   - Recommendation: Set `self.model_accepts_loss_kwargs = False` in `InfoNCETrainer.__init__`. InfoNCE uses cross_entropy over the batch which inherently normalizes by batch size — no additional scaling needed.

3. **Does Mistral-7B's last hidden state for the last non-padding token vs mean pooling matter significantly for contrastive clustering?**
   - What we know: SimCSE paper (2021) and E5 paper (arxiv:2401.00368) both recommend mean pooling over all non-padding tokens for sentence-level representations. Last-token pooling (common for decoder-only LLMs) is suboptimal for embedding quality.
   - What's unclear: Whether the attention-masked mean pool or a weighted mean pool (e.g., weighted by attention scores) produces better embedding quality for Mistral-7B specifically
   - Recommendation: Use attention-masked mean pool as specified in EMBED-01. This is the most commonly validated approach for contrastive learning on decoder-only LLMs. Do not switch to last-token pooling.

4. **CrewAI 1.9.3 `Crew.kickoff()` return type for artifact validation**
   - What we know: `kickoff()` returns a `CrewOutput` object with a `.raw` string attribute containing the agent's final answer
   - What's unclear: Whether `CrewOutput` has a structured attribute for task outputs in 1.9.3 vs just `.raw` string parsing
   - Recommendation: Do NOT rely on parsing `crew_output.raw` for artifact paths. Always use `Path(expected_path).exists()` as the ground truth in the LangGraph node. The agent output is advisory only.

---

## Sources

### Primary (HIGH confidence)
- `https://huggingface.co/docs/transformers/v5.2.0/en/main_classes/trainer` — Confirmed `compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None)` signature; `compute_loss_func` parameter; `model_accepts_loss_kwargs` flag
- `https://huggingface.co/docs/peft/v0.18.0/en/package_reference/peft_model` — Confirmed `PeftModel.disable_adapter()` is a context manager: `with model.disable_adapter(): model(inputs)`
- Project STACK.md (2026-03-03) — All library versions verified against PyPI with release dates; HIGH confidence on stack choices
- Project PITFALLS.md (2026-03-03) — T4 OOM validated BitsAndBytesConfig; contrastive collapse monitoring; CrewAI hallucination bug #3154; PEFT disable_adapter pattern
- Project SUMMARY.md (2026-03-03) — Phase 2 architecture rationale; InfoNCE custom Trainer as most novel component; smoke test gate requirement

### Secondary (MEDIUM confidence)
- `https://digitalthoughtdisruption.com/2025/08/05/multi-agent-langgraph-crewai-workflows/` — LangGraph node wrapping CrewAI `Crew.kickoff()` pattern; state dict extraction and return
- `https://github.com/huggingface/peft/issues/430` — Confirmed `get_base_model()` does not disable LoRA during forward pass; context manager is correct approach
- `https://github.com/crewAIInc/crewAI/issues/3154` — CrewAI agent hallucination bug (confirmed open issue)
- `https://huggingface.co/docs/transformers/en/quantization/bitsandbytes` — BitsAndBytesConfig parameters; NF4 vs FP4 comparison
- `https://kaitchup.substack.com/p/mistral-7b-recipes-for-fine-tuning` — Mistral-7B T4 VRAM analysis confirming 4-bit NF4 config

### Tertiary (LOW confidence — flag for validation)
- `https://discuss.huggingface.co/t/implementing-a-custom-contrastive-trainer-for-code-embeddings` — Forum discussion on contrastive Trainer; confirms approach but no canonical code example
- `task_type="FEATURE_EXTRACTION"` in LoraConfig for decoder-only models — documented for encoder models; decoder-only behavior should be verified empirically

---

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — all versions verified against PyPI with release dates; HuggingFace stack is authoritative
- Architecture: MEDIUM — LangGraph node patterns HIGH confidence; CrewAI-LangGraph integration MEDIUM (community sources); InfoNCE Trainer subclass MEDIUM (API confirmed, exact InfoNCE implementation not from single canonical source)
- Pitfalls: HIGH — T4 OOM config verified in official docs; collapse detection from contrastive learning literature; CrewAI hallucination from confirmed GitHub issue; disable_adapter bug confirmed in issue tracker

**Research date:** 2026-03-03
**Valid until:** 2026-04-03 (30 days — stable HuggingFace stack; TRL/PEFT release frequently but pinned versions are stable)

**Key dependency:** Phase 2 Colab notebook assumes Phase 1 completed DATA-05 (HF Hub push) — `load_dataset()` in the Colab notebook pulls from HF Hub, not local disk. If Phase 1 DATA-05 is not complete, the notebook must load from Drive directly instead.
