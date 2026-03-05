# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Hallucination detection in LLMs using Topological Data Analysis (TDA). Attention weight matrices are extracted from transformer layers during generation, converted to graphs, processed through zigzag persistent homology, and used as features for a hallucination classifier.

## Environment

Use the Python 3.9 environment directly:
```bash
/scratch/gilbreth/gonza982/miniconda3/envs/llms2/bin/python
```

The `pyfzz` (FastZigzag) library must be installed from the parent repo:
```bash
cd /scratch/gilbreth/gonza982/fzz
/scratch/gilbreth/gonza982/miniconda3/envs/llms2/bin/python -m pip install -e .
```

## Architecture

### Notebook Roles

| Notebook | Role |
|---|---|
| `nq_open/nqopen.ipynb` | Generate answers with Llama-3.2-3B on NQ-Open, label with GPT-4o-mini → saves `nqopen_dev_model_outputs_with_labels_llama3.2.json` |
| `nq_open/nqopen_tda_pipeline.ipynb` | Core TDA pipeline: attention → graphs → zigzag filtration → H1 barcodes → RF classifier |
| `nq_open/nqopen_triangles.ipynb` | Same as above but includes 2-simplices (triangles/3-cliques) in the filtration |
| `nq_open/nqopen_early_detection.ipynb` | Tests whether hallucinations are detectable from partial generation (20–100% of tokens) |
| `nq_open/nqopen_eigenmethod.ipynb` | Alternative approach: Laplacian eigenvalues of attention matrices + PCA + Logistic Regression |
| `diff_Dream.ipynb` | Explores Dream-v0-Instruct-7B (diffusion LLM), captures attention during diffusion generation |
| `diff_Dream_labeling.ipynb` | Runs Dream model on RAG-Truth dataset, labels outputs via OpenAI API |

### Python Scripts

| Script | Role |
|---|---|
| `ragtruth_dream_pipeline.py` | End-to-end data collection: generates Dream summaries on RAGTruth Summarization sources, captures per-layer attention at every `SAVE_INTERVAL` diffusion steps, labels via GPT, saves metadata to `ragtruth_dream/results.jsonl` and attention arrays to `ragtruth_dream/attention/{source_id}.npy` (float16, shape `(num_captured_steps, num_layers, seq_len, seq_len)`). Resume-safe: skips already-processed source_ids. Run with `--test N` for quick validation. |
| `ragtruth_dream_tda_pipeline.py` | TDA classifier on the RAGTruth Dream dataset: loads stored `.npy` attention, takes the last diffusion step, builds zigzag filtration across the 28 layer dimension, computes H1 barcodes via pyfzz, sweeps persistence thresholds and vectorization methods, trains RandomForest. |
| `test_attention.py` | Validates the Dream attention-capture hook: checks that hooks fire for all layers at correct diffusion steps, tensor shapes are `(1, 28, seq_len, seq_len)`, rows sum to 1, no NaN/Inf, and attention changes between steps. Run with the llms2 Python. |

### TDA Pipeline (core workflow)

```
Attention matrices (batch, heads, seq, seq) per layer
    ↓
Average across heads, apply 90th-percentile threshold → sparse graph per layer
    ↓
Sequence of graphs across layers → zigzag filtration (via pyfzz)
    ↓
H0/H1 persistence barcodes → filter by persistence threshold (3, 5, 7, 9, 11)
    ↓
Vectorize: persistence_image | betti_curve | entropy | landscape | stats
    ↓
RandomForestClassifier (500 trees, max_depth=10) with RandomOverSampler
    ↓
Metrics: accuracy, AUC-ROC, F1, TPR@5%FPR
```

### Key Functions (defined inline in notebooks)

- `get_graph_from_attn_mats_in_layer(attn, layer, threshold_percentile)` — thresholds attention to a sparse edge list
- `build_zigzag_from_seq_of_graphs(seq_of_graphs, num_vertices)` — builds zigzag filtration from per-layer graphs
- `parse_bars(bars, bar_mapping, num_graphs)` — splits pyfzz output into H0/H1 barcodes
- `vectorize_persistence_diagram(persistence, method)` — converts diagrams to feature vectors
- `select_bars_with_high_persistence(diagram, threshold)` — filters bars by persistence length
- `classify_answer_with_gpt4o_safe(question, best_answer, model_answer)` — GPT-4o-mini labeling with retry

### Models

- **Llama-3.2-3B** — primary answer generation model (NQ-Open experiments)
- **Llama-3.1-8B** — used in eigenmethod and early detection notebooks
- **Dream-v0-Instruct-7B** — diffusion LLM; uses `diffusion_generate()` instead of standard autoregressive generation, captures attention at every 24 diffusion steps
- **GPT-4o-mini** — ground truth labeling for NQ-Open (CORRECT / HALLUCINATION / N/A); requires `OPENAI_API_KEY` set via environment variable, not hardcoded
- **gpt-5.2** — labeler used in `ragtruth_dream_pipeline.py` (HALLUCINATION / NON-HALLUCINATION binary)

### Datasets

- **NQ-Open** (`nq_open/NQ-open.dev.jsonl`) — 3,610 questions; gitignored, keep locally
- **RAG-Truth** (`response.jsonl`, `source_info.jsonl`) — 17k model responses; gitignored, keep locally
- **RAGTruth Dream** (`ragtruth_dream/`) — Dream-generated summaries with attention captures; gitignored
  - `results.jsonl` — original run (943/943 done); attention in `attention/` — **INVALID**: captured without RoPE (see `fix_attention.txt`)
  - `fixed_results.jsonl` — re-run with corrected hook (RoPE applied before Q·Kᵀ, correct KV head expansion order); attention in `fixed_attention/`; **in progress** (~646/943 done as of 2026-03-05, pipeline restarted)
  - `barcodes/tp90/` — H1 barcode cache (layer-dimension zigzag, last diffusion step); computed on original (invalid) attention — will need recomputation after fixed pipeline completes
  - `barcodes/tp90_diffstep/` — H1 barcode cache (diffusion-step zigzag, last layer); also computed on original attention
- **Labeled outputs** (`nq_open/*_with_labels_*.json`) — preprocessed, tracked in git

### Key Parameters

| Parameter | Default | Notes |
|---|---|---|
| `threshold_percentile` | 90 | Attention sparsification |
| `persistence_thresholds` | [3, 5, 7, 9, 11] | Barcode filtering sweep |
| `max_new_tokens` | 128–256 | Answer generation length |
| `SAVE_INTERVAL` | 24 | Diffusion steps between attention captures |
| RF `n_estimators` | 500 | |
| RF `max_depth` | 10 | |
| `test_size` | 0.2 | Train/test split |

## Current State (as of 2026-03-05)

### Completed
- **NQ-Open pipeline** fully done: generation (Llama-3.2-3B), TDA pipeline, early detection, triangles, eigenmethod notebooks all have outputs.
  - Eigenmethod (Laplacian eigenvalues + PCA + LR): AUROC 0.708, accuracy 0.76 on NQ-Open dev.
- **RAGTruth Dream — original data collection** (`results.jsonl`, `attention/`): 943/943 done, but **attention matrices were incorrect** (missing RoPE in hook, wrong KV head expansion order). Bug documented in `fix_attention.txt`.
- **RAGTruth Dream — TDA classification on original (invalid) data**: ran as a baseline; results in `tda_pipeline.log` and `logs/ragtruth_tda_*.log` (see Results below).

### In Progress
- **RAGTruth Dream — fixed data collection** (`fixed_results.jsonl`, `fixed_attention/`): restarted 2026-03-05 00:51, ~646/943 done. PID 229397. Resume-safe; restart command:
  ```bash
  cd /scratch/gilbreth/gonza982/diffllms
  OPENAI_API_KEY=<key> \
    /scratch/gilbreth/gonza982/miniconda3/envs/llms2/bin/python ragtruth_dream_pipeline.py \
    > logs/ragtruth_dream_pipeline_fixed_$(date +%Y%m%d_%H%M%S).log 2>&1 &
  ```

### Next Steps
- Wait for fixed pipeline to finish (943 samples total, 943 sources of type "Summary").
- Recompute barcodes from `fixed_attention/` (delete/ignore `barcodes/tp90` and `barcodes/tp90_diffstep` caches, which used invalid attention).
- Re-run `ragtruth_dream_tda_pipeline.py` on fixed data.

### Results (on original/invalid attention — for reference only)

**Layer-dimension zigzag** (last diffusion step, 28 layers as graph sequence), 943 samples, 741 NON-HAL / 202 HAL:

| pers_thresh | method            |  acc  |  auc  |   f1  | tpr@5%fpr |
|-------------|-------------------|-------|-------|-------|-----------|
| 3           | persistence_image | 0.788 | 0.684 | 0.286 | 0.175     |
| 3           | betti_curve       | 0.751 | 0.670 | 0.319 | 0.175     |
| 3           | entropy           | 0.667 | 0.656 | 0.411 | 0.225     |
| 5           | persistence_image | 0.804 | 0.689 | 0.373 | 0.225     |
| 5           | betti_curve       | 0.751 | 0.661 | 0.390 | 0.075     |
| 7           | persistence_image | 0.788 | 0.688 | 0.286 | 0.200     |
| 9           | persistence_image | 0.799 | 0.695 | 0.269 | 0.200     |
| 11          | persistence_image | 0.778 | 0.681 | 0.160 | 0.125     |

**Diffusion-step zigzag** (last layer, 11 captured steps as graph sequence), same 943 samples:

| pers_thresh | method            |  acc  |  auc  |   f1  | tpr@5%fpr |
|-------------|-------------------|-------|-------|-------|-----------|
| 3           | persistence_image | 0.799 | 0.597 | 0.296 | 0.200     |
| 5           | persistence_image | 0.804 | 0.689 | 0.373 | 0.225     |
| 5           | betti_curve       | 0.751 | 0.661 | 0.390 | 0.075     |
| 5           | entropy           | 0.624 | 0.599 | 0.311 | 0.100     |

(Note: full diffstep table was truncated in logs; layer-dim table is complete.)

## Key Dependencies

- `pyfzz` / FastZigzag — zigzag persistence (local, from `/scratch/gilbreth/gonza982/fzz/`)
- `gudhi` — persistent homology and diagram vectorization
- `torch`, `transformers` — LLM inference and attention extraction
- `scikit-learn`, `imbalanced-learn` — classifiers and oversampling
- `openai` — GPT-4o-mini labeling (set `OPENAI_API_KEY` as env var)
