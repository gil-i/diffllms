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
- **RAGTruth Dream** (`ragtruth_dream/`) — Dream-generated summaries with attention captures; `results.jsonl` tracks metadata/labels, `attention/` holds per-sample `.npy` files; gitignored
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

## Key Dependencies

- `pyfzz` / FastZigzag — zigzag persistence (local, from `/scratch/gilbreth/gonza982/fzz/`)
- `gudhi` — persistent homology and diagram vectorization
- `torch`, `transformers` — LLM inference and attention extraction
- `scikit-learn`, `imbalanced-learn` — classifiers and oversampling
- `openai` — GPT-4o-mini labeling (set `OPENAI_API_KEY` as env var)
