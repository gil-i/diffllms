#!/usr/bin/env python3
"""
ragtruth_dream_tda_pipeline.py

TDA hallucination classifier for the RAGTruth Dream dataset.

Uses the attention matrices from the LAST diffusion step; the zigzag
filtration is built across the LAYER dimension (28 layers → 28 graphs).

Steps:
  1. Load per-sample .npy attention (num_steps, num_layers, seq_len, seq_len)
  2. Take last diffusion step → (num_layers, seq_len, seq_len)
  3. Threshold each layer's matrix → sparse graph
  4. Build zigzag filtration across layers → H1 barcodes via pyfzz
  5. Sweep persistence thresholds and vectorization methods
  6. Train RandomForest, report Accuracy / AUC / F1 / TPR@5%FPR

Usage:
  python ragtruth_dream_tda_pipeline.py [--threshold-percentile 90]
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from collections import Counter

sys.path.insert(0, "/scratch/gilbreth/gonza982/fzz")

import gudhi as gd
from gudhi.representations import PersistenceImage, BettiCurve, Entropy
from pyfzz import pyfzz

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, roc_curve
from imblearn.over_sampling import RandomOverSampler

# ── Paths ────────────────────────────────────────────────────────────────────
RESULTS_FILE = Path("ragtruth_dream/results.jsonl")
ATTN_DIR     = Path("ragtruth_dream/attention")

# ── Fixed parameters ─────────────────────────────────────────────────────────
NUM_LAYERS             = 28
PERSISTENCE_THRESHOLDS = [3, 5, 7, 9, 11]
METHODS                = ["persistence_image", "betti_curve", "entropy"]


# ── Graph helpers ─────────────────────────────────────────────────────────────

def get_graph_from_layer(attn_mat, threshold_percentile=90):
    """
    attn_mat : (seq_len, seq_len) numpy array, already averaged over heads.
    Returns (edge_list, edge_weights) with lower-triangular edges only,
    sorted by ascending weight (as expected by pyfzz).
    """
    mat       = attn_mat.astype(np.float32)
    threshold = np.percentile(mat, threshold_percentile)
    i_idx, j_idx = np.tril_indices_from(mat, k=-1)
    mask      = mat[i_idx, j_idx] >= threshold
    edges     = np.stack([i_idx[mask], j_idx[mask]], axis=-1)
    weights   = mat[i_idx[mask], j_idx[mask]]
    order     = np.argsort(weights)
    return edges[order].tolist(), weights[order].tolist()


def build_zigzag_from_seq_of_graphs(seq_of_graphs, num_vertices):
    zigzag_filt = []
    bar_mapping = {}
    curr_simplices = set()

    for v in range(num_vertices):
        zigzag_filt.append(('i', [v]))
        bar_mapping[len(zigzag_filt) - 1] = 0
        curr_simplices.add((v,))

    first_edges = set(tuple(e) for e in seq_of_graphs[0])
    for edge in first_edges:
        zigzag_filt.append(('i', list(edge)))
        bar_mapping[len(zigzag_filt) - 1] = 0
        curr_simplices.add(edge)

    for idx in range(1, len(seq_of_graphs)):
        prev_edges = set(tuple(e) for e in seq_of_graphs[idx - 1])
        curr_edges = set(tuple(e) for e in seq_of_graphs[idx])
        for edge in curr_edges - prev_edges:
            zigzag_filt.append(('i', list(edge)))
            bar_mapping[len(zigzag_filt) - 1] = idx
            curr_simplices.add(edge)
        for edge in prev_edges - curr_edges:
            zigzag_filt.append(('d', list(edge)))
            bar_mapping[len(zigzag_filt) - 1] = idx
            curr_simplices.discard(edge)

    return zigzag_filt, bar_mapping


def parse_bars(bars, bar_mapping, num_graphs):
    h0_bars, h1_bars = [], []
    for bar in bars:
        b = bar_mapping.get(bar[0], num_graphs)
        d = bar_mapping.get(bar[1], num_graphs)
        if b != d:
            if bar[2] == 0:
                h0_bars.append([b, d])
            elif bar[2] == 1:
                h1_bars.append([b, d])
    return h0_bars, h1_bars


# ── Persistence helpers ───────────────────────────────────────────────────────

def select_bars_with_high_persistence(diagram, threshold):
    filtered = [bar for bar in diagram if (bar[1] - bar[0]) > threshold]
    return np.array(filtered) if filtered else np.array([[0, 0]])


def vectorize_persistence_diagram(persistence, method):
    if method == "persistence_image":
        pi = PersistenceImage(bandwidth=0.1, resolution=[32, 32])
        return pi.fit_transform(persistence)[0]
    if method == "betti_curve":
        bc = BettiCurve()
        return bc.fit_transform(persistence)[0]
    if method == "entropy":
        en = Entropy()
        return en.fit_transform(persistence)[0]
    raise ValueError(f"Unknown method: {method}")


# ── Evaluation helper ─────────────────────────────────────────────────────────

def tpr_at_fpr(y_true, y_score, target_fpr=0.05):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1
    return float(tpr[max(idx, 0)])


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threshold-percentile", type=int, default=90,
                        help="Percentile for attention sparsification (default: 90).")
    args = parser.parse_args()
    tp = args.threshold_percentile

    # ── Load labels ──────────────────────────────────────────────────────────
    records = []
    with open(RESULTS_FILE) as f:
        for line in f:
            r = json.loads(line)
            if r["label"] in ("HALLUCINATION", "NON-HALLUCINATION"):
                records.append(r)

    labels = np.array([1 if r["label"] == "HALLUCINATION" else 0 for r in records])
    print(f"Samples : {len(records)}")
    print(f"Labels  : {dict(Counter(labels))}")

    # ── Compute barcodes ─────────────────────────────────────────────────────
    fzz_engine = pyfzz()
    all_h1 = []
    missing = 0

    print(f"\nBuilding zigzag filtrations (attn threshold={tp}th percentile) …")
    for idx, rec in enumerate(records):
        attn_path = ATTN_DIR / f"{rec['source_id']}.npy"
        if not attn_path.exists():
            print(f"  [WARN] missing {attn_path}, using empty barcode")
            all_h1.append(np.array([[0, 0]]))
            missing += 1
            continue

        # shape: (num_captured_steps, num_layers, seq_len, seq_len) float16
        attn      = np.load(attn_path)
        last_step = attn[-1]               # (num_layers, seq_len, seq_len)
        seq_len   = last_step.shape[1]

        seq_of_graphs = [
            get_graph_from_layer(last_step[layer], tp)[0]
            for layer in range(NUM_LAYERS)
        ]

        zigzag_filt, bar_mapping = build_zigzag_from_seq_of_graphs(seq_of_graphs, seq_len)
        bars = fzz_engine.compute_zigzag(zigzag_filt)
        _, h1_bars = parse_bars(bars, bar_mapping, NUM_LAYERS)
        all_h1.append(np.array(h1_bars) if h1_bars else np.array([[0, 0]]))

        if (idx + 1) % 50 == 0:
            print(f"  {idx + 1}/{len(records)}")

    if missing:
        print(f"[WARN] {missing} samples had missing .npy files and were given empty barcodes.")
    print("Barcodes done.\n")

    # ── Classify ─────────────────────────────────────────────────────────────
    print(f"{'pers_thresh':>12}  {'method':25}  {'acc':>6}  {'auc':>6}  {'f1':>6}  {'tpr@5%fpr':>10}")
    print("-" * 75)

    for pers_thresh in PERSISTENCE_THRESHOLDS:
        for method in METHODS:
            vectors = []
            for h1 in all_h1:
                filtered = select_bars_with_high_persistence(h1, pers_thresh)
                v = vectorize_persistence_diagram([filtered], method=method)
                vectors.append(v)

            X = np.array(vectors)
            X_train, X_test, y_train, y_test = train_test_split(
                X, labels, test_size=0.2, random_state=1, stratify=labels
            )
            X_train, y_train = RandomOverSampler(random_state=42).fit_resample(X_train, y_train)

            clf = RandomForestClassifier(
                n_estimators=500, max_depth=10, random_state=42, n_jobs=-1
            )
            clf.fit(X_train, y_train)
            y_pred  = clf.predict(X_test)
            y_score = clf.predict_proba(X_test)[:, 1]

            acc = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_score)
            f1  = f1_score(y_test, y_pred)
            tpr = tpr_at_fpr(y_test, y_score, 0.05)

            print(f"{pers_thresh:>12}  {method:25}  {acc:>6.3f}  {auc:>6.3f}  {f1:>6.3f}  {tpr:>10.3f}")


if __name__ == "__main__":
    main()
