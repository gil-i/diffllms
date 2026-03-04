#!/usr/bin/env python3
"""
ragtruth_dream_pipeline.py

Processes the RAGTruth Summarization dataset with the Dream diffusion LLM:
  1. For each summary source, generate a response with Dream-v0-Instruct-7B
     while capturing per-layer attention matrices at regular diffusion steps.
  2. Label the response HALLUCINATION / NON-HALLUCINATION via GPT.
  3. Save metadata (source_id, prompt, response, label) → ragtruth_dream/results.jsonl
  4. Save attention matrices → ragtruth_dream/attention/{source_id}.npy
       dtype  : float16
       shape  : (num_captured_steps, num_layers, seq_len, seq_len)
       details: averaged over attention heads; seq_len = prompt_tokens + max_new_tokens

The two sequence dimensions (layers, diffusion steps) are designed to feed directly
into zigzag persistence pipelines:
  - Layer dimension  : fixed graph sequence of length NUM_LAYERS at a single step
  - Step dimension   : graph sequence across captured diffusion steps at a single layer

Usage:
  OPENAI_API_KEY=<key> python ragtruth_dream_pipeline.py [--test N]

  --test N   Process only the first N sources (for quick validation).

Resume-safe: source_ids already in results.jsonl are skipped automatically.
"""

import os
import sys
import json
import time
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from collections import defaultdict
from pathlib import Path
from transformers import AutoModel, AutoTokenizer
from openai import OpenAI

# ── Configuration ──────────────────────────────────────────────────────────────
USER      = "gonza982"
CACHE_DIR = f"/scratch/gilbreth/{USER}/generic_cache_conda_related/hf_cache"
os.environ["HF_HOME"]            = CACHE_DIR
os.environ["TRANSFORMERS_CACHE"] = CACHE_DIR

MODEL_PATH    = "Dream-org/Dream-v0-Instruct-7B"
LABELER_MODEL = "gpt-5.2"

# Generation
MAX_PROMPT_TOKENS = 512        # truncate prompts longer than this (keeps seq_len manageable)
MAX_NEW_TOKENS    = 256
STEPS             = 256        # diffusion denoising steps
TEMPERATURE       = 0.2
TOP_P             = 0.95

# Attention capture
NUM_LAYERS    = 28
NUM_HEADS     = 28
HEAD_DIM      = 128
KV_HEADS      = 4
GQA_RATIO     = NUM_HEADS // KV_HEADS   # 7
SAVE_INTERVAL = 24             # capture attention every N diffusion steps

# I/O
OUT_DIR      = Path("ragtruth_dream")
ATTN_DIR     = OUT_DIR / "attention"
RESULTS_FILE = OUT_DIR / "results.jsonl"
SOURCE_FILE  = Path("source_info.jsonl")


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_done_ids() -> set:
    done = set()
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["source_id"])
                except json.JSONDecodeError:
                    pass
    return done


def load_summary_sources() -> dict:
    sources = {}
    with open(SOURCE_FILE) as f:
        for line in f:
            d = json.loads(line)
            if d["task_type"] == "Summary":
                sources[d["source_id"]] = d
    return sources


# ── Model loading ──────────────────────────────────────────────────────────────

def load_dream_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Loading {MODEL_PATH} on {device} ({dtype}) …")
    model = AutoModel.from_pretrained(
        MODEL_PATH, torch_dtype=dtype, trust_remote_code=True, cache_dir=CACHE_DIR
    )
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, trust_remote_code=True, padding_side="left", cache_dir=CACHE_DIR
    )
    model = model.to(device).eval()
    return model, tokenizer, device


# ── Attention hook ─────────────────────────────────────────────────────────────

def build_hook_state():
    """
    Returns (hook_fn, captured) where:
      captured[diffusion_step] = [layer_0_attn, layer_1_attn, …, layer_27_attn]
      each layer_i_attn is a (seq_len, seq_len) float16 CPU tensor (avg over heads).
    """
    captured   = defaultdict(list)
    call_count = [0]

    def hook_fn(module, args, kwargs, output):
        current_step = call_count[0] // NUM_LAYERS

        if current_step % SAVE_INTERVAL == 0:
            hs = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            if hs is not None:
                with torch.no_grad():
                    bsz, q_len, _ = hs.size()
                    q = module.q_proj(hs).view(bsz, q_len, NUM_HEADS, HEAD_DIM).transpose(1, 2)
                    k = module.k_proj(hs).view(bsz, q_len, KV_HEADS, HEAD_DIM).transpose(1, 2)
                    k = k.repeat_interleave(GQA_RATIO, dim=1)   # expand KV heads to match Q

                    attn = torch.matmul(q, k.transpose(2, 3)) / (HEAD_DIM ** 0.5)
                    attn = F.softmax(attn, dim=-1, dtype=torch.float32)

                    # Average over heads → (seq_len, seq_len), cast to float16
                    attn_avg = attn[0].mean(dim=0).to(torch.float16).cpu()
                    captured[current_step].append(attn_avg)

        call_count[0] += 1

    return hook_fn, captured


# ── Generation ─────────────────────────────────────────────────────────────────

def generate_with_attention(model, tokenizer, device, prompt):
    """
    Run Dream generation on `prompt`, capturing attention at every SAVE_INTERVAL steps.

    Returns:
      response   : str  – decoded generated text
      attn_array : np.ndarray, float16, shape (num_steps, num_layers, seq_len, seq_len)
    """
    messages = [{"role": "user", "content": prompt}]
    inputs   = tokenizer.apply_chat_template(
        messages, return_tensors="pt", return_dict=True, add_generation_prompt=True
    )
    input_ids      = inputs.input_ids.to(device)
    attention_mask = inputs.attention_mask.to(device)

    # Truncate long prompts (keep the trailing tokens so the task instruction is preserved)
    if input_ids.shape[1] > MAX_PROMPT_TOKENS:
        input_ids      = input_ids[:, -MAX_PROMPT_TOKENS:]
        attention_mask = attention_mask[:, -MAX_PROMPT_TOKENS:]

    # Clear stale hooks from any previous run
    for _, module in model.named_modules():
        module._forward_hooks.clear()

    hook_fn, captured = build_hook_state()
    hooks = [
        model.model.layers[i].self_attn.register_forward_hook(hook_fn, with_kwargs=True)
        for i in range(NUM_LAYERS)
    ]

    try:
        output = model.diffusion_generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            steps=STEPS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            alg="entropy",
            alg_temp=0.0,
            return_dict_in_generate=True,
        )
    finally:
        for h in hooks:
            h.remove()

    response = tokenizer.decode(
        output.sequences[0][input_ids.shape[1]:].tolist(),
        skip_special_tokens=True,
    ).strip()

    # Stack into (num_captured_steps, num_layers, seq_len, seq_len)
    steps_sorted = sorted(captured.keys())
    attn_array   = np.stack([
        np.stack([captured[s][layer_i].numpy() for layer_i in range(NUM_LAYERS)])
        for s in steps_sorted
    ])  # dtype: float16

    return response, attn_array


# ── GPT labeling ───────────────────────────────────────────────────────────────

_LABEL_SYSTEM = (
    "You are a fact-checking assistant. Given a source document and a model-generated summary, "
    "determine whether the summary contains any hallucinations. "
    "A hallucination is any claim that contradicts or is not supported by the source document. "
    "Respond with exactly one word: HALLUCINATION or NON-HALLUCINATION."
)


def label_with_gpt(client, source_text, response, max_retries=5) -> str:
    user_msg = (
        f"Source document:\n{source_text}\n\n"
        f"Model-generated summary:\n{response}\n\n"
        "Label (HALLUCINATION or NON-HALLUCINATION):"
    )
    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=LABELER_MODEL,
                messages=[
                    {"role": "system", "content": _LABEL_SYSTEM},
                    {"role": "user",   "content": user_msg},
                ],
                temperature=1.0,
                max_completion_tokens=10,
            )
            raw = completion.choices[0].message.content.strip().upper()
            # Robust parse: check for NON first (it contains HALLUCINATION too)
            if "NON" in raw:
                return "NON-HALLUCINATION"
            if "HALLUCINATION" in raw:
                return "HALLUCINATION"
            print(f"  Unexpected GPT response: {raw!r}. Retrying …")
        except Exception as e:
            wait = 2 ** attempt + random.random()
            print(f"  GPT error (attempt {attempt + 1}/{max_retries}): {e}. "
                  f"Retrying in {wait:.1f}s …")
            time.sleep(wait)
    return "UNKNOWN"


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", type=int, default=None, metavar="N",
                        help="Process only the first N sources (quick test mode).")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        sys.exit("Error: OPENAI_API_KEY environment variable is not set.")

    OUT_DIR.mkdir(exist_ok=True)
    ATTN_DIR.mkdir(exist_ok=True)

    client  = OpenAI(api_key=api_key)
    sources = load_summary_sources()
    done    = load_done_ids()
    pending = [sid for sid in sources if sid not in done]

    if args.test is not None:
        pending = pending[: args.test]

    print(f"Summary sources total : {len(sources)}")
    print(f"Already processed     : {len(done)}")
    print(f"To process now        : {len(pending)}")
    if args.test:
        print(f"(test mode: capped at {args.test})")

    model, tokenizer, device = load_dream_model()

    with open(RESULTS_FILE, "a") as results_f:
        for i, source_id in enumerate(pending, 1):
            src    = sources[source_id]
            prompt = src["prompt"]
            source_text = src["source_info"]
            print(f"\n[{i}/{len(pending)}] source_id={source_id}")

            try:
                response, attn_array = generate_with_attention(
                    model, tokenizer, device, prompt
                )
                print(f"  Response  : {response[:100].replace(chr(10), ' ')}…")
                print(f"  Attn shape: {attn_array.shape}  "
                      f"(steps={attn_array.shape[0]}, layers={attn_array.shape[1]}, "
                      f"seq={attn_array.shape[2]})")

                label = label_with_gpt(client, source_text, response)
                print(f"  Label     : {label}")

                # ── Save attention ────────────────────────────────────────────
                attn_path = ATTN_DIR / f"{source_id}.npy"
                np.save(attn_path, attn_array)

                # ── Save metadata ─────────────────────────────────────────────
                record = {
                    "source_id"  : source_id,
                    "prompt"     : prompt,
                    "response"   : response,
                    "label"      : label,
                    # Stored for easy loading without reading the .npy header
                    "attn_shape" : list(attn_array.shape),
                    "attn_file"  : str(attn_path),
                }
                results_f.write(json.dumps(record) + "\n")
                results_f.flush()

            except Exception as e:
                print(f"  ERROR: {e}")
                continue

    # Summary stats
    done_after = load_done_ids()
    labels = []
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE) as f:
            for line in f:
                labels.append(json.loads(line).get("label", "UNKNOWN"))
    from collections import Counter
    print(f"\nFinished. Total processed: {len(done_after)}")
    print("Label distribution:", dict(Counter(labels)))


if __name__ == "__main__":
    main()
