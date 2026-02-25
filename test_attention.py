"""
Tests for attention matrix extraction from Dream-v0-Instruct-7B using forward hooks.

Validates:
1. Hooks fire for all layers at the correct diffusion steps
2. Captured tensor shapes are correct: (batch, num_heads, seq_len, seq_len)
3. Attention rows sum to 1 (softmax property)
4. Values are non-negative with no NaN/Inf
5. seq_len == input_len + max_new_tokens
6. Attention matrices change across diffusion steps (hooks capture real data)
7. Hooks are cleanly removed after generation
"""

import os
import sys
import torch
import torch.nn.functional as F
from collections import defaultdict
from transformers import AutoModel, AutoTokenizer

# ── Cache dirs ────────────────────────────────────────────────────────────────
USER = "gonza982"
CACHE = f"/scratch/gilbreth/{USER}/generic_cache_conda_related/hf_cache"
os.environ["HF_HOME"] = CACHE
os.environ["TRANSFORMERS_CACHE"] = CACHE

MODEL_PATH = "Dream-org/Dream-v0-Instruct-7B"
NUM_LAYERS  = 28
NUM_HEADS   = 28
HEAD_DIM    = 128
KV_HEADS    = 4           # GQA: 4 key/value heads, each repeated 7× to match 28 Q-heads
GQA_RATIO   = NUM_HEADS // KV_HEADS  # 7

# Keep the test fast: short prompt, few tokens, few steps
MAX_NEW_TOKENS = 32
STEPS          = 48       # enough to get 2 captures at SAVE_INTERVAL=24
SAVE_INTERVAL  = 24

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"


def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    print(f"  [{status}] {name}" + (f": {detail}" if detail else ""))
    return condition


# ── Load model ────────────────────────────────────────────────────────────────
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Loading Dream model on {device} ({dtype}) …")

    model = AutoModel.from_pretrained(
        MODEL_PATH, torch_dtype=dtype, trust_remote_code=True, cache_dir=CACHE
    )
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, trust_remote_code=True, padding_side="left", cache_dir=CACHE
    )
    model = model.to(device).eval()
    return model, tokenizer, device


# ── Hook logic (mirrors diff_Dream.ipynb) ─────────────────────────────────────
def build_hook_state():
    captured = defaultdict(list)   # step -> [layer0_attn, layer1_attn, …]
    call_count = [0]               # mutable container so the closure can write to it

    def hook_fn(module, args, kwargs, output):
        current_step = call_count[0] // NUM_LAYERS

        if current_step % SAVE_INTERVAL == 0:
            hidden_states = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            if hidden_states is not None:
                with torch.no_grad():
                    bsz, q_len, _ = hidden_states.size()
                    q = module.q_proj(hidden_states).view(bsz, q_len, NUM_HEADS, HEAD_DIM).transpose(1, 2)
                    k = module.k_proj(hidden_states).view(bsz, q_len, KV_HEADS,  HEAD_DIM).transpose(1, 2)
                    k = k.repeat_interleave(GQA_RATIO, dim=1)      # expand KV heads to match Q

                    attn = torch.matmul(q, k.transpose(2, 3)) / (HEAD_DIM ** 0.5)
                    attn = F.softmax(attn, dim=-1, dtype=torch.float32)
                    captured[current_step].append(attn.detach().cpu())

        call_count[0] += 1

    return hook_fn, captured


# ── Test ──────────────────────────────────────────────────────────────────────
def run_tests():
    model, tokenizer, device = load_model()

    messages = [{"role": "user", "content": "What is the capital of France?"}]
    inputs     = tokenizer.apply_chat_template(
        messages, return_tensors="pt", return_dict=True, add_generation_prompt=True
    )
    input_ids      = inputs.input_ids.to(device)
    attention_mask = inputs.attention_mask.to(device)
    input_len      = input_ids.shape[1]
    expected_seq   = input_len + MAX_NEW_TOKENS

    print(f"\nPrompt token length : {input_len}")
    print(f"Expected seq length : {expected_seq} (input + {MAX_NEW_TOKENS} new tokens)")
    print(f"Steps / SAVE_INTERVAL: {STEPS} / {SAVE_INTERVAL} → expect "
          f"{len(range(0, STEPS, SAVE_INTERVAL))} captured steps\n")

    # Clear any stale hooks
    for _, module in model.named_modules():
        module._forward_hooks.clear()

    hook_fn, captured = build_hook_state()
    hooks = [
        model.model.layers[i].self_attn.register_forward_hook(hook_fn, with_kwargs=True)
        for i in range(NUM_LAYERS)
    ]

    try:
        model.diffusion_generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            steps=STEPS,
            temperature=0.2,
            top_p=0.95,
            alg="entropy",
            alg_temp=0.0,
        )
    finally:
        for h in hooks:
            h.remove()

    # ── Assertions ────────────────────────────────────────────────────────────
    all_pass = True
    print("=" * 60)
    print("TEST RESULTS")
    print("=" * 60)

    # 1. Hooks were actually removed
    remaining = sum(
        len(model.model.layers[i].self_attn._forward_hooks)
        for i in range(NUM_LAYERS)
    )
    all_pass &= check("Hooks removed after generation", remaining == 0,
                      f"{remaining} hooks still attached")

    # 2. Correct number of steps captured
    expected_steps = len(range(0, STEPS, SAVE_INTERVAL))
    all_pass &= check("Correct number of diffusion steps captured",
                      len(captured) == expected_steps,
                      f"got {len(captured)}, expected {expected_steps}")

    for step_idx, step_key in enumerate(sorted(captured.keys())):
        layers = captured[step_key]
        prefix = f"Step {step_key}"

        # 3. All layers captured for this step
        all_pass &= check(f"{prefix}: all {NUM_LAYERS} layers captured",
                          len(layers) == NUM_LAYERS,
                          f"got {len(layers)}")

        for layer_idx, attn in enumerate(layers):
            tag = f"{prefix} layer {layer_idx}"

            # 4. Shape: (batch=1, heads=28, seq, seq)
            expected_shape = (1, NUM_HEADS, expected_seq, expected_seq)
            all_pass &= check(f"{tag}: shape correct",
                              tuple(attn.shape) == expected_shape,
                              f"got {tuple(attn.shape)}, expected {expected_shape}")

            # 5. Non-negative
            all_pass &= check(f"{tag}: all values ≥ 0",
                              bool((attn >= 0).all()),
                              f"min={attn.min().item():.4f}")

            # 6. No NaN / Inf
            all_pass &= check(f"{tag}: no NaN or Inf",
                              bool(torch.isfinite(attn).all()))

            # 7. Rows sum to 1 (softmax)
            row_sums = attn.sum(dim=-1)
            all_pass &= check(f"{tag}: rows sum to 1 (tol=1e-3)",
                              bool((row_sums - 1.0).abs().max() < 1e-3),
                              f"max deviation={((row_sums - 1.0).abs().max()).item():.2e}")

    # 8. Attention changes across steps (not frozen / trivially constant)
    if len(captured) >= 2:
        steps_sorted = sorted(captured.keys())
        a0 = captured[steps_sorted[0]][0].float()
        a1 = captured[steps_sorted[1]][0].float()
        diff = (a0 - a1).abs().mean().item()
        all_pass &= check("Attention changes between diffusion steps",
                          diff > 1e-4,
                          f"mean |Δattn|={diff:.4e}")

    print("=" * 60)
    print("ALL TESTS PASSED" if all_pass else "SOME TESTS FAILED")
    print("=" * 60)
    return all_pass


if __name__ == "__main__":
    ok = run_tests()
    sys.exit(0 if ok else 1)
