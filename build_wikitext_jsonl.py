import os, json, random
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# =========================
# CONFIG (selon le prof)
# =========================
DATASET_NAME = "wikitext"
DATASET_CONFIG = "wikitext-103-v1"   # tu peux changer en "wikitext-2-v1" si besoin
SPLIT = "test"

PREFIX_TOKENS = 32
GEN_TOKENS = 128
N_EXAMPLES = 50   # mets 50 pour tester, puis 200 pour ton rapport

MODELS = [
    "distilgpt2",
    "gpt2",
    "gpt2-medium",
    "EleutherAI/gpt-neo-125M"
]

# decoding params
BEAM_SIZE = 10
TOP_P = 0.95
EPS_K = 8
EPS_ALPHA = 0.7

OUTDIR = "eval_jsonl"
os.makedirs(OUTDIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# =========================
# epsilon-greedy generation
# =========================
@torch.no_grad()
def epsilon_greedy_generate(model, tokenizer, prefix_ids, max_new_tokens=128, k=8, alpha=0.7):
    model.eval()
    generated = prefix_ids.clone()

    for _ in range(max_new_tokens):
        out = model(input_ids=generated)
        logits = out.logits[:, -1, :]
        probs = torch.softmax(logits, dim=-1)

        if random.random() < alpha:
            next_token = torch.argmax(probs, dim=-1, keepdim=True)
        else:
            topk_probs, topk_ids = torch.topk(probs, k, dim=-1)
            topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)
            idx = torch.multinomial(topk_probs, num_samples=1)
            next_token = topk_ids.gather(-1, idx)

        generated = torch.cat([generated, next_token], dim=1)

        if next_token.item() == tokenizer.eos_token_id:
            break

    return generated

# =========================
# load wikitext texts
# =========================
print("Loading dataset:", DATASET_NAME, DATASET_CONFIG, SPLIT)
ds = load_dataset(DATASET_NAME, DATASET_CONFIG, split=SPLIT)

texts = [x["text"] for x in ds if isinstance(x["text"], str) and len(x["text"].strip()) > 200]
random.shuffle(texts)
texts = texts[:N_EXAMPLES * 3]  # on prend plus, car certains seront trop courts après tokenization

# =========================
# main loop: model × method
# =========================
methods = ["greedy", "beam10", "topp095", "eps_k8_a0.7"]

for model_name in MODELS:
    print("\n=========================")
    print("Model:", model_name)
    print("=========================")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)

    # pad token for GPT-like models
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

    # construire une liste d'exemples (prefix/reference) basée sur tokens
    examples = []
    for t in texts:
        ids = tokenizer.encode(t)
        if len(ids) >= PREFIX_TOKENS + GEN_TOKENS + 5:
            prefix_ids = ids[:PREFIX_TOKENS]
            ref_ids = ids[PREFIX_TOKENS:PREFIX_TOKENS + GEN_TOKENS]

            examples.append({
                "prefix_ids": prefix_ids,
                "prefix": tokenizer.decode(prefix_ids, skip_special_tokens=True),
                "reference": tokenizer.decode(ref_ids, skip_special_tokens=True)
            })

        if len(examples) >= N_EXAMPLES:
            break

    print("Nb examples used:", len(examples))

    def generate_prediction(method, prefix_ids_list):
        prefix_tensor = torch.tensor([prefix_ids_list], dtype=torch.long).to(device)

        if method == "greedy":
            out = model.generate(prefix_tensor, max_new_tokens=GEN_TOKENS, do_sample=False)
        elif method == "beam10":
            out = model.generate(prefix_tensor, max_new_tokens=GEN_TOKENS, do_sample=False, num_beams=BEAM_SIZE)
        elif method == "topp095":
            out = model.generate(prefix_tensor, max_new_tokens=GEN_TOKENS, do_sample=True, top_p=TOP_P, temperature=1.0)
        elif method == "eps_k8_a0.7":
            out = epsilon_greedy_generate(model, tokenizer, prefix_tensor, max_new_tokens=GEN_TOKENS, k=EPS_K, alpha=EPS_ALPHA)
        else:
            raise ValueError("Unknown method")

        # garder seulement la continuation générée
        gen_ids = out[0].tolist()[len(prefix_ids_list):]
        return tokenizer.decode(gen_ids, skip_special_tokens=True)

    for method in methods:
        print("Generating:", method)

        save_path = os.path.join(
            OUTDIR,
            f"wikitext__{model_name.replace('/','_')}__{method}__{PREFIX_TOKENS}_{GEN_TOKENS}.jsonl"
        )

        with open(save_path, "w", encoding="utf-8") as f:
            for ex in examples:
                pred = generate_prediction(method, ex["prefix_ids"])
                item = {
                    "prefix": ex["prefix"],
                    "reference": ex["reference"],
                    "prediction": pred
                }
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        print("[SAVED]", save_path)

print("\n✅ Done. JSONL files are in:", OUTDIR)
