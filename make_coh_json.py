import os, json, glob

IN_DIR = "eval_json"          # contient prefix/reference/prediction
OUT_DIR = "eval_json_coh"     # format attendu par compute_coherence.py
os.makedirs(OUT_DIR, exist_ok=True)

def convert(path_in):
    with open(path_in, "r", encoding="utf-8") as f:
        data = json.load(f)

    out = []
    for item in data:
        out.append({
            "prefix_text": item.get("prefix", ""),
            "generated_result": {"0": item.get("prediction", "")}
        })

    out_path = os.path.join(OUT_DIR, os.path.basename(path_in))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    return out_path, len(out)

if __name__ == "__main__":
    files = glob.glob(os.path.join(IN_DIR, "*.json"))
    if not files:
        print("❌ Aucun fichier .json trouvé dans", IN_DIR)
        raise SystemExit(1)

    for fp in files:
        outp, n = convert(fp)
        print(f"✅ COH {os.path.basename(fp)} -> {os.path.basename(outp)} ({n} examples)")
