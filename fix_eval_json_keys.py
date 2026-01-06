import os, json, glob

IN_DIR = "eval_json"
OUT_DIR = "eval_json_fixed"
os.makedirs(OUT_DIR, exist_ok=True)

def fix_one(path_in):
    with open(path_in, "r", encoding="utf-8") as f:
        data = json.load(f)

    fixed = []
    for item in data:
        fixed.append({
            # champs attendus par les scripts du prof
            "reference_text": item.get("reference", ""),
            "prediction_text": item.get("prediction", ""),
            # on garde aussi le prompt (utile pour coherence si besoin)
            "prompt_text": item.get("prefix", "")
        })

    out_path = os.path.join(OUT_DIR, os.path.basename(path_in))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(fixed, f, indent=2, ensure_ascii=False)

    return out_path, len(fixed)

if __name__ == "__main__":
    files = glob.glob(os.path.join(IN_DIR, "*.json"))
    if not files:
        print("❌ Aucun fichier .json trouvé dans", IN_DIR)
        raise SystemExit(1)

    for fp in files:
        out, n = fix_one(fp)
        print(f"✅ FIXED {os.path.basename(fp)} -> {os.path.basename(out)} ({n} examples)")
