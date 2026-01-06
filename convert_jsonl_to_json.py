import os, json, glob

IN_DIR = "eval_jsonl"
OUT_DIR = "eval_json"
os.makedirs(OUT_DIR, exist_ok=True)

def convert_one(jsonl_path):
    data = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    out_path = os.path.join(OUT_DIR, os.path.basename(jsonl_path).replace(".jsonl", ".json"))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return out_path, len(data)

if __name__ == "__main__":
    files = glob.glob(os.path.join(IN_DIR, "*.jsonl"))
    if not files:
        print("❌ No .jsonl files found in", IN_DIR)
        raise SystemExit(1)

    for fp in files:
        out_path, n = convert_one(fp)
        print(f"✅ {os.path.basename(fp)}  ->  {os.path.basename(out_path)}  ({n} examples)")
