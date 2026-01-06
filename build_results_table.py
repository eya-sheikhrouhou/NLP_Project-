import os, json, csv, glob

DIV_DIR = "eval_json_final"
COH_DIR = "eval_json_coh"
OUT_FILE = "final_results_table.csv"

rows = []

div_files = glob.glob(os.path.join(DIV_DIR, "*_diversity_mauve_gen_length_result.json"))

for div_path in div_files:
    with open(div_path, "r", encoding="utf-8") as f:
        data = json.load(f)[0]

    filename = os.path.basename(div_path)
    parts = filename.split("__")

    dataset = parts[0]
    model = parts[1]
    method = parts[2]

    diversity = data["diversity_dict"]["prediction_div_mean"]
    gen_len = data["gen_length_dict"]["gen_len_mean"]

    mauve = data["mauve_dict"].get("mauve_mean", "NA")

    coh_pattern = f"{dataset}__{model}__{method}*_coherence_result.json"
    coh_files = glob.glob(os.path.join(COH_DIR, coh_pattern))

    coherence = "NA"
    if coh_files:
        with open(coh_files[0], "r", encoding="utf-8") as f:
            coherence = json.load(f)[0]["coherence_mean"]

    rows.append({
        "Dataset": dataset,
        "Model": model,
        "Method": method,
        "Diversity": diversity,
        "MAUVE": mauve,
        "Gen_Length": gen_len,
        "Coherence": coherence
    })

with open(OUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["Dataset", "Model", "Method", "Diversity", "MAUVE", "Gen_Length", "Coherence"]
    )
    writer.writeheader()
    writer.writerows(rows)

print("✅ Tableau final corrigé :", OUT_FILE)
