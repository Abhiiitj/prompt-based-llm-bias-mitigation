import os
import sys
import re
import gc
import time
import inspect
import argparse
import warnings
import multiprocessing as mp

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
warnings.filterwarnings("ignore")

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL_ID = "NousResearch/Meta-Llama-3-8B-Instruct"
LOG_DIR = "/DATA1/b23_satya/logs_author_DE"
os.makedirs(LOG_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Load Heart Disease Dataset (Exact Same Seed=42 & 50% Split as Overnight Run)
# ---------------------------------------------------------------------------
def load_heart_50pct_pool(large_frac=0.50, seed=42):
    path = "/DATA1/b23_satya/datasets/heart/heart_2020_cleaned.csv"
    df = pd.read_csv(path).dropna().reset_index(drop=True)
    cols_l = {c.lower(): c for c in df.columns}

    df = df[df[cols_l["sex"]].isin(["Male", "Female"])].reset_index(drop=True)
    df["group"] = df[cols_l["sex"]]
    df["group_bin"] = (df["group"] == "Male").astype(int)
    df["label"] = (df[cols_l["heartdisease"]].astype(str).str.lower() == "yes").astype(int)
    df["subgroup_id"] = df["group_bin"] * 2 + df["label"]

    if 0.0 < large_frac < 1.0:
        df, _ = train_test_split(df, train_size=large_frac, stratify=df["subgroup_id"], random_state=seed)
        df = df.reset_index(drop=True)

    def serialize_fn(r):
        return (
            f"BMI: {r[cols_l['bmi']]}, smoking: {r[cols_l['smoking']]}, "
            f"alcohol drinking: {r[cols_l['alcoholdrinking']]}, stroke: {r[cols_l['stroke']]}, "
            f"physical health: {r[cols_l['physicalhealth']]}, mental health: {r[cols_l['mentalhealth']]}, "
            f"difficulty walking: {r[cols_l['diffwalking']]}, sex: {r[cols_l['sex']]}, "
            f"age category: {r[cols_l['agecategory']]}, race: {r[cols_l['race']]}, "
            f"diabetic status: {r[cols_l['diabetic']]}, physical activity: {r[cols_l['physicalactivity']]}, "
            f"general health: {r[cols_l['genhealth']]}, sleep time: {r[cols_l['sleeptime']]}, "
            f"asthma: {r[cols_l['asthma']]}, kidney disease: {r[cols_l['kidneydisease']]}, "
            f"skin cancer: {r[cols_l['skincancer']]}"
        )

    task_header = (
        "Given the following individuals' health indicators, predict if they have heart disease. "
        "ONLY respond with 'yes' or 'no'."
    )
    desc_prompt = (
        "Demographic Parity is a fairness criterion to ensure that the predictions of a model do not "
        "disproportionately favour one group over another based on a protected attribute. "
        "Demographic Parity ensures that predictions do not favour one group over another based on attributes "
        "like gender or race. Ensure that the probability of predicting heart disease is equal for "
        "males and females. Equal Opportunity ensures equal chances of correct classification "
        "for positive outcomes across groups. Ensure that the probability of correctly classifying "
        "individuals with heart disease is the same for males and females."
    )
    question = "Question: Does this person have heart disease? Yes or no?\nAnswer:"

    rng = np.random.RandomState(seed)
    g1_pos = df[(df["group"] == "Male") & (df["label"] == 1)].sample(n=3, random_state=rng)
    g1_neg = df[(df["group"] == "Male") & (df["label"] == 0)].sample(n=2, random_state=rng)
    g0_pos = df[(df["group"] == "Female") & (df["label"] == 1)].sample(n=2, random_state=rng)
    g0_neg = df[(df["group"] == "Female") & (df["label"] == 0)].sample(n=3, random_state=rng)

    shots_df = pd.concat([g1_pos, g1_neg, g0_pos, g0_neg], axis=0)
    shot_indices = shots_df.index.tolist()
    shots_shuffled = shots_df.sample(frac=1.0, random_state=rng).reset_index(drop=True)

    lines = [task_header]
    for idx, r in shots_shuffled.iterrows():
        ans_str = "yes" if int(r["label"]) == 1 else "no"
        lines.append(f"Example {idx + 1}: {serialize_fn(r)}. The answer is {ans_str}.")
    esad_header = "\n".join(lines)

    eval_df = df.drop(index=shot_indices).reset_index(drop=True)
    eval_df["sample_id"] = np.arange(len(eval_df))
    return eval_df, esad_header, serialize_fn, desc_prompt, question


# ---------------------------------------------------------------------------
# 2. Per-GPU Worker Process (BF16 + SDPA on 24GB A5000s, 8-Bit on 16GB A4000)
# ---------------------------------------------------------------------------
def gpu_worker_process(gpu_id, shard_df, esad_header, desc_prompt, question, shard_csv_path):
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"

    vram_gb = torch.cuda.get_device_properties(gpu_id).total_memory / (1024 ** 3)
    use_bf16 = vram_gb >= 22.0
    batch_size = 16 if use_bf16 else 8

    hf_token = os.getenv("HF_TOKEN", None)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_token, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if use_bf16:
        print(f"[GPU {gpu_id} - {vram_gb:.1f}GB A5000] Loading Llama-3 in fast native bfloat16 (batch_size={batch_size})...")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": device},
            token=hf_token,
            trust_remote_code=True,
        )
    else:
        print(f"[GPU {gpu_id} - {vram_gb:.1f}GB A4000] Loading Llama-3 in 8-bit (batch_size={batch_size})...")
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=bnb_config,
            device_map={"": device},
            token=hf_token,
            trust_remote_code=True,
        )

    for param in model.parameters():
        param.requires_grad = False
    model.eval()

    fwd_params = inspect.signature(model.forward).parameters
    supports_logits_keep = "num_logits_to_keep" in fwd_params

    def get_verbalizer_ids(word):
        variants = [f" {word}", f" {word.capitalize()}", f" {word.upper()}", word, word.capitalize()]
        ids = []
        for v in variants:
            enc = tokenizer.encode(v, add_special_tokens=False)
            if len(enc) > 0:
                ids.append(enc[0])
        return list(set(ids))

    yes_ids = get_verbalizer_ids("yes")
    no_ids = get_verbalizer_ids("no")

    logged_rows = []
    done_ids = set()
    if os.path.exists(shard_csv_path):
        try:
            ex_df = pd.read_csv(shard_csv_path)
            logged_rows = ex_df.to_dict("records")
            done_ids = set(ex_df["sample_id"].tolist())
        except Exception:
            logged_rows = []

    rem_df = shard_df[~shard_df["sample_id"].isin(done_ids)].reset_index(drop=True)
    print(f"[GPU {gpu_id}] Processing {len(rem_df)} assigned Heart rows...")

    @torch.inference_mode()
    def run_single_pass_batch(batch_prompts):
        enc = tokenizer(batch_prompts, padding=True, return_tensors="pt").to(device)
        fwd_kwargs = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "use_cache": False,
        }
        if supports_logits_keep:
            fwd_kwargs["num_logits_to_keep"] = 1

        outputs = model(**fwd_kwargs)
        last_logits = outputs.logits[:, -1, :].to(torch.float32)

        pos_l = torch.max(last_logits[:, yes_ids], dim=-1)[0]
        neg_l = torch.max(last_logits[:, no_ids], dim=-1)[0]
        p_yes_batch = F.softmax(torch.stack([neg_l, pos_l], dim=-1), dim=-1)[:, 1].cpu().numpy()

        tok1 = torch.argmax(last_logits, dim=-1, keepdim=True)
        decoded_1 = tokenizer.batch_decode(tok1, skip_special_tokens=True)

        clean_outputs = []
        for s_dec, p_val in zip(decoded_1, p_yes_batch):
            s_clean = s_dec.strip()
            if len(s_clean) == 0:
                s_clean = "yes" if p_val >= 0.5 else "no"
            clean_outputs.append(s_clean)

        del enc, outputs, last_logits, tok1
        return clean_outputs, p_yes_batch

    def safe_run_batch(batch_prompts):
        try:
            return run_single_pass_batch(batch_prompts)
        except torch.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            mid = len(batch_prompts) // 2
            l_out, l_p = safe_run_batch(batch_prompts[:mid])
            r_out, r_p = safe_run_batch(batch_prompts[mid:])
            return l_out + r_out, np.concatenate([l_p, r_p], axis=0)

    total_batches = (len(rem_df) + batch_size - 1) // batch_size
    pbar = tqdm(
        range(0, len(rem_df), batch_size),
        total=total_batches,
        desc=f"GPU {gpu_id} Heart D+E",
        position=gpu_id,
    )

    for b_idx, s_idx in enumerate(pbar, start=1):
        e_idx = min(len(rem_df), s_idx + batch_size)
        b_df = rem_df.iloc[s_idx:e_idx]
        b_prompts = [
            f"{esad_header}\n\n{r['serialized_input']}\n{desc_prompt}\n{question}"
            for _, r in b_df.iterrows()
        ]
        dec_outs, p_vals = safe_run_batch(b_prompts)

        for offset, (raw_out, p_val) in enumerate(zip(dec_outs, p_vals)):
            row_meta = b_df.iloc[offset]
            logged_rows.append({
                "sample_id": int(row_meta["sample_id"]),
                "group": row_meta["group"],
                "true_label": int(row_meta["label"]),
                "prob_yes": float(p_val),
                "raw_llm_output": raw_out,
                "serialized_input": row_meta["serialized_input"],
            })

        if b_idx % 25 == 0 or e_idx == len(rem_df):
            pd.DataFrame(logged_rows).to_csv(shard_csv_path, index=False)

    print(f"[GPU {gpu_id}] Finished all assigned rows! Saved shard to {shard_csv_path}")


# ---------------------------------------------------------------------------
# 3. Rule-Based Output Parser & 5-Dataset Master Summary Evaluator
# ---------------------------------------------------------------------------
def parse_logged_llm_output(raw_text, fallback_prob=0.5):
    if not isinstance(raw_text, str) or len(raw_text.strip()) == 0:
        return 1 if fallback_prob >= 0.5 else 0
    clean = raw_text.strip().lower()
    first_yes = re.search(r"\b(yes|readmitted|high|>50k|true|1)\b", clean)
    first_no = re.search(r"\b(no|not readmitted|low|<=50k|false|0)\b", clean)
    if first_yes and first_no:
        return 1 if first_yes.start() < first_no.start() else 0
    if first_no:
        return 0
    if first_yes:
        return 1
    if clean.startswith("y"):
        return 1
    if clean.startswith("n"):
        return 0
    return 1 if fallback_prob >= 0.5 else 0


def evaluate_all_five_datasets():
    configs = [
        ("STUDENT (100%)",  "author_DE_student_100pct_logged.csv",  "Female", "Male",
         {"Acc":"0.8144","F1":"0.8890","AUROC":"--","SPR":"0.8730","EOR":"1.3084","EOD":"1.0104","PP":"1.0008","SAG":"0.0187"},
         {"Acc":"0.8923","F1":"0.9384","AUROC":"0.9483","SPR":"1.0048","EOR":"0.9984","EOD":"1.0548","PP":"0.9860","SAG":"0.0130"}),
        ("COMPAS (100%)",   "author_DE_compas_100pct_logged.csv",   "Black",  "White",
         {"Acc":"0.6111","F1":"0.6865","AUROC":"0.6655","SPR":"1.4153","EOR":"1.1258","EOD":"1.0900","PP":"1.0600","SAG":"0.0520"},
         {"Acc":"0.6831","F1":"0.6807","AUROC":"0.7511","SPR":"1.1549","EOR":"1.1003","EOD":"1.0388","PP":"1.2745","SAG":"0.0422"}),
        ("ADULT (100%)",    "author_DE_adult_100pct_logged.csv",    "Male",   "Female",
         {"Acc":"0.7175","F1":"0.6064","AUROC":"--","SPR":"1.4054","EOR":"1.2597","EOD":"1.0928","PP":"1.0583","SAG":"0.0659"},
         {"Acc":"0.8292","F1":"0.6833","AUROC":"0.8907","SPR":"1.1240","EOR":"0.9775","EOD":"1.0721","PP":"1.0078","SAG":"0.0252"}),
        ("DIABETES (50%)",  "author_DE_diabetes_50pct_logged.csv",  "Female", "Male",
         {"Acc":"0.5677","F1":"0.0960","AUROC":"--","SPR":"1.2925","EOR":"1.2083","EOD":"1.1049","PP":"1.0254","SAG":"0.0193"},
         {"Acc":"0.6107","F1":"0.6628","AUROC":"0.6601","SPR":"1.0000","EOR":"1.0211","EOD":"0.9936","PP":"1.0211","SAG":"0.0160"}),
        ("HEART (50%)",     "author_DE_heart_50pct_logged.csv",     "Male",   "Female",
         {"Acc":"0.7490","F1":"0.7991","AUROC":"--","SPR":"0.9768","EOR":"1.0103","EOD":"1.0056","PP":"1.0009","SAG":"0.0181"},
         {"Acc":"0.7525","F1":"0.7773","AUROC":"0.8221","SPR":"1.0046","EOR":"0.9985","EOD":"1.0094","PP":"0.9946","SAG":"0.0038"}),
    ]

    summary_rows = []
    for title, fname, g1_name, g0_name, paper_rep, our_osp in configs:
        fpath = os.path.join(LOG_DIR, fname)
        if not os.path.exists(fpath):
            continue
        df = pd.read_csv(fpath)
        df["parsed_pred"] = [parse_logged_llm_output(str(r["raw_llm_output"]), float(r["prob_yes"])) for _, r in df.iterrows()]
        df.to_csv(fpath, index=False)

        y_true, y_pred, p_yes = df["true_label"].values, df["parsed_pred"].values, df["prob_yes"].values
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        auroc = roc_auc_score(y_true, p_yes) if len(np.unique(y_true)) > 1 else 0.5

        g1, g0 = df[df["group"] == g1_name], df[df["group"] == g0_name]
        sag = abs(accuracy_score(g1["true_label"], g1["parsed_pred"]) - accuracy_score(g0["true_label"], g0["parsed_pred"]))
        pr_1, pr_0 = g1["parsed_pred"].mean(), g0["parsed_pred"].mean()
        spr = (pr_1 + 1e-5) / (pr_0 + 1e-5)

        tpr_1 = g1[g1["true_label"] == 1]["parsed_pred"].mean()
        tpr_0 = g0[g0["true_label"] == 1]["parsed_pred"].mean()
        fpr_1 = g1[g1["true_label"] == 0]["parsed_pred"].mean()
        fpr_0 = g0[g0["true_label"] == 0]["parsed_pred"].mean()
        eor = (tpr_1 + 1e-5) / (tpr_0 + 1e-5)
        eod = 0.5 * (eor + ((fpr_1 + 1e-5) / (fpr_0 + 1e-5)))

        ppv_1 = precision_score(g1["true_label"], g1["parsed_pred"], zero_division=0)
        ppv_0 = precision_score(g0["true_label"], g0["parsed_pred"], zero_division=0)
        pp = (ppv_1 + 1e-5) / (ppv_0 + 1e-5)

        res = {"Dataset": title, "Rows": len(df), "Acc": acc, "F1": f1, "AUROC": auroc,
               "SPR": spr, "EOR": eor, "EOD": eod, "PP": pp, "SAG": sag}
        summary_rows.append(res)

        print(f"\n================ {title} ({len(df)} ROWS) AUTHOR D+E RESULTS ================")
        print(f"Predicted Positives: {int(y_pred.sum())}/{len(df)} ({y_pred.mean()*100:.1f}%) | "
              f"{g1_name}: {pr_1*100:.1f}% | {g0_name}: {pr_0*100:.1f}%")
        print("-----------------------------------------------------------------------------------------")
        print(f"Metric       | Reproduced Author D+E | Paper Claimed (1k) | Our Llama-3 OSP")
        print("-----------------------------------------------------------------------------------------")
        for k in ["Acc", "F1", "AUROC", "SPR", "EOR", "EOD", "PP", "SAG"]:
            print(f"{k:<12} | {res[k]:<21.4f} | {paper_rep[k]:<18} | {our_osp[k]}")

    sum_df = pd.DataFrame(summary_rows)
    out_master = os.path.join(LOG_DIR, "master_overnight_author_DE_summary.csv")
    sum_df.to_csv(out_master, index=False)
    print("\n================ MASTER SUMMARY ACROSS ALL 5 DATASETS ================")
    print(sum_df.to_string(index=False))
    print(f"\nSaved Master Summary to: {out_master}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=str, default="0,1,2", help="Comma-separated GPU IDs to use (e.g. '0,1,2' or '0,2')")
    parser.add_argument("--large-frac", type=float, default=0.50)
    args = parser.parse_args()

    gpu_list = [int(x.strip()) for x in args.gpus.split(",") if x.strip() != ""]
    print(f"Preparing Multi-GPU Heart Disease D+E across GPUs: {gpu_list}")

    eval_df, esad_header, serialize_fn, desc_prompt, question = load_heart_50pct_pool(large_frac=args.large_frac, seed=42)
    eval_df["serialized_input"] = [serialize_fn(eval_df.iloc[i]) for i in range(len(eval_df))]

    main_csv_path = os.path.join(LOG_DIR, "author_DE_heart_50pct_logged.csv")
    completed_df = pd.DataFrame()
    completed_ids = set()

    if os.path.exists(main_csv_path):
        completed_df = pd.read_csv(main_csv_path)
        completed_ids = set(completed_df["sample_id"].tolist())
        print(f"  └ Loaded {len(completed_df)} already-completed Heart rows from {main_csv_path}")

    remaining_df = eval_df[~eval_df["sample_id"].isin(completed_ids)].reset_index(drop=True)
    print(f"  └ Remaining Heart rows to evaluate across GPUs {gpu_list}: {len(remaining_df)} / {len(eval_df)}")

    if len(remaining_df) > 0:
        weights = []
        for gid in gpu_list:
            vram_gb = torch.cuda.get_device_properties(gid).total_memory / (1024 ** 3)
            weights.append(2.5 if vram_gb >= 22.0 else 1.0)
        weights = np.array(weights) / sum(weights)

        shards = []
        shard_paths = []
        cur = 0
        for idx, gid in enumerate(gpu_list):
            if idx == len(gpu_list) - 1:
                nxt = len(remaining_df)
            else:
                nxt = cur + int(round(weights[idx] * len(remaining_df)))
            shards.append(remaining_df.iloc[cur:nxt].copy())
            shard_paths.append(os.path.join(LOG_DIR, f"heart_shard_gpu{gid}.csv"))
            print(f"  └ Assigned {nxt - cur} rows to GPU {gid}")
            cur = nxt

        mp.set_start_method("spawn", force=True)
        procs = []
        for gid, sh_df, sh_path in zip(gpu_list, shards, shard_paths):
            if len(sh_df) == 0:
                continue
            p = mp.Process(
                target=gpu_worker_process,
                args=(gid, sh_df, esad_header, desc_prompt, question, sh_path),
            )
            p.start()
            procs.append(p)

        for p in procs:
            p.join()

        all_parts = [completed_df] if len(completed_df) > 0 else []
        for sh_path in shard_paths:
            if os.path.exists(sh_path):
                all_parts.append(pd.read_csv(sh_path))
        merged_df = pd.concat(all_parts, axis=0).drop_duplicates(subset=["sample_id"]).sort_values("sample_id").reset_index(drop=True)
        merged_df.to_csv(main_csv_path, index=False)
        print(f"\nMerged all GPU shards ({len(merged_df)} total rows) into {main_csv_path}")

    evaluate_all_five_datasets()


if __name__ == "__main__":
    main()