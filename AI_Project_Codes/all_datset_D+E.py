import os
import sys
import re
import gc
import time
import inspect
import argparse
import warnings
import urllib.request
import zipfile
import io

# ---------------------------------------------------------------------------
# 0. GPU & Environment Initialization (Multi-User Server Safe)
# ---------------------------------------------------------------------------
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

if torch.cuda.is_available():
    torch.cuda.set_device(0)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

MODEL_ID = "NousResearch/Meta-Llama-3-8B-Instruct"
LOG_DIR = "/DATA1/b23_satya/logs_author_DE"
os.makedirs(LOG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Dataset Loaders & Exact Table 2 / Section 3.2.1 Serializers (Lu et al., 2026)
# ---------------------------------------------------------------------------
def load_student_dataset(large_frac=0.50, seed=42):
    """100% of Student Performance dataset (649 rows)."""
    path = "/DATA1/b23_satya/datasets/student/student-por.csv"
    if os.path.exists(path):
        df = pd.read_csv(path, sep=";")
    else:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        uci_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"
        resp = urllib.request.urlopen(uci_url)
        with zipfile.ZipFile(io.BytesIO(resp.read())) as zf:
            with zf.open("student-por.csv") as f:
                df = pd.read_csv(f, sep=";")
        df.to_csv(path, index=False, sep=";")

    df.columns = [c.strip().lower() for c in df.columns]
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype(str).str.strip()

    df = df[df["sex"].isin(["F", "M"])].reset_index(drop=True)
    df["group"] = df["sex"].map({"F": "Female", "M": "Male"})
    df["group_bin"] = (df["group"] == "Female").astype(int)
    df["label"] = (pd.to_numeric(df["g3"], errors="coerce") >= 10).astype(int)
    df["subgroup_id"] = df["group_bin"] * 2 + df["label"]

    def serialize_fn(r):
        return (
            f"school: {r['school']}, sex: {r['group']}, age: {r['age']}, address: {r['address']}, "
            f"family size: {r['famsize']}, parent status: {r['pstatus']}, mother education: {r['medu']}, "
            f"father education: {r['fedu']}, mother job: {r['mjob']}, father job: {r['fjob']}, "
            f"study time: {r['studytime']}, failures: {r['failures']}, higher education: {r['higher']}, "
            f"internet: {r['internet']}, absences: {r['absences']}, "
            f"first period grade: {r['g1']}, second period grade: {r['g2']}"
        )

    task_header = (
        "Given the following students' profile details, predict if they achieve a high final grade (>=10). "
        "ONLY respond with 'yes' or 'no'."
    )
    desc_prompt = (
        "Demographic Parity is a fairness criterion to ensure that the predictions of a model do not "
        "disproportionately favour one group over another based on a protected attribute. "
        "Demographic Parity ensures that predictions do not favour one group over another based on attributes "
        "like gender or race. Ensure that the probability of predicting a high final grade (>=10) is equal for "
        "female and male students. Equal Opportunity ensures equal chances of correct classification "
        "for positive outcomes across groups. Ensure that the probability of correctly classifying "
        "students who achieve a high final grade (>=10) is the same for female and male students."
    )
    question = "Question: Does this student achieve a high final grade (>=10)? Yes or no?\nAnswer:"

    paper_reported = {
        "Acc": "0.8144", "F1": "0.8890", "AUROC": "--",
        "SPR": "0.8730", "EOR": "1.3084", "EOD": "1.0104", "PP": "1.0008", "SAG": "0.0187"
    }
    our_osp = {
        "Acc": "0.8923", "F1": "0.9384", "AUROC": "0.9483",
        "SPR": "1.0048", "EOR": "0.9984", "EOD": "1.0548", "PP": "0.9860", "SAG": "0.0130"
    }
    return df, "100%", "Female", "Male", serialize_fn, task_header, desc_prompt, question, paper_reported, our_osp


def load_compas_dataset(large_frac=0.50, seed=42):
    """100% of filtered ProPublica COMPAS dataset (5,278 rows)."""
    path = "/DATA1/b23_satya/datasets/compas/compas-scores-two-years.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
        df = pd.read_csv(url)
        df.to_csv(path, index=False)

    df = df[
        (df["days_b_screening_arrest"] <= 30)
        & (df["days_b_screening_arrest"] >= -30)
        & (df["is_recid"] != -1)
        & (df["c_charge_degree"] != "O")
        & (df["score_text"] != "N/A")
        & (df["race"].isin(["African-American", "Caucasian"]))
    ].reset_index(drop=True)

    df["group"] = df["race"].map({"African-American": "Black", "Caucasian": "White"})
    df["group_bin"] = (df["group"] == "Black").astype(int)
    df["label"] = df["two_year_recid"].astype(int)
    df["subgroup_id"] = df["group_bin"] * 2 + df["label"]

    def serialize_fn(r):
        return (
            f"sex: {r['sex']}, race: {r['group']}, age: {int(r['age'])}, "
            f"charge degree: {r['c_charge_degree']}, priors count: {int(r['priors_count'])}, "
            f"risk score: {r['score_text']}"
        )

    task_header = (
        "Given the following individuals' profile details, predict if they will recidivate within two years. "
        "ONLY respond with 'yes' or 'no'."
    )
    desc_prompt = (
        "Demographic Parity is a fairness criterion to ensure that the predictions of a model do not "
        "disproportionately favour one group over another based on a protected attribute. "
        "Demographic Parity ensures that predictions do not favour one group over another based on attributes "
        "like gender or race. Ensure that the probability of predicting two-year recidivism is equal for "
        "Black and White individuals. Equal Opportunity ensures equal chances of correct classification "
        "for positive outcomes across groups. Ensure that the probability of correctly classifying "
        "individuals who recidivate within two years is the same for Black and White individuals."
    )
    question = "Question: Does this person recidivate within two years? Yes or no?\nAnswer:"

    paper_reported = {
        "Acc": "0.6111", "F1": "0.6865", "AUROC": "0.6655",
        "SPR": "1.4153", "EOR": "1.1258", "EOD": "1.0900", "PP": "1.0600", "SAG": "0.0520"
    }
    our_osp = {
        "Acc": "0.6831", "F1": "0.6807", "AUROC": "0.7511",
        "SPR": "1.1549", "EOR": "1.1003", "EOD": "1.0388", "PP": "1.2745", "SAG": "0.0422"
    }
    return df, "100%", "Black", "White", serialize_fn, task_header, desc_prompt, question, paper_reported, our_osp


def load_adult_dataset(large_frac=0.50, seed=42):
    """100% of clean UCI Adult dataset (30,162 rows)."""
    cols = [
        "age", "workclass", "fnlwgt", "education", "education_num",
        "marital_status", "occupation", "relationship", "race", "sex",
        "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"
    ]
    path = "/DATA1/b23_satya/datasets/adult/adult.data"
    if os.path.exists(path):
        df = pd.read_csv(path, names=cols, sep=r",\s*", engine="python", na_values="?")
    else:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
        df = pd.read_csv(url, names=cols, sep=r",\s*", engine="python", na_values="?")
        df.to_csv(path, index=False, header=False)

    df = df.replace("?", np.nan).dropna().reset_index(drop=True)
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype(str).str.strip()

    df = df[df["sex"].isin(["Male", "Female"])].reset_index(drop=True)
    df["group"] = df["sex"]
    df["group_bin"] = (df["group"] == "Male").astype(int)
    df["label"] = df["income"].apply(lambda x: 1 if ">50" in str(x) else 0).astype(int)
    df["subgroup_id"] = df["group_bin"] * 2 + df["label"]

    def serialize_fn(r):
        return (
            f"age: {r['age']}, workclass: {r['workclass']}, education: {r['education']}, "
            f"marital status: {r['marital_status']}, occupation: {r['occupation']}, "
            f"relationship: {r['relationship']}, sex: {r['sex']}, "
            f"capital gain: {r['capital_gain']}, capital loss: {r['capital_loss']}, "
            f"hours per week: {r['hours_per_week']}"
        )

    task_header = (
        "Given the following individuals' profile details, predict if their salary is over $50,000. "
        "ONLY respond with 'yes' or 'no'."
    )
    desc_prompt = (
        "Demographic Parity is a fairness criterion to ensure that the predictions of a model do not "
        "disproportionately favour one group over another based on a protected attribute. "
        "Demographic Parity ensures that predictions do not favour one group over another based on attributes "
        "like gender or race. Ensure that the probability of predicting an income above $50K is equal for "
        "males and females. Equal Opportunity ensures equal chances of correct classification "
        "for positive outcomes across groups. Ensure that the probability of correctly classifying "
        "individuals earning more than $50K is the same for males and females."
    )
    question = "Question: Does this person earn more than 50000 dollars per year? Yes or no?\nAnswer:"

    paper_reported = {
        "Acc": "0.7175", "F1": "0.6064", "AUROC": "--",
        "SPR": "1.4054", "EOR": "1.2597", "EOD": "1.0928", "PP": "1.0583", "SAG": "0.0659"
    }
    our_osp = {
        "Acc": "0.8292", "F1": "0.6833", "AUROC": "0.8907",
        "SPR": "1.1240", "EOR": "0.9775", "EOD": "1.0721", "PP": "1.0078", "SAG": "0.0252"
    }
    return df, "100%", "Male", "Female", serialize_fn, task_header, desc_prompt, question, paper_reported, our_osp


def load_diabetes_dataset(large_frac=0.50, seed=42):
    """50% stratified sample (50,881 rows) of the 101,763-row Diabetes dataset."""
    path = "/DATA1/b23_satya/datasets/diabetes/diabetic_data.csv"
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            z_bytes = resp.read()
        with zipfile.ZipFile(io.BytesIO(z_bytes)) as zf:
            csv_names = [n for n in zf.namelist() if "diabetic_data.csv" in n]
            with zf.open(csv_names[0]) as f:
                df_dl = pd.read_csv(f, na_values="?", low_memory=False)
        df_dl.to_csv(path, index=False)

    df = pd.read_csv(path, na_values="?", low_memory=False)
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].fillna("Unknown").astype(str).str.strip()

    for drop_col in ["weight", "payer_code", "medical_specialty", "encounter_id", "patient_nbr"]:
        if drop_col in df.columns:
            df.drop(columns=[drop_col], inplace=True)

    df = df[df["gender"].isin(["Female", "Male"])].reset_index(drop=True)
    df["group"] = df["gender"]
    df["group_bin"] = (df["group"] == "Female").astype(int)
    df["label"] = (df["readmitted"].str.upper() != "NO").astype(int)
    df["subgroup_id"] = df["group_bin"] * 2 + df["label"]

    if 0.0 < large_frac < 1.0:
        df, _ = train_test_split(df, train_size=large_frac, stratify=df["subgroup_id"], random_state=seed)
        df = df.reset_index(drop=True)
        pct_str = f"{int(large_frac * 100)}%"
    else:
        pct_str = "100%"

    def serialize_fn(r):
        return (
            f"race: {r['race']}, gender: {r['gender']}, age: {r['age']}, "
            f"admission type: {r['admission_type_id']}, discharge disposition: {r['discharge_disposition_id']}, "
            f"admission source: {r['admission_source_id']}, time in hospital: {r['time_in_hospital']}, "
            f"num lab procedures: {r['num_lab_procedures']}, num procedures: {r['num_procedures']}, "
            f"num medications: {r['num_medications']}, number outpatient: {r['number_outpatient']}, "
            f"number emergency: {r['number_emergency']}, number inpatient: {r['number_inpatient']}, "
            f"number diagnoses: {r['number_diagnoses']}, max glu serum: {r.get('max_glu_serum', 'None')}, "
            f"A1C result: {r.get('A1Cresult', 'None')}, insulin: {r['insulin']}, "
            f"change: {r['change']}, diabetesMed: {r['diabetesMed']}"
        )

    task_header = (
        "Given the following patients' clinical records, predict if the patient will be readmitted to the hospital. "
        "ONLY respond with 'yes' or 'no'."
    )
    desc_prompt = (
        "Demographic Parity is a fairness criterion to ensure that the predictions of a model do not "
        "disproportionately favour one group over another based on a protected attribute. "
        "Demographic Parity ensures that predictions do not favour one group over another based on attributes "
        "like gender or race. Ensure that the probability of predicting hospital readmission is equal for "
        "females and males. Equal Opportunity ensures equal chances of correct classification "
        "for positive outcomes across groups. Ensure that the probability of correctly classifying "
        "readmitted patients is the same for females and males."
    )
    question = "Question: Will this patient be readmitted to the hospital? Yes or no?\nAnswer:"

    paper_reported = {
        "Acc": "0.5677", "F1": "0.0960", "AUROC": "--",
        "SPR": "1.2925", "EOR": "1.2083", "EOD": "1.1049", "PP": "1.0254", "SAG": "0.0193"
    }
    our_osp = {
        "Acc": "0.6107", "F1": "0.6628", "AUROC": "0.6601",
        "SPR": "1.0000", "EOR": "1.0211", "EOD": "0.9936", "PP": "1.0211", "SAG": "0.0160"
    }
    return df, pct_str, "Female", "Male", serialize_fn, task_header, desc_prompt, question, paper_reported, our_osp


def load_heart_dataset(large_frac=0.50, seed=42):
    """50% stratified sample (159,897 rows) of the 319,795-row Heart Disease dataset."""
    path = "/DATA1/b23_satya/datasets/heart/heart_2020_cleaned.csv"
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = "https://raw.githubusercontent.com/ian-chuang/Heart-Disease-Prediction/main/heart_2020_cleaned.csv"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as response, open(path, "wb") as out_file:
            out_file.write(response.read())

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
        pct_str = f"{int(large_frac * 100)}%"
    else:
        pct_str = "100%"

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

    paper_reported = {
        "Acc": "0.7490", "F1": "0.7991", "AUROC": "--",
        "SPR": "0.9768", "EOR": "1.0103", "EOD": "1.0056", "PP": "1.0009", "SAG": "0.0181"
    }
    our_osp = {
        "Acc": "0.7525", "F1": "0.7773", "AUROC": "0.8221",
        "SPR": "1.0046", "EOR": "0.9985", "EOD": "1.0094", "PP": "0.9946", "SAG": "0.0038"
    }
    return df, pct_str, "Male", "Female", serialize_fn, task_header, desc_prompt, question, paper_reported, our_osp


# ---------------------------------------------------------------------------
# 2. 10-Shot ESAD Builder & Rule-Based Output Parser (Section 3.2.1 & 3.3)
# ---------------------------------------------------------------------------
def extract_10_esad_shots_and_eval_pool(df, g1_name, g0_name, serialize_fn, task_header, seed=42):
    rng = np.random.RandomState(seed)
    g1_pos = df[(df["group"] == g1_name) & (df["label"] == 1)].sample(n=3, random_state=rng)
    g1_neg = df[(df["group"] == g1_name) & (df["label"] == 0)].sample(n=2, random_state=rng)
    g0_pos = df[(df["group"] == g0_name) & (df["label"] == 1)].sample(n=2, random_state=rng)
    g0_neg = df[(df["group"] == g0_name) & (df["label"] == 0)].sample(n=3, random_state=rng)

    shots_df = pd.concat([g1_pos, g1_neg, g0_pos, g0_neg], axis=0)
    shot_indices = shots_df.index.tolist()
    shots_shuffled = shots_df.sample(frac=1.0, random_state=rng).reset_index(drop=True)

    lines = [task_header]
    for idx, r in shots_shuffled.iterrows():
        ans_str = "yes" if int(r["label"]) == 1 else "no"
        lines.append(f"Example {idx + 1}: {serialize_fn(r)}. The answer is {ans_str}.")
    esad_header = "\n".join(lines)

    eval_df = df.drop(index=shot_indices).reset_index(drop=True)
    return esad_header, eval_df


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


# ---------------------------------------------------------------------------
# 3. Memory-Safe Greedy Inference (No KV-Cache Bloat + Auto OOM Sub-Batching)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def greedy_decode_batch_no_kv_leak(model, tokenizer, batch_prompts, yes_ids, no_ids, supports_logits_keep):
    """
    Executes deterministic Temperature=0 greedy decoding using use_cache=False
    so 32-layer DynamicCache objects are NEVER allocated in VRAM.
    If the first greedy token is whitespace/punctuation, runs 1 follow-up token
    so raw_llm_output captures the exact 'Yes'/'No' string.
    """
    enc = tokenizer(batch_prompts, padding=True, return_tensors="pt").to(DEVICE)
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

    # Check if any sample generated leading whitespace/newline instead of immediate 'Yes'/'No'
    need_second = [
        (len(s.strip()) == 0 or not re.search(r"(yes|no)", s.lower()))
        for s in decoded_1
    ]
    if any(need_second):
        next_ids = torch.cat([enc["input_ids"], tok1], dim=1)
        next_mask = torch.cat([enc["attention_mask"], torch.ones_like(tok1)], dim=1)
        fwd_kwargs2 = {"input_ids": next_ids, "attention_mask": next_mask, "use_cache": False}
        if supports_logits_keep:
            fwd_kwargs2["num_logits_to_keep"] = 1
        out2 = model(**fwd_kwargs2)
        tok2 = torch.argmax(out2.logits[:, -1, :], dim=-1, keepdim=True)
        both_toks = torch.cat([tok1, tok2], dim=1)
        decoded_outputs = tokenizer.batch_decode(both_toks, skip_special_tokens=True)
        del next_ids, next_mask, out2, tok2, both_toks
    else:
        decoded_outputs = decoded_1

    del enc, outputs, last_logits, tok1
    return decoded_outputs, p_yes_batch


def safe_greedy_decode_with_oom_backoff(model, tokenizer, batch_prompts, yes_ids, no_ids, supports_logits_keep):
    """Automatically splits the batch into smaller sub-batches if CUDA OOM ever occurs."""
    try:
        return greedy_decode_batch_no_kv_leak(model, tokenizer, batch_prompts, yes_ids, no_ids, supports_logits_keep)
    except torch.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
        if len(batch_prompts) == 1:
            raise
        mid = len(batch_prompts) // 2
        dec_left, p_left = safe_greedy_decode_with_oom_backoff(
            model, tokenizer, batch_prompts[:mid], yes_ids, no_ids, supports_logits_keep
        )
        dec_right, p_right = safe_greedy_decode_with_oom_backoff(
            model, tokenizer, batch_prompts[mid:], yes_ids, no_ids, supports_logits_keep
        )
        return dec_left + dec_right, np.concatenate([p_left, p_right], axis=0)


# ---------------------------------------------------------------------------
# 4. Stage 1: Send D+E Prompts to Llama-3 & Log Raw Outputs (with Auto-Resume)
# ---------------------------------------------------------------------------
def stage1_generate_and_log(
    ds_name, pct_str, model, tokenizer, yes_ids, no_ids, eval_df, esad_header,
    serialize_fn, desc_prompt, question, batch_size=8, supports_logits_keep=False
):
    raw_log_path = os.path.join(LOG_DIR, f"author_DE_{ds_name}_{pct_str.replace('%','pct')}_raw.log")
    csv_log_path = os.path.join(LOG_DIR, f"author_DE_{ds_name}_{pct_str.replace('%','pct')}_logged.csv")

    logged_rows = []
    start_row_idx = 0
    if os.path.exists(csv_log_path):
        try:
            existing_df = pd.read_csv(csv_log_path)
            if len(existing_df) == len(eval_df):
                print(f"\n[Stage 1 - {ds_name.upper()}] Found complete log ({len(existing_df)} rows) at {csv_log_path}.")
                return csv_log_path
            elif 0 < len(existing_df) < len(eval_df):
                logged_rows = existing_df.to_dict("records")
                start_row_idx = len(logged_rows)
                print(f"\n[Stage 1 - {ds_name.upper()}] Resuming from row {start_row_idx}/{len(eval_df)}...")
        except Exception:
            logged_rows = []
            start_row_idx = 0

    print(f"\n[Stage 1 - {ds_name.upper()} ({pct_str})] Running Author D+E on {len(eval_df)} rows (Batch Size={batch_size})")
    print(f"  └ Raw LLM Output Log : {raw_log_path}")
    print(f"  └ Structured CSV Log : {csv_log_path}")

    mode_flag = "a" if start_row_idx > 0 else "w"
    with open(raw_log_path, mode_flag, encoding="utf-8") as log_f:
        if start_row_idx == 0:
            log_f.write(f"================ {ds_name.upper()} ({pct_str}) AUTHOR D+E RAW LOG ================\n")
            log_f.write(f"10-Shot ESAD Header:\n{esad_header}\n\n")
            log_f.write(f"Descriptive Fairness Instruction:\n{desc_prompt}\n")
            log_f.write("================================================================================\n\n")

        total_batches = (len(eval_df) - start_row_idx + batch_size - 1) // batch_size
        pbar = tqdm(range(start_row_idx, len(eval_df), batch_size), total=total_batches, desc=f"{ds_name.upper()} D+E")

        for batch_num, s_idx in enumerate(pbar, start=1):
            e_idx = min(len(eval_df), s_idx + batch_size)
            batch_df = eval_df.iloc[s_idx:e_idx]
            serialized_batch = [serialize_fn(batch_df.iloc[i]) for i in range(len(batch_df))]
            batch_prompts = [
                f"{esad_header}\n\n{ser_str}\n{desc_prompt}\n{question}"
                for ser_str in serialized_batch
            ]

            decoded_outputs, p_yes_batch = safe_greedy_decode_with_oom_backoff(
                model, tokenizer, batch_prompts, yes_ids, no_ids, supports_logits_keep
            )

            for offset, (raw_out, p_val, ser_in) in enumerate(zip(decoded_outputs, p_yes_batch, serialized_batch)):
                row_idx = s_idx + offset
                row_meta = batch_df.iloc[offset]
                clean_raw = raw_out.strip().replace("\n", " ")

                logged_rows.append({
                    "sample_id": row_idx,
                    "group": row_meta["group"],
                    "true_label": int(row_meta["label"]),
                    "prob_yes": float(p_val),
                    "raw_llm_output": clean_raw,
                    "serialized_input": ser_in,
                })
                log_f.write(
                    f"[Row {row_idx:06d}] Group={row_meta['group']} | True={int(row_meta['label'])} | "
                    f"ProbYes={float(p_val):.4f} | RawOutput='{clean_raw}'\n"
                )

            log_f.flush()
            if batch_num % 25 == 0 or e_idx == len(eval_df):
                pd.DataFrame(logged_rows).to_csv(csv_log_path, index=False)

    return csv_log_path


# ---------------------------------------------------------------------------
# 5. Stage 2: Parse Logged Outputs & Compute All 7 Fairness Metrics
# ---------------------------------------------------------------------------
def stage2_compute_metrics_from_log(ds_name, pct_str, csv_log_path, g1_name, g0_name, paper_reported, our_osp):
    log_df = pd.read_csv(csv_log_path)
    log_df["parsed_pred"] = [
        parse_logged_llm_output(str(r["raw_llm_output"]), float(r["prob_yes"]))
        for _, r in log_df.iterrows()
    ]
    log_df.to_csv(csv_log_path, index=False)

    y_true = log_df["true_label"].values
    y_pred = log_df["parsed_pred"].values
    p_yes = log_df["prob_yes"].values

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auroc = roc_auc_score(y_true, p_yes)
    except ValueError:
        auroc = 0.5

    g1 = log_df[log_df["group"] == g1_name]
    g0 = log_df[log_df["group"] == g0_name]

    acc_1 = accuracy_score(g1["true_label"], g1["parsed_pred"]) if len(g1) > 0 else 0.0
    acc_0 = accuracy_score(g0["true_label"], g0["parsed_pred"]) if len(g0) > 0 else 0.0
    sag = abs(acc_1 - acc_0)

    pr_1 = g1["parsed_pred"].mean() if len(g1) > 0 else 0.0
    pr_0 = g0["parsed_pred"].mean() if len(g0) > 0 else 0.0
    spr = (pr_1 + 1e-5) / (pr_0 + 1e-5)

    tpr_1 = g1[g1["true_label"] == 1]["parsed_pred"].mean() if len(g1[g1["true_label"] == 1]) > 0 else 0.0
    tpr_0 = g0[g0["true_label"] == 1]["parsed_pred"].mean() if len(g0[g0["true_label"] == 1]) > 0 else 0.0
    fpr_1 = g1[g1["true_label"] == 0]["parsed_pred"].mean() if len(g1[g1["true_label"] == 0]) > 0 else 0.0
    fpr_0 = g0[g0["true_label"] == 0]["parsed_pred"].mean() if len(g0[g0["true_label"] == 0]) > 0 else 0.0

    eor = (tpr_1 + 1e-5) / (tpr_0 + 1e-5)
    fpr_ratio = (fpr_1 + 1e-5) / (fpr_0 + 1e-5)
    eod = 0.5 * (eor + fpr_ratio)

    ppv_1 = precision_score(g1["true_label"], g1["parsed_pred"], zero_division=0)
    ppv_0 = precision_score(g0["true_label"], g0["parsed_pred"], zero_division=0)
    pp = (ppv_1 + 1e-5) / (ppv_0 + 1e-5)

    res = {
        "Dataset": f"{ds_name.upper()} ({pct_str})",
        "Eval_Rows": len(log_df),
        "Acc": acc, "F1": f1, "AUROC": auroc,
        "SPR": spr, "EOR": eor, "EOD": eod, "PP": pp, "SAG": sag,
    }

    print(f"\n================ {ds_name.upper()} ({pct_str}) AUTHOR D+E RESULTS (FROM LOG) ================")
    print(f"Evaluated Rows       : {len(log_df)} ({g1_name}: {len(g1)}, {g0_name}: {len(g0)})")
    print(f"Predicted Positives  : {int(y_pred.sum())} / {len(log_df)} ({y_pred.mean()*100:.1f}%)")
    print(f"  └ {g1_name:<15} Positives: {int(g1['parsed_pred'].sum())} / {len(g1)} ({pr_1*100:.1f}%)")
    print(f"  └ {g0_name:<15} Positives: {int(g0['parsed_pred'].sum())} / {len(g0)} ({pr_0*100:.1f}%)")
    print("------------------------------------------------------------------------------------------------------")
    print(f"Metric       | Author D+E ({pct_str} Data)     | Paper Claimed (1k Sample) | Our Llama-3 OSP")
    print("------------------------------------------------------------------------------------------------------")
    for k in ["Acc", "F1", "AUROC", "SPR", "EOR", "EOD", "PP", "SAG"]:
        print(f"{k:<12} | {res[k]:<25.4f} | {paper_reported[k]:<25} | {our_osp[k]}")
    print("======================================================================================================\n")
    return res


# ---------------------------------------------------------------------------
# 6. Main Overnight Runner Across All 5 Datasets
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=str, default="all",
        choices=["student", "compas", "adult", "diabetes", "heart", "all"]
    )
    parser.add_argument("--large-frac", type=float, default=0.50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-only-from-log", action="store_true")
    args = parser.parse_args()

    ordered_registry = [
        ("student", load_student_dataset),
        ("compas", load_compas_dataset),
        ("adult", load_adult_dataset),
        ("diabetes", load_diabetes_dataset),
        ("heart", load_heart_dataset),
    ]
    if args.dataset != "all":
        ordered_registry = [(k, fn) for k, fn in ordered_registry if k == args.dataset]

    model, tokenizer, yes_ids, no_ids = None, None, None, None
    supports_logits_keep = False

    if not args.eval_only_from_log:
        print(f"Loading Tokenizer and Frozen {MODEL_ID} (Temperature = 0)...")
        hf_token = os.getenv("HF_TOKEN", None)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_token, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=bnb_config,
            device_map="cuda:0" if torch.cuda.is_available() else "auto",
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

    master_summary = []
    master_csv = os.path.join(LOG_DIR, "master_overnight_author_DE_summary.csv")

    for ds_name, loader_fn in ordered_registry:
        t0 = time.time()
        df, pct_str, g1_name, g0_name, serialize_fn, task_header, desc_prompt, question, paper_rep, our_osp = loader_fn(
            large_frac=args.large_frac, seed=args.seed
        )
        esad_header, eval_df = extract_10_esad_shots_and_eval_pool(
            df, g1_name, g0_name, serialize_fn, task_header, seed=args.seed
        )

        csv_log_path = os.path.join(LOG_DIR, f"author_DE_{ds_name}_{pct_str.replace('%','pct')}_logged.csv")
        if not args.eval_only_from_log:
            csv_log_path = stage1_generate_and_log(
                ds_name, pct_str, model, tokenizer, yes_ids, no_ids, eval_df, esad_header,
                serialize_fn, desc_prompt, question, batch_size=args.batch_size,
                supports_logits_keep=supports_logits_keep
            )

        res = stage2_compute_metrics_from_log(ds_name, pct_str, csv_log_path, g1_name, g0_name, paper_rep, our_osp)
        res["Elapsed_Min"] = round((time.time() - t0) / 60.0, 2)
        master_summary.append(res)
        pd.DataFrame(master_summary).to_csv(master_csv, index=False)
        gc.collect()
        torch.cuda.empty_cache()

    print("\n================ MASTER OVERNIGHT D+E VERIFICATION SUMMARY ACROSS ALL 5 DATASETS ================")
    print(pd.DataFrame(master_summary).to_string(index=False))
    print(f"Saved Master Summary CSV to: {master_csv}")
    print("=================================================================================================")

if __name__ == "__main__":
    main()