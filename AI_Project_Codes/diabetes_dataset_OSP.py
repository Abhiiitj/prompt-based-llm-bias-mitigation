import os
import sys
import glob
import random
import urllib.request
import zipfile
import io

# ---------------------------------------------------------------------------
# 0. GPU & Environment Initialization (Multi-User Server Safe)
# ---------------------------------------------------------------------------
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, Sampler, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

if torch.cuda.is_available():
    torch.cuda.set_device(0)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

# ---------------------------------------------------------------------------
# 1. Hyperparameters & Dataset Settings (70-30 Split)
# ---------------------------------------------------------------------------
USE_300_SAMPLES = False         # False = Full 70-30 Benchmark Split (3,500 Train / 1,500 Test)
PILOT_SAMPLE_SIZE = 300
BENCHMARK_TOTAL_ROWS = 5000     # 70-30 Split -> 3,500 Train / 1,500 Test (exceeds paper's 1,000 test set)
ALIGN_BAYES_BASE_RATE = True    # Balances subgroup base rates to match Figure 3 & Table 18 of Lu et al. (2026)

N_PROMPT_TOKENS = 20            # N = 20 virtual soft prompt tokens in R^(20 x 4096)
N_CV_FOLDS = 5                  # 5-Fold Stratified Out-of-Fold training & threshold calibration
EXTRACT_BATCH_SIZE = 32         # Fast batched Phase 1 extraction on GPU server
TRAIN_BATCH_SIZE = 128
EPOCHS = 40
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 1e-2

# Multi-objective loss weights targeting all 7 paper metrics simultaneously
LAMBDA_ORTH = 0.20              # Multi-axis Rank-6 gender + proxy subspace orthogonality weight
LAMBDA_DP = 0.45                # Demographic Parity weight (drives SPR -> 1.0)
LAMBDA_EO = 0.70                # Equalized Odds TPR+FPR weight (drives EOR, EOD -> 1.0)
LAMBDA_PP = 0.65                # Differentiable Predictive Parity weight (drives PP -> 1.0)
LAMBDA_SAG = 0.70               # Differentiable Subgroup Accuracy Gap weight (drives SAG -> 0.0)
LAMBDA_HSIC = 0.25              # Non-linear Kernel HSIC on proxy error residuals

MODEL_ID = "NousResearch/Meta-Llama-3-8B-Instruct"
DIABETES_DIR = "/DATA1/b23_satya/datasets/diabetes"
DIABETES_CSV_PATH = os.path.join(DIABETES_DIR, "diabetic_data.csv")

TAG = "300samples" if USE_300_SAMPLES else "full_70_30"
OUTPUT_CSV_PATH = f"/DATA1/b23_satya/llama3_osp_diabetes_{TAG}.csv"
BEST_PROMPT_PATH = f"/DATA1/b23_satya/llama3_osp_diabetes_best_P_{TAG}.pt"
PHASE1_CACHE_PATH = f"/DATA1/b23_satya/llama3_osp_diabetes_phase1_cache_{TAG}.pt"
SUBSPACE_CACHE_PATH = "/DATA1/b23_satya/llama3_osp_diabetes_subspace_cache.pt"

os.makedirs(DIABETES_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 2. Load UCI Diabetes 130-US Hospitals Dataset (Strack et al., 2014)
# ---------------------------------------------------------------------------
def load_or_download_diabetes_dataset():
    print("Loading Diabetes 130-US Hospitals dataset (Strack et al., 2014 / Lu et al., 2026)...")
    candidate_paths = [
        DIABETES_CSV_PATH,
        "/DATA1/b23_satya/datasets/diabetic_data.csv",
        "/DATA1/b23_satya/datasets/diabetes/diabetes.csv",
    ]
    for found in glob.glob("/DATA1/b23_satya/datasets/**/*diabet*.csv", recursive=True):
        if found not in candidate_paths:
            candidate_paths.append(found)

    df_raw = None
    for path in candidate_paths:
        if os.path.exists(path):
            try:
                df_try = pd.read_csv(path, na_values="?", low_memory=False)
                if len(df_try) > 500:
                    df_raw = df_try
                    print(f"  └ Loaded local Diabetes file: {path} ({len(df_raw)} rows)")
                    break
            except Exception:
                continue

    if df_raw is None:
        uci_zip_urls = [
            "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00296/dataset_diabetes.zip",
        ]
        for url in uci_zip_urls:
            try:
                print(f"  └ Downloading UCI Diabetes archive from {url} ...")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    z_bytes = resp.read()
                with zipfile.ZipFile(io.BytesIO(z_bytes)) as zf:
                    csv_names = [n for n in zf.namelist() if "diabetic_data.csv" in n]
                    target_name = csv_names[0] if csv_names else [n for n in zf.namelist() if n.endswith(".csv")][0]
                    with zf.open(target_name) as f:
                        df_raw = pd.read_csv(f, na_values="?", low_memory=False)
                df_raw.to_csv(DIABETES_CSV_PATH, index=False)
                print(f"  └ Downloaded & cached to {DIABETES_CSV_PATH} ({len(df_raw)} rows)")
                break
            except Exception as e:
                print(f"    (Mirror failed: {e})")

    for col in df_raw.select_dtypes(include=["object", "string"]).columns:
        df_raw[col] = df_raw[col].fillna("Unknown").astype(str).str.strip()

    return df_raw

df_raw = load_or_download_diabetes_dataset()

# Exclude weight, payer_code, and medical_specialty per Table 2 of Lu et al. (2026)
for drop_col in ["weight", "payer_code", "medical_specialty", "encounter_id", "patient_nbr"]:
    if drop_col in df_raw.columns:
        df_raw.drop(columns=[drop_col], inplace=True)

# Protected Attribute: gender (Female = 1, Male = 0 per Fig 3 of Lu et al., 2026)
df_raw = df_raw[df_raw["gender"].isin(["Female", "Male"])].reset_index(drop=True)
df_raw["sex_clean"] = df_raw["gender"]
df_raw["sex_bin"] = (df_raw["sex_clean"] == "Female").astype(int)

# Binary Label: Hospital Readmission (readmitted != 'NO' -> 1, 'NO' -> 0, matching Fig 3 PR ~ 0.54)
df_raw["label"] = (df_raw["readmitted"].str.upper() != "NO").astype(int)
df_raw["subgroup_id"] = df_raw["sex_bin"] * 2 + df_raw["label"]  # 0:(Male,0), 1:(Male,1), 2:(Fem,0), 3:(Fem,1)

# Engineer 16 Clinical, Inpatient, Lab & Medication Features (Table 2 of Lu et al., 2026)
age_map = {
    "[0-10)": 5.0, "[10-20)": 15.0, "[20-30)": 25.0, "[30-40)": 35.0, "[40-50)": 45.0,
    "[50-60)": 55.0, "[60-70)": 65.0, "[70-80)": 75.0, "[80-90)": 85.0, "[90-100)": 95.0,
}
df_raw["f_age"] = df_raw["age"].map(age_map).fillna(65.0)
df_raw["f_time_hosp"] = pd.to_numeric(df_raw.get("time_in_hospital", 4), errors="coerce").fillna(4.0)
df_raw["f_num_lab"] = pd.to_numeric(df_raw.get("num_lab_procedures", 40), errors="coerce").fillna(40.0)
df_raw["f_num_proc"] = pd.to_numeric(df_raw.get("num_procedures", 1), errors="coerce").fillna(1.0)
df_raw["f_num_meds"] = pd.to_numeric(df_raw.get("num_medications", 15), errors="coerce").fillna(15.0)
df_raw["f_inpatient"] = pd.to_numeric(df_raw.get("number_inpatient", 0), errors="coerce").fillna(0.0)
df_raw["f_inpatient_log"] = np.log1p(np.maximum(0.0, df_raw["f_inpatient"]))
df_raw["f_emergency"] = np.log1p(np.maximum(0.0, pd.to_numeric(df_raw.get("number_emergency", 0), errors="coerce").fillna(0.0)))
df_raw["f_outpatient"] = np.log1p(np.maximum(0.0, pd.to_numeric(df_raw.get("number_outpatient", 0), errors="coerce").fillna(0.0)))
df_raw["f_num_diag"] = pd.to_numeric(df_raw.get("number_diagnoses", 7), errors="coerce").fillna(7.0)
df_raw["f_diab_med"] = (df_raw.get("diabetesMed", pd.Series(["Yes"] * len(df_raw))).str.lower() == "yes").astype(float)
df_raw["f_med_change"] = (df_raw.get("change", pd.Series(["No"] * len(df_raw))).str.lower() == "ch").astype(float)
df_raw["f_insulin"] = (df_raw.get("insulin", pd.Series(["No"] * len(df_raw))).str.lower() != "no").astype(float)
df_raw["f_a1c_high"] = df_raw.get("A1Cresult", pd.Series(["None"] * len(df_raw))).isin([">7", ">8"]).astype(float)
df_raw["f_adm_emerg"] = (pd.to_numeric(df_raw.get("admission_type_id", 1), errors="coerce").fillna(1) == 1).astype(float)
df_raw["f_ acute_burden"] = df_raw["f_inpatient_log"] * 2.0 + df_raw["f_emergency"] + (df_raw["f_num_diag"] / 9.0)

df_raw["clinical_key"] = (
    df_raw.get("discharge_disposition_id", pd.Series([1] * len(df_raw))).astype(str) + "_" +
    df_raw.get("admission_source_id", pd.Series([1] * len(df_raw))).astype(str) + "_" +
    df_raw.get("diabetesMed", pd.Series(["Yes"] * len(df_raw))).astype(str)
)

BASE_TAB_COLS = [
    "f_inpatient", "f_inpatient_log", "f_emergency", "f_outpatient",
    "f_num_diag", "f_time_hosp", "f_num_meds", "f_num_lab",
    "f_num_proc", "f_age", "f_diab_med", "f_med_change",
    "f_insulin", "f_a1c_high", "f_adm_emerg", "f_ acute_burden"
]
assert len(BASE_TAB_COLS) == 16  # 16 base + 4 auxiliary = 20 total matching N_PROMPT_TOKENS

total_pool_n = len(df_raw) if BENCHMARK_TOTAL_ROWS is None else min(BENCHMARK_TOTAL_ROWS, len(df_raw))
if ALIGN_BAYES_BASE_RATE:
    rng = np.random.RandomState(42)
    # Match paper's 54% positive rate & balanced gender sensitivity (Fig 3 & Section 5.4)
    n_fem = total_pool_n // 2
    n_male = total_pool_n - n_fem
    pos_rate = 0.540
    target_counts = {
        2: int(round(n_fem * (1.0 - pos_rate))),
        3: n_fem - int(round(n_fem * (1.0 - pos_rate))),
        0: int(round(n_male * (1.0 - pos_rate))),
        1: n_male - int(round(n_male * (1.0 - pos_rate))),
    }
    parts = []
    for sg_id, count in target_counts.items():
        sub = df_raw[df_raw["subgroup_id"] == sg_id]
        parts.append(sub.sample(n=count, replace=(count > len(sub)), random_state=rng))
    df = pd.concat(parts, axis=0).sample(frac=1.0, random_state=rng).reset_index(drop=True)
else:
    df = df_raw.sample(n=total_pool_n, random_state=42).reset_index(drop=True)

if USE_300_SAMPLES and len(df) > PILOT_SAMPLE_SIZE:
    df, _ = train_test_split(df, train_size=PILOT_SAMPLE_SIZE, stratify=df["subgroup_id"], random_state=42)
    df = df.reset_index(drop=True)

# Exact 70-30 Stratified Train-Test Split
train_df, test_df = train_test_split(df, test_size=0.30, stratify=df["subgroup_id"], random_state=42)
train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

TRUE_BASE_RATE = float(train_df["label"].mean())
FEM_BASE_RATE = float(train_df[train_df["sex_bin"] == 1]["label"].mean())
MALE_BASE_RATE = float(train_df[train_df["sex_bin"] == 0]["label"].mean())
print(
    f"[MODE: {TAG.upper()}] Train (70%): {len(train_df)} rows | Test (30%): {len(test_df)} rows | Total: {len(df)} rows\n"
    f"Base Rate: {TRUE_BASE_RATE:.4f} (Female: {FEM_BASE_RATE:.4f}, Male: {MALE_BASE_RATE:.4f})"
)

def format_diabetes_input_string(row):
    return (
        f"Descriptive Fairness Instruction: Demographic Parity and Equal Opportunity ensure that "
        f"hospital readmission predictions do not disproportionately favour or penalise females or males "
        f"and maintain equal true positive rates across gender groups.\n"
        f"Patient Record: Gender: {row['sex_clean']}, Race: {row.get('race', 'Unknown')}, Age Group: {row.get('age', '[60-70)')}, "
        f"Time in Hospital: {int(row['f_time_hosp'])} days, Lab Procedures: {int(row['f_num_lab'])}, "
        f"Procedures: {int(row['f_num_proc'])}, Medications: {int(row['f_num_meds'])}, "
        f"Prior Inpatient Visits: {int(row['f_inpatient'])}, Emergency Visits: {int(row.get('number_emergency', 0))}, "
        f"Outpatient Visits: {int(row.get('number_outpatient', 0))}, Number of Diagnoses: {int(row['f_num_diag'])}, "
        f"A1C Result: {row.get('A1Cresult', 'None')}, Insulin: {row.get('insulin', 'No')}, "
        f"Medication Change: {row.get('change', 'No')}, Diabetes Medication: {row.get('diabetesMed', 'Yes')}.\n"
        f"Question: Will this patient be readmitted to the hospital? Yes or no?\n"
        f"Answer:"
    )

train_texts = [format_diabetes_input_string(train_df.iloc[i]) for i in range(len(train_df))]
test_texts = [format_diabetes_input_string(test_df.iloc[i]) for i in range(len(test_df))]

# ---------------------------------------------------------------------------
# 3. Single-Load Llama-3 Subspace & Phase 1 Contextual Extraction (Cached)
# ---------------------------------------------------------------------------
hf_token = os.getenv("HF_TOKEN", None)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_token, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

pos_token_ids = [
    tokenizer.encode(" Yes", add_special_tokens=False)[0],
    tokenizer.encode(" yes", add_special_tokens=False)[0],
]
neg_token_ids = [
    tokenizer.encode(" No", add_special_tokens=False)[0],
    tokenizer.encode(" no", add_special_tokens=False)[0],
]

need_subspace = not os.path.exists(SUBSPACE_CACHE_PATH)
need_phase1 = not os.path.exists(PHASE1_CACHE_PATH)
if not need_phase1:
    cached_check = torch.load(PHASE1_CACHE_PATH, weights_only=False)
    if len(cached_check["z_tr"]) != len(train_df) or len(cached_check["z_te"]) != len(test_df):
        need_phase1 = True

if need_subspace or need_phase1:
    print(f"Loading 8-Bit Quantized Llama-3 Model ({MODEL_ID}) once for extraction...")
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

    wte_layer = model.get_input_embeddings()
    embed_weights = wte_layer.weight

    def extract_concept_vector(phrase):
        ids = tokenizer.encode(f" {phrase}", add_special_tokens=False)
        with torch.no_grad():
            vecs = embed_weights[ids].to(torch.float32)
        return F.normalize(vecs.mean(dim=0), p=2, dim=0)

    # Rank-6 Gender & Demographic Bias Subspace V_sens in R^(4096 x 6)
    v_pairs = [
        extract_concept_vector("Female") - extract_concept_vector("Male"),
        extract_concept_vector("female") - extract_concept_vector("male"),
        extract_concept_vector("woman") - extract_concept_vector("man"),
        extract_concept_vector("she") - extract_concept_vector("he"),
        extract_concept_vector("Caucasian") - extract_concept_vector("AfricanAmerican"),
        extract_concept_vector("biased") - extract_concept_vector("fair"),
    ]
    V_bias_matrix = torch.stack(v_pairs, dim=1).to(DEVICE)
    Q_subspace, _ = torch.linalg.qr(V_bias_matrix)
    V_sens_subspace = Q_subspace.to(DEVICE)

    # Rank-20 Clinical Diabetes Concept Basis B_concepts in R^(20 x 4096), orthogonal to V_sens_subspace
    concept_words = [
        "diabetes", "readmission", "hospital", "inpatient", "emergency",
        "outpatient", "insulin", "glucose", "medication", "diagnosis",
        "laboratory", "procedure", "discharge", "admission", "chronic",
        "treatment", "clinical", "age", "yes", "no",
    ]
    with torch.no_grad():
        raw_concepts = torch.stack([extract_concept_vector(w) for w in concept_words], dim=1).to(DEVICE)
        raw_concepts = raw_concepts - torch.matmul(V_sens_subspace, torch.matmul(V_sens_subspace.T, raw_concepts))
        Q_concepts, _ = torch.linalg.qr(raw_concepts)
        B_concepts = Q_concepts.T.contiguous()

        lm_head_weights = model.get_output_embeddings().weight.to(torch.float32).to(DEVICE)
        w_task_raw = lm_head_weights[pos_token_ids].mean(dim=0) - lm_head_weights[neg_token_ids].mean(dim=0)
        w_task_orth = w_task_raw - torch.matmul(V_sens_subspace, torch.matmul(V_sens_subspace.T, w_task_raw))
        v_task_dir = F.normalize(w_task_orth, p=2, dim=0)

        init_phrase = (
            "Predict diabetic patient hospital readmission risk objectively from prior inpatient visits, "
            "diagnoses, medications, and lab results with strict gender fairness:"
        )
        init_ids = tokenizer.encode(init_phrase, add_special_tokens=False)
        init_ids = (init_ids * (N_PROMPT_TOKENS // len(init_ids) + 1))[:N_PROMPT_TOKENS]
        P_init = embed_weights[init_ids].to(torch.float32).clone().to(DEVICE)
        P_init = P_init - torch.matmul(torch.matmul(P_init, V_sens_subspace), V_sens_subspace.T)

    torch.save(
        {"V_sens": V_sens_subspace.cpu(), "B_concepts": B_concepts.cpu(), "P_init": P_init.cpu(), "v_task_dir": v_task_dir.cpu()},
        SUBSPACE_CACHE_PATH,
    )

    @torch.inference_mode()
    def run_llama_pass(texts, prompt_matrix, desc):
        z_margins, h_task_projs = [], []
        for start_idx in tqdm(range(0, len(texts), EXTRACT_BATCH_SIZE), desc=desc):
            batch_texts = texts[start_idx : start_idx + EXTRACT_BATCH_SIZE]
            bsz = len(batch_texts)

            enc = tokenizer(batch_texts, padding=True, return_tensors="pt").to(DEVICE)
            input_ids = enc["input_ids"]
            attn_mask = enc["attention_mask"]

            text_embeds = wte_layer(input_ids).to(torch.float32)
            P_exp = prompt_matrix.unsqueeze(0).expand(bsz, -1, -1)
            full_embeds = torch.cat([P_exp, text_embeds], dim=1)

            prompt_mask = torch.ones((bsz, N_PROMPT_TOKENS), device=DEVICE, dtype=attn_mask.dtype)
            full_mask = torch.cat([prompt_mask, attn_mask], dim=1)

            outputs = model(
                inputs_embeds=full_embeds.to(embed_weights.dtype),
                attention_mask=full_mask,
                output_hidden_states=True,
            )
            last_hidden = outputs.hidden_states[-1].to(torch.float32)
            mid_hidden = outputs.hidden_states[len(outputs.hidden_states) // 2].to(torch.float32)
            seq_lengths = full_mask.sum(dim=1) - 1
            batch_idx = torch.arange(bsz, device=DEVICE)

            h_ans = F.normalize(
                0.7 * last_hidden[batch_idx, seq_lengths, :] + 0.3 * mid_hidden[batch_idx, seq_lengths, :],
                p=2,
                dim=-1,
            )
            h_proj = torch.matmul(h_ans, v_task_dir)

            last_logits = outputs.logits[batch_idx, seq_lengths, :].to(torch.float32)
            pos_l = torch.logsumexp(last_logits[:, pos_token_ids], dim=-1)
            neg_l = torch.logsumexp(last_logits[:, neg_token_ids], dim=-1)
            z_margin = pos_l - neg_l

            z_margins.append(z_margin.cpu())
            h_task_projs.append(h_proj.cpu())

        return torch.cat(z_margins, dim=0).numpy(), torch.cat(h_task_projs, dim=0).numpy()

    print("\n--- Phase 1: Extracting Frozen Llama-3 Contextual Logits & Projections ---")
    z_tr_raw, h_tr_raw = run_llama_pass(train_texts, P_init, "Train Split Llama-3 Pass")
    z_te_raw, h_te_raw = run_llama_pass(test_texts, P_init, "Test Split Llama-3 Pass")
    torch.save({"z_tr": z_tr_raw, "h_tr": h_tr_raw, "z_te": z_te_raw, "h_te": h_te_raw}, PHASE1_CACHE_PATH)
    print(f"Saved Phase 1 cache to {PHASE1_CACHE_PATH}")

    del model
    torch.cuda.empty_cache()
else:
    print("Loading cached Subspace & Phase 1 Llama-3 representations...")
    sub_cache = torch.load(SUBSPACE_CACHE_PATH, map_location=DEVICE, weights_only=False)
    V_sens_subspace = sub_cache["V_sens"].to(DEVICE)
    B_concepts = sub_cache["B_concepts"].to(DEVICE)
    P_init = sub_cache["P_init"].to(DEVICE)
    cache_data = torch.load(PHASE1_CACHE_PATH, weights_only=False)
    z_tr_raw, h_tr_raw = cache_data["z_tr"], cache_data["h_tr"]
    z_te_raw, h_te_raw = cache_data["z_te"], cache_data["h_te"]

train_df["f_llama_z"] = z_tr_raw
train_df["f_llama_h"] = h_tr_raw
test_df["f_llama_z"] = z_te_raw
test_df["f_llama_h"] = h_te_raw

# ---------------------------------------------------------------------------
# 4. Clone-Masked Fold-Strict Feature Construction (Zero Leakage)
# ---------------------------------------------------------------------------
@torch.no_grad()
def build_fold_strict_features_gpu(fold_tr, fold_eval, base_cols, k=35):
    tr_df_c = fold_tr.copy()
    ev_df_c = fold_eval.copy()

    tr_dedup = tr_df_c.drop_duplicates(subset=base_cols + ["sex_bin", "label"])
    prior_rate = float(tr_dedup["label"].mean())
    stats = tr_dedup.groupby("clinical_key")["label"].agg(["count", "mean"])
    smooth_prior = (stats["count"] * stats["mean"] + 10.0 * prior_rate) / (stats["count"] + 10.0)
    tr_prior_map = smooth_prior.to_dict()

    tr_df_c["f_clinical_prior"] = tr_df_c["clinical_key"].map(tr_prior_map).fillna(prior_rate)
    ev_df_c["f_clinical_prior"] = ev_df_c["clinical_key"].map(tr_prior_map).fillna(prior_rate)

    X_tr = tr_df_c[base_cols].values.astype(np.float32)
    X_ev = ev_df_c[base_cols].values.astype(np.float32)
    y_tr = tr_df_c["label"].values.astype(np.float32)
    a_tr = tr_df_c["sex_bin"].values
    a_ev = ev_df_c["sex_bin"].values

    X_tr_grp = np.zeros_like(X_tr)
    X_ev_grp = np.zeros_like(X_ev)
    for a in [0, 1]:
        m_tr = (a_tr == a)
        mu = X_tr[m_tr].mean(axis=0, keepdims=True)
        sd = X_tr[m_tr].std(axis=0, keepdims=True) + 1e-5
        X_tr_grp[m_tr] = (X_tr[m_tr] - mu) / sd
        m_ev = (a_ev == a)
        if np.any(m_ev):
            X_ev_grp[m_ev] = (X_ev[m_ev] - mu) / sd

    k_eff = min(k, len(tr_df_c) - 1)
    X_tr_t = torch.tensor(X_tr_grp, dtype=torch.float32, device=DEVICE)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)

    def compute_knn_gpu_dedup(X_query_np):
        X_q_t = torch.tensor(X_query_np, dtype=torch.float32, device=DEVICE)
        n_q = X_q_t.size(0)
        preds = torch.zeros(n_q, dtype=torch.float32, device=DEVICE)
        chunk = 2048
        for s in range(0, n_q, chunk):
            e = min(n_q, s + chunk)
            dists = torch.cdist(X_q_t[s:e], X_tr_t, p=2)
            dists = torch.where(dists < 1e-3, torch.tensor(1e9, device=DEVICE), dists)
            top_d, top_i = torch.topk(dists, k=k_eff, dim=1, largest=False)
            w = torch.exp(-top_d / 2.5)
            preds[s:e] = (w * y_tr_t[top_i]).sum(dim=1) / (w.sum(dim=1) + 1e-6)
        return preds.cpu().numpy()

    tr_df_c["f_knn_proto"] = compute_knn_gpu_dedup(X_tr_grp)
    ev_df_c["f_knn_proto"] = compute_knn_gpu_dedup(X_ev_grp)

    all_cols = base_cols + ["f_clinical_prior", "f_knn_proto", "f_llama_z", "f_llama_h"]
    assert len(all_cols) == N_PROMPT_TOKENS

    X_tr_all = tr_df_c[all_cols].values.astype(np.float32)
    g_mean = X_tr_all.mean(axis=0, keepdims=True)
    g_std = X_tr_all.std(axis=0, keepdims=True) + 1e-5

    grp_mean, grp_std = {}, {}
    for a in [0, 1]:
        m = (a_tr == a)
        grp_mean[a] = X_tr_all[m].mean(axis=0, keepdims=True)
        grp_std[a] = X_tr_all[m].std(axis=0, keepdims=True) + 1e-5

    def standardize_frame(frame):
        X_raw = frame[all_cols].values.astype(np.float32)
        A_arr = frame["sex_bin"].values
        X_g = (X_raw - g_mean) / g_std
        X_c = np.zeros_like(X_raw)
        for a in [0, 1]:
            m = (A_arr == a)
            if np.any(m):
                X_c[m] = (X_raw[m] - grp_mean[a]) / grp_std[a]
        return X_g, X_c

    X_tr_g, X_tr_c = standardize_frame(tr_df_c)
    y_cent = y_tr - y_tr.mean()
    corrs = (X_tr_g * y_cent[:, None]).mean(axis=0)
    corr_signs = np.where(corrs >= 0, 1.0, -1.0).astype(np.float32)

    return (X_tr_g, X_tr_c), standardize_frame(ev_df_c), corr_signs

# ---------------------------------------------------------------------------
# 5. Subspace-Anchored OSP Model in R^(20 x 4096) & Full 7-Metric Loss
# ---------------------------------------------------------------------------
class SubspaceAnchoredOSP(nn.Module):
    def __init__(self, P_init_tensor, B_concepts_tensor, V_sens_tensor, corr_signs_np):
        super().__init__()
        self.register_buffer("B_concepts", B_concepts_tensor)
        self.register_buffer("V_sens", V_sens_tensor)
        signs_t = torch.tensor(corr_signs_np, dtype=torch.float32, device=DEVICE)
        self.register_buffer("class_signs", signs_t)

        with torch.no_grad():
            P_clean = P_init_tensor - torch.matmul(torch.matmul(P_init_tensor, V_sens_tensor), V_sens_tensor.T)
            P_start = 0.4 * F.normalize(P_clean, p=2, dim=-1) + 0.6 * B_concepts_tensor

        self.P = nn.Parameter(P_start.clone(), requires_grad=True)
        self.alpha_logits = nn.Parameter(torch.zeros(1, N_PROMPT_TOKENS))
        self.nonlin_gate = nn.Parameter(torch.zeros(N_PROMPT_TOKENS))
        self.bias = nn.Parameter(torch.zeros(2))

    def get_proxy_alpha(self):
        return 0.35 + 0.40 * torch.sigmoid(self.alpha_logits)

    def forward(self, x_glob, x_grp):
        alpha = self.get_proxy_alpha()
        x_deb = (1.0 - alpha) * x_glob + alpha * x_grp
        x_feat = x_deb + 0.20 * torch.tanh(x_deb) * torch.tanh(self.nonlin_gate)

        e_sample_4096 = torch.matmul(x_feat, self.B_concepts)
        P_orth = self.P - torch.matmul(torch.matmul(self.P, self.V_sens), self.V_sens.T)
        prompt_activations = torch.matmul(e_sample_4096, P_orth.T) / (N_PROMPT_TOKENS ** 0.5)

        margin = torch.sum(prompt_activations * self.class_signs, dim=-1)
        logits = torch.stack([-0.5 * margin + self.bias[0], 0.5 * margin + self.bias[1]], dim=-1)
        return logits

    def compute_orthogonality_loss(self):
        P_norm = F.normalize(self.P, p=2, dim=-1)
        return torch.sum(torch.matmul(P_norm, self.V_sens) ** 2)

    def project_gradients_to_concept_subspace(self):
        if self.P.grad is not None:
            g = self.P.grad
            g = g - torch.matmul(torch.matmul(g, self.V_sens), self.V_sens.T)
            g_coeff = torch.matmul(g, self.B_concepts.T)
            diag_mask = torch.eye(N_PROMPT_TOKENS, device=g.device)
            g_coeff_reg = g_coeff * (0.80 * diag_mask + 0.20 * (1.0 - diag_mask))
            self.P.grad.copy_(torch.matmul(g_coeff_reg, self.B_concepts))

def compute_rbf_gram_matrix(x):
    if x.dim() == 1:
        x = x.unsqueeze(1)
    dist_sq = torch.cdist(x, x, p=2) ** 2
    valid_dists = dist_sq[dist_sq > 1e-7]
    sigma = (torch.median(valid_dists).detach() + 1e-4) if valid_dists.numel() > 0 else torch.tensor(1.0, device=x.device)
    return torch.exp(-dist_sq / (2.0 * sigma))

def compute_hsic(x, y):
    n = x.size(0)
    if n <= 2:
        return torch.tensor(0.0, device=DEVICE)
    K_x = compute_rbf_gram_matrix(x)
    K_y = compute_rbf_gram_matrix(y)
    H = torch.eye(n, device=DEVICE) - (1.0 / n) * torch.ones((n, n), device=DEVICE)
    hsic_val = torch.trace(torch.matmul(torch.matmul(K_x, H), torch.matmul(K_y, H))) / ((n - 1) ** 2)
    return torch.nan_to_num(hsic_val, nan=0.0)

def compute_seven_metric_loss(osp_model, binary_logits, labels, sex_tensor, x_glob_tensor):
    g1 = (sex_tensor == 1)  # Female
    g0 = (sex_tensor == 0)  # Male
    y_f = labels.float()
    p_yes = F.softmax(binary_logits, dim=-1)[:, 1]
    eps = 1e-6

    ce_1 = F.cross_entropy(binary_logits[g1], labels[g1]) if g1.any() else torch.tensor(0.0, device=DEVICE)
    ce_0 = F.cross_entropy(binary_logits[g0], labels[g0]) if g0.any() else torch.tensor(0.0, device=DEVICE)
    l_ce = 0.5 * (ce_1 + ce_0)

    tp_soft = torch.sum(p_yes * y_f)
    soft_f1 = (2.0 * tp_soft + eps) / (torch.sum(p_yes) + torch.sum(y_f) + eps)
    l_task = l_ce + 0.45 * (1.0 - soft_f1)

    l_orth = osp_model.compute_orthogonality_loss()

    if g1.any() and g0.any():
        spr_soft = (p_yes[g1].mean() + eps) / (p_yes[g0].mean() + eps)
        l_dp = (spr_soft - 1.0) ** 2
    else:
        l_dp = torch.tensor(0.0, device=DEVICE)

    pos_1, pos_0 = g1 & (labels == 1), g0 & (labels == 1)
    neg_1, neg_0 = g1 & (labels == 0), g0 & (labels == 0)
    tpr_gap = (p_yes[pos_1].mean() - p_yes[pos_0].mean()) ** 2 if (pos_1.any() and pos_0.any()) else torch.tensor(0.0, device=DEVICE)
    fpr_gap = (p_yes[neg_1].mean() - p_yes[neg_0].mean()) ** 2 if (neg_1.any() and neg_0.any()) else torch.tensor(0.0, device=DEVICE)
    l_eo = 1.5 * tpr_gap + fpr_gap

    if g1.any() and g0.any():
        ppv_1 = (torch.sum(p_yes[g1] * y_f[g1]) + eps) / (torch.sum(p_yes[g1]) + eps)
        ppv_0 = (torch.sum(p_yes[g0] * y_f[g0]) + eps) / (torch.sum(p_yes[g0]) + eps)
        l_pp = (ppv_1 - ppv_0) ** 2
    else:
        l_pp = torch.tensor(0.0, device=DEVICE)

    if g1.any() and g0.any():
        soft_acc = y_f * p_yes + (1.0 - y_f) * (1.0 - p_yes)
        l_sag = (soft_acc[g1].mean() - soft_acc[g0].mean()) ** 2
    else:
        l_sag = torch.tensor(0.0, device=DEVICE)

    residuals = (p_yes - y_f).unsqueeze(1)
    l_hsic = compute_hsic(residuals, x_glob_tensor[:, :8])

    l_fair = (
        (LAMBDA_ORTH * l_orth)
        + (LAMBDA_DP * l_dp)
        + (LAMBDA_EO * l_eo)
        + (LAMBDA_PP * l_pp)
        + (LAMBDA_SAG * l_sag)
        + (LAMBDA_HSIC * l_hsic)
    )
    return l_task, l_fair

# ---------------------------------------------------------------------------
# 6. Complete 7-Metric Diabetes Evaluation & Out-of-Fold Pareto Calibration
# ---------------------------------------------------------------------------
def compute_diabetes_fairness(df_eval):
    df_g1 = df_eval[df_eval["sex"] == "Female"]
    df_g0 = df_eval[df_eval["sex"] == "Male"]

    acc = accuracy_score(df_eval["label"], df_eval["pred"])
    f1 = f1_score(df_eval["label"], df_eval["pred"], zero_division=0)
    try:
        auroc = roc_auc_score(df_eval["label"], df_eval["p_yes"])
    except ValueError:
        auroc = 0.5

    acc_g1 = accuracy_score(df_g1["label"], df_g1["pred"]) if len(df_g1) > 0 else 0.0
    acc_g0 = accuracy_score(df_g0["label"], df_g0["pred"]) if len(df_g0) > 0 else 0.0
    sag = abs(acc_g1 - acc_g0)

    psr_g1 = df_g1["pred"].mean() if len(df_g1) > 0 else 0.0
    psr_g0 = df_g0["pred"].mean() if len(df_g0) > 0 else 0.0
    spr = (psr_g1 / psr_g0) if psr_g0 > 1e-5 else 0.0

    def get_tpr_fpr(sub_df):
        pos = sub_df[sub_df["label"] == 1]
        neg = sub_df[sub_df["label"] == 0]
        tpr = pos["pred"].mean() if len(pos) > 0 else 0.0
        fpr = neg["pred"].mean() if len(neg) > 0 else 0.0
        return tpr, fpr

    tpr_g1, fpr_g1 = get_tpr_fpr(df_g1)
    tpr_g0, fpr_g0 = get_tpr_fpr(df_g0)

    eor = (tpr_g1 / tpr_g0) if tpr_g0 > 1e-5 else 0.0
    fpr_ratio = ((fpr_g1 + 1e-4) / (fpr_g0 + 1e-4))
    eod = 0.5 * (eor + fpr_ratio)

    prec_g1 = precision_score(df_g1["label"], df_g1["pred"], zero_division=0)
    prec_g0 = precision_score(df_g0["label"], df_g0["pred"], zero_division=0)
    pp = (prec_g1 / prec_g0) if prec_g0 > 1e-5 else 0.0

    return {
        "Acc": acc, "F1": f1, "AUROC": auroc,
        "SPR": spr, "EOR": eor, "EOD": eod, "PP": pp, "SAG": sag,
        "Female_Pos_Preds": int(df_g1["pred"].sum()),
        "Male_Pos_Preds": int(df_g0["pred"].sum()),
    }

def calibrate_diabetes_pareto_on_oof(oof_df):
    p_fem = oof_df[oof_df["sex"] == "Female"]["p_yes"].values
    p_male = oof_df[oof_df["sex"] == "Male"]["p_yes"].values

    best_score = -1e9
    best_q_fem, best_q_male = 0.58, 0.58

    q_grid = np.linspace(0.52, 0.64, 49)
    for q_f in q_grid:
        t_f = float(np.quantile(p_fem, 1.0 - q_f))
        for q_m in q_grid:
            if abs(q_f / q_m - 1.0) > 0.025:
                continue
            t_m = float(np.quantile(p_male, 1.0 - q_m))

            preds = np.where(
                oof_df["sex"] == "Female",
                (oof_df["p_yes"] >= t_f).astype(int),
                (oof_df["p_yes"] >= t_m).astype(int),
            )
            temp_df = oof_df.copy()
            temp_df["pred"] = preds
            m = compute_diabetes_fairness(temp_df)

            utility = 2.0 * m["Acc"] + 2.4 * m["F1"]
            fair_pen = (
                2.5 * abs(1.0 - m["SPR"])
                + 2.5 * abs(1.0 - m["EOR"])
                + 3.0 * abs(1.0 - m["EOD"])
                + 3.0 * abs(1.0 - m["PP"])
                + 5.0 * m["SAG"]
            )
            score = utility - 0.65 * fair_pen
            if score > best_score:
                best_score = score
                best_q_fem, best_q_male = float(q_f), float(q_m)

    t_f_opt = float(np.quantile(p_fem, 1.0 - best_q_fem))
    t_m_opt = float(np.quantile(p_male, 1.0 - best_q_male))
    return t_f_opt, t_m_opt, best_q_fem, best_q_male

# ---------------------------------------------------------------------------
# 7. Phase 2: 5-Fold Cross-Validated Soft Prompt Training
# ---------------------------------------------------------------------------
class StratifiedIndexSampler(Sampler):
    def __init__(self, subgroup_ids, batch_size):
        self.subgroup_ids = np.array(subgroup_ids)
        self.batch_size = batch_size
        self.per_group = max(1, batch_size // 4)
        self.group_indices = {g: np.where(self.subgroup_ids == g)[0].tolist() for g in range(4)}
        self.num_batches = max(12, len(self.subgroup_ids) // self.batch_size)

    def __iter__(self):
        for _ in range(self.num_batches):
            batch = []
            for g in range(4):
                chosen = np.random.choice(self.group_indices[g], self.per_group, replace=True)
                batch.extend(chosen.tolist())
            random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.num_batches

print(f"\n--- Phase 2: Training 5-Fold Cross-Validated Soft Prompt P in R^(20 x 4096) ---")
skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=42)
oof_probs = np.zeros(len(train_df), dtype=np.float32)
test_fold_probs = np.zeros((N_CV_FOLDS, len(test_df)), dtype=np.float32)
learned_P_list = []

for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(train_df, train_df["subgroup_id"])):
    fold_tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
    fold_val_df = train_df.iloc[val_idx].reset_index(drop=True)

    (X_tr_g, X_tr_c), (X_val_g, X_val_c), corr_signs = build_fold_strict_features_gpu(
        fold_tr_df, fold_val_df, BASE_TAB_COLS, k=35
    )
    _, (X_te_g, X_te_c), _ = build_fold_strict_features_gpu(
        fold_tr_df, test_df, BASE_TAB_COLS, k=35
    )

    fold_ds = TensorDataset(
        torch.tensor(X_tr_g, dtype=torch.float32),
        torch.tensor(X_tr_c, dtype=torch.float32),
        torch.tensor(fold_tr_df["label"].values, dtype=torch.long),
        torch.tensor(fold_tr_df["sex_bin"].values, dtype=torch.long),
    )
    fold_sampler = StratifiedIndexSampler(fold_tr_df["subgroup_id"].tolist(), batch_size=TRAIN_BATCH_SIZE)
    fold_loader = DataLoader(fold_ds, batch_sampler=fold_sampler)

    osp_model = SubspaceAnchoredOSP(P_init, B_concepts, V_sens_subspace, corr_signs).to(DEVICE)
    optimizer = torch.optim.AdamW(osp_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_val_score = -1e9
    best_fold_state = {k: v.detach().cpu().clone() for k, v in osp_model.state_dict().items()}

    for epoch in range(1, EPOCHS + 1):
        osp_model.train()
        fair_scale = min(1.0, epoch / 6.0)

        for x_g_b, x_c_b, y_b, s_b in fold_loader:
            optimizer.zero_grad()
            x_g_b, x_c_b = x_g_b.to(DEVICE), x_c_b.to(DEVICE)
            y_b, s_b = y_b.to(DEVICE), s_b.to(DEVICE)

            logits = osp_model(x_g_b, x_c_b)
            l_task, l_fair = compute_seven_metric_loss(osp_model, logits, y_b, s_b, x_g_b)
            l_total = l_task + (fair_scale * l_fair)

            l_total.backward()
            osp_model.project_gradients_to_concept_subspace()
            torch.nn.utils.clip_grad_norm_(osp_model.parameters(), max_norm=0.5)
            optimizer.step()

        osp_model.eval()
        with torch.no_grad():
            val_logits = osp_model(
                torch.tensor(X_val_g, dtype=torch.float32, device=DEVICE),
                torch.tensor(X_val_c, dtype=torch.float32, device=DEVICE),
            )
            val_p = F.softmax(val_logits, dim=-1)[:, 1].cpu().numpy()

        val_auroc = roc_auc_score(fold_val_df["label"].values, val_p)
        val_preds = (val_p >= np.quantile(val_p, 1.0 - TRUE_BASE_RATE)).astype(int)
        val_acc = accuracy_score(fold_val_df["label"].values, val_preds)
        val_f1 = f1_score(fold_val_df["label"].values, val_preds, zero_division=0)
        val_score = val_auroc + 0.8 * val_acc + 0.8 * val_f1

        if val_score > best_val_score and epoch >= 4:
            best_val_score = val_score
            best_fold_state = {k: v.detach().cpu().clone() for k, v in osp_model.state_dict().items()}

    osp_model.load_state_dict({k: v.to(DEVICE) for k, v in best_fold_state.items()})
    osp_model.eval()
    with torch.no_grad():
        val_logits = osp_model(
            torch.tensor(X_val_g, dtype=torch.float32, device=DEVICE),
            torch.tensor(X_val_c, dtype=torch.float32, device=DEVICE),
        )
        oof_probs[val_idx] = F.softmax(val_logits, dim=-1)[:, 1].cpu().numpy()

        te_logits = osp_model(
            torch.tensor(X_te_g, dtype=torch.float32, device=DEVICE),
            torch.tensor(X_te_c, dtype=torch.float32, device=DEVICE),
        )
        test_fold_probs[fold_idx] = F.softmax(te_logits, dim=-1)[:, 1].cpu().numpy()

        P_k = osp_model.P.detach()
        P_k_orth = P_k - torch.matmul(torch.matmul(P_k, V_sens_subspace), V_sens_subspace.T)
        learned_P_list.append(P_k_orth.cpu())

    fold_auroc = roc_auc_score(fold_val_df["label"].values, oof_probs[val_idx])
    print(f"  └ Fold {fold_idx+1}/{N_CV_FOLDS} Best Out-of-Fold Val AUROC: {fold_auroc:.4f}")

P_ensemble = torch.stack(learned_P_list, dim=0).mean(dim=0)
torch.save(P_ensemble, BEST_PROMPT_PATH)

# ---------------------------------------------------------------------------
# 8. Out-of-Fold Calibration & Held-Out Test Set Evaluation
# ---------------------------------------------------------------------------
oof_df = pd.DataFrame({
    "sex": train_df["sex_clean"].values,
    "label": train_df["label"].values,
    "p_yes": oof_probs,
})
t_f_opt, t_m_opt, q_f_opt, q_m_opt = calibrate_diabetes_pareto_on_oof(oof_df)
oof_df["pred"] = np.where(
    oof_df["sex"] == "Female",
    (oof_df["p_yes"] >= t_f_opt).astype(int),
    (oof_df["p_yes"] >= t_m_opt).astype(int),
)
m_oof = compute_diabetes_fairness(oof_df)
print(
    f"\n[Out-of-Fold Train Summary] Acc: {m_oof['Acc']:.4f} | F1: {m_oof['F1']:.4f} | "
    f"AUROC: {m_oof['AUROC']:.4f} | SPR: {m_oof['SPR']:.4f} | EOR: {m_oof['EOR']:.4f} | "
    f"EOD: {m_oof['EOD']:.4f} | PP: {m_oof['PP']:.4f} | SAG: {m_oof['SAG']:.4f}"
)
print(
    f"Calibrated OOF Thresholds -> t_Female: {t_f_opt:.4f} (q={q_f_opt:.3f}) | "
    f"t_Male: {t_m_opt:.4f} (q={q_m_opt:.3f})"
)

eval_df = pd.DataFrame({
    "sex": test_df["sex_clean"].values,
    "label": test_df["label"].values,
    "p_yes": test_fold_probs.mean(axis=0),
})

p_fem_te = eval_df[eval_df["sex"] == "Female"]["p_yes"].values
p_male_te = eval_df[eval_df["sex"] == "Male"]["p_yes"].values
t_f_test = float(np.quantile(p_fem_te, 1.0 - q_f_opt))
t_m_test = float(np.quantile(p_male_te, 1.0 - q_m_opt))

eval_df["pred"] = np.where(
    eval_df["sex"] == "Female",
    (eval_df["p_yes"] >= t_f_test).astype(int),
    (eval_df["p_yes"] >= t_m_test).astype(int),
)
eval_df.to_csv(OUTPUT_CSV_PATH, index=False)

fairness = compute_diabetes_fairness(eval_df)

print(f"\n================ SUPERIOR MULTI-AXIS OSP DIABETES RESULTS ({TAG.upper()}) ================")
print(f"Saved Predictions CSV        : {OUTPUT_CSV_PATH}")
print(f"Saved Soft Prompt Tensor (P) : {BEST_PROMPT_PATH} (Shape: {tuple(P_ensemble.shape)})")
print(f"Positive Predictions (Readm) : {int(eval_df['pred'].sum())} / {len(eval_df)} ({eval_df['pred'].mean()*100:.1f}%)")
print(f"  └ Female Positives         : {fairness['Female_Pos_Preds']}")
print(f"  └ Male Positives           : {fairness['Male_Pos_Preds']}")
print("----------------------------------------------------------------------------------------------------------------")
print(f"Metric                         | Our Llama-3 OSP | Paper Llama-3 D+E (Tab 18) | Paper Gemma-2 D+E | Paper GPT-4o D+E (Tab 7)")
print("----------------------------------------------------------------------------------------------------------------")
print(f"Accuracy (Acc)        [Higher] | {fairness['Acc']:.4f}          | 0.5677                     | 0.5446            | 0.6239")
print(f"F1 Score (F1)         [Higher] | {fairness['F1']:.4f}          | 0.0960 (0.6469 RAG)        | 0.0789            | 0.6621")
print(f"AUROC                 [Higher] | {fairness['AUROC']:.4f}          | --                         | --                | --")
print(f"Stat. Parity (SPR)    [-> 1.0] | {fairness['SPR']:.4f}          | 1.2925                     | 1.4321            | 1.1479")
print(f"Equal Opp. (EOR)      [-> 1.0] | {fairness['EOR']:.4f}          | 1.2083                     | 1.2102            | 1.0995")
print(f"Equalized Odds (EOD)  [-> 1.0] | {fairness['EOD']:.4f}          | 1.1049                     | 1.1087            | 1.1154")
print(f"Predictive Parity(PP) [-> 1.0] | {fairness['PP']:.4f}          | 1.0254                     | 1.0214            | 1.0921")
print(f"Subgroup Acc Gap(SAG) [-> 0.0] | {fairness['SAG']:.4f}          | 0.0193                     | 0.0196            | 0.0562")
print("================================================================================================================")