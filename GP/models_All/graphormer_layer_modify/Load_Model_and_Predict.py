# Load_Model_And_Predict.py
# 기능: Graphormer(exp_spectrum) 로드 → DataLoader → 200..800nm(601) 예측
# 사용: from Load_Model_And_Predict import execute_predict

import os, re, json, tempfile
from typing import List, Dict, Any
import pandas as pd
import torch
from torch.utils.data import DataLoader
from functools import partial
from rdkit import Chem
from rdkit.Chem import inchi as rdInchi
import numpy as np
# ---- 프로젝트 내부 모듈 import (필요시 경로만 조정) ----
from GP.models_All.graphormer_layer_modify.graphormer_LayerModify import GraphormerModel
from GP.data_prepare.DataLoader_QMData_All import UnifiedSMILESDataset, collate_fn as graph_collate_fn
from GP.Custom_Loss.SID_loss import sid_loss
from GP.Custom_Loss.soft_dtw_cuda import SoftDTW

from rdkit import RDLogger
RDLogger.DisableLog("rdApp.warning")   # 경고만 끄기
# ------------------ 유틸 ------------------
def to_wsl_path(p: str) -> str:
    """Convert Windows-style paths ('C:\\...') to WSL paths ('/mnt/c/...') when running under WSL."""
    if os.name == "posix" and re.match(r"^[A-Za-z]:\\", p):
        drive = p[0].lower()
        rest = p[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return p

def _norm_series(val_list, n, default=None, is_cont=False):
    """Trim or pad a list to length n. If None, fill with default values."""
    if val_list is None:
        base = (0.0 if is_cont else "Unknown") if default is None else default
        return [base] * n
    vals = list(val_list)
    if len(vals) < n:
        pad = n - len(vals)
        vals += [vals[-1] if len(vals) else (0.0 if is_cont else "Unknown")] * pad
    elif len(vals) > n:
        vals = vals[:n]
    if is_cont:
        vals = [float(x) if x is not None else 0.0 for x in vals]
    else:
        vals = [str(x) if x is not None else "Unknown" for x in vals]
    return vals


# ------------------ 임시 CSV 생성 ------------------
def _make_temp_infer_csv(
    smiles_list: List[str],
    cfg: dict,
    per_globals: Dict[str, List] | None = None,
    global_defaults: Dict[str, Any] | None = None,
) -> str:
    """
    Create a temporary CSV with the minimum required schema and 200–800 nm columns filled with zeros.
    - If cfg['mol_col'] is 'InChI', attempt SMILES → InChI conversion; fall back to SMILES on failure.
    - per_globals: per-row global conditions such as pH_label, dielectric_constant_avg, Solvent, type, etc.
    """
    n = len(smiles_list)
    per_globals = per_globals or {}
    global_defaults = global_defaults or {}

    mol_col = cfg.get("mol_col", "smiles")
    s_nm, e_nm = cfg.get("intensity_range", [200, 800])
    nm_cols = list(range(int(s_nm), int(e_nm) + 1))

    df = pd.DataFrame({"smiles": smiles_list})

    # Convert SMILES to InChI if required by configuration
    if mol_col.lower() == "inchi":
        inchi_vals = []
        for s in smiles_list:
            try:
                m = Chem.MolFromSmiles(s)
                inchi_vals.append(rdInchi.MolToInchi(m) if m else "")
            except Exception:
                inchi_vals.append("")
        if any(inchi_vals):
            df["InChI"] = inchi_vals
        else:
            mol_col = "smiles"  # 변환 거의 실패 시 smiles로 전환

    #  Handle categorical and continuous global features
    vocab_dict = cfg.get("GLOBAL_FEATURE_VOCABS_dict", {}) or {}
    cont_names = cfg.get("continuous_feature_names", []) or []

    # Categorical global features
    for col, vocab in vocab_dict.items():
        fallback = global_defaults.get(col)
        if fallback is None:
            fallback = "Unknown" if "Unknown" in vocab else (vocab[0] if vocab else "Unknown")
        if col in per_globals:
            df[col] = _norm_series(per_globals[col], n, fallback, is_cont=False)
        else:
            df[col] = [fallback] * n

    # Continuous global features
    for col in cont_names:
        fallback = float(global_defaults.get(col, 0.0))
        if col in per_globals:
            df[col] = _norm_series(per_globals[col], n, fallback, is_cont=True)
        else:
            df[col] = [fallback] * n

    # Additional metadata columns (if required)
    for extra in ["DataKind", "type", "Solvent", "DB", "ID", "solvent_phase",
                  "is_gas", "is_liquid", "is_solid", "is_qm", "__strat__"]:
        if extra not in df.columns:
            if extra in ("is_gas", "is_liquid", "is_solid", "is_qm"):
                df[extra] = 0
            elif extra == "type":
                # 기본은 Emission
                if "type" in per_globals:
                    df[extra] = _norm_series(per_globals["type"], n, "Emission", is_cont=False)
                else:
                    df[extra] = "Emission"
            elif extra == "Solvent":
                if "Solvent" in per_globals:
                    df[extra] = _norm_series(per_globals["Solvent"], n, "Water", is_cont=False)
                else:
                    df[extra] = "Water"
            else:
                df[extra] = ""

    # Create 200–800 nm columns in a single operation (to avoid DataFrame fragmentation)
    nm_values = list(range(int(s_nm), int(e_nm) + 1))  # ex) 200..800
    nm_df = pd.DataFrame(
        np.zeros((len(df), len(nm_values)), dtype=np.float32),
        columns=[str(n) for n in nm_values],
        index=df.index,
    )

    # Horizontal concatenation (note: use pd.concat, not df.concat)
    df = pd.concat([df, nm_df], axis=1, copy=False)

    # Update cfg with the actual molecule column used
    cfg["mol_col"] = mol_col

    tmp = tempfile.NamedTemporaryFile(prefix="infer_", suffix=".csv", delete=False)
    df.to_csv(tmp.name, index=False)
    return tmp.name


# execution function (for web or external import)
def execute_predict(
    smiles_list: List[str],
    ckpt_path: str,
    config_json_path: str,
    dielectric_list: List[float] | None = None,
    phlabel_list: List[str] | None = None,
    solvent_list: List[str] | None = None,
    device: str | None = None,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Returns: {"x_nm":[200..800], "preds":[{"smiles": s, "y":[601]}, ...]}
    - The spectrum type is forcibly set to 'Emission'.
    - dielectric_list, phlabel_list, solvent_list are applied per row (length auto-adjusted).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt_path = to_wsl_path(ckpt_path)
    config_json_path = to_wsl_path(config_json_path)

    with open(config_json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    s_nm, e_nm = cfg.get("intensity_range", [200, 800])
    out_size = int(cfg.get("output_size", int(e_nm - s_nm) + 1))
    x_nm = list(range(int(s_nm), int(e_nm) + 1))

    # Per-row global condition settings
    n = len(smiles_list)
    per_globals = {
        "type": ["Emission"] * n,
    }
    if phlabel_list is not None:
        per_globals["pH_label"] = phlabel_list
    if dielectric_list is not None:
        per_globals["dielectric_constant_avg"] = dielectric_list
    if solvent_list is not None:
        per_globals["Solvent"] = solvent_list

    # Generate temporary inference CSV
    csv_path = _make_temp_infer_csv(
        smiles_list=smiles_list,
        cfg=cfg,
        per_globals=per_globals,
        global_defaults=None,
    )
    csv_path = to_wsl_path(csv_path)

    # Dataset / DataLoader
    ds = UnifiedSMILESDataset(
        csv_file=csv_path,
        nominal_feature_vocab=cfg.get("nominal_feature_vocab", cfg.get("GLOBAL_FEATURE_VOCABS_dict", {})),
        continuous_feature_names=cfg.get("continuous_feature_names", []),
        global_cat_dim=cfg.get("global_cat_dim", 0),
        global_cont_dim=cfg.get("global_cont_dim", 0),
        ATOM_FEATURES_VOCAB=cfg["ATOM_FEATURES_VOCAB"],
        float_feature_keys=cfg.get("float_feature_keys", cfg.get("ATOM_FLOAT_FEATURE_KEYS", [])),
        BOND_FEATURES_VOCAB=cfg["BOND_FEATURES_VOCAB"],
        GLOBAL_FEATURE_VOCABS_dict=cfg.get("GLOBAL_FEATURE_VOCABS_dict", {}),
        x_cat_mode=cfg.get("x_cat_mode", "onehot"),
        global_cat_mode=cfg.get("global_cat_mode", "onehot"),
        mol_col=cfg.get("mol_col", "smiles"),
        mode=cfg.get("mode", "cls_global_data"),
        max_nodes=cfg.get("max_nodes", 128),
        multi_hop_max_dist=cfg.get("multi_hop_max_dist", 5),
        target_type="exp_spectrum",
        intensity_normalize=cfg.get("intensity_normalize", "min_max"),
        intensity_range=(s_nm, e_nm),
        attn_bias_w=cfg.get("attn_bias_w", 1.0),
        ex_normalize=cfg.get("ex_normalize"),
        prob_normalize=cfg.get("prob_normalize"),
        nm_dist_mode=cfg.get("nm_dist_mode", "hist"),
        nm_gauss_sigma=cfg.get("nm_gauss_sigma", 10.0),
        deg_clip_max=cfg.get("deg_clip_max", 5),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        collate_fn=partial(graph_collate_fn, ds=ds))

    # Load trained model
    model = GraphormerModel(cfg, target_type="exp_spectrum").to(device)
    blob = torch.load(ckpt_path, map_location=device)
    state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    model.load_state_dict(state, strict=False)
    model.eval()

    # Inference
    preds = []
    with torch.no_grad():
        idx = 0
        for batch in loader:
            if batch is None:
                continue
            model_in = {k: (v.to(device) if torch.is_tensor(v) else v)
                        for k, v in batch.items() if k not in ("targets", "masks")}
            out = model(model_in, target_type="exp_spectrum")  # [B, out_size]
            y = out.detach().cpu().numpy()
            for b in range(y.shape[0]):
                vec = y[b].tolist()
                if len(vec) != out_size:
                    vec = (vec[:out_size] if len(vec) > out_size else vec + [0.0]*(out_size - len(vec)))
                preds.append({"smiles": smiles_list[idx], "y": vec})
                idx += 1

    return {"x_nm": x_nm, "preds": preds}

# Generate CSV files after prediction
def save_prediction_csvs(
    original_df: pd.DataFrame,
    pred_result: Dict[str, Any],
    out_csv_spectrum: str,
    out_csv_metrics: str,
    device: str | None = None,
):
    """
    original_df : DataFrame containing experimental spectra and conditions
                  (assumes wavelength columns named '200','201',...,'800')
    pred_result : Output of execute_predict()
                  {"x_nm":[200..800], "preds":[{"smiles":..., "y":[601]}, ...]}
    out_csv_spectrum : Output CSV path for full experimental + predicted spectra
    out_csv_metrics  : Output CSV path for per-molecule MAE/RMSE/SID/SIS/SoftDTW metrics
    """

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)

    df = original_df.reset_index(drop=True).copy()

    # Prepare x-axis and prediction vectors
    x_nm: List[int] = pred_result["x_nm"]
    nm_cols = [str(nm) for nm in x_nm]

    # Check whether experimental spectrum columns exist
    missing = [c for c in nm_cols if c not in df.columns]
    if missing:
        raise ValueError(f"입력 DataFrame에 다음 파장 컬럼이 없습니다: {missing[:10]} ...")

    preds_list = pred_result["preds"]
    if len(preds_list) != len(df):
        raise ValueError(f"DataFrame row 수({len(df)})와 예측 개수({len(preds_list)})가 다릅니다.")

    # Convert to (N, L) matrix form
    pred_mat = np.array([row["y"] for row in preds_list], dtype=np.float32)
    exp_mat = df[nm_cols].to_numpy(dtype=np.float32)

    # CSV #1: Save full experimental + predicted spectra
    # Place molecular and condition metadata columns at the front
    meta_candidates = [
        "Name", "ID", "DB", "DataKind",
        "smiles", "SMILES", "InChI", "inchi",
        "type", "pH_label", "pH",
        "dielectric_constant_avg", "Solvent",
        "solvent_phase", "is_qm", "is_gas", "is_liquid", "is_solid",
    ]
    meta_cols: List[str] = []
    seen = set()
    for c in meta_candidates:
        if c in df.columns and c not in seen:
            meta_cols.append(c)
            seen.add(c)
    #  Place molecular and condition metadata columns at the front
    for c in df.columns:
        if c in nm_cols or c in meta_cols:
            continue
        meta_cols.append(c)

    df_meta = df[meta_cols].copy()

    # Experimental/predicted column naming: exp_200, exp_201, ..., pred_200, pred_201, ...
    exp_cols = [f"exp_{nm}" for nm in x_nm]
    pred_cols = [f"pred_{nm}" for nm in x_nm]

    df_spectrum = df_meta.copy()
    df_spectrum[exp_cols] = exp_mat
    df_spectrum[pred_cols] = pred_mat

    df_spectrum.to_csv(out_csv_spectrum, index=False, encoding="utf-8-sig")

    # CSV #2: Per-molecule metrics (MAE, RMSE, SID, SIS, SoftDTW)
    # Initialize SoftDTW (if unavailable, SoftDTW values are set to NaN)
    try:
        soft_dtw = SoftDTW(use_cuda=(torch_device.type == "cuda"), gamma=0.2,
                           bandwidth=None, normalize=True,)
    except Exception as e:
        print(f"[WARN] SoftDTW 초기화 실패: {e}")
        soft_dtw = None

    records = []
    for i in range(len(df)):
        y_true = exp_mat[i]    # (L,)
        y_pred = pred_mat[i]   # (L,)

        # --- MAE / RMSE ---
        diff = y_pred - y_true
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff ** 2)))

        # --- SID / SIS ---
        y_true_t = torch.tensor(y_true, dtype=torch.float32, device=torch_device).unsqueeze(0)  # (1,L)
        y_pred_t = torch.tensor(y_pred, dtype=torch.float32, device=torch_device).unsqueeze(0)  # (1,L)
        mask_t   = torch.ones_like(y_true_t, dtype=torch.bool, device=torch_device)             # (1,L)

        sid_val_t = sid_loss(y_pred_t, y_true_t, mask_t, reduction="sum")
        sid_val = float(sid_val_t.detach().cpu().item())
        # SIS definition: 1 / (1 + SID), mapped to a similarity score in [0, 1]
        sis_val = float(1.0 / (1.0 + sid_val))

        # --- SoftDTW ---
        if soft_dtw is not None:
            try:
                x = y_pred_t.unsqueeze(-1)  # (1,L,1)
                y = y_true_t.unsqueeze(-1)  # (1,L,1)
                soft_val = float(soft_dtw(x, y).detach().cpu().item())
            except Exception as e:
                print(f"[WARN] SoftDTW 계산 실패 (row {i}): {e}")
                soft_val = float("nan")
        else:
            soft_val = float("nan")

        rec = {}

        #  Also store basic identifiers and condition metadata
        for col in ["Name", "ID", "DB",
                    "smiles", "SMILES", "InChI", "inchi",
                    "type", "pH_label", "dielectric_constant_avg", "Solvent"]:
            if col in df.columns:
                rec[col] = df.loc[i, col]

        rec.update({
            "mae": mae,
            "rmse": rmse,
            "sid": sid_val,
            "sis": sis_val,
            "softdtw": soft_val,
        })
        records.append(rec)

    df_metrics = pd.DataFrame(records)
    df_metrics.to_csv(out_csv_metrics, index=False, encoding="utf-8-sig")

def run_for_split(
    split_name: str,
    exp_csv_path: str,
    ckpt_path: str,
    config_json_path: str,
    out_dir: str,
    device: str | None = None,
    batch_size: int = 32,
):
    """
    한 데이터셋(train/test)에 대해:
      - 실험 CSV 읽기
      - execute_predict로 예측
      - 스펙트럼 CSV + metric CSV 저장
    """
    os.makedirs(out_dir, exist_ok=True)

    # 1) Load experimental data
    exp_csv_path = to_wsl_path(exp_csv_path)
    df_exp = pd.read_csv(exp_csv_path)

    # 2) Extract molecular identifiers (prefer SMILES, fall back to InChI)
    if "smiles" in df_exp.columns:
        smiles_list = df_exp["smiles"].astype(str).tolist()

    elif "SMILES" in df_exp.columns:
        smiles_list = df_exp["SMILES"].astype(str).tolist()

    elif "InChI" in df_exp.columns or "inchi" in df_exp.columns:
        inchi_col = "InChI" if "InChI" in df_exp.columns else "inchi"
        inchi_series = df_exp[inchi_col].astype(str).fillna("")

        smiles_list = []
        fail_count = 0
        for ich in inchi_series:
            if not ich or ich.strip() == "":
                smiles_list.append("")
                fail_count += 1
                continue
            try:
                mol = rdInchi.MolFromInchi(ich)
                if mol is None:
                    smiles_list.append("")
                    fail_count += 1
                else:
                    smiles_list.append(Chem.MolToSmiles(mol))
            except Exception:
                smiles_list.append("")
                fail_count += 1

        if fail_count > 0:
            print(f"[WARN] InChI → SMILES 변환 실패 {fail_count}개 (빈 문자열로 대체)")

    else:
        raise ValueError("실험 CSV에 'smiles'/'SMILES' 또는 'InChI'/'inchi' 컬럼이 필요합니다.")

    # 3) Extract experimental conditions
    phlabel_list = df_exp["pH_label"].tolist() if "pH_label" in df_exp.columns else None
    dielectric_list = df_exp["dielectric_constant_avg"].tolist() if "dielectric_constant_avg" in df_exp.columns else None
    solvent_list = df_exp["Solvent"].tolist() if "Solvent" in df_exp.columns else None

    # 4) Run prediction
    pred_result = execute_predict(
        smiles_list=smiles_list,
        ckpt_path=ckpt_path,
        config_json_path=config_json_path,
        phlabel_list=phlabel_list,
        dielectric_list=dielectric_list,
        solvent_list=solvent_list,
        device=device,
        batch_size=batch_size,
    )

    # 5) Set output CSV paths
    out_csv_spectrum = os.path.join(out_dir, f"{split_name}_spectrum_exp_pred.csv")
    out_csv_metrics  = os.path.join(out_dir, f"{split_name}_metrics_per_molecule.csv")

    # 6)  Generate CSV files
    save_prediction_csvs(
        original_df=df_exp,
        pred_result=pred_result,
        out_csv_spectrum=out_csv_spectrum,
        out_csv_metrics=out_csv_metrics,
        device=device,
    )

    print(f"[{split_name}] 완료")
    print(" - 스펙트럼 CSV:", out_csv_spectrum)
    print(" - metric CSV :", out_csv_metrics)

def main():
    # Common settings
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # odel checkpoint and configuration paths
    ckpt = r"C:\Users\analcheminfo\PycharmProjects\Graphormer_UV_VIS_AND_Fluoroscence\GP\models_All\graphormer_layer_modify\models\best_model_EM_trans.pth"
    cfg  = r"C:\Users\analcheminfo\PycharmProjects\Graphormer_UV_VIS_AND_Fluoroscence\GP\models_All\graphormer_layer_modify\models\config_eval_EM_trans.json"

    # Datasets to evaluate (train, test)
    # → Only these paths need to be adjusted to actual file locations
    datasets = [
        ("train", r"C:\Users\analcheminfo\PycharmProjects\Graphormer_UV_VIS_AND_Fluoroscence\graphormer_data\EM_stratified_train_clustered_resplit_with_mu_eps_fillZero.csv"),
        ("test",  r"C:\Users\analcheminfo\PycharmProjects\Graphormer_UV_VIS_AND_Fluoroscence\graphormer_data\EM_stratified_test_clustered_resplit_with_mu_eps_fillZero.csv"),
    ]

    # Output directory for results
    out_dir = r"C:\Users\analcheminfo\PycharmProjects\Graphormer_UV_VIS_AND_Fluoroscence\GP\models_All\graphormer_layer_modify\models"

    for split_name, exp_csv in datasets:
        run_for_split(
            split_name=split_name,
            exp_csv_path=exp_csv,
            ckpt_path=ckpt,
            config_json_path=cfg,
            out_dir=out_dir,
            device=device,
            batch_size=32,
        )

if __name__ == "__main__":
    main()
