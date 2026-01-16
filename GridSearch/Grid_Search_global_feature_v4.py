# -*- coding: utf-8 -*-
# Grid_Search_global_feature_v5.py
#
# 전역 피처:
#   - 연속형: dielectric_constant_avg
#   - 명목형: solvent_phase, pH_label, type, is_qm
# 기본 조합: ["dielectric_constant_avg","solvent_phase","pH_label","type","is_qm"]

from __future__ import annotations
import os, csv, hashlib
from datetime import datetime
from typing import List, Dict, Any, Tuple

from rdkit import RDLogger; RDLogger.DisableLog('rdApp.warning')
import warnings
from numba import NumbaPerformanceWarning; warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)

# ---- (1) 경로/고정값 ----
TRAIN_CSV = "../graphormer_data/EM_stratified_train_clustered_resplit_with_mu_eps_fillZero.csv"
TEST_CSV  = "../graphormer_data/EM_stratified_test_clustered_resplit_with_mu_eps_fillZero.csv"
CONFIG_CSV_LIST = [
    TRAIN_CSV,
    TEST_CSV,
]
VOCAB_FILE = None

NUM_EPOCHS   = 5
BATCH_SIZE   = 50
N_PAIRS      = 50
ALPHA        = 0.12
NUM_WORKERS  = 4
N_SPLITS     = 5
TARGET_TYPE  = "exp_spectrum"
INT_RANGE    = (200, 800)
EX_NORM      = "ex_min_max"
PROB_NORM    = "prob_min_max"

DEG_CLAMP_MAX = 5

# ---- (2) Global feature 세트 ----
# (order, multihot_map, tag, continuous_override)
GLOBAL_FEATURE_SETS: List[Tuple[List[str], Dict[str, bool], str, List[str]]] = [
    (["dielectric_constant_avg","pH_label"], {}, "GF=eps+pH", ["dielectric_constant_avg"]),
    (["dielectric_constant_avg"],            {}, "GF=eps",    ["dielectric_constant_avg"]),
    (["pH_label"],                           {}, "GF=pH",     []),
    (["type"],                               {}, "GF=type",   []),
]

# ---- (3) 학습 모드/손실 ----
MODE_GRID: List[str] = [
    "cls_global_data",
]

LOSS_GRID: List[List[str]] = [
    ["MAE"],
    ["MSE"],
    ["SID"],
    ["SoftDTW"],
    ["MAE", "SID"],
    ["MAE", "SoftDTW"],
    ["MSE", "SID"],
    ["MSE", "SoftDTW"],
    ["SID", "SoftDTW"],
]

USE_GRADNORM_GRID = [True]

# ---- (4) 출력 헤드(마지막 레이어) 그리드 ----
# Graphormer_LayerModify의 설정과 1:1 매핑됨.
#   - out_num_layers: 1 이면 단일 선형, 2 이상이면 out_hidden_dims로 중간 차원 지정
#   - out_final_activation: "softplus"/"softmax"/"none" 등
#   - out_init: "random"/"identity"/"constant"\
# softplus, softmax 등 비교해 보기
OUT_HEAD_GRID: List[Dict[str, Any]] = [
    dict(tag="head=1xSoftplus",
         out_num_layers=1, out_hidden_dims=[],
         out_activation="relu", out_final_activation="softplus",
         out_bias=True, out_dropout=0.0,
         out_build_in_forward=False, out_freeze=False,
         out_init="random", out_const_value=0.0),

    dict(tag="head=2x512+Softplus",
         out_num_layers=2, out_hidden_dims=[512],
         out_activation="relu", out_final_activation="softplus",
         out_bias=True, out_dropout=0.0,
         out_build_in_forward=False, out_freeze=False,
         out_init="random", out_const_value=0.0),

    #dict(tag="head=1xSoftMax",
    #     out_num_layers=1, out_hidden_dims=[],
    #     out_activation="relu", out_final_activation="softmax",
    #     out_bias=True, out_dropout=0.0,
    #     out_build_in_forward=False, out_freeze=False,
    #     out_init="random", out_const_value=0.0),

    #dict(tag="head=2x512+SoftMax",
    #     out_num_layers=2, out_hidden_dims=[512],
    #     out_activation="relu", out_final_activation="softmax",
    #     out_bias=True, out_dropout=0.0,
    #     out_build_in_forward=False, out_freeze=False,
    #     out_init="random", out_const_value=0.0),

    # 비교용: 활성화 없음(손실이 양수화/정규화 처리하는 경우)
    #dict(tag="head=1xNone",
    #     out_num_layers=1, out_hidden_dims=[],
    #     out_activation="relu", out_final_activation="none",
    #     out_bias=True, out_dropout=0.0,
    #     out_build_in_forward=False, out_freeze=False,
    #     out_init="random", out_const_value=0.0),

    # 고정 헤드 실험: identity 초기화(항등행렬, 단일 레이어일 때 의미 명확) + freeze
    #dict(tag="head=1xSoftplus_identity_frozen_id",
    #     out_num_layers=1, out_hidden_dims=[],
    #     out_activation="relu", out_final_activation="softplus",
    #     out_bias=True, out_dropout=0.0,
    #     out_build_in_forward=False, out_freeze=True,
    #     out_init="identity", out_const_value=0.0),

    # 고정 헤드 실험: random 초기화(단일 레이어일 때 의미 명확) + freeze
    #dict(tag="head=1xSoftplus_random_frozen_id",
    #     out_num_layers=1, out_hidden_dims=[],
    #     out_activation="relu", out_final_activation="softplus",
    #     out_bias=True, out_dropout=0.0,
    #     out_build_in_forward=False, out_freeze=True,
    #     out_init="random", out_const_value=0.0),


    # # 상수 초기화 및 고정 헤드(원하면 값만 바꿔가며 실험)
    # dict(tag="head=1xConst0.01",
    #      out_num_layers=1, out_hidden_dims=[],
    #      out_activation="relu", out_final_activation="softplus",
    #      out_bias=True, out_dropout=0.0,
    #      out_build_in_forward=False, out_freeze=True,
    #      out_init="constant", out_const_value=0.01),
]

# ---- 조합 수 ----
combinations = (
    len(MODE_GRID)
    * len(LOSS_GRID)
    * len(USE_GRADNORM_GRID)
    * len(GLOBAL_FEATURE_SETS)
    * len(OUT_HEAD_GRID)
)

def _make_config_slug_and_sig(cfg: Dict[str, Any]) -> tuple[str, str]:
    keys = [
        "mode","target_type","embedding_dim","num_encoder_layers","num_attention_heads",
        "activation_fn","dropout","attention_dropout","activation_dropout",
        "intensity_normalize","intensity_range","ex_normalize","prob_normalize",
        "multi_hop_max_dist","attn_bias_w","global_cat_dim","global_cont_dim",
        # 출력 헤드까지 포함(실험 구분)
        "output_size","out_num_layers","out_hidden_dims","out_activation",
        "out_final_activation","out_bias","out_dropout",
        "out_build_in_forward","out_freeze","out_init","out_const_value",
    ]
    slug = "_".join(f"{k}-{cfg.get(k)}" for k in keys if k in cfg)
    return slug, hashlib.md5(slug.encode("utf-8")).hexdigest()[:8]

# ---- (5) 의존 모듈 ----
from GP.models_All.graphormer_layer_modify.graphormer_LayerModify_CV_milestone import run_cv_and_final_training_milestone
from GP.data_prepare.Pre_Defined_Vocab_Generator import generate_graphormer_config
from GP.data_prepare.DataLoader_QMData_All import UnifiedSMILESDataset, collate_fn
from torch.utils.data import DataLoader
from functools import partial

def main():
    tstamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    os.makedirs("grid_runs", exist_ok=True)
    master_summary: List[Dict[str, Any]] = []

    print(f"[INFO] Total grid combinations = {combinations}")

    vocab_sources = list(CONFIG_CSV_LIST)
    if VOCAB_FILE and str(VOCAB_FILE).strip():
        vocab_sources.append(VOCAB_FILE)

    count = 0
    for mode in MODE_GRID:
        for gf_order, gf_mh, gf_tag, cont_override in GLOBAL_FEATURE_SETS:
            print("\n[CONFIG] build start:", gf_tag, "| mode=", mode)
            base_cfg = generate_graphormer_config(
                dataset_path_list=vocab_sources,
                mode=mode,
                target_type=TARGET_TYPE,
                intensity_range=INT_RANGE,
                ex_normalize=EX_NORM,
                prob_normalize=PROB_NORM,
                global_feature_order=gf_order,
                global_multihot_cols=gf_mh,
                continuous_feature_names=cont_override,
            )

            # 출력 길이 지정(스펙트럼 길이)
            s, e = base_cfg["intensity_range"]
            base_cfg["output_size"] = int(e - s) + 1

            # ---- Probe 1-batch로 입력 차원 확인 ----
            try:
                probe_ds = UnifiedSMILESDataset(
                    csv_file=TRAIN_CSV,
                    mol_col=base_cfg["mol_col"],
                    nominal_feature_vocab=base_cfg["nominal_feature_vocab"],
                    continuous_feature_names=base_cfg.get("continuous_feature_names", []),
                    global_cat_dim=base_cfg.get("global_cat_dim", 0),
                    global_cont_dim=base_cfg.get("global_cont_dim", 0),
                    ATOM_FEATURES_VOCAB=base_cfg["ATOM_FEATURES_VOCAB"],
                    float_feature_keys=base_cfg.get("float_feature_keys", base_cfg.get("ATOM_FLOAT_FEATURE_KEYS", [])),
                    BOND_FEATURES_VOCAB=base_cfg["BOND_FEATURES_VOCAB"],
                    GLOBAL_FEATURE_VOCABS_dict=base_cfg.get("GLOBAL_FEATURE_VOCABS_dict"),
                    mode=base_cfg["mode"],
                    max_nodes=base_cfg.get("max_nodes", 128),
                    multi_hop_max_dist=base_cfg.get("multi_hop_max_dist", 5),
                    target_type=base_cfg.get("target_type", "exp_spectrum"),
                    attn_bias_w=base_cfg.get("attn_bias_w", 1.0),
                    ex_normalize=base_cfg.get("ex_normalize"),
                    prob_normalize=base_cfg.get("prob_normalize"),
                    nm_dist_mode=base_cfg.get("nm_dist_mode", "hist"),
                    nm_gauss_sigma=base_cfg.get("nm_gauss_sigma", 10.0),
                    intensity_normalize=base_cfg.get("intensity_normalize", "min_max"),
                    intensity_range=base_cfg.get("intensity_range", (200, 800)),
                    x_cat_mode=base_cfg.get("x_cat_mode", "onehot"),
                    global_cat_mode=base_cfg.get("global_cat_mode", "onehot"),
                    deg_clip_max=base_cfg.get("deg_clip_max", 5),
                )
                probe_loader = DataLoader(probe_ds, batch_size=1, shuffle=False,
                                          collate_fn=partial(collate_fn, ds=probe_ds))
                batch0 = next(iter(probe_loader))
            except Exception as e:
                print(f"[WARN] Probe dataset/loader 실패: {e}")
                print("[WARN] 전역 피처/CSV 컬럼(특히 dtype)을 확인하세요.")
                continue

            # ---- 입력 차원 확정 ----
            try: F_cat = batch0["x_cat_onehot"].shape[-1]
            except: F_cat = base_cfg.get("num_categorical_features", 0)
            try: F_cont = batch0["x_cont"].shape[-1]
            except: F_cont = base_cfg.get("num_continuous_features", 0)
            try:
                num_in_deg  = int(batch0["in_degree"].max().item()) + 1
                num_out_deg = int(batch0["out_degree"].max().item()) + 1
            except:
                num_in_deg  = base_cfg.get("num_in_degree", 5)
                num_out_deg = base_cfg.get("num_out_degree", 5)
            try: num_edges = batch0["attn_edge_type"].shape[-1]
            except: num_edges = base_cfg.get("num_edges", 14)

            base_cfg.update({
                "num_categorical_features": F_cat,
                "num_continuous_features":  F_cont,
                "num_in_degree": DEG_CLAMP_MAX + 1,
                "num_out_degree": DEG_CLAMP_MAX + 1,
                "num_edges": num_edges,
                "num_spatial": base_cfg.get("num_spatial", 512),
                "deg_clip_max" : 6
            })
            print("[CONFIG] build end:", gf_tag, "| dims:",
                  {"F_cat": F_cat, "F_cont": F_cont,
                   "in": base_cfg.get("num_in_degree"), "out": base_cfg.get("num_out_degree"),
                   "edges": num_edges})

            # ---- LOSS × GN × OUT_HEAD ----
            for use_gn in USE_GRADNORM_GRID:
                for out_head in OUT_HEAD_GRID:
                    cfg = dict(base_cfg)
                    cfg["use_gradnorm"] = bool(use_gn)

                    # 출력 헤드 설정을 config에 주입
                    cfg.update({
                        "out_num_layers":      out_head["out_num_layers"],
                        "out_hidden_dims":     list(out_head["out_hidden_dims"]),
                        "out_activation":      out_head["out_activation"],
                        "out_final_activation":out_head["out_final_activation"],
                        "out_bias":            out_head["out_bias"],
                        "out_dropout":         out_head["out_dropout"],
                        "out_build_in_forward":out_head["out_build_in_forward"],
                        "out_freeze":          out_head["out_freeze"],
                        "out_init":            out_head["out_init"],
                        "out_const_value":     out_head["out_const_value"],
                    })

                    cfg_slug, cfg_sig = _make_config_slug_and_sig(cfg)

                    for loss_list in LOSS_GRID:
                        count += 1
                        loss_tag = "-".join(loss_list)
                        gn_tag   = "GN" if use_gn else "NoGN"
                        tag = f"{tstamp}__{gf_tag}__{mode}__{gn_tag}__{out_head['tag']}__full_{loss_tag}"
                        save_csv = os.path.join("grid_runs", f"cv_{tag}.csv")

                        print("\n" + "="*100)
                        print(f"[GRID] {count}/{combinations} | {gf_tag} | mode={mode} | {gn_tag} | {out_head['tag']} | full_loss={loss_list}")
                        print(f"[SAVE] {save_csv}")
                        print("="*100)

                        run_cv_and_final_training_milestone(
                            config=cfg,
                            train_csv=TRAIN_CSV,
                            test_csv=TEST_CSV,
                            n_splits=N_SPLITS,
                            save_path=save_csv,
                            loss_functions_full=list(loss_list),
                            num_epochs=NUM_EPOCHS,
                            batch_size=BATCH_SIZE,
                            n_pairs=N_PAIRS,
                            alpha=ALPHA,
                            num_workers=NUM_WORKERS,
                            debug=False,
                            cfg_slug=cfg_slug,
                            cfg_sig=cfg_sig,
                            use_gradnorm=use_gn,

                            # 🔻 마일스톤 완전 OFF (그리드 속도 ↑)
                            save_milestones=[],
                            draw_overlays_on_milestone=False,
                            figure_milestones=[],
                        )

                        # 간단 메타만 누적
                        # (세부 결과는 각 csv에 저장됨)
                        # 원하면 더 많은 열 추가 가능
                        master_summary.append({
                            "tag": tag,
                            "global_features": gf_tag,
                            "mode": mode,
                            "use_gradnorm": use_gn,
                            "out_head": out_head["tag"],
                            "loss_full": loss_tag,
                            "cv_results_csv": save_csv,
                        })

    # ---- 요약 저장 ----
    summary_path = os.path.join("grid_runs", f"grid_summary_{tstamp}.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["tag","global_features","mode","use_gradnorm","out_head","loss_full","cv_results_csv"]
        )
        writer.writeheader(); writer.writerows(master_summary)
    print(f"\n✅ Done. Master summary saved to: {summary_path}")

if __name__ == "__main__":
    main()
