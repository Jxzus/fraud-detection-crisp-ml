"""Fase 6 de CRISP-ML(Q): Monitoreo de deriva de datos (PSI), deriva temporal y alertas operativas.

Evalúa la estabilidad poblacional (Population Stability Index - PSI) entre los meses iniciales
(referencia: meses 0 a 5) y los meses finales de operación (producción reciente: meses 6 y 7),
así como la evolución de AUC-PR, Recall, FPR y equidad etaria por ventana temporal en Test.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

PSI_WARNING_THRESHOLD: float = 0.10
PSI_CRITICAL_THRESHOLD: float = 0.25


def compute_psi(
    reference: np.ndarray | pd.Series,
    current: np.ndarray | pd.Series,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Calcula el Population Stability Index (PSI) entre una distribución base y una actual.

    Regla estándar bancaria de riesgo (Siddiqi, 2017):
    - PSI < 0.10: Estabilidad poblacional (sin cambio significativo).
    - 0.10 <= PSI < 0.25: Deriva moderada (alerta preventiva de monitoreo).
    - PSI >= 0.25: Deriva crítica (requiere recalibración de umbral o reentrenamiento).
    """
    ref_arr = np.asarray(reference, dtype=np.float64)
    cur_arr = np.asarray(current, dtype=np.float64)
    ref_arr = ref_arr[~np.isnan(ref_arr)]
    cur_arr = cur_arr[~np.isnan(cur_arr)]
    if len(ref_arr) == 0 or len(cur_arr) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    bin_edges = np.unique(np.quantile(ref_arr, quantiles))
    if len(bin_edges) < 2:
        return 0.0
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_arr, bins=bin_edges)
    cur_counts, _ = np.histogram(cur_arr, bins=bin_edges)

    ref_pct = np.clip(ref_counts / max(1, len(ref_arr)), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(1, len(cur_arr)), eps, 1.0)

    psi_val = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(0.0, psi_val)


def classify_psi_status(psi_value: float) -> str:
    """Clasifica la severidad del PSI según umbrales bancarios estándar."""
    if psi_value >= PSI_CRITICAL_THRESHOLD:
        return "CRITICO (reentrenar / recalibrar)"
    if psi_value >= PSI_WARNING_THRESHOLD:
        return "ALERTA_MODERADA (vigilancia)"
    return "ESTABLE"


def generate_drift_monitoring_report(
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    test_probs: np.ndarray,
    y_pred_mitigated: np.ndarray,
    monitored_features: list[str] | None = None,
) -> dict[str, Any]:
    """Genera el reporte completo de Fase 6 (CRISP-ML(Q)) sobre deriva temporal y PSI en Test."""
    if monitored_features is None:
        monitored_features = [
            "current_address_months_count",
            "name_email_similarity",
            "credit_risk_score",
            "proposed_credit_limit",
            "velocity_4w",
            "velocity_6h",
            "days_since_request",
            "income",
            "customer_age",
        ]

    y_arr = np.asarray(y_test, dtype=np.int8)
    prob_arr = np.asarray(test_probs, dtype=np.float64)
    pred_arr = np.asarray(y_pred_mitigated, dtype=np.int8)
    months = X_test["month"].to_numpy(dtype=np.int8)

    ref_mask = months <= 5
    late_mask = months >= 6

    # 1. PSI de características numéricas y del score de probabilidad predicho
    feature_psi_list: list[dict[str, Any]] = []
    for col in monitored_features:
        if col not in X_test.columns:
            continue
        col_vals = X_test[col].to_numpy(dtype=np.float64)
        psi_v = compute_psi(col_vals[ref_mask], col_vals[late_mask], n_bins=10)
        feature_psi_list.append(
            {
                "feature": col,
                "psi_months_0_5_vs_6_7": round(psi_v, 5),
                "status": classify_psi_status(psi_v),
                "ref_mean": round(float(np.nanmean(col_vals[ref_mask])), 4),
                "late_mean": round(float(np.nanmean(col_vals[late_mask])), 4),
            }
        )
    feature_psi_list.sort(key=lambda d: float(d["psi_months_0_5_vs_6_7"]), reverse=True)

    score_psi = compute_psi(prob_arr[ref_mask], prob_arr[late_mask], n_bins=10)

    # 2. Evolución por ventanas temporales en Test (Meses 0-2, Meses 3-5, Meses 6-7)
    windows = [
        ("months_0_2_early", (months >= 0) & (months <= 2)),
        ("months_3_5_mid", (months >= 3) & (months <= 5)),
        ("months_6_7_late_peak", (months >= 6) & (months <= 7)),
    ]
    temporal_windows: dict[str, dict[str, Any]] = {}
    for w_name, w_mask in windows:
        yw = y_arr[w_mask]
        pw = prob_arr[w_mask]
        prw = pred_arr[w_mask]
        age_ge50_w = (X_test["customer_age"].to_numpy()[w_mask] >= 50)

        tn, fp, fn, tp = confusion_matrix(yw, prw, labels=[0, 1]).ravel()
        fpr_w = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        rec_w = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        ap_w = float(average_precision_score(yw, pw)) if yw.sum() > 0 else 0.0
        roc_w = float(roc_auc_score(yw, pw)) if len(np.unique(yw)) > 1 else 0.0

        # Brecha de FPR por edad dentro de la ventana temporal
        fpr_lt, fpr_ge = 0.0, 0.0
        for is_sen, m_grp in ((False, ~age_ge50_w), (True, age_ge50_w)):
            tn_g, fp_g, _, _ = confusion_matrix(yw[m_grp], prw[m_grp], labels=[0, 1]).ravel()
            val_f = float(fp_g / (fp_g + tn_g)) if (fp_g + tn_g) > 0 else 0.0
            if is_sen:
                fpr_ge = val_f
            else:
                fpr_lt = val_f

        temporal_windows[w_name] = {
            "rows": int(w_mask.sum()),
            "positives": int(yw.sum()),
            "fraud_prevalence_pct": round(float(100.0 * yw.mean()), 3),
            "ap": round(ap_w, 4),
            "roc_auc": round(roc_w, 4),
            "recall": round(rec_w, 4),
            "fpr": round(fpr_w, 4),
            "age_fpr_gap": round(abs(fpr_ge - fpr_lt), 4),
        }

    # 3. Desglose mes a mes (0 a 7) en Test
    monthly_series: list[dict[str, Any]] = []
    for m in sorted(np.unique(months).tolist()):
        mm = months == m
        ym = y_arr[mm]
        pm = prob_arr[mm]
        prm = pred_arr[mm]
        tn, fp, fn, tp = confusion_matrix(ym, prm, labels=[0, 1]).ravel()
        fpr_m = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        rec_m = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        ap_m = float(average_precision_score(ym, pm)) if ym.sum() > 0 else 0.0
        monthly_series.append(
            {
                "month": int(m),
                "rows": int(mm.sum()),
                "positives": int(ym.sum()),
                "fraud_rate_pct": round(float(100.0 * ym.mean()), 3),
                "ap": round(ap_m, 4),
                "recall": round(rec_m, 4),
                "fpr": round(fpr_m, 4),
            }
        )

    return {
        "crisp_ml_phase": "Phase 6 - Monitoring and Maintenance",
        "reference_window": "months 0-5",
        "production_window": "months 6-7",
        "predicted_score_psi": round(score_psi, 5),
        "predicted_score_psi_status": classify_psi_status(score_psi),
        "feature_psi_ranking": feature_psi_list,
        "temporal_windows_evaluation": temporal_windows,
        "monthly_test_evolution": monthly_series,
        "governance_sla_policy": {
            "psi_warning_threshold": PSI_WARNING_THRESHOLD,
            "psi_critical_retraining_threshold": PSI_CRITICAL_THRESHOLD,
            "max_operational_fpr_trigger": 0.055,
            "max_subgroup_fpr_gap_trigger": 0.05,
            "recommended_cadence": "Recalibración mensual de umbrales por subgrupo en ventana móvil de validación y reentrenamiento trimestral de LightGBM.",
        },
    }
