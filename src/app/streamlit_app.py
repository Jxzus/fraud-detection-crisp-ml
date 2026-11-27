"""Prototipo interactivo consolidado en Streamlit para sustentación en vivo (Fases 5 y 6 CRISP-ML(Q) — Hito 4).

Integra en una interfaz ejecutiva 100% en español de 4 pestañas:
1. Simulador en Vivo y Casos Reales de Prueba (TN, TP, Adulto Mayor Rescatado, FP_01 y FN_01),
   comparando en tiempo real FLAML (LightGBM) frente a la Línea Base (Regresión Logística) bajo
   umbrales equitativos por edad calibrados en validación (Delta FPR = 0.0070 <= 0.05).
2. Tabla comparativa de modelos (Validación Cruzada 5 pliegues y Prueba) y curvas PR / ROC (Figuras 06 y 07).
3. Auditoría de IA Responsable (Equidad por subgrupos, Figura 08) y Monitoreo en Producción Fase 6
   mediante Índice de Estabilidad Poblacional (PSI) y evolución mensual (Figura 10).
4. Explorador interactivo de los 12 casos reales de error (6 FP + 6 FN) auditados en Prueba (Figura 09).

Ejecución:
    streamlit run src/app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd
import streamlit as st

from src.config import EXPERIMENTS_DIR, SEED
from src.features.preprocessing import replace_negative_sentinels_df

FIGURES_DIR = EXPERIMENTS_DIR / "figures"

FEATURE_LABELS_ES: dict[str, str] = {
    "customer_age": "Edad del solicitante (años)",
    "income": "Cuantil de ingresos",
    "credit_risk_score": "Puntaje de riesgo crediticio",
    "proposed_credit_limit": "Cupo de crédito solicitado",
    "name_email_similarity": "Similitud nombre-correo",
    "employment_status": "Estado laboral",
    "housing_status": "Estado de vivienda",
    "payment_type": "Tipo de pago",
    "source": "Canal de origen",
    "device_os": "Sistema operativo del dispositivo",
    "keep_alive_session": "Sesión persistente activa",
    "phone_home_valid": "Teléfono fijo válido",
    "phone_mobile_valid": "Teléfono móvil válido",
    "email_is_free": "Correo de proveedor gratuito",
    "has_other_cards": "Posee otras tarjetas bancarias",
    "foreign_request": "Solicitud desde el extranjero",
    "prev_address_months_count": "Antigüedad en domicilio previo (meses)",
    "current_address_months_count": "Antigüedad en domicilio actual (meses)",
    "bank_months_count": "Antigüedad de relación bancaria (meses)",
    "days_since_request": "Días transcurridos desde la solicitud",
    "intended_balcon_amount": "Monto proyectado de transferencia de saldo",
    "zip_count_4w": "Solicitudes en mismo código postal (4 sem.)",
    "velocity_6h": "Velocidad de solicitudes (6 horas)",
    "velocity_24h": "Velocidad de solicitudes (24 horas)",
    "velocity_4w": "Velocidad de solicitudes (4 semanas)",
    "bank_branch_count_8w": "Visitas a sucursales bancarias (8 sem.)",
    "date_of_birth_distinct_emails_4w": "Correos distintos con misma fecha nac. (4 sem.)",
    "session_length_in_minutes": "Duración de la sesión (minutos)",
    "device_distinct_emails_8w": "Correos distintos en el dispositivo (8 sem.)",
    "device_fraud_count": "Conteo histórico de fraude en dispositivo",
    "month": "Mes de operación (0 a 7)",
}

MODEL_NAMES_ES: dict[str, str] = {
    "baseline_logreg_naive_050": "1. Línea Base Regresión Logística (umbral fijo 0.50)",
    "baseline_logreg_balanced": "2. Línea Base Regresión Logística Balanceada (umbral calibrado en Val)",
    "logreg_smote_infold": "3. Regresión Logística + SMOTE en pliegues (0.1)",
    "lgbm_smote_infold": "4. LightGBM + SMOTE en pliegues (0.1)",
    "flaml_best_lgbm": "5. Mejor Modelo FLAML (LightGBM, umbral global Val)",
    "flaml_best_global_tau": "5. Mejor Modelo FLAML (LightGBM, umbral global Val)",
    "flaml_best_lgbm_age_mitigated": "6. Mejor Modelo FLAML (LightGBM + Mitigación Etaria en Val)",
    "flaml_best_age_group_mitigated": "6. Mejor Modelo FLAML (LightGBM + Mitigación Etaria en Val)",
}

OS_LABELS_ES: dict[str, str] = {
    "windows": "Windows",
    "other": "Otro sistema",
    "linux": "Linux",
    "macintosh": "Macintosh (macOS)",
    "x11": "X11 (Unix)",
}

AGE_GROUP_LABELS_ES: dict[str, str] = {
    "age_<50": "Menores de 50 años (< 50)",
    "age_>=50": "Mayores o iguales a 50 años (>= 50)",
}

WINDOW_LABELS_ES: dict[str, str] = {
    "months_0_2_early": "Ventana Temprana (Meses 0 a 2)",
    "months_3_5_mid": "Ventana Intermedia (Meses 3 a 5)",
    "months_6_7_late_peak": "Ventana Reciente / Pico (Meses 6 a 7)",
}

st.set_page_config(
    page_title="Detección de Fraude Bancario | CRISP-ML(Q) Hito 4",
    layout="wide",
)


@st.cache_resource
def load_models() -> tuple[dict[str, Any] | None, Any | None]:
    """Carga en caché los artefactos serializados de FLAML (lgbm) y Línea Base (LogReg)."""
    flaml_path = EXPERIMENTS_DIR / "models" / "flaml_best.joblib"
    base_path = EXPERIMENTS_DIR / "models" / "baseline_logreg.joblib"
    flaml_bundle = joblib.load(flaml_path) if flaml_path.is_file() else None
    base_pipe = joblib.load(base_path) if base_path.is_file() else None
    return flaml_bundle, base_pipe


@st.cache_data
def load_json_artifact(filename: str) -> dict[str, Any] | None:
    """Lee un artefacto JSON de experiments/ si existe."""
    path = EXPERIMENTS_DIR / filename
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def explain_local_risk_drivers(record: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Genera explicaciones causales locales en español (factor, dirección, justificación)."""
    drivers: list[tuple[str, str, str]] = []
    limit_val = float(record.get("proposed_credit_limit", 500.0))
    if limit_val >= 1500.0:
        drivers.append(
            (
                f"Cupo de crédito solicitado = ${limit_val:.0f}",
                "Incrementa riesgo (+)",
                "Los cupos altos (>= $1.500) concentran intentos de maximizar extracción en fraude de apertura.",
            )
        )
    elif limit_val <= 300.0:
        drivers.append(
            (
                f"Cupo de crédito solicitado = ${limit_val:.0f}",
                "Reduce riesgo (-)",
                "Cupo inicial conservador asociado a menor exposición financiera.",
            )
        )

    sim_val = float(record.get("name_email_similarity", 0.5))
    if sim_val < 0.20:
        drivers.append(
            (
                f"Similitud nombre-correo = {sim_val:.3f}",
                "Incrementa riesgo (+)",
                "Baja correspondencia léxica entre el nombre del titular y la dirección de correo (2.º predictor global).",
            )
        )
    elif sim_val >= 0.60:
        drivers.append(
            (
                f"Similitud nombre-correo = {sim_val:.3f}",
                "Reduce riesgo (-)",
                "Alta consistencia entre la identidad declarada y el correo electrónico.",
            )
        )

    addr_months = float(record.get("current_address_months_count", 36.0))
    if addr_months >= 80.0:
        drivers.append(
            (
                f"Antigüedad en domicilio actual = {addr_months:.0f} meses",
                "Factor contextual (1.er predictor)",
                "Mayor estabilidad domiciliaria reduce el riesgo basal en jóvenes, aunque interactúa con edad >= 50 años.",
            )
        )
    elif 0 <= addr_months <= 12.0:
        drivers.append(
            (
                f"Antigüedad en domicilio actual = {addr_months:.0f} meses",
                "Incrementa riesgo (+)",
                "Cambio reciente de domicilio o baja trazabilidad residencial.",
            )
        )

    dev_os = str(record.get("device_os", "other"))
    dev_os_es = OS_LABELS_ES.get(dev_os, dev_os)
    if dev_os == "windows":
        drivers.append(
            (
                f"Sistema operativo = {dev_os_es}",
                "Incrementa riesgo (+)",
                "El 78.3% de los fraudes capturados provienen de sesiones de escritorio en Windows.",
            )
        )
    else:
        drivers.append(
            (
                f"Sistema operativo = {dev_os_es}",
                "Reduce riesgo (-)",
                "Sistema operativo con menor tasa basal de ataques automatizados en el conjunto de datos.",
            )
        )

    keep_alive = int(record.get("keep_alive_session", 1))
    if keep_alive == 0:
        drivers.append(
            (
                "Sesión persistente = No (0)",
                "Incrementa riesgo (+)",
                "Sesión sin persistencia (frecuente en navegación privada o automatizada: 77.1% de los fraudes).",
            )
        )
    else:
        drivers.append(
            (
                "Sesión persistente = Sí (1)",
                "Reduce riesgo (-)",
                "Sesión persistente estándar de usuario bancario recurrente.",
            )
        )

    phone_home = int(record.get("phone_home_valid", 0))
    if phone_home == 1:
        drivers.append(
            (
                "Teléfono fijo válido = Sí (1)",
                "Reduce riesgo (-)",
                "Verificación positiva de línea fija residencial (4.º predictor de mayor importancia).",
            )
        )
    else:
        drivers.append(
            (
                "Teléfono fijo válido = No (0)",
                "Incrementa riesgo (+)",
                "Ausencia de teléfono fijo residencial verificable.",
            )
        )

    crs = int(record.get("credit_risk_score", 120))
    if crs >= 190:
        drivers.append(
            (
                f"Puntaje de riesgo crediticio = {crs}",
                "Incrementa riesgo (+)",
                "Las identidades sintéticas suelen fabricar puntajes crediticios artificialmente altos para pedir cupos máximos.",
            )
        )
    return drivers


flaml_bundle, baseline_pipe = load_models()
full_results = load_json_artifact("latest_full_results.json")
error_audit = load_json_artifact("error_analysis_hito3.json")
drift_report = load_json_artifact("drift_monitoring_hito4.json")

st.title("Sistema de Detección de Fraude en Apertura de Cuentas Digitales")
st.caption(
    f"Metodología CRISP-ML(Q) (Fases 1 a 6) | Ruta C (Aprendizaje Automático) | Conjunto de Datos BAF (NeurIPS 2022) | Semilla = {SEED}"
)

# Barra lateral de control operativo
st.sidebar.header("Política Operativa de Decisión")
policy_mode = st.sidebar.radio(
    "Modo de umbral de clasificación:",
    options=[
        "Equitativo por Edad (Calibrado en Validación: Brecha FPR <= 5%)",
        "Global Estándar (Calibrado en Validación: umbral = 0.0355)",
        "Umbral Manual Interactivo",
    ],
    index=0,
    help="Define la regla operativa aplicada sobre la probabilidad de fraude estimada por LightGBM.",
)

manual_tau = st.sidebar.slider(
    "Umbral manual de decisión (solo en modo Manual)",
    min_value=0.005,
    max_value=0.950,
    value=0.0355,
    step=0.005,
    disabled=(policy_mode != "Umbral Manual Interactivo"),
)

st.sidebar.markdown("---")
st.sidebar.subheader("Resumen Ejecutivo (Prueba = 15.000)")
st.sidebar.metric("Mejor AUC-PR (Validación Cruzada)", "0.1797", "+20.25% vs. Línea Base (0.1494)")
st.sidebar.metric("Sensibilidad a FPR <= 5% (Prueba)", "50.30% (83/165)", "FPR en Prueba = 4.77% (<= 5%)")
st.sidebar.metric("Brecha Etaria (Delta FPR)", "0.70% (0.0070)", "-91.1% vs. sin mitigar (7.86%)")
st.sidebar.metric("Estabilidad de Puntaje (PSI)", "0.0176 (ESTABLE)", "Meses 0-5 vs. Meses 6-7")

tab_sim, tab_models, tab_fair_drift, tab_errors = st.tabs(
    [
        "1. Simulador en Vivo y Casos Reales",
        "2. Comparativa de Modelos y Curvas",
        "3. IA Responsable y Monitoreo PSI (Fase 6)",
        "4. Auditoría de 12 Casos de Error (FP/FN)",
    ]
)

with tab_sim:
    st.subheader("Evaluación en Vivo de Solicitudes de Apertura y Casos Reales de Prueba")
    presets_dict = (drift_report or {}).get("live_demo_presets", {})
    preset_keys = list(presets_dict.keys())
    preset_labels = {
        k: f"{presets_dict[k]['title']} [Fila de Prueba #{presets_dict[k]['test_index']}]"
        for k in preset_keys
    }
    preset_labels["CUSTOM"] = "Modo Personalizado — Ajustar parámetros manualmente"

    selected_preset_key = st.selectbox(
        "Seleccione un caso real del conjunto de Prueba (15.000 filas) o configure uno personalizado:",
        options=preset_keys + ["CUSTOM"],
        format_func=lambda k: preset_labels.get(k, k),
    )

    if selected_preset_key != "CUSTOM" and selected_preset_key in presets_dict:
        preset_obj = presets_dict[selected_preset_key]
        default_feats = preset_obj["features"]
        etiqueta_real_es = "Fraude Real (1)" if int(preset_obj["y_true"]) == 1 else "Solicitud Legítima (0)"
        st.info(
            f"**{preset_obj['title']}** (Fila de Prueba `#{preset_obj['test_index']}`, etiqueta real: "
            f"**{etiqueta_real_es}**): {preset_obj['explanation']}"
        )
    else:
        preset_obj = None
        default_feats = {
            "income": 0.5,
            "name_email_similarity": 0.65,
            "prev_address_months_count": -1.0,
            "current_address_months_count": 36.0,
            "customer_age": 34,
            "days_since_request": 0.02,
            "intended_balcon_amount": -1.0,
            "payment_type": "AA",
            "zip_count_4w": 1200,
            "velocity_6h": 4500.0,
            "velocity_24h": 4200.0,
            "velocity_4w": 4800.0,
            "bank_branch_count_8w": 10,
            "date_of_birth_distinct_emails_4w": 5,
            "employment_status": "CA",
            "credit_risk_score": 120,
            "email_is_free": 1,
            "housing_status": "BC",
            "phone_home_valid": 1,
            "phone_mobile_valid": 1,
            "bank_months_count": 24.0,
            "has_other_cards": 0,
            "proposed_credit_limit": 500.0,
            "foreign_request": 0,
            "source": "INTERNET",
            "session_length_in_minutes": 5.5,
            "device_os": "other",
            "keep_alive_session": 1,
            "device_distinct_emails_8w": 1.0,
            "device_fraud_count": 0,
            "month": 3,
        }

    col_form, col_result = st.columns([1.15, 1.0])

    with col_form:
        with st.form("hito4_live_form"):
            st.markdown("**Atributos Principales de la Solicitud Bancaria**")
            c1, c2, c3 = st.columns(3)
            customer_age = c1.number_input(
                "Edad del solicitante (años)",
                18,
                90,
                int(default_feats["customer_age"]),
                step=1,
            )
            income = c2.slider(
                "Cuantil de ingresos (0.1 a 0.9)",
                0.1,
                0.9,
                float(round(default_feats["income"], 1)),
                0.1,
            )
            proposed_credit_limit = c3.number_input(
                "Cupo de crédito solicitado ($)",
                190.0,
                2100.0,
                float(default_feats["proposed_credit_limit"]),
                step=100.0,
            )

            name_email_similarity = c1.slider(
                "Similitud nombre-correo (0 a 1)",
                0.0,
                1.0,
                float(round(default_feats["name_email_similarity"], 3)),
                0.01,
            )
            current_address_months_count = c2.number_input(
                "Antigüedad en domicilio actual (meses)",
                -1.0,
                450.0,
                float(default_feats["current_address_months_count"]),
                step=6.0,
            )
            credit_risk_score = c3.number_input(
                "Puntaje de riesgo crediticio",
                -190,
                400,
                int(default_feats["credit_risk_score"]),
                step=5,
            )

            os_options = ["windows", "other", "linux", "macintosh", "x11"]
            default_os = str(default_feats["device_os"])
            device_os = c1.selectbox(
                "Sistema operativo del dispositivo",
                os_options,
                index=os_options.index(default_os) if default_os in os_options else 1,
                format_func=lambda k: OS_LABELS_ES.get(k, k),
            )

            emp_options = ["CA", "CB", "CC", "CD", "CE", "CF", "CG"]
            default_emp = str(default_feats["employment_status"])
            employment_status = c2.selectbox(
                "Categoría de estado laboral",
                emp_options,
                index=emp_options.index(default_emp) if default_emp in emp_options else 0,
            )

            keep_alive_session = c3.selectbox(
                "Sesión persistente activa",
                [1, 0],
                index=0 if int(default_feats["keep_alive_session"]) == 1 else 1,
                format_func=lambda v: "Sí (1)" if v == 1 else "No (0)",
            )

            phone_home_valid = c1.selectbox(
                "Teléfono fijo residencial válido",
                [1, 0],
                index=0 if int(default_feats["phone_home_valid"]) == 1 else 1,
                format_func=lambda v: "Sí (1)" if v == 1 else "No (0)",
            )
            has_other_cards = c2.selectbox(
                "Posee otras tarjetas bancarias",
                [0, 1],
                index=1 if int(default_feats["has_other_cards"]) == 1 else 0,
                format_func=lambda v: "Sí (1)" if v == 1 else "No (0)",
            )
            month_val = c3.number_input(
                "Mes de la solicitud (0 a 7)",
                0,
                7,
                int(default_feats["month"]),
                step=1,
            )

            st.form_submit_button("Evaluar Solicitud y Generar Diagnóstico Causal")

    live_record_dict = dict(default_feats)
    live_record_dict.update(
        {
            "customer_age": int(customer_age),
            "income": float(income),
            "proposed_credit_limit": float(proposed_credit_limit),
            "name_email_similarity": float(name_email_similarity),
            "current_address_months_count": float(current_address_months_count),
            "credit_risk_score": int(credit_risk_score),
            "device_os": str(device_os),
            "employment_status": str(employment_status),
            "keep_alive_session": int(keep_alive_session),
            "phone_home_valid": int(phone_home_valid),
            "has_other_cards": int(has_other_cards),
            "month": int(month_val),
        }
    )
    sample_df = pd.DataFrame([live_record_dict])

    with col_result:
        st.markdown("**Resultado de Inferencia del Agente en Tiempo Real**")
        if flaml_bundle is not None:
            prob_flaml = float(
                flaml_bundle["automl"].predict_proba(replace_negative_sentinels_df(sample_df))[0, 1]
            )
            age_group_key = "age_>=50" if int(customer_age) >= 50 else "age_<50"
            age_group_es = AGE_GROUP_LABELS_ES[age_group_key]
            tau_equitable = float(flaml_bundle["age_group_thresholds"][age_group_key])
            tau_global = float(flaml_bundle["threshold"])

            if policy_mode.startswith("Equitativo"):
                active_tau = tau_equitable
                policy_tag = f"Umbral equitativo ({age_group_es})"
            elif policy_mode.startswith("Global"):
                active_tau = tau_global
                policy_tag = "Umbral global de Validación"
            else:
                active_tau = float(manual_tau)
                policy_tag = "Umbral manual personalizado"

            is_fraud_flaml = prob_flaml >= active_tau
            m1, m2 = st.columns(2)
            m1.metric(
                "Probabilidad de Fraude (FLAML LightGBM)",
                f"{prob_flaml:.4f} ({prob_flaml * 100:.2f}%)",
                delta=f"{policy_tag}: {active_tau:.4f}",
            )

            if baseline_pipe is not None:
                prob_base = float(baseline_pipe.predict_proba(sample_df)[0, 1])
                m2.metric(
                    "Probabilidad Línea Base (Reg. Logística)",
                    f"{prob_base:.4f} ({prob_base * 100:.2f}%)",
                    delta="Umbral Línea Base = 0.8173",
                )

            if is_fraud_flaml:
                st.error(
                    f"**VEREDICTO DEL AGENTE: ALERTA DE FRAUDE / REVISIÓN MANUAL** "
                    f"(Probabilidad `{prob_flaml:.4f}` >= Umbral `{active_tau:.4f}`)"
                )
            else:
                st.success(
                    f"**VEREDICTO DEL AGENTE: SOLICITUD APROBADA SIN FRICCIÓN** "
                    f"(Probabilidad `{prob_flaml:.4f}` < Umbral `{active_tau:.4f}`)"
                )

            pred_global = prob_flaml >= tau_global
            pred_eq = prob_flaml >= tau_equitable
            st.caption(
                f"Comparación de políticas para **{age_group_es}**: "
                f"Con **umbral global único ({tau_global:.4f})** -> `{'BLOQUEO / ALERTA' if pred_global else 'APROBADA'}` | "
                f"Con **umbral equitativo por edad ({tau_equitable:.4f})** -> `{'BLOQUEO / ALERTA' if pred_eq else 'APROBADA'}`."
            )

            st.markdown("**Factores Causales Locales Detectados en la Solicitud**")
            drivers = explain_local_risk_drivers(live_record_dict)
            drivers_df = pd.DataFrame(
                drivers, columns=["Atributo y Valor", "Efecto en el Riesgo", "Justificación de Negocio"]
            )
            st.dataframe(drivers_df, use_container_width=True, hide_index=True)
        else:
            st.warning("Ejecute el entrenamiento del modelo para habilitar la evaluación en tiempo real.")

with tab_models:
    st.subheader("Comparativa Experimental de Arquitecturas (Fases 4 y 5 CRISP-ML(Q))")
    if full_results is not None:
        models_dict = full_results.get("models", {})
        rows_leaderboard = []
        for m_name, m_data in models_dict.items():
            cv_d = m_data.get("cv_5fold", {})
            test_d = m_data.get("test_metrics", {})
            fair_age = m_data.get("subgroup_fairness_test", {}).get("age_group", {})
            rows_leaderboard.append(
                {
                    "Arquitectura / Configuración": MODEL_NAMES_ES.get(m_name, m_name),
                    "Validación Cruzada AUC-PR (Media ± Desv.)": (
                        f"{cv_d.get('ap_mean', 0):.4f} ± {cv_d.get('ap_std', 0):.4f}"
                        if "ap_mean" in cv_d
                        else "Calibración post-hoc en Validación"
                    ),
                    "Prueba AUC-PR": round(float(test_d.get("ap", 0)), 4),
                    "Prueba ROC-AUC": round(float(test_d.get("roc_auc", 0)), 4),
                    "Sensibilidad en Prueba (FPR <= 5%)": f"{100.0 * float(test_d.get('recall', 0)):.2f}%",
                    "Falsos Positivos en Prueba (FPR)": f"{100.0 * float(test_d.get('fpr', 0)):.2f}%",
                    "Puntaje F1 en Prueba": round(float(test_d.get("f1", 0)), 4),
                    "Brecha Etaria (Delta FPR)": round(float(fair_age.get("max_fpr_gap", 0)), 4),
                }
            )
        st.dataframe(pd.DataFrame(rows_leaderboard), use_container_width=True, hide_index=True)

    c_fig6, c_fig7 = st.columns(2)
    fig6_path = FIGURES_DIR / "06_model_comparison_cv_test.png"
    fig7_path = FIGURES_DIR / "07_pr_roc_curves_hito3.png"
    if fig6_path.is_file():
        c_fig6.image(str(fig6_path), caption="Figura 6: Comparativa de Modelos en Validación Cruzada y Prueba")
    if fig7_path.is_file():
        c_fig7.image(
            str(fig7_path),
            caption="Figura 7: Curvas Precisión-Sensibilidad (PR) y ROC en Prueba (15.000 filas)",
        )

with tab_fair_drift:
    st.subheader("Auditoría de Equidad (IA Responsable) y Monitoreo de Deriva Temporal (Fase 6)")
    c_f8, c_f10 = st.columns(2)
    fig8_path = FIGURES_DIR / "08_fairness_mitigation_age_fpr.png"
    fig10_path = FIGURES_DIR / "10_temporal_drift_psi_monitoring.png"
    if fig8_path.is_file():
        c_f8.image(
            str(fig8_path),
            caption="Figura 8: Reducción del 91.1% en la brecha de falsos positivos por edad (0.0786 -> 0.0070)",
        )
    if fig10_path.is_file():
        c_f10.image(
            str(fig10_path),
            caption="Figura 10: Índice de Estabilidad Poblacional (PSI) y Desempeño Mensual en Prueba",
        )

    if drift_report is not None:
        col_psi, col_win = st.columns([1.1, 1.0])
        with col_psi:
            st.markdown("**Ranking de Deriva por Atributo (PSI: Meses 0-5 vs. Meses 6-7)**")
            raw_psi_list = drift_report.get("feature_psi_ranking", [])
            psi_rows_es = [
                {
                    "Atributo Monitoreado": FEATURE_LABELS_ES.get(item["feature"], item["feature"]),
                    "Índice PSI (M0-5 vs M6-7)": item["psi_months_0_5_vs_6_7"],
                    "Estado Operativo": item["status"],
                    "Media Ref. (Meses 0-5)": item["ref_mean"],
                    "Media Reciente (Meses 6-7)": item["late_mean"],
                }
                for item in raw_psi_list
            ]
            st.dataframe(pd.DataFrame(psi_rows_es), use_container_width=True, hide_index=True)
        with col_win:
            st.markdown("**Desempeño por Ventana Temporal en el Conjunto de Prueba**")
            win_dict = drift_report.get("temporal_windows_evaluation", {})
            win_rows_es = []
            for k, v in win_dict.items():
                win_rows_es.append(
                    {
                        "Ventana Temporal": WINDOW_LABELS_ES.get(k, k),
                        "Registros": v["rows"],
                        "Fraudes Reales": v["positives"],
                        "Prevalencia (%)": f"{v['fraud_prevalence_pct']:.3f}%",
                        "AUC-PR": v["ap"],
                        "ROC-AUC": v["roc_auc"],
                        "Sensibilidad (Recall)": f"{v['recall'] * 100:.2f}%",
                        "FPR Operativo": f"{v['fpr'] * 100:.2f}%",
                        "Brecha Etaria": v["age_fpr_gap"],
                    }
                )
            st.dataframe(pd.DataFrame(win_rows_es), use_container_width=True, hide_index=True)
            st.info(
                "**Política de Gobernanza Fase 6:** Aunque las velocidades de solicitud en 4 semanas (`PSI = 2.94`) y 6 horas (`PSI = 0.92`) "
                "presentan deriva en los meses 6 y 7, el ensamble `LightGBM` es altamente resiliente porque asigna mayor peso "
                "a la antigüedad domiciliaria y a la similitud nombre-correo, manteniendo el **PSI del puntaje predicho en `0.0176` (ESTABLE)**. "
                "No obstante, el aumento de prevalencia en los meses 6 y 7 (`1.24%`) eleva la tasa de falsos positivos a `6.04%`, activando la regla de "
                "recalibración mensual de umbrales en ventana móvil."
            )

with tab_errors:
    st.subheader("Auditoría Profunda de 12 Casos Reales de Error en Prueba (6 Falsos Positivos + 6 Falsos Negativos)")
    fig9_path = FIGURES_DIR / "09_feature_importance_and_errors.png"
    if fig9_path.is_file():
        st.image(
            str(fig9_path),
            caption="Figura 9: Importancia de Características (LightGBM) y Perfiles de Errores (TP, FP, FN, TN)",
        )
    if error_audit is not None:
        cases_list = error_audit.get("cases", [])
        case_map = {c["case_id"]: c for c in cases_list}

        def _format_err_case(cid: str) -> str:
            c = case_map[cid]
            tipo_es = "Falso Positivo (Cliente Legítimo Rechazado)" if c["error_type"] == "FP" else "Falso Negativo (Fraude No Detectado)"
            return f"Fila #{c['test_row_index']} — {tipo_es} | Probabilidad = {c['predicted_prob']:.4f}"

        selected_err_id = st.selectbox(
            "Seleccione un caso individual auditado para inspeccionar sus atributos en español:",
            options=list(case_map.keys()),
            format_func=_format_err_case,
        )
        if selected_err_id in case_map:
            c_obj = case_map[selected_err_id]
            tipo_largo = "Falso Positivo (FP)" if c_obj["error_type"] == "FP" else "Falso Negativo (FN)"
            etiqueta_real = "Fraude Real (1)" if int(c_obj["y_true"]) == 1 else "Solicitud Legítima (0)"
            prediccion_str = "Alerta de Fraude (1)" if int(c_obj["y_pred"]) == 1 else "Solicitud Aprobada (0)"
            grupo_edad_es = AGE_GROUP_LABELS_ES.get(c_obj["age_group"], c_obj["age_group"])
            st.markdown(
                f"**Fila de Prueba `#{c_obj['test_row_index']}`** | Tipo de error: **{tipo_largo}** | "
                f"Realidad: **{etiqueta_real}** | Decisión del modelo: **{prediccion_str}** | "
                f"Probabilidad estimada: **`{c_obj['predicted_prob']:.4f}`** | "
                f"Umbral aplicado: **`{c_obj['active_threshold_tau']:.4f}`** ({grupo_edad_es})"
            )
            st.write("**Factores causales identificados:**", ", ".join(c_obj.get("causal_drivers", [])))
            feats_es = [
                {
                    "Atributo de la Solicitud": FEATURE_LABELS_ES.get(k, k),
                    "Valor Registrado": OS_LABELS_ES.get(str(v), v) if k == "device_os" else v,
                }
                for k, v in c_obj.get("features", {}).items()
            ]
            st.dataframe(pd.DataFrame(feats_es), use_container_width=True, hide_index=True)
