"""HormAI backend: API Flask que sirve los modelos de predicción en FIV.

Endpoints:
    GET  /health                  -> estado del servicio
    POST /predecir/aspirados      -> nº de ovocitos aspirados (regresión, XGBoost)
    POST /predecir/maduros        -> grupo de ovocitos maduros MII (clasificación, CatBoost)
    POST /predecir/calidad        -> grupo de calidad ovocitaria (clasificación, CatBoost)
    GET  /                        -> interfaz web (frontend/index.html)
"""
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "modelos"
FRONTEND_DIR = BASE_DIR.parent / "frontend"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("hormai")

app = Flask(__name__)
CORS(app)

# Modelos y métricas de validación (obtenidas en HormAI.ipynb)
modelo_aspirados = joblib.load(MODELS_DIR / "aspirados_xgb.pkl")
modelo_mii = joblib.load(MODELS_DIR / "maduros_catboost.pkl")
modelo_calidad = joblib.load(MODELS_DIR / "calidad_catboost.pkl")
METRICAS = json.loads((MODELS_DIR / "metricas.json").read_text(encoding="utf-8"))

# --- Esquemas de entrada -----------------------------------------------------

# Aspirados: claves de la petición -> columnas con las que se entrenó el modelo
CAMPOS_ASPIRADOS = {
    "edad": "PATIENT AGE",
    "bmi": "PATIENT BMI",
    "amh": "ANTIUMULLERIANA_DE",
    "n_folic_antral_der": "N_FOLIC_ANTRAL_DER_IN.-",
    "n_folic_antral_izq": "N_FOLIC_ANTRAL_IZQ_IN.-",
    "dosis_total": "DOSIS TOTAL",
    "rfa": "RFA",
    "estim_final_cod": "ESTIMULACIÓN FINAL COD",
    "dias_estim_e_cl": "dias_estim_e_cl.-",
    "p4_dhcg_de": "P4_DHCG_DE.-",
    "nivel_fsh_h_de": "NIVEL_FSH_H_DE.-_OK",
    "ult_lin_endom": "ULT_LIN_ENDOM",
    "amp_fsh_e_cl": "ampollas_fsh_e_cl.-",
    "amp_lh_e_cl": "ampollas_lh_e_cl.-",
}
MODIFICABLES_ASPIRADOS = ["dosis_total", "rfa", "dias_estim_e_cl", "amp_fsh_e_cl", "amp_lh_e_cl"]

COLUMNAS_MADUROS = [
    "PATIENT AGE", "PATIENT BMI", "ANTIUMULLERIANA_DE", "N_FOLIC_ANTRAL_DER_IN.-",
    "N_FOLIC_ANTRAL_IZQ_IN.-", "DOSIS TOTAL", "RFA", "ESTIMULACIÓN FINAL COD",
    "ASPIRADOS_PREDICT", "NIVEL_FSH_H_DE.-_OK", "P4_DHCG_DE.-", "dias_estim_e_cl.-",
    "ampollas_fsh_e_cl.-", "ampollas_lh_e_cl.-",
]
COLUMNAS_CALIDAD = COLUMNAS_MADUROS + [
    "d2_celulas.-", "d3_celulas.-", "dia5.-", "OVO_MII_INSEMIN_IN.-_OK_GRUPO",
]
CATEGORICAS = {"ESTIMULACIÓN FINAL COD", "d2_celulas.-", "d3_celulas.-", "dia5.-",
               "OVO_MII_INSEMIN_IN.-_OK_GRUPO"}

RANGOS_MADUROS = {
    "Bajo numero de maduracion": "[1-8]",
    "Medio numero de maduracion": "[8-14]",
    "Alto numero de maduracion": "[14-40]",
}
RECOMENDACION_MADUROS = {
    "Alto numero de maduracion": "Respuesta ovárica favorable. No parecen necesarios cambios en el protocolo; mantener seguimiento individualizado.",
    "Medio numero de maduracion": "Respuesta parcial. Valorar un ajuste progresivo de la dosis de FSH y revisar el momento del disparo de hCG.",
    "Bajo numero de maduracion": "Maduración incompleta. Reevaluar el protocolo hormonal (dosis o duración de la estimulación) y el momento del disparo.",
}
RANGOS_CALIDAD = {
    "Maduros con alta calidad": "[A-B]",
    "Maduros con media calidad": "[C-D]",
    "Maduros con baja calidad": "[E]",
}
RECOMENDACION_CALIDAD = {
    "Maduros con alta calidad": "Buena calidad ovocitaria. Mantener el protocolo salvo indicación clínica.",
    "Maduros con media calidad": "Calidad intermedia. Revisar el protocolo de estimulación y el momento del disparo de hCG.",
    "Maduros con baja calidad": "Calidad baja. Valorar cambio de protocolo, días de estimulación o dosis de gonadotropinas.",
}

AVISO = "Herramienta de apoyo a la decisión clínica. No sustituye el criterio médico."


class EntradaInvalida(ValueError):
    pass


def _fila(data: dict, columnas: list[str]) -> pd.DataFrame:
    faltan = [c for c in columnas if c not in data]
    if faltan:
        raise EntradaInvalida(f"Faltan campos: {', '.join(faltan)}")
    valores = [str(data[c]) if c in CATEGORICAS else float(data[c]) for c in columnas]
    return pd.DataFrame([valores], columns=columnas)


def _clase(pred) -> str:
    valor = pred[0]
    return str(valor[0]) if isinstance(valor, (list, np.ndarray)) else str(valor)


def sugerencias_mejora(fila: pd.DataFrame, modelo, modificables: list[str]) -> dict:
    """Análisis 'qué pasaría si': busca el cambio en cada variable modificable
    que más aumenta la predicción. Es exploratorio, no causal."""
    base = float(modelo.predict(fila)[0])
    sugerencias = {}
    for clave in modificables:
        col = CAMPOS_ASPIRADOS[clave]
        mejor_delta, mejor_mejora = None, 0.0
        actual = float(fila[col].iloc[0])
        if actual <= 0:
            continue
        # Solo cambios realistas: ±5 %, ±10 % y ±20 % del valor actual
        for factor in [-0.2, -0.1, -0.05, 0.05, 0.1, 0.2]:
            delta = round(actual * factor, 2)
            prueba = fila.copy()
            prueba[col] = actual + delta
            mejora = float(modelo.predict(prueba)[0]) - base
            if mejora > mejor_mejora:
                mejor_delta, mejor_mejora = delta, mejora
        if mejor_mejora > 0.5:
            sugerencias[clave] = {"cambio_sugerido": mejor_delta,
                                  "mejora_prediccion": round(mejor_mejora, 2)}
    return sugerencias


@app.errorhandler(EntradaInvalida)
def entrada_invalida(e):
    return jsonify({"error": str(e)}), 400


@app.get("/health")
def health():
    return jsonify({"status": "ok", "modelos": list(METRICAS)})


@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.post("/predecir/aspirados")
def predecir_aspirados():
    data = request.get_json(force=True) or {}
    faltan = [k for k in CAMPOS_ASPIRADOS if k not in data]
    if faltan:
        raise EntradaInvalida(f"Faltan campos: {', '.join(faltan)}")
    fila = pd.DataFrame([[float(data[k]) for k in CAMPOS_ASPIRADOS]],
                        columns=list(CAMPOS_ASPIRADOS.values()))
    pred = float(modelo_aspirados.predict(fila)[0])
    log.info("aspirados pred=%.2f", pred)
    return jsonify({
        "prediccion": round(pred, 2),
        "metricas_validacion": METRICAS["aspirados"],
        "sugerencias_mejora": sugerencias_mejora(fila, modelo_aspirados, MODIFICABLES_ASPIRADOS),
        "aviso": AVISO,
    })


@app.post("/predecir/maduros")
def predecir_maduros():
    fila = _fila(request.get_json(force=True) or {}, COLUMNAS_MADUROS)
    clase = _clase(modelo_mii.predict(fila))
    log.info("maduros pred=%s", clase)
    return jsonify({
        "prediccion": f"{clase} {RANGOS_MADUROS.get(clase, '')}".strip(),
        "metricas_validacion": METRICAS["maduros"],
        "recomendacion_clinica": RECOMENDACION_MADUROS.get(clase, "Revisa los datos introducidos."),
        "aviso": AVISO,
    })


@app.post("/predecir/calidad")
def predecir_calidad():
    fila = _fila(request.get_json(force=True) or {}, COLUMNAS_CALIDAD)
    clase = _clase(modelo_calidad.predict(fila))
    log.info("calidad pred=%s", clase)
    return jsonify({
        "prediccion": f"{clase} {RANGOS_CALIDAD.get(clase, '')}".strip(),
        "metricas_validacion": METRICAS["calidad"],
        "recomendacion_clinica": RECOMENDACION_CALIDAD.get(clase, "Revisa los datos introducidos."),
        "aviso": AVISO,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
