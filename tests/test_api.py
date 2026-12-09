import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app import app  # noqa: E402

PACIENTE = {
    "PATIENT AGE": 34, "PATIENT BMI": 23.5, "ANTIUMULLERIANA_DE": 2.8,
    "N_FOLIC_ANTRAL_DER_IN.-": 8, "N_FOLIC_ANTRAL_IZQ_IN.-": 7, "DOSIS TOTAL": 2250,
    "RFA": 1, "ESTIMULACIÓN FINAL COD": 1, "ASPIRADOS_PREDICT": 12,
    "NIVEL_FSH_H_DE.-_OK": 7.2, "P4_DHCG_DE.-": 0.8, "dias_estim_e_cl.-": 10,
    "ampollas_fsh_e_cl.-": 15, "ampollas_lh_e_cl.-": 5,
}
ASPIRADOS = {
    "edad": 34, "bmi": 23.5, "amh": 2.8, "n_folic_antral_der": 8, "n_folic_antral_izq": 7,
    "dosis_total": 2250, "rfa": 1, "estim_final_cod": 1, "dias_estim_e_cl": 10,
    "p4_dhcg_de": 0.8, "nivel_fsh_h_de": 7.2, "ult_lin_endom": 9.5,
    "amp_fsh_e_cl": 15, "amp_lh_e_cl": 5,
}


@pytest.fixture
def client():
    return app.test_client()


def test_health(client):
    assert client.get("/health").json["status"] == "ok"


def test_aspirados(client):
    r = client.post("/predecir/aspirados", json=ASPIRADOS)
    assert r.status_code == 200
    assert 0 <= r.json["prediccion"] <= 60
    assert "R2" in r.json["metricas_validacion"]


def test_maduros(client):
    r = client.post("/predecir/maduros", json=PACIENTE)
    assert r.status_code == 200
    assert r.json["prediccion"].split(" [")[0] in {
        "Bajo numero de maduracion", "Medio numero de maduracion", "Alto numero de maduracion"}


def test_calidad(client):
    datos = dict(PACIENTE, **{"d2_celulas.-": 4, "d3_celulas.-": 8, "dia5.-": "BL",
                              "OVO_MII_INSEMIN_IN.-_OK_GRUPO": "Medio"})
    r = client.post("/predecir/calidad", json=datos)
    assert r.status_code == 200
    assert "calidad" in r.json["prediccion"]


def test_faltan_campos(client):
    r = client.post("/predecir/maduros", json={"PATIENT AGE": 34})
    assert r.status_code == 400
    assert "Faltan campos" in r.json["error"]
