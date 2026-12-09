# HormAI – Predicción personalizada en reproducción asistida

HormAI predice, de forma encadenada, variables clave de un ciclo de fecundación in vitro (FIV) a partir de datos clínicos de la paciente y del protocolo de estimulación. Está pensado como **apoyo a la decisión clínica** para el equipo médico, no como sustituto de su criterio.

Proyecto de fin de máster (Máster en Machine Learning e IA, Universidad Europea).

## Qué predice

| Paso | Variable | Tipo | Modelo | Resultado en validación |
|---|---|---|---|---|
| 1 | Nº de ovocitos aspirados | Regresión | XGBoost | MAE 1.48 · RMSE 2.14 · R² 0.93 (hold-out 80/20) |
| 2 | Grupo de ovocitos maduros (MII): bajo / medio / alto | Clasificación | CatBoost | Accuracy 0.85 · F1 macro 0.86 (CV 5 folds) |
| 3 | Grupo de calidad ovocitaria: alta / media / baja | Clasificación | CatBoost con pesos de clase | Accuracy 0.81 · F1 macro 0.80 (hold-out) |
| 4 | Puntuación embrionaria (iDAScore) | Regresión | XGBoost | MAE 0.99 · RMSE 1.56 · R² 0.65 |
| 5 | Implantación | Clasificación binaria | XGBoost | Accuracy 0.55–0.57: no mejora al azar, no se usa |

La predicción de cada paso alimenta al siguiente (por ejemplo, los aspirados predichos son una variable del modelo de maduros).

## Datos

- ~24.600 ciclos con datos clínicos anonimizados y 24 variables: edad, IMC, AMH, recuento de folículos antrales, dosis y días de estimulación, FSH/LH, progesterona el día de la hCG, grosor endometrial…
- Imputación de nulos con la mediana en variables hormonales.
- Codificación one-hot / label según la variable.

Los datos no se incluyen en el repositorio por ser información clínica.

## Proceso de modelado (`HormAI.ipynb`)

1. Análisis exploratorio: distribuciones, correlaciones y relación de cada variable con el objetivo.
2. Comparación de modelos: regresión lineal, Random Forest, Gradient Boosting, MLP, XGBoost y CatBoost.
3. Ajuste de hiperparámetros con GridSearchCV y validación cruzada (estratificada en clasificación).
4. Desbalanceo de clases: pesos de clase (`compute_class_weight`) en el modelo de calidad.
5. Interpretabilidad con SHAP.
6. Discretización de los objetivos clínicos en grupos (bajo/medio/alto) cuando la regresión no era estable.

## Limitaciones conocidas

- **Overfitting detectado y corregido:** un Random Forest inicial daba R² 0.99 en entrenamiento pero 0.12–0.27 en validación cruzada; se descartó.
- **Posible fuga de datos en aspirados:** el dataset contiene varias filas por paciente y la división train/test fue aleatoria por fila. El R² de 0.93 puede estar inflado; el siguiente paso es validar con `GroupKFold` por paciente.
- **Implantación:** con los datos disponibles el modelo no supera el azar (≈0.56), así que no se ofrece en la API.
- Las sugerencias "qué pasaría si" del endpoint de aspirados son exploratorias (cambios de ±5–20 % en variables modificables), no causales.

## Arquitectura

```
frontend/index.html  ──►  backend/app.py (Flask)  ──►  backend/modelos/*.pkl
                           /predecir/aspirados   (XGBoost)
                           /predecir/maduros     (CatBoost)
                           /predecir/calidad     (CatBoost)
                           /health
```

Las métricas de validación de cada modelo están en `backend/modelos/metricas.json` y se devuelven en cada respuesta.

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
python backend/app.py            # http://localhost:5000
pytest -q                        # tests de la API
```

Con Docker:

```bash
docker build -t hormai .
docker run -p 5000:5000 hormai
```

Ejemplo de petición:

```bash
curl -X POST http://localhost:5000/predecir/aspirados -H "Content-Type: application/json" -d '{
  "edad": 34, "bmi": 23.5, "amh": 2.8, "n_folic_antral_der": 8, "n_folic_antral_izq": 7,
  "dosis_total": 2250, "rfa": 1, "estim_final_cod": 1, "dias_estim_e_cl": 10,
  "p4_dhcg_de": 0.8, "nivel_fsh_h_de": 7.2, "ult_lin_endom": 9.5,
  "amp_fsh_e_cl": 15, "amp_lh_e_cl": 5}'
```

## Siguientes pasos

- Validación por paciente (`GroupKFold`) y calibración de probabilidades.
- Despliegue en AWS (contenedor en ECS/App Runner o endpoint de SageMaker) con monitorización de drift.
- Exportar los modelos con `save_model` nativo de XGBoost/CatBoost en lugar de pickle.

## Tecnologías

Python · pandas · scikit-learn · XGBoost · CatBoost · SHAP · Flask · Docker · pytest

## Autor

Carlos Rodríguez Fuster – [LinkedIn](https://linkedin.com/in/carlosrodriguezfuster)
