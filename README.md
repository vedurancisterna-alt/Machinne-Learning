# MCDI504 – Machine Learning I · Grupo 2

**Integrantes:** Verónica Durán Cisterna, Raúl Moya Arriagada, Daniela Rojas Vilches y Manuel Sánchez Cárcamo  
**Docente:** David Ruete Zúñiga  
**Universidad Andrés Bello** — Magíster en Ciencia de Datos e Inteligencia Artificial  

Proyecto grupal sobre el conjunto de datos **California Housing** (censo de Estados Unidos de 1990, disponible en `scikit-learn`): estimar el valor mediano de la vivienda por zona censal (`MedHouseVal`) con **aprendizaje supervisado de regresión** (Fase 2) y clasificar las zonas de **valor alto** con redes neuronales (Fase 3). El repositorio se organiza en una carpeta por evaluación, con los datos compartidos en `datos/`.

---

## Estructura del repositorio

Una carpeta por evaluación del curso, con la misma convención del repositorio de MCDI503: `S` para sumativas y `F` para formativas. Las evaluaciones pendientes tienen su carpeta creada, con un README que indica peso y plazo.

```text
Machinne-Learning/
├── README.md
├── requirements.txt                # Dependencias con versiones fijadas (Python 3.13)
├── datos/
│   ├── README.md                   # Origen y diccionario de variables
│   └── california_housing.csv      # Conjunto de datos original (20.640 × 9), sin modificar
├── S1/                             # Sumativa 1 · Fase 1 (entregada, 81/81)
│   ├── README.md
│   ├── F1_Definicion.ipynb
│   └── MCDI504_S1_1_GRUPO2.docx / .pdf
├── F2/                             # Formativa 2 · Fase 2 (en revisión del grupo)
│   ├── README.md
│   ├── F2_Regresion.ipynb
│   ├── MCDI504_S2_1_GRUPO2.docx / .pdf
│   ├── figures/                    # F2_fig1 a F2_fig7 (generadas por el notebook)
│   └── resultados/                 # Tablas CSV de métricas (generadas por el notebook)
├── F3/                             # Formativa 3 · Fase 3 con KNN, árbol, SVM y Bayes (pendiente)
├── S2/                             # Sumativa 2 · Fases 2 y 3 (vence 10-01-2027)
│   ├── README.md
│   ├── F3_RedesNeuronales.ipynb    # Clasificación con redes de 1, 2 y 3 capas ocultas
│   ├── MCDI504_S3_2_GRUPO2_borrador.md
│   ├── figures/                    # F3_fig1 a F3_fig7 (generadas por el notebook)
│   └── resultados/                 # Tablas CSV (generadas por el notebook)
├── F4/                             # Formativa 4 · Fase 4 (pendiente)
└── S3/                             # Sumativa 3 · Informe final, Fase 4 (pendiente, vence 17-01-2027)
```

La Formativa 1 es un cuestionario en Canvas y la Sumativa 4 es una autoevaluación y coevaluación individual, por lo que no tienen carpeta.

## Cómo reproducir

1. Clonar el repositorio y crear un entorno con Python 3.13.
2. Instalar las dependencias: `python -m pip install -r requirements.txt`.
3. Abrir el notebook de la fase **desde su carpeta** (por ejemplo, `F2/F2_Regresion.ipynb` o `S2/F3_RedesNeuronales.ipynb`) en VS Code o Jupyter, seleccionar el kernel y ejecutar *Restart Kernel → Run All*.
4. Los notebooks leen el CSV desde `../datos/` y, si no existe (por ejemplo, en Colab), descargan la versión oficial con `fetch_california_housing`.

---

## Fase 1: Definición y orientación de la situación

Delimitación del problema, revisión de calidad de los datos, justificación del aprendizaje supervisado de regresión y relación con la metodología KDD. En esta fase no se entrenan modelos. Detalle en [`S1/README.md`](S1/README.md).

- **Estructura y calidad:** 20.640 registros completos, 8 variables predictoras numéricas y 1 variable objetivo continua (`MedHouseVal`, en cientos de miles de USD), con **0 valores faltantes** y **0 duplicados completos**.
- **Censura superior:** 965 zonas censales (4,68 %) en el tope de `MedHouseVal` (5,00001) y 1.273 zonas (6,17 %) en el límite de 52 años de `HouseAge`.
- **Correlaciones:** `MedInc` tiene la asociación lineal más fuerte con el valor de la vivienda (r = 0,688; p < 0,001).

## Fase 2: Implementación de modelos de regresión supervisada

Tres modelos comparados sobre las **mismas 4.128 zonas de prueba** (partición 80/20, `random_state = 42`). Detalle en [`F2/README.md`](F2/README.md).

| Modelo | MSE | RMSE | R² |
|---|---|---|---|
| Regresión lineal simple (`MedInc`) | 0,7091 | 0,8421 (USD 84.209) | 0,4589 |
| Árbol de decisión (`max_depth = 9`) | 0,4151 | 0,6443 (USD 64.426) | 0,6833 |
| Red neuronal MLP (1 capa de 100 neuronas) | 0,3017 | 0,5493 (USD 54.930) | 0,7697 |

- **Sin fuga de información:** la partición se hace antes de todo ajuste; el escalador, la elección del predictor y la profundidad del árbol usan solo entrenamiento.
- **Limitación principal:** los tres modelos subestiman las zonas de alto valor y las del tope censurado (USD 500.001).

## Fase 3: Clasificación con redes neuronales (en revisión del grupo)

Clase `ValorAlto`: 1 si `MedHouseVal` ≥ percentil 75 de entrenamiento (USD 265.125 de 1990). Misma partición de la Fase 2; 1.016 de las 4.128 zonas de prueba (24,6 %) son de valor alto. Detalle en [`S2/README.md`](S2/README.md).

| Red | Exactitud | Precisión (alto) | Sensibilidad (alto) | F1 (alto) | AUC ROC | F1 en VC (media ± desv.) |
|---|---|---|---|---|---|---|
| Red 1 (100) | 0,8891 | 0,8207 | 0,7028 | 0,7572 | 0,9411 | 0,7574 ± 0,0169 |
| Red 2 (100-50) | 0,8937 | 0,8153 | 0,7343 | 0,7727 | 0,9443 | 0,7707 ± 0,0238 |
| Red 3 (100-50-25) | 0,8944 | 0,8420 | 0,7028 | 0,7661 | 0,9452 | 0,7776 ± 0,0112 |

- **Sin fuga de información:** el umbral de la clase se calcula solo con entrenamiento, `MedHouseVal` no es predictor y el escalamiento va dentro de un `Pipeline`.
- **Hallazgo principal:** agregar capas mejora poco el F1 y el AUC, y no reduce de forma estable los falsos negativos; la mayoría de los errores son los mismos en las tres redes y están cerca del umbral.

---

## Registro de cambios

- **17/12/2026:** Se actualizó el flujo exploratorio completo de la Fase 1 (inspección estructural, estadística descriptiva, análisis IQR, visualizaciones y correlaciones con p-valores) y se incorporó el informe `MCDI504_S1_1_GRUPO2`.
- **19/12/2026:** Se agregó la Fase 2: notebook `F2_Regresion.ipynb` (regresión lineal simple, árbol de decisión y red neuronal, con MSE, RMSE y R² en prueba), figuras, tablas de resultados, `requirements.txt` con versiones fijadas e informe `MCDI504_S2_1_GRUPO2`.
- **19/12/2026:** Se reorganizó el repositorio en carpetas con los datos compartidos en `datos/`. Los archivos de la Fase 1 solo cambiaron de ubicación; su contenido es el mismo que se entregó en Canvas.
- **19/12/2026:** Se ordenó el repositorio por evaluación: `S1/` con lo entregado en la Sumativa 1, `F2/` con el avance de la Formativa 2 y carpetas con README para las evaluaciones pendientes (`F3/`, `S2/`, `F4/`, `S3/`).
- **19/12/2026:** Se agregó la Fase 3 en `S2/`: notebook `F3_RedesNeuronales.ipynb` (clase de valor alto, tres redes neuronales de clasificación, matrices de confusión, validación cruzada y análisis de errores), figuras, tablas de resultados y borrador del informe.
