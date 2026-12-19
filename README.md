# MCDI504 – Machine Learning I · Grupo 2

**Integrantes:** Verónica Durán Cisterna, Raúl Moya Arriagada, Daniela Rojas Vilches y Manuel Sánchez Cárcamo  
**Docente:** David Ruete Zúñiga  
**Universidad Andrés Bello** — Magíster en Ciencia de Datos e Inteligencia Artificial  

Proyecto grupal sobre el conjunto de datos **California Housing** (censo de Estados Unidos de 1990, disponible en `scikit-learn`): estimar el valor mediano de la vivienda por zona censal (`MedHouseVal`) con **aprendizaje supervisado de regresión**. El repositorio se organiza en una carpeta por fase del proyecto, con los datos compartidos en `datos/`.

---

## Estructura del repositorio

```text
Machinne-Learning/
├── README.md                       # Este archivo
├── requirements.txt                # Dependencias con versiones fijadas (Python 3.13)
├── .gitignore
├── datos/
│   ├── README.md                   # Origen y diccionario de variables
│   └── california_housing.csv      # Conjunto de datos original (20.640 × 9), sin modificar
├── F1/                             # Fase 1: definición y orientación (Sumativa 1)
│   ├── README.md
│   ├── F1_Definicion.ipynb
│   ├── MCDI504_S1_1_GRUPO2.docx
│   └── MCDI504_S1_1_GRUPO2.pdf
└── F2/                             # Fase 2: modelos de regresión (Formativa 2)
    ├── README.md
    ├── F2_Regresion.ipynb
    ├── MCDI504_S2_1_GRUPO2.docx
    ├── MCDI504_S2_1_GRUPO2.pdf
    ├── figures/                    # F2_fig1 a F2_fig7 (generadas por el notebook)
    └── resultados/                 # Tablas CSV de métricas (generadas por el notebook)
```

Las fases 3 y 4 se agregarán como `F3/` y `F4/` con la misma estructura.

## Cómo reproducir

1. Clonar el repositorio y crear un entorno con Python 3.13.
2. Instalar las dependencias: `python -m pip install -r requirements.txt`.
3. Abrir el notebook de la fase **desde su carpeta** (por ejemplo, `F2/F2_Regresion.ipynb`) en VS Code o Jupyter, seleccionar el kernel y ejecutar *Restart Kernel → Run All*.
4. Los notebooks leen el CSV desde `../datos/` y, si no existe (por ejemplo, en Colab), descargan la versión oficial con `fetch_california_housing`.

---

## Fase 1: Definición y orientación de la situación

Delimitación del problema, revisión de calidad de los datos, justificación del aprendizaje supervisado de regresión y relación con la metodología KDD. En esta fase no se entrenan modelos. Detalle en [`F1/README.md`](F1/README.md).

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

---

## Registro de cambios

- **17/12/2026:** Se actualizó el flujo exploratorio completo de la Fase 1 (inspección estructural, estadística descriptiva, análisis IQR, visualizaciones y correlaciones con p-valores) y se incorporó el informe `MCDI504_S1_1_GRUPO2`.
- **19/12/2026:** Se agregó la Fase 2: notebook `F2_Regresion.ipynb` (regresión lineal simple, árbol de decisión y red neuronal, con MSE, RMSE y R² en prueba), figuras, tablas de resultados, `requirements.txt` con versiones fijadas e informe `MCDI504_S2_1_GRUPO2`.
- **19/12/2026:** Se reorganizó el repositorio en carpetas por fase (`F1/`, `F2/`) con los datos compartidos en `datos/`. Los archivos de la Fase 1 solo cambiaron de ubicación; su contenido es el mismo que se entregó en Canvas.
