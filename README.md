# MCDI504 – Machine Learning I · Grupo 2

**Integrantes:** Verónica Durán Cisterna, Raúl Moya Arriagada, Daniela Rojas Vilches y Manuel Sánchez Cárcamo  
**Docente:** David Ruete Zúñiga  
**Universidad Andrés Bello** — Magíster en Ciencia de Datos e Inteligencia Artificial  

---

## Fase 1: Definición y orientación de la situación (California Housing)

Este repositorio contiene los entregables y la evidencia técnica de la **Fase 1** del proyecto grupal sobre el conjunto de datos **California Housing** (censo de Estados Unidos de 1990, disponible en `scikit-learn`).

El objetivo de esta etapa es delimitar el problema analítico, inspeccionar la estructura y calidad de los datos, justificar la selección del enfoque de **aprendizaje supervisado de regresión** y articular el flujo inicial con la metodología **KDD** (*Knowledge Discovery in Databases*). De acuerdo con el alcance de la Fase 1, **no se entrenan modelos predictivos en esta entrega**.

### Estructura del repositorio

```text
Machinne-Learning/
├── datos/
│   └── california_housing.csv
├── docs/
│   └── MCDI504_S1_1_GRUPO2.pdf
├── figures/
│   ├── fig1_diagrama_kdd.png
│   ├── fig2_distribucion_medhouseval.png
│   ├── fig3_boxplots_predictores.png
│   ├── fig4_correlacion_pearson.png
│   └── fig5_pvalores_pearson.png
├── notebooks/
│   └── F1_Definicion.ipynb
└── README.md
```

### Cómo reproducir el análisis

1. Abrir el notebook [`notebooks/F1_Definicion.ipynb`](notebooks/F1_Definicion.ipynb) en Jupyter Notebook, VS Code o directamente en [Google Colab](https://colab.research.google.com/github/vedurancisterna-alt/Machinne-Learning/blob/main/notebooks/F1_Definicion.ipynb).
2. Ejecutar las celdas en orden secuencial.
3. El notebook lee el archivo local `datos/california_housing.csv` y, en caso de ejecutarse en un entorno sin copia local (como Colab), descarga automáticamente el conjunto de datos oficial mediante `fetch_california_housing(as_frame=True)` de `scikit-learn`.
4. Al ejecutarse, el notebook genera las visualizaciones exploratorias dentro de la carpeta `figures/`.

### Principales hallazgos de la Fase 1

- **Estructura y calidad:** 20.640 registros completos, 8 variables predictoras numéricas (`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`) y 1 variable objetivo continua (`MedHouseVal`, en cientos de miles de USD), con **0 valores faltantes** y **0 duplicados completos**.
- **Rango y censura superior:** `MedHouseVal` varía entre USD 14.999 y USD 500.001, con **965 zonas censales (4,68%)** concentradas en el tope máximo (`5.00001`). De forma similar, `HouseAge` presenta **1.273 zonas (6,17%)** en el límite de 52 años.
- **Correlaciones iniciales:** `MedInc` muestra la asociación lineal más fuerte con el valor mediano de la vivienda ($r = 0,688$; $p < 0,001$). También se observa alta colinealidad entre `Latitude` y `Longitude` ($r = -0,925$) y entre `AveRooms` y `AveBedrms` ($r = 0,848$).
- **Proyección a Fase 2:** Se realizará primero la partición entrenamiento/prueba (*train/test split*) antes de ajustar cualquier transformador de escala (evitando *data leakage*), para luego comparar modelos de regresión supervisada evaluando el error en dólares (RMSE y MAE).

### Registro de cambios

- **17/12/2026:** Se actualizó el flujo exploratorio completo en `notebooks/F1_Definicion.ipynb` (inspección estructural, estadística descriptiva, análisis IQR, visualizaciones y correlaciones con p-valores), se incorporó el informe final `docs/MCDI504_S1_1_GRUPO2.pdf` y se organizaron las figuras en `figures/`.
