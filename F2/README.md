# F2 · Formativa 2: Avance del proyecto, Fase 2

- **Peso:** 0 % · **Plazo en Canvas:** 17-01-2027 (el docente pidió entregarla cuanto antes) · **Estado:** en revisión del grupo.
- Es la base de la Fase 2 dentro de la Sumativa 2 (carpeta `S2/`).

| Archivo | Contenido |
|---|---|
| `F2_Regresion.ipynb` | Notebook de la Fase 2: preparación, regresión lineal simple, árbol de decisión, red neuronal, evaluación y comparación. |
| `MCDI504_S2_1_GRUPO2.docx` / `.pdf` | Informe de la Formativa 2. |
| `figures/F2_fig1` a `F2_fig7` | Figuras que genera el notebook y que usa el informe (la numeración coincide con la del informe). |
| `resultados/F2_metricas_prueba.csv` | MSE, RMSE y R² en prueba de los tres modelos. |
| `resultados/F2_diagnostico_complementario.csv` | Entrenamiento frente a prueba, con línea base y regresión lineal múltiple como referencias. |
| `resultados/F2_error_por_tramo.csv` | RMSE y sesgo de cada modelo por tramo de valor real. |

## Ejecución

Abrir `F2_Regresion.ipynb` desde esta carpeta y ejecutar *Restart Kernel → Run All* (unos 20 segundos). El notebook lee `../datos/california_housing.csv` y vuelve a escribir `figures/` y `resultados/`; con `RANDOM_STATE = 42`, las cifras son las mismas en cada ejecución.
