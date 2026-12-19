# S2 · Sumativa 2: Avance del proyecto, Fases 2 y 3

- **Peso:** 33 % · **Plazo en Canvas:** 10-01-2027, 23:59 (hora de Chile). Canvas abre la tarea el 04-01-2027.
- **Estado:** Fase 3 implementada (borrador, en revisión del grupo). La Fase 2 está en la carpeta `F2/`.
- **Pendiente:** las instrucciones y la rúbrica oficiales siguen bloqueadas en Canvas. Lo de esta carpeta sigue la presentación de la tarea (`Presentacion_Tarea_Fase3_MCDI504_con_guion.pptx`, anuncio «Material Semana 2»); hay que revisarlo cuando se publique la pauta.

| Archivo | Contenido |
|---|---|
| `F3_RedesNeuronales.ipynb` | Notebook de la Fase 3: clase objetivo, exploración, preparación, tres redes neuronales de clasificación (una, dos y tres capas ocultas), evaluación, validación cruzada, análisis de errores y comparación. |
| `MCDI504_S3_2_GRUPO2_borrador.md` | Borrador del informe de la Fase 3 (texto y tablas). Se pasa a la plantilla institucional cuando Canvas la publique; el nombre `MCDI504_S3_2_GRUPOX` es el que indica la presentación de la tarea. |
| `figures/F3_fig1` a `F3_fig7` | Figuras que genera el notebook (la numeración coincide con la del informe). |
| `resultados/F3_*.csv` | Tablas que genera el notebook: distribución de clases, asimetría, configuración de las redes, métricas en prueba, matrices de confusión, validación cruzada, coincidencia de errores, distancia de los errores al umbral y resumen comparativo. |

## Definición del problema (Fase 3)

- **Clase:** `ValorAlto` = 1 si `MedHouseVal` ≥ percentil 75 de entrenamiento (2,65125, es decir, USD 265.125 de 1990); 0 en otro caso.
- **Partición:** la misma de la Fase 2 (80/20, `random_state = 42`); las 4.128 zonas de prueba son las mismas.
- **Redes:** Red 1 (100), Red 2 (100-50) y Red 3 (100-50-25), con `MLPClassifier`, ReLU, Adam y parada temprana.

## Ejecución

Abrir `F3_RedesNeuronales.ipynb` desde esta carpeta y ejecutar *Restart Kernel → Run All* (unos 40 segundos). El notebook lee `../datos/california_housing.csv` y vuelve a escribir `figures/` y `resultados/`; con `RANDOM_STATE = 42`, las cifras son las mismas en cada ejecución. Usa las librerías de `../requirements.txt`, sin dependencias nuevas.
