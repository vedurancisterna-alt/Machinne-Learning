# MCDI504 · Machine Learning I — Avance del proyecto, Fase 3: clasificación con redes neuronales

> **Borrador para revisión del Grupo 2.** La pauta y la rúbrica oficiales de la Sumativa 2 siguen bloqueadas en Canvas; esta estructura sigue la presentación de la tarea (Ruete, 2026d). Cuando se publiquen, hay que pasar el texto a la plantilla institucional (portada e índice), revisar el límite de páginas y ajustar los títulos a los criterios de la rúbrica. Todas las cifras salen de `S2/F3_RedesNeuronales.ipynb`; la sección del notebook que respalda cada tabla va entre corchetes.

**Integrantes:** Verónica Durán C., Raúl Moya A., Daniela Rojas V. y Manuel Sánchez C.
**Docente:** PhD. David Ruete Z.
**Repositorio:** https://github.com/vedurancisterna-alt/Machinne-Learning/ (carpeta `S2/`)

---

## I. Introducción y caso de clasificación

En la Fase 2 estimamos el valor mediano de la vivienda por zona censal de California (`MedHouseVal`, censo de 1990; Pace y Barry, 1997) con regresión, y los tres modelos subestimaron las zonas de mayor valor. En esta fase convertimos el caso en un problema de **clasificación supervisada**: predecir si una zona pertenece al grupo de **valor alto**. Comparamos tres redes neuronales de una, dos y tres capas ocultas que predicen la misma clase y se evalúan sobre las mismas zonas de prueba (Ruete, 2026d).

**Tabla 1.** Definición del caso de clasificación.

| Elemento | Definición |
|---|---|
| Unidad de observación | Un grupo de bloques censales de California (20.640 zonas). |
| Clase objetivo | `ValorAlto` = 1 si `MedHouseVal` ≥ percentil 75 de entrenamiento (2,65125, es decir, USD 265.125 de 1990); 0 en otro caso. |
| Clase de interés | `ValorAlto = 1`. |
| Predictores | Los 8 del censo (`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`). `MedHouseVal` se excluye porque la clase se deriva de ella. |
| Decisión que apoya | Priorizar zonas para un análisis territorial de valor alto (por ejemplo, revisar la exposición de una cartera de seguros o de créditos hipotecarios). |
| Error más costoso | Falso negativo: una zona de valor alto que queda fuera de la lista priorizada. |

## II. Exploración y preparación de los datos

**Distribución de clases** [sección 3]. El umbral se calcula solo con las 16.512 zonas de entrenamiento, después de partir los datos con la misma partición 80/20 de la Fase 2 (`random_state = 42`). El 25,0 % del entrenamiento y el 24,6 % de la prueba (1.016 de 4.128 zonas) son de valor alto: las clases están desbalanceadas 1 a 3 y la partición no quedó sesgada (Figura 1). Con este desbalance, una regla que diga siempre «no alto» acierta en el 75,4 % de la prueba, por lo que la exactitud no basta para comparar modelos (Ruete, 2026b).

**Patrones relevantes** [sección 4]. En entrenamiento, el ingreso mediano es la variable que más separa las clases: 5,406 en las zonas de valor alto frente a 3,141 en el resto (1,72 veces). Las zonas de valor alto tienen viviendas algo más grandes y menos ocupantes por hogar, y se concentran en franjas costeras (bahía de San Francisco, Los Ángeles y San Diego), un patrón no lineal de latitud y longitud (Figuras 2 y 3). Son asociaciones, no relaciones causales.

**Transformaciones** [secciones 4.1 y 4.2]. No hay variables categóricas que codificar ni valores faltantes. `AveOccup`, `AveRooms`, `AveBedrms` y `Population` tienen colas muy largas (asimetría de 88,05, 18,61, 23,17 y 5,28), por lo que se les aplica `log1p` y luego se estandarizan las 8 variables con `StandardScaler`, porque las redes se entrenan por gradiente y son sensibles a la escala (Ruete, 2026a). El escalador va dentro de un `Pipeline`: sus parámetros se ajustan solo con entrenamiento (scikit-learn developers, s. f.-b).

## III. Arquitecturas de las redes neuronales

Las tres redes comparten datos, preprocesamiento y condiciones de entrenamiento; solo cambia la cantidad de capas ocultas [sección 5].

**Tabla 2.** Configuración de las tres redes (`MLPClassifier`; scikit-learn developers, s. f.-a).

| Red | Capas ocultas | Neuronas por capa | Parámetros | Épocas ejecutadas |
|---|---|---|---|---|
| Red 1 (100) | 1 | 100 | 1.001 | 35 |
| Red 2 (100-50) | 2 | 100-50 | 6.001 | 32 |
| Red 3 (100-50-25) | 3 | 100-50-25 | 7.251 | 20 |

Condiciones comunes: activación ReLU en las capas ocultas, salida logística, pérdida de entropía cruzada, optimizador Adam (Kingma y Ba, 2015) con tasa de aprendizaje 0,001, regularización L2 de 0,0001, máximo de 500 épocas y parada temprana con el 10 % del entrenamiento como validación interna (Goodfellow et al., 2016). Las redes más profundas bajan más rápido la pérdida de entrenamiento, pero la Red 3 tuvo la menor exactitud de validación interna (0,8874 frente a 0,9062 de la Red 2): ajustar mejor el entrenamiento no garantizó generalizar mejor (Figura 4).

## IV. Evaluación en el conjunto de prueba

**Tabla 3.** Métricas en las mismas 4.128 zonas de prueba; la clase positiva es «valor alto» [sección 6].

| Modelo | Exactitud | Precisión | Sensibilidad | F1 | AUC ROC | FN | FP |
|---|---|---|---|---|---|---|---|
| Línea base (siempre «no alto») | 0,7539 | 0,0000 | 0,0000 | 0,0000 | — | 1.016 | 0 |
| Red 1 (100) | 0,8891 | 0,8207 | 0,7028 | 0,7572 | 0,9411 | 302 | 156 |
| Red 2 (100-50) | 0,8937 | 0,8153 | **0,7343** | **0,7727** | 0,9443 | **270** | 169 |
| Red 3 (100-50-25) | **0,8944** | **0,8420** | 0,7028 | 0,7661 | **0,9452** | 302 | **134** |

La Figura 5 muestra la matriz de confusión de cada red, con el mismo orden de clases. Las tres superan con claridad a la línea base. La Red 2 detecta 746 de las 1.016 zonas de valor alto, 32 más que las otras dos, a cambio de 13 falsos positivos más que la Red 1. La Red 3 tiene la mayor exactitud, precisión y AUC, pero deja fuera las mismas 302 zonas que la Red 1. En las tres redes hay entre 1,6 y 2,3 falsos negativos por cada falso positivo: con el umbral de 0,5 son conservadoras justo en el error que más importa para el caso.

## V. Comparación de las tres redes

**Estabilidad** [sección 7]. Como las diferencias en prueba son pequeñas, repetimos el entrenamiento con validación cruzada estratificada de 5 particiones, solo en entrenamiento (Ruete, 2026c).

**Tabla 4.** Validación cruzada (media ± desviación estándar).

| Red | Exactitud | Sensibilidad | F1 | AUC ROC |
|---|---|---|---|---|
| Red 1 (100) | 0,8876 ± 0,0067 | 0,7028 ± 0,0272 | 0,7574 ± 0,0169 | 0,9343 ± 0,0089 |
| Red 2 (100-50) | 0,8917 ± 0,0100 | 0,7292 ± 0,0329 | 0,7707 ± 0,0238 | 0,9412 ± 0,0094 |
| Red 3 (100-50-25) | 0,8972 ± 0,0045 | 0,7190 ± 0,0178 | 0,7776 ± 0,0112 | 0,9471 ± 0,0064 |

La Red 3 tiene la mejor media en exactitud, F1 y AUC, y la menor variabilidad. La Red 2 vuelve a tener la mayor sensibilidad, pero su ventaja (0,0102) es menor que su propia desviación (0,0329), así que no es estable. La Red 1 queda última en las cuatro métricas (Figura 6).

**Errores que se repiten y que cambian** [sección 8]. 250 zonas de valor alto quedan sin detectar en las tres redes: el 83 % de los falsos negativos de la Red 1 y el 93 % de los de la Red 2. Solo 56 falsos negativos aparecen en una sola red. Los errores se concentran cerca del umbral: la mitad de los falsos negativos de la Red 1 está a menos de USD 42.725 del corte y la mitad de los falsos positivos, a menos de USD 34.875, mientras que las zonas bien clasificadas están, en la mediana, a USD 116.025 (Figura 7). Una zona de USD 270.000 y otra de USD 260.000 tienen predictores casi iguales, pero caen en clases distintas; parte del error viene de convertir un valor continuo en dos clases. La excepción son 18 falsos negativos en el tope censurado (USD 500.001), que merecen una revisión aparte.

**Elección.** Proponemos la **Red 3 (100-50-25)** como arquitectura preliminar: es la mejor y la más estable en validación cruzada, y su mayor AUC indica que ordena mejor las zonas por probabilidad, lo que permite recuperar falsos negativos bajando el umbral de decisión (Ruete, 2026b). Sus límites: es la más compleja y, con el umbral de 0,5, no reduce los falsos negativos frente a la Red 1. Si el grupo prioriza el resultado observado en prueba sobre falsos negativos, la alternativa es la Red 2.

## VI. Notebook y repositorio

`S2/F3_RedesNeuronales.ipynb` contiene la preparación, el entrenamiento de las tres redes y su evaluación, con el orden pregunta → código → resultado → interpretación → decisión. Se ejecuta completo con *Restart Kernel → Run All* en unos 40 segundos y entrega las mismas cifras en cada corrida (`RANDOM_STATE = 42`). Lee los datos desde `../datos/california_housing.csv` (o los descarga con `fetch_california_housing`) y escribe las figuras en `S2/figures/` y las tablas en `S2/resultados/`. Las redes tienen el mismo nombre en el código, en las matrices y en las tablas.

## VII. Conclusiones

1. La clase `ValorAlto` se construyó sin fuga de información: umbral calculado solo con entrenamiento, `MedHouseVal` fuera de los predictores y escalamiento dentro de un `Pipeline`.
2. Las tres redes superan con claridad a la línea base (exactitud de 0,889 a 0,894 frente a 0,754; AUC sobre 0,94).
3. Agregar capas mejora poco: el F1 en validación cruzada sube de 0,757 a 0,778 con 7 veces más parámetros, y la sensibilidad no mejora de forma estable.
4. Los falsos negativos son el error dominante y en su mayoría son los mismos en las tres redes, concentrados cerca del umbral.
5. Para la Fase 4 proyectamos ajustar el umbral de decisión con curvas precisión-recall en entrenamiento y revisar los falsos negativos del tope censurado.

## VIII. Referencias (APA 7)

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep learning*. MIT Press. https://www.deeplearningbook.org/

Kingma, D. P., & Ba, J. (2015). *Adam: A method for stochastic optimization* [Ponencia]. 3rd International Conference on Learning Representations, San Diego, CA, Estados Unidos. https://arxiv.org/abs/1412.6980

Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters, 33*(3), 291–297. https://doi.org/10.1016/S0167-7152(96)00140-X

Ruete, D. (2026a). *Regresión con redes neuronales artificiales* [Apunte]. Universidad Andrés Bello, Santiago, Chile.

Ruete, D. (2026b). *Métricas de evaluación: accuracy, F1-score, curva ROC-AUC, curvas precisión-recall, matriz de confusión* [Apunte]. Universidad Andrés Bello, Santiago, Chile.

Ruete, D. (2026c). *Técnicas de evaluación: validación cruzada (K-Fold Cross-validation, Leave-One-Out validation, Hold-Out validation)* [Apunte]. Universidad Andrés Bello, Santiago, Chile.

Ruete, D. (2026d). *Informe de la Fase 3 sobre clasificación con redes neuronales* [Presentación de la tarea]. Universidad Andrés Bello, Santiago, Chile.

scikit-learn developers. (s. f.-a). *MLPClassifier*. https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html

scikit-learn developers. (s. f.-b). *Neural network models (supervised)*. https://scikit-learn.org/stable/modules/neural_networks_supervised.html

## Anexos

- **Anexo A.** Figuras 1 a 7 (`S2/figures/F3_fig1` a `F3_fig7`).
- **Anexo B.** Reportes de clasificación por red y tablas de `S2/resultados/` (coincidencia de errores y distancia al umbral).
- **Anexo C. Declaración de uso de inteligencia artificial** (redacción a confirmar por el grupo): siguiendo los lineamientos institucionales sobre inteligencia artificial generativa, declaramos que usamos Claude (Anthropic) para apoyar la estructuración del notebook, la revisión del código y la redacción preliminar de este informe. Todas las cifras provienen de la ejecución del notebook `F3_RedesNeuronales.ipynb` y las referencias fueron verificadas por el equipo. Los integrantes revisaron y editaron el contenido, y asumen la plena responsabilidad del informe.

## Decisiones que el grupo debe revisar

| Decisión | Lo que se hizo | Alternativa |
|---|---|---|
| Definición de la clase | Percentil 75 de entrenamiento (clases 25/75). | Mediana (50/50), umbral fijo en dólares (por ejemplo, USD 300.000) o tres clases. |
| Error más costoso | Falso negativo. | Falso positivo, si el uso del modelo fuera otro. |
| Partición | La de la Fase 2, sin estratificar. | Estratificada por la clase. |
| Transformación | `log1p` en 4 variables + `StandardScaler`. | Solo `StandardScaler`, como en la Fase 2. |
| Neuronas por capa | 100 / 100-50 / 100-50-25. | Las del cuaderno docente de la sumativa (Titanic), cuando esté disponible. |
| Red elegida | Red 3. | Red 2 (menos falsos negativos en prueba) o Red 1 (más simple). |
