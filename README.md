# Grupo 2 · MCDI504
Verónica Durán Cisterna, Raúl Moya Arriagada, Daniela Rojas Vilches y Manuel Sánchez Cárcamo

Docente: David Ruete

## Fase 1 · California Housing

[Base CSV](datos/california_housing.csv) · [Abrir notebook en Colab](https://colab.research.google.com/github/vedurancisterna-alt/Machinne-Learning/blob/main/F1_Definici%C3%B3n.ipynb)

Ejecutar las celdas en orden con pandas. El bloque A reproduce cinco observaciones del ejemplo docente. El B lee el CSV local o lo descarga del repositorio en Colab. Se verificaron 20.640 filas, ocho predictores y una respuesta continua (MedHouseVal en centenas de miles de dólares), sin nulos ni filas duplicadas. El bloque C justifica la regresión supervisada. Esta fase no entrena modelos.

### Procedencia
El profesor usa [fetch_california_housing(as_frame=True)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html). El [CSV de apoyo](https://github.com/seydivakkas/Python-AI-Kutuphaneleri/blob/4c26b1d7b6b33a3c6c64b31c893f402744711a98/gun_180/data/california_housing.csv) se verificó reconstruyendo los datos censales originales, cotejando su SHA-256 con el del [archivo cal_housing.data](https://github.com/easontia/Past-Works/blob/d0b604a9f6954d875ed7d9fe8cf051bfc9bb29d3/AM%20170B/hw3/CaliforniaHousing/cal_housing.data) y reproduciendo las transformaciones de scikit-learn. Coincidieron todos los valores.

### Registro de cambios
17/12/2026 · Se incorporó la base y se ejecutó la verificación completa. Los informes [PDF](MCDI504_S1_1_GRUPO2.pdf) y [Word](MCDI504_S1_1_GRUPO2.docx) incorporan la ejecución del bloque B del commit 0738447. Los valores medianos por zona van de USD 14.999 a USD 500.001. Hay 965 zonas en el máximo (4,68 %). La portada, el notebook y este README identifican a los integrantes del Grupo 2 y al docente.
