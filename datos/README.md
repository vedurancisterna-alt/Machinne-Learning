# Datos: California Housing

- **Archivo:** `california_housing.csv` (20.640 filas × 9 columnas, sin valores faltantes). Se conserva sin modificaciones.
- **Origen:** censo de Estados Unidos de 1990 (Pace y Barry, 1997), distribuido por `scikit-learn` mediante `fetch_california_housing(as_frame=True)`.
- **Unidad de análisis:** cada fila es un grupo de bloques censales (*block group*) de California.

| Variable | Rol | Descripción |
|---|---|---|
| `MedInc` | Predictora | Ingreso mediano de los hogares (decenas de miles de USD). |
| `HouseAge` | Predictora | Antigüedad mediana de las viviendas (años; tope en 52). |
| `AveRooms` | Predictora | Promedio de habitaciones por hogar. |
| `AveBedrms` | Predictora | Promedio de dormitorios por hogar. |
| `Population` | Predictora | Población de la zona censal. |
| `AveOccup` | Predictora | Promedio de ocupantes por hogar. |
| `Latitude` | Predictora | Latitud de la zona (grados). |
| `Longitude` | Predictora | Longitud de la zona (grados). |
| `MedHouseVal` | Objetivo | Valor mediano de la vivienda (cientos de miles de USD de 1990; tope en 5,00001). |

Los notebooks de cada fase leen este archivo con la ruta relativa `../datos/california_housing.csv`.
