# IMAA-riesgo-crediticio
# Predicción del incumplimiento de pago en clientes de tarjetas de crédito

Trabajo Práctico Integrador — Implementación de Modelos de Aprendizaje Automático (2026).

Especialización en Gestión y Análisis de Datos en Organizaciones — ENAP, Universidad de Buenos Aires.

## 1. Objetivo

Desarrollar un modelo de clasificación que permita estimar la probabilidad de incumplimiento de pago de los clientes de tarjetas de crédito y apoyar la priorización de las acciones de seguimiento y cobranza preventiva.

## 2. Fuente de datos

Se utiliza el conjunto de datos [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), del repositorio UCI Machine Learning Repository.

El conjunto contiene 30.000 registros de clientes de tarjetas de crédito de Taiwán, correspondientes al año 2005.

Los datos se descargan directamente desde el notebook y se dividen en tres conjuntos:

| Conjunto | Registros |
|---|---:|
| Entrenamiento | 20.400 |
| Evaluación | 5.100 |
| Producción simulada | 4.500 |

## 3. Metodología

- Entendimiento del problema y definición de métricas.
- Análisis exploratorio, limpieza e ingeniería de predictores.
- Entrenamiento y comparación de Regresión Logística, Random Forest y LightGBM.
- Calibración de probabilidades y selección de umbrales.
- Análisis de errores y equidad.
- Persistencia y despliegue del modelo.
- Monitoreo del desempeño y detección de drift.
- Interpretación global e individual de las predicciones.

## 4. Modelo seleccionado

Se selecciona LightGBM con calibración sigmoidal, considerando el desempeño predictivo, la calidad de las probabilidades estimadas y los resultados del análisis de errores.

**Versión del modelo:** 1.0.0.

| Métrica | Evaluación offline | Producción simulada |
|---|---:|---:|
| ROC-AUC | 0,7862 | 0,7822 |
| Average Precision | 0,5665 | 0,5669 |
| Recall | 0,5239 | 0,5136 |
| Precision | 0,5840 | 0,5742 |
| F1-score | 0,5523 | 0,5422 |
| Tasa de alertas | 0,1984 | 0,1978 |
| Brier Score | 0,1323 | 0,1342 |

## 5. Estructura del repositorio

| Archivo | Descripción |
|---|---|
| app.py | Aplicación de predicción desarrollada en Streamlit. |
| credit_preprocessing.py | Limpieza, transformación e ingeniería de predictores. |
| credit_inference.py | Generación y registro de predicciones. |
| requirements.txt | Dependencias de la aplicación. |
| modelos/modelo_crediticio_v1.joblib | Modelo entrenado, pipeline y configuración. |
| data/ejemplo_clientes.csv | Datos de ejemplo para probar la aplicación. |

## 6. Ejecución de la aplicación

La aplicación se encuentra disponible en:

[Evaluación de riesgo crediticio — Streamlit](https://imaa-riesgo-crediticio-jgzakurendautazujwfrru.streamlit.app/)

Para ejecutarla localmente, se recomienda utilizar Python 3.13, descargar o clonar el repositorio e instalar las dependencias mediante:

```bash
pip install -r requirements.txt
```

Desde el directorio del repositorio, ejecutar:

```bash
streamlit run app.py
```

La aplicación permite cargar un archivo CSV con el identificador del cliente y los 23 predictores originales, generar probabilidades de incumplimiento, consultar los niveles de riesgo y descargar las predicciones.

También se dispone de un archivo de ejemplo para comprobar su funcionamiento.

## 7. Reproducción del trabajo

El desarrollo metodológico se encuentra en el siguiente notebook:

[Trabajo Práctico Integrador — Google Colab](https://colab.research.google.com/drive/1FYM8ODdegIMzBYDLBEPAdLVW_6GUZJE-)

El notebook contiene los procedimientos de adquisición de datos, preparación, entrenamiento, evaluación, despliegue, monitoreo e interpretación del modelo.

La simulación de producción incluye la descarga del lote reservado, su procesamiento mediante la aplicación publicada y la incorporación de las predicciones al notebook.

Las dependencias adicionales para reproducir el notebook se encuentran en el archivo `requirements_notebook.txt`. El entorno utilizado para el desarrollo es Google Colab.

## 8. Limitaciones

Los datos corresponden a un único período histórico, por lo que el monitoreo realizado constituye una simulación de producción y no una evaluación temporal real.

La capacidad de seguimiento del 20 % constituye un supuesto operativo que deberá validarse con el área de negocio.

La aplicación se desarrolla como un prototipo académico de apoyo a la toma de decisiones y no sustituye la evaluación del analista de riesgos.
