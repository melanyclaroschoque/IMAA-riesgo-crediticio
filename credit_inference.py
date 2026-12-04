
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd


def predecir_clientes(datos, artefacto, ruta_bitacora="logs/predicciones.csv"):

    # Validación de los datos de entrada
    columnas = ["ID"] + list(artefacto["predictores"])
    faltantes = set(columnas) - set(datos.columns)

    if faltantes:
        raise ValueError(f"Columnas faltantes: {sorted(faltantes)}")

    if datos.empty or datos["ID"].isna().any() or not datos["ID"].is_unique:
        raise ValueError("Se requieren clientes con identificadores válidos y únicos.")

    entradas = datos[artefacto["predictores"]]

    # Predicción y medición del tiempo de procesamiento
    inicio = perf_counter()

    probabilidades = artefacto["modelo"].predict_proba(entradas)[:, 1]

    niveles = np.select(
        [
            probabilidades >= artefacto["umbral_alto"],
            probabilidades >= artefacto["umbral_medio"]
        ],
        ["Alto", "Medio"],
        default="Bajo"
    )

    latencia_ms = (perf_counter() - inicio) * 1000

    # Resultados de la predicción
    resultados = pd.DataFrame({
        "ID": datos["ID"].to_numpy(),
        "Probabilidad": probabilidades,
        "Prediccion": (
            probabilidades >= artefacto["umbral_medio"]
        ).astype(int),
        "Nivel de riesgo": niveles
    })

    # Registro de las predicciones para el monitoreo
    registro = resultados.assign(
        fecha=datetime.now(timezone.utc).isoformat(),
        lote_id=str(uuid4()),
        version_modelo=artefacto["version"],
        registros_lote=len(datos),
        latencia_lote_ms=latencia_ms,
        LIMIT_BAL=entradas["LIMIT_BAL"].to_numpy(),
        PAY_0=entradas["PAY_0"].to_numpy()
    )

    ruta = Path(ruta_bitacora)
    ruta.parent.mkdir(parents=True, exist_ok=True)

    registro.to_csv(
        ruta,
        mode="a",
        header=not ruta.exists(),
        index=False
    )

    return resultados
