import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler


def limpiar_categorias(datos):
    datos = datos.copy()

    datos["EDUCATION"] = datos["EDUCATION"].replace({
        0: 4,
        5: 4,
        6: 4
    })

    datos["MARRIAGE"] = datos["MARRIAGE"].replace({
        0: 3
    })

    return datos


def construir_predictores(datos):
    datos = datos.copy()

    columnas_saldos = [
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
        "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"
    ]

    columnas_pagos = [
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
        "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
    ]

    columnas_estados = [
        "PAY_0", "PAY_2", "PAY_3",
        "PAY_4", "PAY_5", "PAY_6"
    ]

    datos["SALDO_PROMEDIO"] = datos[columnas_saldos].mean(axis=1)
    datos["PAGO_PROMEDIO"] = datos[columnas_pagos].mean(axis=1)

    utilizaciones = datos[columnas_saldos].div(
        datos["LIMIT_BAL"], axis=0
    )

    datos["UTILIZACION_PROMEDIO"] = utilizaciones.mean(axis=1)
    datos["UTILIZACION_MAXIMA"] = utilizaciones.max(axis=1)

    datos["PAGO_PROMEDIO_SOBRE_LIMITE"] = (
        datos["PAGO_PROMEDIO"] / datos["LIMIT_BAL"]
    )

    datos["MESES_CON_ATRASO"] = (
        datos[columnas_estados] > 0
    ).sum(axis=1)

    datos["ATRASO_MAXIMO"] = (
        datos[columnas_estados]
        .clip(lower=0)
        .max(axis=1)
    )

    datos["TIENE_SALDO_NEGATIVO"] = (
        datos[columnas_saldos]
        .lt(0)
        .any(axis=1)
        .astype(int)
    )

    return datos


CATEGORICAS = [
    "SEX", "EDUCATION", "MARRIAGE",
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]

NUMERICAS = (
    ["LIMIT_BAL", "AGE"]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)

DERIVADAS = [
    "SALDO_PROMEDIO",
    "PAGO_PROMEDIO",
    "UTILIZACION_PROMEDIO",
    "UTILIZACION_MAXIMA",
    "PAGO_PROMEDIO_SOBRE_LIMITE",
    "MESES_CON_ATRASO",
    "ATRASO_MAXIMO",
    "TIENE_SALDO_NEGATIVO"
]

ENTRADAS = NUMERICAS + CATEGORICAS


def preparar_entrada(datos):

    if not isinstance(datos, pd.DataFrame):
        raise TypeError(
            "Se espera un DataFrame con las columnas originales"
        )

    datos = (
        datos[ENTRADAS]
        .copy()
        .apply(pd.to_numeric, errors="raise")
    )

    if not np.isfinite(datos.to_numpy(dtype=float)).all():
        raise ValueError(
            "La entrada contiene datos faltantes o no finitos"
        )

    if (datos["LIMIT_BAL"] <= 0).any():
        raise ValueError("LIMIT_BAL debe ser positivo")

    return construir_predictores(limpiar_categorias(datos))


def crear_pipeline(modelo, escalar=True, incluir_derivadas=True):

    numericas = NUMERICAS + (
        DERIVADAS if incluir_derivadas else []
    )

    prep = ColumnTransformer([
        (
            "numericas",
            RobustScaler() if escalar else "passthrough",
            numericas
        ),
        (
            "categoricas",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAS
        )
    ], remainder="drop")

    return Pipeline([
        (
            "predictores",
            FunctionTransformer(
                preparar_entrada,
                validate=False
            )
        ),
        ("preprocesamiento", prep),
        ("modelo", modelo)
    ])

