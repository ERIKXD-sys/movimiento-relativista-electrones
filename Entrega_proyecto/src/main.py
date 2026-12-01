import sys
from pathlib import Path
import numpy as np

# Permite ejecutar tanto `python src/main.py` como `python -m src.main`
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.graficas import generar_todas_las_figuras
from src.modelo import (
    ANGLE_SPREAD_DEG,
    B_REFERENCE,
    B_VALUES,
    DATA_DIR,
    FIGURE_DIR,
    N_ELECTRONS,
    RANDOM_SEED,
    RELATIVE_ENERGY_SPREAD,
    REST_ENERGY_EV,
    RESULTS_DIR,
)
from src.simulacion import (
    ejecutar_barrido,
    ejecutar_convergencia,
    simular_energias_clave,
)


def guardar_parametros_entrada():
    """Guarda un archivo de parámetros de entrada en datos/datos.txt."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ruta_datos = DATA_DIR / "datos.txt"
    contenido = (
        "Proyecto 17: Movimiento relativista de un haz de electrones en campo magnético\n"
        f"N_ELECTRONS={N_ELECTRONS}\n"
        f"B_REFERENCE_T={B_REFERENCE}\n"
        f"B_VALUES_T={list(B_VALUES)}\n"
        f"RELATIVE_ENERGY_SPREAD={RELATIVE_ENERGY_SPREAD}\n"
        f"ANGLE_SPREAD_DEG={ANGLE_SPREAD_DEG}\n"
        f"RANDOM_SEED={RANDOM_SEED}\n"
        "ENERGY_SWEEP_RANGE_EV=1.0 to 20000000.0\n"
        "CONVERGENCE_RESOLUTIONS=[200, 400, 800, 1600]\n"
    )
    ruta_datos.write_text(contenido, encoding="utf-8")
    return ruta_datos


def guardar_resumen_texto(df, tabla_conv):
    """Guarda resúmenes en texto en datos/resultados.txt y resultados/resumen.txt."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    resumen_ref = df[df["campo_magnetico_T"] == B_REFERENCE][
        [
            "energia_cinetica_MeV",
            "radio_teorico_m",
            "radio_simulado_m",
            "incertidumbre_estadistica_radio_m",
            "error_relativo",
        ]
    ].head(12)

    texto = (
        "RESUMEN DE SIMULACION - PROYECTO 17\n"
        "===================================\n\n"
        "1. Muestra de resultados para B = 0.5 T:\n"
        + resumen_ref.to_string(index=False)
        + "\n\n2. Prueba de convergencia numérica (6 MeV, 0.5 T):\n"
        + tabla_conv.to_string(index=False)
        + "\n"
    )

    ruta_datos_txt = DATA_DIR / "resultados.txt"
    ruta_resultados_txt = RESULTS_DIR / "resumen_resultados.txt"
    ruta_datos_txt.write_text(texto, encoding="utf-8")
    ruta_resultados_txt.write_text(texto, encoding="utf-8")
    return ruta_datos_txt, ruta_resultados_txt


def main():
    """Orquesta la simulación, exportación de datos/resultados y generación de figuras."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_SEED)

    print("======================================================")
    print(" PROYECTO 17 - ELECTRONES EN CAMPO MAGNÉTICO")
    print("======================================================")
    print(f"Energía en reposo del electrón: {REST_ENERGY_EV / 1e6:.6f} MeV")
    print(f"Electrones por condición: {N_ELECTRONS} | Semilla: {RANDOM_SEED}")

    ruta_datos = guardar_parametros_entrada()
    df_barrido = ejecutar_barrido(rng=rng)
    resultados_clave = simular_energias_clave(rng=rng)
    tabla_convergencia = ejecutar_convergencia(semilla=RANDOM_SEED)

    ruta_csv_resultados = RESULTS_DIR / "resultados.csv"
    ruta_csv_convergencia = RESULTS_DIR / "convergencia_numerica.csv"
    df_barrido.to_csv(ruta_csv_resultados, index=False, float_format="%.10e")
    tabla_convergencia.to_csv(
        ruta_csv_convergencia, index=False, float_format="%.10e"
    )

    ruta_datos_txt, _ = guardar_resumen_texto(df_barrido, tabla_convergencia)
    generar_todas_las_figuras(df_barrido, resultados_clave, tabla_convergencia)

    print("\nArchivos generados correctamente:")
    print(f" - {ruta_datos.relative_to(RAIZ_PROYECTO)}")
    print(f" - {ruta_datos_txt.relative_to(RAIZ_PROYECTO)}")
    print(f" - {ruta_csv_resultados.relative_to(RAIZ_PROYECTO)}")
    print(f" - {ruta_csv_convergencia.relative_to(RAIZ_PROYECTO)}")
    print(f" - Figuras PNG y PDF en: {FIGURE_DIR.relative_to(RAIZ_PROYECTO)}/")
    print("\nProceso completado.")


if __name__ == "__main__":
    main()