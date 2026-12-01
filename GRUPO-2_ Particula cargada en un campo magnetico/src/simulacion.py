import numpy as np
import pandas as pd

from src.modelo import (
    ANGLE_SPREAD_DEG,
    B_REFERENCE,
    B_VALUES,
    C_LIGHT,
    DEFLECTION_DEG,
    M_ELECTRON,
    N_ELECTRONS,
    Q_ELECTRON,
    RANDOM_SEED,
    RELATIVE_ENERGY_SPREAD,
    STEPS_PER_CYCLOTRON_PERIOD,
    energia_a_joule,
    modelo_relativista,
)


def generar_haz(
    energia_central_ev,
    n_particulas=N_ELECTRONS,
    rng=None,
    dispersion_relativa=RELATIVE_ENERGY_SPREAD,
    dispersion_angular_deg=ANGLE_SPREAD_DEG,
):
    """Genera energías (eV) y ángulos iniciales (rad) de un haz gaussiano."""
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    sigma_k = dispersion_relativa * energia_central_ev
    energias = rng.normal(energia_central_ev, sigma_k, n_particulas)
    energias = np.maximum(energias, 1.0e-6)

    angulos = np.deg2rad(rng.normal(0.0, dispersion_angular_deg, n_particulas))
    return energias, angulos


def momento_inicial(energias_ev, angulos_rad):
    """Construye el vector momento relativista inicial [kg*m/s] en el plano xy."""
    k_cin = energia_a_joule(energias_ev)
    mc2 = M_ELECTRON * C_LIGHT**2
    p_mod = np.sqrt(k_cin * (k_cin + 2.0 * mc2)) / C_LIGHT

    p_vectores = np.zeros((len(p_mod), 3), dtype=float)
    p_vectores[:, 0] = p_mod * np.cos(angulos_rad)
    p_vectores[:, 1] = p_mod * np.sin(angulos_rad)
    return p_vectores


def avanzar_boris_relativista(posiciones, momentos, q, masa, b_vector, dt):
    """Avanza un paso temporal del integrador Boris relativista con E = 0."""
    p = momentos
    p2 = np.sum(p * p, axis=1)
    gamma = np.sqrt(1.0 + p2 / (masa * masa * C_LIGHT * C_LIGHT))

    t = (q * dt / (2.0 * gamma * masa))[:, None] * b_vector[None, :]
    t2 = np.sum(t * t, axis=1)
    s = 2.0 * t / (1.0 + t2)[:, None]

    p_prima = p + np.cross(p, t)
    p_nuevo = p + np.cross(p_prima, s)

    p2_nuevo = np.sum(p_nuevo * p_nuevo, axis=1)
    gamma_nuevo = np.sqrt(1.0 + p2_nuevo / (masa * masa * C_LIGHT * C_LIGHT))
    v_nuevo = p_nuevo / (gamma_nuevo * masa)[:, None]
    r_nuevo = posiciones + v_nuevo * dt
    return r_nuevo, p_nuevo


def ajustar_circulo(x, y):
    """Ajuste algebraico por mínimos cuadrados de un círculo 2D; devuelve (xc, yc, r)."""
    matriz_a = np.column_stack((2.0 * x, 2.0 * y, np.ones_like(x)))
    vector_b = x * x + y * y
    solucion, *_ = np.linalg.lstsq(matriz_a, vector_b, rcond=None)
    xc, yc, constante = solucion
    radio = np.sqrt(max(constante + xc**2 + yc**2, 0.0))
    return xc, yc, radio


def simular_haz(
    energia_central_ev,
    campo_t,
    n_particulas=N_ELECTRONS,
    rng=None,
    guardar_trayectorias=False,
    pasos_por_periodo=STEPS_PER_CYCLOTRON_PERIOD,
):
    """Simula un haz de electrones hasta la deflexión nominal configurada."""
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    energias, angulos = generar_haz(energia_central_ev, n_particulas, rng)
    momentos = momento_inicial(energias, angulos)
    posiciones = np.zeros((n_particulas, 3), dtype=float)

    parametros = modelo_relativista(energia_central_ev, campo_t)
    periodo = float(parametros["periodo_s"])
    dt = periodo / pasos_por_periodo
    tiempo_final = periodo * DEFLECTION_DEG / 360.0
    n_pasos = int(np.ceil(tiempo_final / dt))
    dt = tiempo_final / n_pasos

    b_vector = np.array([0.0, 0.0, campo_t], dtype=float)
    historial = [posiciones.copy()]

    for _ in range(n_pasos):
        posiciones, momentos = avanzar_boris_relativista(
            posiciones, momentos, Q_ELECTRON, M_ELECTRON, b_vector, dt
        )
        historial.append(posiciones.copy())

    historial = np.asarray(historial)
    radios = np.empty(n_particulas, dtype=float)
    for idx in range(n_particulas):
        puntos = historial[:, idx, :]
        _, _, radios[idx] = ajustar_circulo(puntos[:, 0], puntos[:, 1])

    return {
        "energias_ev": energias,
        "angulos_rad": angulos,
        "posiciones_finales_m": posiciones,
        "radios_m": radios,
        "dt_s": dt,
        "n_pasos": n_pasos,
        "trayectorias": historial if guardar_trayectorias else None,
    }


def construir_barrido_energetico():
    """Construye la malla logarítmica de energías [eV] más puntos clave."""
    energias_log = np.geomspace(1.0, 20.0e6, 90)
    energias_clave = np.array([
        1.0, 100.0, 1.0e3, 1.0e5, 5.0e5,
        1.0e6, 4.0e6, 6.0e6, 10.0e6, 15.0e6, 20.0e6,
    ])
    return np.unique(np.concatenate((energias_log, energias_clave)))


def ejecutar_barrido(rng=None, b_valores=B_VALUES, n_particulas=N_ELECTRONS):
    """Ejecuta el barrido en energía y campo magnético y retorna un DataFrame."""
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    filas = []
    energias = construir_barrido_energetico()

    for campo_b in b_valores:
        for k0_ev in energias:
            sim = simular_haz(k0_ev, campo_b, n_particulas=n_particulas, rng=rng)
            teoria = modelo_relativista(k0_ev, campo_b)
            r_teorico = float(teoria["radio_teorico_m"])
            radios = sim["radios_m"]

            r_medio = float(np.mean(radios))
            sigma_r = float(np.std(radios, ddof=1))
            sem_r = sigma_r / np.sqrt(len(radios))
            error_rel = abs(r_medio - r_teorico) / r_teorico

            filas.append({
                "energia_cinetica_eV": k0_ev,
                "energia_cinetica_MeV": k0_ev / 1.0e6,
                "campo_magnetico_T": campo_b,
                "velocidad_m_s": float(teoria["velocidad_m_s"]),
                "beta": float(teoria["beta"]),
                "gamma": float(teoria["gamma"]),
                "momento_kg_m_s": float(teoria["momento_kg_m_s"]),
                "radio_teorico_m": r_teorico,
                "radio_simulado_m": r_medio,
                "desviacion_estandar_radio_m": sigma_r,
                "incertidumbre_estadistica_radio_m": sem_r,
                "error_relativo": error_rel,
                "dt_s": sim["dt_s"],
                "numero_pasos": sim["n_pasos"],
                "numero_electrones": n_particulas,
            })

    return pd.DataFrame(filas)


def simular_energias_clave(rng=None, campo_t=B_REFERENCE, n_particulas=N_ELECTRONS):
    """Simula trayectorias detalladas para cuatro energías representativas."""
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    energias_clave = {
        "1 eV": 1.0,
        "100 keV": 100.0e3,
        "6 MeV": 6.0e6,
        "15 MeV": 15.0e6,
    }
    return {
        etiqueta: simular_haz(
            energia,
            campo_t,
            n_particulas=n_particulas,
            rng=rng,
            guardar_trayectorias=True,
        )
        for etiqueta, energia in energias_clave.items()
    }


def ejecutar_convergencia(
    resoluciones=(200, 400, 800, 1600),
    energia_ev=6.0e6,
    campo_t=B_REFERENCE,
    n_particulas=N_ELECTRONS,
    semilla=RANDOM_SEED,
):
    """Evalúa la estabilidad del radio medio al variar pasos por período."""
    r_teorico = float(modelo_relativista(energia_ev, campo_t)["radio_teorico_m"])
    filas = []

    for resolucion in resoluciones:
        rng_local = np.random.default_rng(semilla)
        sim = simular_haz(
            energia_ev,
            campo_t,
            n_particulas=n_particulas,
            rng=rng_local,
            guardar_trayectorias=False,
            pasos_por_periodo=resolucion,
        )
        radios = sim["radios_m"]
        r_medio = float(np.mean(radios))
        desviacion = float(np.std(radios, ddof=1))
        error_pct = abs(r_medio - r_teorico) / r_teorico * 100.0

        filas.append({
            "resolucion": resolucion,
            "pasos_ejecutados": sim["n_pasos"],
            "radio_teorico_m": r_teorico,
            "radio_medio_m": r_medio,
            "desviacion_estandar_m": desviacion,
            "error_relativo_porcentaje": error_pct,
        })

    tabla = pd.DataFrame(filas)
    tabla["cambio_entre_resoluciones_porcentaje"] = (
        tabla["radio_medio_m"].pct_change().abs() * 100.0
    )
    return tabla