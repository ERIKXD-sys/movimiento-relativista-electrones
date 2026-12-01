from pathlib import Path
import numpy as np
from scipy.constants import elementary_charge, electron_mass, c

# 1. Constantes físicas y parámetros base del experimento numérico
E_CHARGE = elementary_charge       # Carga elemental [C]
Q_ELECTRON = -E_CHARGE             # Carga del electrón [C]
M_ELECTRON = electron_mass         # Masa en reposo del electrón [kg]
C_LIGHT = c                        # Velocidad de la luz [m/s]
EV_TO_J = E_CHARGE                 # Conversión eV -> J
REST_ENERGY_EV = M_ELECTRON * C_LIGHT**2 / EV_TO_J

N_ELECTRONS = 100
B_REFERENCE = 0.5                  # Campo magnético de referencia [T]
B_VALUES = (0.1, 0.5, 1.5)         # Barrido de campos magnéticos [T]
RELATIVE_ENERGY_SPREAD = 0.005     # Dispersión energética relativa (0.5 %)
ANGLE_SPREAD_DEG = 0.5             # Desviación estándar angular [grados]
STEPS_PER_CYCLOTRON_PERIOD = 400   # Resolución temporal base
DEFLECTION_DEG = 90.0              # Deflexión nominal [grados]
RANDOM_SEED = 202617               # Semilla para reproducibilidad

# Rutas relativas respecto a la raíz del proyecto (Entrega_proyecto/)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datos"
RESULTS_DIR = BASE_DIR / "resultados"
FIGURE_DIR = BASE_DIR / "figuras"


def energia_a_joule(energia_ev):
    """Convierte energía cinética de eV a joule."""
    return np.asarray(energia_ev, dtype=float) * EV_TO_J


def modelo_relativista(energia_ev, campo_t):
    """
    Calcula gamma, beta, velocidad, momento, radio de Larmor y período ciclotrón.
    Supone velocidad inicial perpendicular al campo magnético uniforme.
    """
    k_cin = energia_a_joule(energia_ev)
    mc2 = M_ELECTRON * C_LIGHT**2
    gamma = 1.0 + k_cin / mc2

    momento = np.sqrt(k_cin * (k_cin + 2.0 * mc2)) / C_LIGHT
    energia_total = k_cin + mc2
    velocidad = momento * C_LIGHT**2 / energia_total
    beta = velocidad / C_LIGHT

    campo = np.asarray(campo_t, dtype=float)
    radio = momento / (E_CHARGE * campo)
    omega_c = E_CHARGE * campo / (gamma * M_ELECTRON)
    periodo = 2.0 * np.pi / omega_c

    return {
        "gamma": gamma,
        "beta": beta,
        "velocidad_m_s": velocidad,
        "momento_kg_m_s": momento,
        "radio_teorico_m": radio,
        "omega_c_rad_s": omega_c,
        "periodo_s": periodo,
    }


def radio_clasico(energia_ev, campo_t):
    """Calcula el radio de giro clásico no relativista [m] para comparación."""
    k_cin = energia_a_joule(energia_ev)
    p_clasico = np.sqrt(2.0 * M_ELECTRON * k_cin)
    return p_clasico / (E_CHARGE * np.asarray(campo_t, dtype=float))