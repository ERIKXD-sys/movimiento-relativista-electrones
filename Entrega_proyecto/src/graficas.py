import matplotlib.pyplot as plt
import numpy as np

from src.modelo import (
    B_REFERENCE,
    B_VALUES,
    FIGURE_DIR,
    modelo_relativista,
    radio_clasico,
)


def guardar_figura(fig, nombre):
    """Guarda cada figura en PNG (300 dpi) y PDF vectorial dentro de figuras/."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{nombre}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / f"{nombre}.pdf", bbox_inches="tight")
    plt.close(fig)


def graficar_trayectorias(resultados_clave, campo_t=B_REFERENCE):
    """Figura 1: trayectorias x-y en cuatro paneles para distintas energías."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.ravel()

    for ax, (etiqueta, resultado) in zip(axes, resultados_clave.items()):
        tray = resultado["trayectorias"]
        for idx in range(tray.shape[1]):
            ax.plot(
                tray[:, idx, 0] * 100.0,
                tray[:, idx, 1] * 100.0,
                lw=0.8,
                alpha=0.65,
            )
        ax.set_title(f"Electrones de {etiqueta}")
        ax.set_xlabel("x (cm)")
        ax.set_ylabel("y (cm)")
        ax.grid(True, alpha=0.35)
        ax.set_aspect("equal", adjustable="datalim")

    fig.suptitle(
        "Figura 1. Trayectorias relativistas de 100 electrones\n"
        f"Campo uniforme B = {campo_t:.1f} T; deflexión nominal = 90°",
        fontsize=13,
    )
    fig.tight_layout()
    guardar_figura(fig, "figura_01_trayectorias")


def graficar_barrido(df, b_valores=B_VALUES):
    """Figura 2: comparación del radio de giro teórico vs. simulado."""
    fig, ax = plt.subplots(figsize=(9, 6))
    colores = {0.1: "tab:blue", 0.5: "tab:orange", 1.5: "tab:green"}

    for campo_b in b_valores:
        sub = df[df["campo_magnetico_T"] == campo_b].sort_values(
            "energia_cinetica_eV"
        )
        color = colores.get(campo_b, None)
        ax.plot(
            sub["energia_cinetica_eV"],
            sub["radio_teorico_m"],
            color=color,
            lw=2,
            label=f"Teoría relativista, B={campo_b} T",
        )
        ax.scatter(
            sub["energia_cinetica_eV"],
            sub["radio_simulado_m"],
            color=color,
            s=13,
            alpha=0.65,
            label=f"Simulación, B={campo_b} T",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Energía cinética K (eV)")
    ax.set_ylabel("Radio de giro r (m)")
    ax.set_title("Figura 2. Radio de giro frente a energía cinética")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    guardar_figura(fig, "figura_02_radio_vs_energia")


def graficar_clasico_relativista(campo_t=B_REFERENCE):
    """Figura 3: divergencia entre los modelos clásico y relativista."""
    energias = np.geomspace(1.0, 20.0e6, 500)
    r_rel = modelo_relativista(energias, campo_t)["radio_teorico_m"]
    r_cl = radio_clasico(energias, campo_t)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(energias / 1.0e6, r_rel, lw=2.3, label="Modelo relativista")
    ax.plot(energias / 1.0e6, r_cl, "--", lw=2.3, label="Modelo clásico")
    ax.axvspan(
        1.0, 20.0, alpha=0.10, label="Intervalo de energías médicas estudiado"
    )
    ax.axvline(
        0.511, color="gray", ls=":", lw=1.5, label=r"$m_e c^2 = 0.511$ MeV"
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Energía cinética K (MeV)")
    ax.set_ylabel("Radio de giro r (m)")
    ax.set_title(f"Figura 3. Comparación clásica-relativista (B={campo_t:.1f} T)")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    guardar_figura(fig, "figura_03_clasico_vs_relativista")


def graficar_dispersion(resultados_clave, clave="6 MeV"):
    """Figura 4: distribución del desplazamiento transversal a la salida."""
    resultado = resultados_clave[clave]
    x_final = resultado["posiciones_finales_m"][:, 0]
    x_centrado = x_final - np.mean(x_final)
    sigma_x = np.std(x_centrado, ddof=1)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(
        x_centrado * 1.0e3,
        bins=18,
        density=True,
        alpha=0.75,
        edgecolor="black",
        label="Distribución simulada",
    )
    ax.axvline(0.0, color="black", ls="--", label="Centroide")
    ax.axvline(
        +sigma_x * 1.0e3,
        color="tab:red",
        ls=":",
        label=rf"$+\sigma = {sigma_x * 1e3:.3g}$ mm",
    )
    ax.axvline(
        -sigma_x * 1.0e3,
        color="tab:red",
        ls=":",
        label=rf"$-\sigma = {-sigma_x * 1e3:.3g}$ mm",
    )
    ax.set_xlabel("Desplazamiento transversal respecto al centroide (mm)")
    ax.set_ylabel("Densidad de probabilidad (mm$^{-1}$)")
    ax.set_title(
        "Figura 4. Dispersión espacial del haz a la salida del imán\n"
        f"100 electrones, K = {clave}, B = {B_REFERENCE:.1f} T, deflexión nominal 90°"
    )
    ax.grid(True, alpha=0.35)
    ax.legend()
    fig.tight_layout()
    guardar_figura(fig, "figura_04_histograma_dispersion")


def graficar_convergencia(tabla_convergencia):
    """Figura 5: convergencia numérica del radio medio frente a resolución."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(
        tabla_convergencia["resolucion"],
        tabla_convergencia["radio_medio_m"],
        marker="o",
        linewidth=2,
        markersize=8,
        label="Radio medio simulado",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(tabla_convergencia["resolucion"])
    ax.set_xticklabels(tabla_convergencia["resolucion"])
    ax.set_xlabel("Pasos por período ciclotrón")
    ax.set_ylabel("Radio medio (m)")
    ax.set_title("Figura 5. Convergencia numérica del radio de Larmor")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    guardar_figura(fig, "figura_05_convergencia")


def generar_todas_las_figuras(df, resultados_clave, tabla_convergencia):
    """Genera y guarda las cinco figuras del proyecto en PNG y PDF."""
    graficar_trayectorias(resultados_clave)
    graficar_barrido(df)
    graficar_clasico_relativista()
    graficar_dispersion(resultados_clave)
    graficar_convergencia(tabla_convergencia)