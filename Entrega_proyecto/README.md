# INTEGRANTES
Erik Steven Lopez           224018032
Joseph Chicaiza Benavides   224018062
Edison German Tarapues      224018042
Estevan Santiago Obando     224018065

# Movimiento relativista de un haz de electrones en un campo magnético

Simulación numérica del movimiento de electrones en un campo magnético uniforme mediante el algoritmo de Boris relativista, incluyendo análisis de trayectorias, radio de giro, comparación clásica y relativista, dispersión del haz y convergencia numérica.

## Repositorio

https://github.com/ERIKXD-sys/movimiento-relativista-electrones

## Estructura del proyecto

```text
Entrega_proyecto/
├── datos/
│   ├── datos.txt
│   └── resultados.txt
├── figuras/
├── informe/
│   └── informe.tex
├── resultados/
│   ├── resultados.csv
│   └── convergencia_numerica.csv
├── src/
│   ├── modelo.py
│   ├── simulacion.py
│   ├── graficas.py
│   └── main.py
└── README.md
```

## Requisitos

- Python 3
- `numpy`
- `scipy`
- `pandas`
- `matplotlib`

Instalación de dependencias:

```bash
pip install numpy scipy pandas matplotlib
```

## Uso

Ejecutar desde la raíz del proyecto:

```bash
python src/main.py
```

## Salidas

- `datos/`: archivos `datos.txt` y `resultados.txt`.
- `resultados/`: archivos `resultados.csv` y `convergencia_numerica.csv`.
- `figuras/`: gráficas generadas en formatos PNG y PDF.
- `informe/`: archivos del informe y documentación del proyecto.