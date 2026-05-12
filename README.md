# analisis-modelo-glucosa-insulina-beta
Análisis numérico e interactivo de un modelo dinámico de glucosa, insulina y función beta, incluyendo cálculo de equilibrios, Jacobiana, autovalores, clasificación de estabilidad y retratos fase locales y globales en 3D.

# Análisis del Modelo Glucosa-Insulina-Beta

Este repositorio contiene un análisis numérico e interactivo de un modelo dinámico relacionado con la glucosa, la insulina y la función de las células beta. El código permite calcular equilibrios del sistema, analizar su estabilidad mediante la matriz Jacobiana y generar retratos fase interactivos en tres dimensiones.

## Descripción del proyecto

El objetivo principal de este proyecto es estudiar el comportamiento cualitativo de un sistema de ecuaciones diferenciales ordinarias que modela la interacción entre:

- `G`: concentración de glucosa.
- `I`: concentración de insulina.
- `β`: variable asociada a la función o masa de células beta.

A partir del sistema dinámico se calculan automáticamente los puntos de equilibrio y se analiza la estabilidad local de cada uno usando autovalores de la matriz Jacobiana. Además, se generan gráficas interactivas para visualizar las trayectorias del sistema alrededor de los equilibrios y desde distintas condiciones iniciales.

## Estructura del modelo

El sistema de ecuaciones utilizado es:

```text
dG/dt = R0 + Ge - (EG0 + SI * I) * G

dI/dt = beta * sigma * G^2 / (alpha + G^2) - (rho + k) * I

dβ/dt = (-d0 + r1 * G - r2 * G^2) * beta
