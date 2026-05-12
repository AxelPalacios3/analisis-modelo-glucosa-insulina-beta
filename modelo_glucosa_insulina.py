"""
Modelo dinámico glucosa-insulina-beta.

Este script calcula equilibrios, analiza estabilidad local mediante autovalores
 y genera retratos fase interactivos en Plotly.

Estructura pensada para GitHub:
- Las funciones principales son reutilizables.
- Los parámetros están agrupados en un diccionario.
- La ejecución directa está separada en main().
"""

import numpy as np
from scipy.integrate import solve_ivp
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ============================================================
# Parámetros del modelo
# ============================================================

DEFAULT_PARAMS = {
    "R0": 864,
    "Ge": 140,
    "EG0": 1.44,
    "SI": 0.72,
    "sigma": 43.2,
    "alpha": 20000,
    "rho": 0.41,
    "k": 432,
    "d0": 0.06,
    "r1": 0.84e-3,
    "r2": 0.24e-5,
}


# ============================================================
# Sistema de ecuaciones diferenciales
# ============================================================

def system(t, state, params=DEFAULT_PARAMS):
    """
    Define el sistema dinámico del modelo.

    Variables de estado:
    - G: concentración de glucosa.
    - I: concentración de insulina.
    - beta: variable asociada a la función/capacidad beta.

    Parámetros:
    - t: tiempo. No se usa explícitamente porque el sistema es autónomo,
      pero solve_ivp lo requiere.
    - state: arreglo con las variables [G, I, beta].
    - params: diccionario con los parámetros del modelo.

    Regresa:
    - np.array con las derivadas [dG/dt, dI/dt, dbeta/dt].
    """
    G, I, beta = state

    R0 = params["R0"]
    Ge = params["Ge"]
    EG0 = params["EG0"]
    SI = params["SI"]
    sigma = params["sigma"]
    alpha = params["alpha"]
    rho = params["rho"]
    k = params["k"]
    d0 = params["d0"]
    r1 = params["r1"]
    r2 = params["r2"]

    # Ecuación para la glucosa.
    dG = R0 + Ge - (EG0 + SI * I) * G

    # Ecuación para la insulina.
    dI = beta * sigma * G**2 / (alpha + G**2) - (rho + k) * I

    # Ecuación para beta.
    d_beta = (-d0 + r1 * G - r2 * G**2) * beta

    return np.array([dG, dI, d_beta], dtype=float)


# ============================================================
# Matriz Jacobiana
# ============================================================

def jacobian(state, params=DEFAULT_PARAMS):
    """
    Calcula la matriz Jacobiana del sistema en un punto dado.

    La Jacobiana permite analizar la estabilidad local de los equilibrios.
    Sus autovalores indican si el equilibrio es estable, inestable o silla.

    Parámetros:
    - state: arreglo con el punto [G, I, beta].
    - params: diccionario con los parámetros del modelo.

    Regresa:
    - Matriz 3x3 con las derivadas parciales del sistema.
    """
    G, I, beta = state

    EG0 = params["EG0"]
    SI = params["SI"]
    sigma = params["sigma"]
    alpha = params["alpha"]
    rho = params["rho"]
    k = params["k"]
    d0 = params["d0"]
    r1 = params["r1"]
    r2 = params["r2"]

    return np.array([
        [
            -EG0 - SI * I,
            -SI * G,
            0.0,
        ],
        [
            2 * alpha * sigma * beta * G / (alpha + G**2)**2,
            -(rho + k),
            sigma * G**2 / (alpha + G**2),
        ],
        [
            beta * (r1 - 2 * r2 * G),
            0.0,
            -d0 + r1 * G - r2 * G**2,
        ],
    ], dtype=float)


# ============================================================
# Equilibrios del sistema
# ============================================================

def get_equilibria(params=DEFAULT_PARAMS):
    """
    Calcula automáticamente los puntos de equilibrio del sistema.

    El equilibrio E0 se calcula imponiendo beta = 0 e I = 0.
    Los otros equilibrios se obtienen resolviendo la ecuación cuadrática:

        -d0 + r1*G - r2*G^2 = 0

    Después se calculan I y beta para cada raíz válida.

    Parámetros:
    - params: diccionario con los parámetros del modelo.

    Regresa:
    - Diccionario con la forma {"E0": np.array([...]), "E1": ..., ...}.
    """
    equilibria = {}

    R0 = params["R0"]
    Ge = params["Ge"]
    EG0 = params["EG0"]
    SI = params["SI"]
    sigma = params["sigma"]
    alpha = params["alpha"]
    rho = params["rho"]
    k = params["k"]
    d0 = params["d0"]
    r1 = params["r1"]
    r2 = params["r2"]

    # Equilibrio sin actividad beta ni insulina.
    G0 = (R0 + Ge) / EG0
    equilibria["E0"] = np.array([G0, 0.0, 0.0])

    # Raíces de la ecuación cuadrática para G.
    discriminant = r1**2 - 4 * r2 * d0

    if discriminant >= 0:
        G_roots = [
            (r1 - np.sqrt(discriminant)) / (2 * r2),
            (r1 + np.sqrt(discriminant)) / (2 * r2),
        ]

        counter = 1

        for G in G_roots:
            I = (R0 + Ge - EG0 * G) / (SI * G)
            beta = ((rho + k) * I * (alpha + G**2)) / (sigma * G**2)

            # Solo se guardan equilibrios biológicamente válidos.
            if G > 0 and I > 0 and beta > 0:
                equilibria[f"E{counter}"] = np.array([G, I, beta])
                counter += 1

    return equilibria


# ============================================================
# Integración numérica de trayectorias
# ============================================================

def integrate_trajectory(initial_state, t_span=(0, 30), samples=1200, params=DEFAULT_PARAMS):
    """
    Integra numéricamente el sistema desde una condición inicial.

    Parámetros:
    - initial_state: condición inicial [G0, I0, beta0].
    - t_span: intervalo de integración, por ejemplo (0, 30).
    - samples: cantidad de puntos evaluados en el tiempo.
    - params: diccionario con los parámetros del modelo.

    Regresa:
    - Matriz sol.y con las trayectorias de G, I y beta.
      Fila 0: G(t), fila 1: I(t), fila 2: beta(t).
    """
    t_eval = np.linspace(t_span[0], t_span[1], samples)

    sol = solve_ivp(
        fun=lambda t, y: system(t, y, params),
        t_span=t_span,
        y0=initial_state,
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10,
    )

    return sol.y


# ============================================================
# Clasificación de estabilidad
# ============================================================

def classify_equilibrium(eigenvalues):
    """
    Clasifica un equilibrio a partir de los autovalores de la Jacobiana.

    Parámetros:
    - eigenvalues: arreglo con los autovalores.

    Regresa:
    - Texto con la clasificación del equilibrio.
    """
    real_parts = np.real(eigenvalues)

    if np.all(real_parts < 0):
        return "nodo estable"

    if np.any(real_parts > 0) and np.any(real_parts < 0):
        return "punto silla"

    if np.all(real_parts > 0):
        return "nodo inestable"

    return "revisar caso"


# ============================================================
# Direcciones locales a partir de autovectores
# ============================================================

def eigen_directions(equilibrium, scale=0.08, params=DEFAULT_PARAMS):
    """
    Calcula direcciones locales alrededor de un equilibrio.

    Las direcciones se obtienen a partir de los autovectores de la Jacobiana.
    Sirven para generar trayectorias cercanas al equilibrio y visualizar
    el comportamiento local del sistema.

    Parámetros:
    - equilibrium: punto de equilibrio [G, I, beta].
    - scale: factor de escala para que las direcciones sean visibles.
    - params: diccionario con los parámetros del modelo.

    Regresa:
    - eigvals: autovalores de la Jacobiana.
    - directions: lista de vectores dirección normalizados y escalados.
    """
    eigvals, eigvecs = np.linalg.eig(jacobian(equilibrium, params))

    directions = []

    for i in range(len(eigvals)):
        vec = np.real(eigvecs[:, i])
        norm = np.linalg.norm(vec)

        if norm > 0:
            vec = vec / norm

            # El escalamiento se adapta al tamaño de cada variable.
            relative_scale = scale * np.maximum(np.abs(equilibrium), 1.0)
            direction = vec * relative_scale

            directions.append(direction)

    return eigvals, directions


# ============================================================
# Impresión de resultados
# ============================================================

def print_equilibrium_data(params=DEFAULT_PARAMS):
    """
    Imprime los equilibrios, sus autovalores y su clasificación local.

    Esta función es útil para revisar rápidamente los resultados numéricos
    antes de interpretar las gráficas.
    """
    equilibria = get_equilibria(params)

    for name, point in equilibria.items():
        eigvals = np.linalg.eigvals(jacobian(point, params))
        classification = classify_equilibrium(eigvals)

        print(name, point)
        print("autovalores =", eigvals)
        print("Clasificación:", classification)
        print()


# ============================================================
# Retrato fase local interactivo
# ============================================================

def plot_local_phase_plotly(params=DEFAULT_PARAMS, output_file="fig_phase_local_interactiva.html"):
    """
    Genera retratos fase locales alrededor de cada equilibrio.

    Para cada equilibrio:
    - Calcula direcciones locales con autovectores.
    - Perturba ligeramente el equilibrio en ambas direcciones.
    - Integra trayectorias cercanas.
    - Grafica las trayectorias en 3D con Plotly.

    Parámetros:
    - params: diccionario con los parámetros del modelo.
    - output_file: nombre del archivo HTML de salida.

    Regresa:
    - fig: objeto Figure de Plotly.
    """
    equilibria = get_equilibria(params)

    fig = make_subplots(
        rows=1,
        cols=len(equilibria),
        specs=[[{"type": "scene"} for _ in equilibria]],
        subplot_titles=list(equilibria.keys()),
    )

    for col, (name, eq) in enumerate(equilibria.items(), start=1):
        _, directions = eigen_directions(eq, params=params)

        for direction in directions:
            for sign in [1, -1]:
                seed = eq + sign * direction

                # Evita condiciones iniciales negativas o exactamente cero.
                seed = np.maximum(seed, 1e-8)

                curve = integrate_trajectory(
                    seed,
                    t_span=(0, 25),
                    samples=1000,
                    params=params,
                )

                fig.add_trace(
                    go.Scatter3d(
                        x=curve[0],
                        y=curve[1],
                        z=curve[2],
                        mode="lines",
                        line=dict(width=5),
                        name=f"{name} trayectoria",
                        showlegend=False,
                    ),
                    row=1,
                    col=col,
                )

        # Marca el equilibrio en la gráfica.
        fig.add_trace(
            go.Scatter3d(
                x=[eq[0]],
                y=[eq[1]],
                z=[eq[2]],
                mode="markers+text",
                marker=dict(size=6, color="black"),
                text=[name],
                textposition="top center",
                name=name,
                showlegend=False,
            ),
            row=1,
            col=col,
        )

        fig.update_scenes(
            xaxis_title="G",
            yaxis_title="I",
            zaxis_title="β",
            row=1,
            col=col,
        )

    fig.update_layout(
        title="Retratos fase locales alrededor de los equilibrios",
        height=600,
        width=1500,
    )

    fig.write_html(output_file)
    fig.show()

    return fig


# ============================================================
# Retrato fase global interactivo
# ============================================================

def plot_global_phase_plotly(
    params=DEFAULT_PARAMS,
    initial_conditions=None,
    output_file="fig_phase_global_interactiva.html",
):
    """
    Genera un retrato fase global del sistema.

    Se integran varias trayectorias desde diferentes condiciones iniciales.
    Esto permite observar hacia qué equilibrio tiende el sistema según
    el punto de partida.

    Parámetros:
    - params: diccionario con los parámetros del modelo.
    - initial_conditions: lista de condiciones iniciales. Si no se proporciona,
      se usan valores predeterminados.
    - output_file: nombre del archivo HTML de salida.

    Regresa:
    - fig: objeto Figure de Plotly.
    """
    equilibria = get_equilibria(params)

    if initial_conditions is None:
        initial_conditions = [
            [50, 2, 20],
            [80, 5, 100],
            [100, 10, 300],
            [120, 15, 400],
            [180, 4, 80],
            [220, 3, 60],
            [250, 4, 50],
            [300, 2, 30],
            [400, 1, 10],
            [600, 0.5, 5],
            [700, 0.1, 1],
            [750, 0.05, 0.5],
        ]

    fig = go.Figure()

    for initial_state in initial_conditions:
        curve = integrate_trajectory(
            initial_state,
            t_span=(0, 45),
            samples=1500,
            params=params,
        )

        # Trayectoria completa.
        fig.add_trace(
            go.Scatter3d(
                x=curve[0],
                y=curve[1],
                z=curve[2],
                mode="lines",
                line=dict(width=5),
                name=f"Inicio {initial_state}",
            )
        )

        # Punto inicial de la trayectoria.
        fig.add_trace(
            go.Scatter3d(
                x=[curve[0, 0]],
                y=[curve[1, 0]],
                z=[curve[2, 0]],
                mode="markers",
                marker=dict(size=4),
                showlegend=False,
            )
        )

    # Agrega los equilibrios calculados.
    for name, eq in equilibria.items():
        fig.add_trace(
            go.Scatter3d(
                x=[eq[0]],
                y=[eq[1]],
                z=[eq[2]],
                mode="markers+text",
                marker=dict(size=7, color="black"),
                text=[name],
                textposition="top center",
                name=name,
            )
        )

    fig.update_layout(
        title="Retrato fase global interactivo",
        scene=dict(
            xaxis_title="G",
            yaxis_title="I",
            zaxis_title="β",
        ),
        height=750,
        width=950,
    )

    fig.write_html(output_file)
    fig.show()

    return fig


# ============================================================
# Función principal
# ============================================================

def main():
    """
    Ejecuta el flujo completo del análisis.

    Esta función permite correr el archivo directamente desde terminal:

        python modelo_glucosa_insulina.py

    También permite importar las funciones desde otro notebook o script
    sin que se ejecuten automáticamente las gráficas.
    """
    print_equilibrium_data(DEFAULT_PARAMS)

    plot_local_phase_plotly(DEFAULT_PARAMS)
    plot_global_phase_plotly(DEFAULT_PARAMS)

    print("Figuras generadas:")
    print("fig_phase_local_interactiva.html")
    print("fig_phase_global_interactiva.html")


if __name__ == "__main__":
    main()
