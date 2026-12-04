"""Ecuación de Calor 2D por Elementos Finitos (FEM P1)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.sparse.linalg import spsolve


def build_unit_square_tri_mesh(n_div: int) -> tuple[np.ndarray, np.ndarray]:
    """Genera una malla triangular estructurada P1 en [0, 1] x [0, 1]."""
    xs = np.linspace(0.0, 1.0, n_div + 1)
    ys = np.linspace(0.0, 1.0, n_div + 1)
    X, Y = np.meshgrid(xs, ys)
    nodes = np.column_stack([X.ravel(), Y.ravel()])

    triangles = []
    stride = n_div + 1
    for j in range(n_div):
        for i in range(n_div):
            n0 = j * stride + i
            n1 = n0 + 1
            n2 = n0 + stride
            n3 = n2 + 1
            triangles.append([n0, n1, n3])
            triangles.append([n0, n3, n2])

    return nodes, np.array(triangles, dtype=np.int32)


def assemble_fem_matrices(
    nodes: np.ndarray, triangles: np.ndarray
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Ensambla las matrices globales dispersas de rigidez K y masa M (P1)."""
    n_nodes = nodes.shape[0]
    rows, cols, k_vals, m_vals = [], [], [], []

    for tri in triangles:
        pts = nodes[tri]
        x1, y1 = pts[0]
        x2, y2 = pts[1]
        x3, y3 = pts[2]

        area = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        b = np.array([y2 - y3, y3 - y1, y1 - y2])
        c = np.array([x3 - x2, x1 - x3, x2 - x1])

        ke = (np.outer(b, b) + np.outer(c, c)) / (4.0 * area)
        me = (area / 12.0) * (np.ones((3, 3)) + np.eye(3))

        for a_loc in range(3):
            for b_loc in range(3):
                rows.append(tri[a_loc])
                cols.append(tri[b_loc])
                k_vals.append(ke[a_loc, b_loc])
                m_vals.append(me[a_loc, b_loc])

    K = sp.coo_matrix((k_vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
    M = sp.coo_matrix((m_vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
    return K, M


def solve_heat_fem(
    n_div: int = 30, dt: float = 0.005, steps: int = 20
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """Resuelve ∂u/∂t - ∇²u = 0 con Euler implícito y Dirichlet u=0 en frontera."""
    nodes, triangles = build_unit_square_tri_mesh(n_div)
    K, M = assemble_fem_matrices(nodes, triangles)

    # Identificar nodos interiores
    eps = 1e-12
    x, y = nodes[:, 0], nodes[:, 1]
    interior = (x > eps) & (x < 1.0 - eps) & (y > eps) & (y < 1.0 - eps)

    # Condición inicial: pulso gaussiano centrado en (0.5, 0.5)
    u = np.exp(-40.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))
    u[~interior] = 0.0

    A_sys = (M + dt * K).tocsr()
    A_int = A_sys[interior][:, interior]
    M_int = M[interior][:, interior]

    u_int = u[interior]
    for _ in range(steps):
        rhs = M_int @ u_int
        u_int = spsolve(A_int, rhs)

    u[interior] = u_int
    return A_sys, nodes, u


def plot_heat_fem(output_path: Path) -> None:
    """Grafica el patrón de dispersión FEM y la temperatura final."""
    n_div = 30
    A_sys, nodes, u = solve_heat_fem(n_div=n_div)
    grid_side = n_div + 1
    u_grid = u.reshape((grid_side, grid_side))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    ax1.spy(A_sys[:200, :200], markersize=1.5, color="#2c3e50")
    ax1.set_title("Patrón de dispersión FEM (primeros 200×200)")
    ax1.set_xlabel("Columna")
    ax1.set_ylabel("Fila")

    im = ax2.imshow(u_grid, origin="lower", extent=[0, 1, 0, 1], cmap="magma")
    ax2.set_title("Ecuación de Calor 2D (FEM P1, t = 0.1)")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    fig.colorbar(im, ax=ax2, label="Temperatura u(x, y)")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


if __name__ == "__main__":
    plot_heat_fem(Path(__file__).resolve().parents[1] / "figures" / "heat_fem.png")


def animate_heat_fem(
    output_path: Path, n_div: int = 30, dt: float = 0.005, steps: int = 30
) -> None:
    """Genera un GIF animado de la difusión de calor 2D (FEM P1)."""
    nodes, triangles = build_unit_square_tri_mesh(n_div)
    K, M = assemble_fem_matrices(nodes, triangles)
    eps = 1e-12
    x, y = nodes[:, 0], nodes[:, 1]
    interior = (x > eps) & (x < 1.0 - eps) & (y > eps) & (y < 1.0 - eps)

    u = np.exp(-40.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))
    u[~interior] = 0.0

    A_sys = (M + dt * K).tocsr()
    A_int = A_sys[interior][:, interior]
    M_int = M[interior][:, interior]

    grid_side = n_div + 1
    frames = [u.reshape((grid_side, grid_side)).copy()]
    u_int = u[interior]
    for _ in range(steps):
        u_int = spsolve(A_int, M_int @ u_int)
        u_full = np.zeros_like(u)
        u_full[interior] = u_int
        frames.append(u_full.reshape((grid_side, grid_side)))

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=110)
    im = ax.imshow(
        frames[0], origin="lower", extent=[0, 1, 0, 1], cmap="magma", vmin=0.0, vmax=1.0
    )
    fig.colorbar(im, ax=ax, label="Temperatura u(x, y)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    title = ax.set_title("Calor 2D (FEM P1) — t = 0.000")

    def update(frame_idx: int):
        im.set_data(frames[frame_idx])
        title.set_text(f"Calor 2D (FEM P1) — t = {frame_idx * dt:.3f}")
        return [im, title]

    anim = FuncAnimation(fig, update, frames=len(frames), interval=120, blit=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(output_path, writer=PillowWriter(fps=8))
    plt.close(fig)
