"""Ecuación de Transporte (Advección-Difusión) 2D por Volúmenes Finitos (FVM)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.sparse.linalg import splu, spsolve


def assemble_transport_fvm(
    nx: int = 40,
    ny: int = 40,
    vx: float = 1.0,
    vy: float = 0.5,
    diff: float = 0.02,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Ensambla v·∇u - D∇²u = 0 en [0,1]x[0,1] con esquema upwind + central."""
    n = nx * ny
    hx = 1.0 / nx
    hy = 1.0 / ny

    # Coeficientes de flujo (upwind para vx > 0, vy > 0) y difusión
    a_w = diff / (hx * hx) + max(vx, 0.0) / hx
    a_e = diff / (hx * hx) + max(-vx, 0.0) / hx
    a_s = diff / (hy * hy) + max(vy, 0.0) / hy
    a_n = diff / (hy * hy) + max(-vy, 0.0) / hy
    a_p = a_w + a_e + a_s + a_n

    rows, cols, vals = [], [], []
    b = np.zeros(n, dtype=np.float64)

    for j in range(ny):
        for i in range(nx):
            idx = j * nx + i
            rows.append(idx)
            cols.append(idx)
            vals.append(a_p)

            # Vecino Oeste (x = 0 -> entrada u = 1 en y < 0.5, 0 en y >= 0.5)
            if i > 0:
                rows.append(idx)
                cols.append(idx - 1)
                vals.append(-a_w)
            else:
                y_cell = (j + 0.5) * hy
                u_in = 1.0 if y_cell < 0.5 else 0.0
                b[idx] += a_w * u_in

            # Vecino Este (x = 1 -> Dirichlet u = 0)
            if i < nx - 1:
                rows.append(idx)
                cols.append(idx + 1)
                vals.append(-a_e)

            # Vecino Sur (y = 0 -> entrada u = 1)
            if j > 0:
                rows.append(idx)
                cols.append(idx - nx)
                vals.append(-a_s)
            else:
                b[idx] += a_s * 1.0

            # Vecino Norte (y = 1 -> Dirichlet u = 0)
            if j < ny - 1:
                rows.append(idx)
                cols.append(idx + nx)
                vals.append(-a_n)

    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    return A, b


def solve_transport_fvm(nx: int = 40, ny: int = 40) -> tuple[sp.csr_matrix, np.ndarray]:
    """Resuelve la ecuación de transporte 2D por FVM."""
    A, b = assemble_transport_fvm(nx, ny)
    u = spsolve(A, b)
    return A, u.reshape((ny, nx))


def plot_transport_fvm(output_path: Path) -> None:
    """Grafica el patrón de dispersión FVM y el campo de concentración."""
    A, u_grid = solve_transport_fvm(40, 40)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    ax1.spy(A[:200, :200], markersize=1.5, color="#2c3e50")
    ax1.set_title("Patrón de dispersión FVM (no simétrica)")
    ax1.set_xlabel("Columna")
    ax1.set_ylabel("Fila")

    im = ax2.imshow(u_grid, origin="lower", extent=[0, 1, 0, 1], cmap="plasma")
    ax2.set_title("Ecuación de Transporte 2D (FVM Upwind)")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    fig.colorbar(im, ax=ax2, label="Concentración u(x, y)")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


if __name__ == "__main__":
    plot_transport_fvm(
        Path(__file__).resolve().parents[1] / "figures" / "transport_fvm.png"
    )


def solve_transport_unsteady(
    nx: int = 40, ny: int = 40, dt: float = 0.02, steps: int = 40
) -> list[np.ndarray]:
    """Resuelve ∂u/∂t + v·∇u - D∇²u = 0 con Euler implícito (I + dt*A) u^{n+1} = u^n + dt*b."""
    A, b = assemble_transport_fvm(nx, ny)
    n = nx * ny
    M_sys = (sp.eye(n, format="csc") + dt * A.tocsc()).tocsc()
    lu = splu(M_sys)

    u = np.zeros(n, dtype=np.float64)
    frames = [u.reshape((ny, nx)).copy()]
    for _ in range(steps):
        u = lu.solve(u + dt * b)
        frames.append(u.reshape((ny, nx)).copy())
    return frames


def animate_transport_unsteady(
    output_path: Path, nx: int = 40, ny: int = 40, dt: float = 0.02, steps: int = 40
) -> None:
    """Genera un GIF animado de la ecuación de transporte no estacionaria (FVM)."""
    frames = solve_transport_unsteady(nx=nx, ny=ny, dt=dt, steps=steps)

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=110)
    im = ax.imshow(
        frames[0],
        origin="lower",
        extent=[0, 1, 0, 1],
        cmap="plasma",
        vmin=0.0,
        vmax=1.0,
    )
    fig.colorbar(im, ax=ax, label="Concentración u(x, y)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    title = ax.set_title("Transporte 2D (FVM) — t = 0.00")

    def update(frame_idx: int):
        im.set_data(frames[frame_idx])
        title.set_text(f"Transporte 2D (FVM) — t = {frame_idx * dt:.2f}")
        return [im, title]

    anim = FuncAnimation(fig, update, frames=len(frames), interval=100, blit=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(output_path, writer=PillowWriter(fps=10))
    plt.close(fig)
