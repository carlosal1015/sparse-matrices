"""Ecuación de Laplace 2D por Diferencias Finitas (FDM)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def assemble_laplace_2d(nx: int, ny: int) -> tuple[sp.csr_matrix, np.ndarray]:
    """Ensambla el sistema A u = b para -∇²u = 0 en [0,1]x[0,1] con Dirichlet."""
    n = nx * ny
    hx = 1.0 / (nx + 1)
    hy = 1.0 / (ny + 1)
    cx = 1.0 / (hx * hx)
    cy = 1.0 / (hy * hy)

    main_diag = 2.0 * (cx + cy) * np.ones(n)
    off_x = -cx * np.ones(n - 1)
    off_x[np.arange(1, n) % nx == 0] = 0.0
    off_y = -cy * np.ones(n - nx)

    A = sp.diags(
        [main_diag, off_x, off_x, off_y, off_y],
        offsets=[0, -1, 1, -nx, nx],
        format="csr",
        dtype=np.float64,
    )

    # Condición de frontera: u = sin(pi * x) en y = 1, 0 en el resto
    b = np.zeros(n, dtype=np.float64)
    x_inner = np.linspace(hx, 1.0 - hx, nx)
    top_row_idx = np.arange((ny - 1) * nx, ny * nx)
    b[top_row_idx] += cy * np.sin(np.pi * x_inner)

    return A, b


def solve_laplace_2d(nx: int = 40, ny: int = 40) -> tuple[sp.csr_matrix, np.ndarray]:
    """Resuelve la ecuación de Laplace 2D y devuelve (A, u_grid)."""
    A, b = assemble_laplace_2d(nx, ny)
    u = spsolve(A, b)
    return A, u.reshape((ny, nx))


def plot_laplace(output_path: Path) -> None:
    """Grafica el patrón de dispersión y la solución de Laplace 2D."""
    A, u_grid = solve_laplace_2d(40, 40)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    ax1.spy(A[:200, :200], markersize=1.5, color="#2c3e50")
    ax1.set_title("Patrón de dispersión (primeros 200×200)")
    ax1.set_xlabel("Columna")
    ax1.set_ylabel("Fila")

    im = ax2.imshow(u_grid, origin="lower", extent=[0, 1, 0, 1], cmap="inferno")
    ax2.set_title("Solución de Laplace 2D (FDM)")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    fig.colorbar(im, ax=ax2, label="u(x, y)")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


if __name__ == "__main__":
    plot_laplace(Path(__file__).resolve().parents[1] / "figures" / "laplace_fdm.png")
