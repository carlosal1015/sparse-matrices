"""Ecuación de Poisson 2D por Diferencias Finitas (FDM)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def assemble_poisson_2d(
    nx: int, ny: int
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """Ensambla -∇²u = f(x,y) en [0,1]x[0,1] con u = 0 en la frontera."""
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

    x = np.linspace(hx, 1.0 - hx, nx)
    y = np.linspace(hy, 1.0 - hy, ny)
    X, Y = np.meshgrid(x, y)

    # Solución exacta: u(x,y) = sin(pi*x)*sin(pi*y) -> f = 2*pi^2*sin(pi*x)*sin(pi*y)
    f = 2.0 * (np.pi**2) * np.sin(np.pi * X) * np.sin(np.pi * Y)
    u_exact = np.sin(np.pi * X) * np.sin(np.pi * Y)

    return A, f.ravel(), u_exact


def solve_poisson_2d(
    nx: int = 40, ny: int = 40
) -> tuple[sp.csr_matrix, np.ndarray, float]:
    """Resuelve Poisson 2D y devuelve (A, u_grid, max_error)."""
    A, b, u_exact = assemble_poisson_2d(nx, ny)
    u = spsolve(A, b).reshape((ny, nx))
    max_error = float(np.max(np.abs(u - u_exact)))
    return A, u, max_error


def plot_poisson(output_path: Path) -> None:
    """Grafica el patrón de dispersión y la solución de Poisson 2D."""
    A, u_grid, max_err = solve_poisson_2d(40, 40)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    ax1.spy(A[:200, :200], markersize=1.5, color="#2c3e50")
    ax1.set_title("Patrón de dispersión (primeros 200×200)")
    ax1.set_xlabel("Columna")
    ax1.set_ylabel("Fila")

    im = ax2.imshow(u_grid, origin="lower", extent=[0, 1, 0, 1], cmap="viridis")
    ax2.set_title(f"Solución Poisson 2D (error máx: {max_err:.2e})")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    fig.colorbar(im, ax=ax2, label="u(x, y)")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


if __name__ == "__main__":
    plot_poisson(Path(__file__).resolve().parents[1] / "figures" / "poisson_fdm.png")
