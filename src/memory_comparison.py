"""Comparación de uso de memoria entre matrices densas y dispersas (CSR)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp


def dense_memory_bytes(n: int, dtype_bytes: int = 8) -> int:
    """Calcula los bytes exactos de una matriz densa n x n."""
    return n * n * dtype_bytes


def csr_memory_bytes(matrix: sp.csr_matrix) -> int:
    """Calcula los bytes exactos ocupados por los arreglos de una matriz CSR."""
    return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)


def build_2d_laplacian_csr(grid_size: int) -> sp.csr_matrix:
    """Construye el Laplaciano 2D (stencil de 5 puntos) de tamaño N x N."""
    n = grid_size * grid_size
    main_diag = 4.0 * np.ones(n)
    off_x = -1.0 * np.ones(n - 1)
    off_x[np.arange(1, n) % grid_size == 0] = 0.0
    off_y = -1.0 * np.ones(n - grid_size)
    return sp.diags(
        [main_diag, off_x, off_x, off_y, off_y],
        offsets=[0, -1, 1, -grid_size, grid_size],
        format="csr",
        dtype=np.float64,
    )


def compute_memory_curve(grid_sizes: list[int]) -> dict[str, list[float]]:
    """Calcula el uso de memoria en MiB para distintos tamaños de malla."""
    n_values = []
    dense_mib = []
    sparse_mib = []

    for g in grid_sizes:
        n = g * g
        mat = build_2d_laplacian_csr(g)
        n_values.append(n)
        dense_mib.append(dense_memory_bytes(n) / (1024**2))
        sparse_mib.append(csr_memory_bytes(mat) / (1024**2))

    return {"n": n_values, "dense_mib": dense_mib, "sparse_mib": sparse_mib}


def plot_memory_comparison(output_path: Path) -> None:
    """Genera la gráfica comparativa de memoria hasta 2 GiB (N = 16,384)."""
    grid_sizes = [16, 32, 48, 64, 80, 96, 112, 128]
    stats = compute_memory_curve(grid_sizes)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    # Escala lineal
    ax1.plot(
        stats["n"],
        stats["dense_mib"],
        "o-",
        color="#c0392b",
        lw=2,
        label="Densa (float64)",
    )
    ax1.plot(
        stats["n"],
        stats["sparse_mib"],
        "s-",
        color="#2980b9",
        lw=2,
        label="Dispersa CSR (float64)",
    )
    ax1.axhline(2048, color="#7f8c8d", ls="--", lw=1, label="2 GiB (2048 MiB)")
    ax1.set_title("Uso de memoria (escala lineal)")
    ax1.set_xlabel("Dimensión N (nodos = m × m)")
    ax1.set_ylabel("Memoria (MiB)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Escala logarítmica
    ax2.semilogy(
        stats["n"],
        stats["dense_mib"],
        "o-",
        color="#c0392b",
        lw=2,
        label="Densa (float64)",
    )
    ax2.semilogy(
        stats["n"],
        stats["sparse_mib"],
        "s-",
        color="#2980b9",
        lw=2,
        label="Dispersa CSR (float64)",
    )
    ax2.set_title("Uso de memoria (escala logarítmica)")
    ax2.set_xlabel("Dimensión N (nodos = m × m)")
    ax2.set_ylabel("Memoria (MiB)")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend()

    n_max = stats["n"][-1]
    d_max = stats["dense_mib"][-1]
    s_max = stats["sparse_mib"][-1]
    fig.suptitle(
        f"Comparación de memoria: N={n_max:,} → Densa: {d_max:.0f} MiB (2.0 GiB) vs CSR: {s_max:.2f} MiB",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


if __name__ == "__main__":
    plot_memory_comparison(
        Path(__file__).resolve().parents[1] / "figures" / "memory_comparison.png"
    )
