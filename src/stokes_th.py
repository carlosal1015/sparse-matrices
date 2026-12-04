"""Problema de Stokes 2D con elementos Taylor-Hood (P2/P1).

Al ser F = nu * A simétrica definida positiva (SPD), el complemento de Schur
S = B F^{-1} B^T también es SPD, por lo que se resuelve con Gradiente Conjugado (CG)
además de Uzawa y el sistema bloque directo.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, cg, splu, spsolve

from navier_stokes_th import (
    apply_cavity_bc,
    assemble_stokes_operators,
    build_taylor_hood_mesh,
)


def solve_stokes_methods(n_div: int = 8, nu: float = 0.1) -> dict:
    """Resuelve Stokes 2D por sistema directo, Uzawa y Schur (CG)."""
    p2_nodes, p2_tris, p1_nodes, p1_tris = build_taylor_hood_mesh(n_div)
    n_u = p2_nodes.shape[0]
    n_p = p1_nodes.shape[0]

    A_visc, B = assemble_stokes_operators(p2_nodes, p2_tris, p1_nodes, p1_tris, nu)
    F_ff, B_ff, rhs_u, rhs_p, u_dir = apply_cavity_bc(A_visc, B, p2_nodes, n_p)

    x, y = p2_nodes[:, 0], p2_nodes[:, 1]
    on_b = (x < 1e-12) | (x > 1.0 - 1e-12) | (y < 1e-12) | (y > 1.0 - 1e-12)
    free_u_mask = ~np.concatenate([on_b, on_b])

    # 1. Directo
    K_blk = sp.bmat([[F_ff, B_ff.T], [B_ff, None]], format="csr")
    sol = spsolve(K_blk, np.concatenate([rhs_u, rhs_p]))
    u_direct = u_dir.copy()
    u_direct[free_u_mask] = sol[: F_ff.shape[0]]
    p_direct = np.zeros(n_p, dtype=np.float64)
    p_direct[1:] = sol[F_ff.shape[0] :]

    lu_F = splu(F_ff.tocsc())

    # 2. Uzawa
    p_uz = np.zeros(B_ff.shape[0], dtype=np.float64)
    alpha = 0.25 * nu * (n_div**2)
    uzawa_res = []
    for _ in range(1000):
        u_uz_free = lu_F.solve(rhs_u - B_ff.T @ p_uz)
        r_p = B_ff @ u_uz_free - rhs_p
        uzawa_res.append(float(np.linalg.norm(r_p)))
        p_uz = p_uz + alpha * r_p
        if uzawa_res[-1] < 1e-8:
            break

    u_uzawa = u_dir.copy()
    u_uzawa[free_u_mask] = lu_F.solve(rhs_u - B_ff.T @ p_uz)
    p_uzawa = np.zeros(n_p, dtype=np.float64)
    p_uzawa[1:] = p_uz

    # 3. Complemento de Schur con Gradiente Conjugado (CG)
    def schur_matvec(v: np.ndarray) -> np.ndarray:
        return B_ff @ lu_F.solve(B_ff.T @ v)

    S_op = LinearOperator(
        (B_ff.shape[0], B_ff.shape[0]), matvec=schur_matvec, dtype=np.float64
    )
    schur_rhs = B_ff @ lu_F.solve(rhs_u) - rhs_p
    schur_res = []
    p_sc, _ = cg(
        S_op,
        schur_rhs,
        rtol=1e-9,
        atol=1e-12,
        callback=lambda xk: schur_res.append(
            float(np.linalg.norm(S_op @ xk - schur_rhs))
        ),
    )

    u_schur = u_dir.copy()
    u_schur[free_u_mask] = lu_F.solve(rhs_u - B_ff.T @ p_sc)
    p_schur = np.zeros(n_p, dtype=np.float64)
    p_schur[1:] = p_sc

    return {
        "p2_nodes": p2_nodes,
        "K_blk": K_blk,
        "u_direct": u_direct,
        "p_direct": p_direct,
        "u_uzawa": u_uzawa,
        "u_schur": u_schur,
        "uzawa_res": uzawa_res,
        "schur_res": schur_res,
    }


def plot_stokes_th(output_path: Path) -> None:
    """Grafica el patrón spy, campo de velocidad y convergencia Uzawa vs Schur-CG."""
    res = solve_stokes_methods(n_div=8, nu=0.1)
    p2 = res["p2_nodes"]
    n_u = p2.shape[0]
    n_side = int(np.sqrt(n_u))

    ux = res["u_direct"][:n_u].reshape((n_side, n_side))
    uy = res["u_direct"][n_u:].reshape((n_side, n_side))
    speed = np.sqrt(ux**2 + uy**2)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)

    ax1.spy(res["K_blk"], markersize=0.6, color="#2c3e50")
    ax1.set_title("Matriz Stokes SPD en bloques (P2/P1)")
    ax1.set_xlabel("Columna")
    ax1.set_ylabel("Fila")

    im = ax2.imshow(speed, origin="lower", extent=[0, 1, 0, 1], cmap="viridis")
    xs = np.linspace(0, 1, n_side)
    ax2.streamplot(xs, xs, ux, uy, color="white", density=1.1, linewidth=0.8)
    ax2.set_title("Flujo de Stokes 2D (|u| y líneas de corriente)")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    fig.colorbar(im, ax=ax2, label="|u|")

    ax3.semilogy(res["uzawa_res"], "-", label="Uzawa")
    ax3.semilogy(res["schur_res"], "o--", markersize=3, label="Schur (CG)")
    ax3.set_title("Convergencia en Stokes (SPD)")
    ax3.set_xlabel("Iteración")
    ax3.set_ylabel("Residuo")
    ax3.grid(True, which="both", alpha=0.3)
    ax3.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


if __name__ == "__main__":
    plot_stokes_th(Path(__file__).resolve().parents[1] / "figures" / "stokes_th.png")
