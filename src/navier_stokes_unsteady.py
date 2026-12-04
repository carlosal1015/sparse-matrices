"""Navier-Stokes no estacionario 2D: esquema IMEX y método de proyección de Chorin-Temam."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.sparse.linalg import splu, spsolve

from navier_stokes_th import (
    apply_cavity_bc,
    assemble_convection,
    assemble_stokes_operators,
    build_taylor_hood_mesh,
    gauss_quadrature_tri_7,
    p2_basis,
)


def assemble_p2_mass(
    p2_nodes: np.ndarray, p2_tris: np.ndarray, p1_nodes: np.ndarray, p1_tris: np.ndarray
) -> sp.csr_matrix:
    """Ensambla la matriz de masa M_u (2*n_u x 2*n_u) para elementos P2."""
    n_u = p2_nodes.shape[0]
    q_pts, q_w = gauss_quadrature_tri_7()
    rows, cols, vals = [], [], []

    for e in range(p1_tris.shape[0]):
        t1 = p1_tris[e]
        t2 = p2_tris[e]
        coords = p1_nodes[t1]
        J = np.column_stack([coords[1] - coords[0], coords[2] - coords[0]])
        detJ = abs(np.linalg.det(J))

        me = np.zeros((6, 6), dtype=np.float64)
        for (xi, eta), w in zip(q_pts, q_w):
            phi2, _ = p2_basis(xi, eta)
            me += (w * detJ) * np.outer(phi2, phi2)

        for a_loc in range(6):
            ia = t2[a_loc]
            for b_loc in range(6):
                ib = t2[b_loc]
                v = me[a_loc, b_loc]
                rows.extend([ia, ia + n_u])
                cols.extend([ib, ib + n_u])
                vals.extend([v, v])

    return sp.coo_matrix((vals, (rows, cols)), shape=(2 * n_u, 2 * n_u)).tocsr()


def solve_ns_imex(
    n_div: int = 8, nu: float = 0.1, dt: float = 0.02, steps: int = 25
) -> dict:
    """Resuelve Navier-Stokes no estacionario 2D con esquema IMEX acoplado."""
    p2_nodes, p2_tris, p1_nodes, p1_tris = build_taylor_hood_mesh(n_div)
    n_u = p2_nodes.shape[0]
    n_p = p1_nodes.shape[0]

    A_visc, B = assemble_stokes_operators(p2_nodes, p2_tris, p1_nodes, p1_tris, nu)
    M_u = assemble_p2_mass(p2_nodes, p2_tris, p1_nodes, p1_tris)
    F_imex = (M_u / dt + A_visc).tocsr()

    F_ff, B_ff, rhs_u_bc, rhs_p_bc, u_dir = apply_cavity_bc(F_imex, B, p2_nodes, n_p)
    K_blk = sp.bmat([[F_ff, B_ff.T], [B_ff, None]], format="csr")
    lu_blk = splu(K_blk.tocsc())

    x, y = p2_nodes[:, 0], p2_nodes[:, 1]
    on_b = (x < 1e-12) | (x > 1.0 - 1e-12) | (y < 1e-12) | (y > 1.0 - 1e-12)
    free_u_mask = ~np.concatenate([on_b, on_b])

    u = u_dir.copy()
    ke_history = []
    for _ in range(steps):
        C_n = assemble_convection(p2_nodes, p2_tris, p1_nodes, p1_tris, u)
        rhs_u = rhs_u_bc + ((M_u / dt - C_n) @ u)[free_u_mask]
        sol = lu_blk.solve(np.concatenate([rhs_u, rhs_p_bc]))
        u = u_dir.copy()
        u[free_u_mask] = sol[: F_ff.shape[0]]
        ke_history.append(0.5 * float(u @ (M_u @ u)))

    return {"p2_nodes": p2_nodes, "u": u, "ke": ke_history}


def solve_ns_chorin(
    nx: int = 24, ny: int = 24, nu: float = 0.1, dt: float = 0.005, steps: int = 100
) -> dict:
    """Resuelve Navier-Stokes no estacionario 2D por proyección de Chorin-Temam."""
    hx = 1.0 / (nx - 1)
    hy = 1.0 / (ny - 1)

    # Matriz de Poisson para la presión con Neumann homogéneo y p[0,0]=0
    n_p = nx * ny
    main_p = np.zeros(n_p)
    rows, cols, vals = [], [], []
    for j in range(ny):
        for i in range(nx):
            idx = j * nx + i
            if idx == 0:
                rows.append(0)
                cols.append(0)
                vals.append(1.0)
                continue
            diag = 0.0
            if i > 0:
                rows.append(idx)
                cols.append(idx - 1)
                vals.append(-1.0 / hx**2)
                diag += 1.0 / hx**2
            if i < nx - 1:
                rows.append(idx)
                cols.append(idx + 1)
                vals.append(-1.0 / hx**2)
                diag += 1.0 / hx**2
            if j > 0:
                rows.append(idx)
                cols.append(idx - nx)
                vals.append(-1.0 / hy**2)
                diag += 1.0 / hy**2
            if j < ny - 1:
                rows.append(idx)
                cols.append(idx + nx)
                vals.append(-1.0 / hy**2)
                diag += 1.0 / hy**2
            rows.append(idx)
            cols.append(idx)
            vals.append(diag)

    L_p = sp.coo_matrix((vals, (rows, cols)), shape=(n_p, n_p)).tocsc()
    lu_p = splu(L_p)

    ux = np.zeros((ny, nx), dtype=np.float64)
    uy = np.zeros((ny, nx), dtype=np.float64)
    ux[-1, :] = 1.0

    ke_history = []
    for _ in range(steps):
        ux_s = ux.copy()
        uy_s = uy.copy()

        # 1. Predictor explícito (advección + difusión)
        dux_dx = (ux[1:-1, 2:] - ux[1:-1, :-2]) / (2.0 * hx)
        dux_dy = (ux[2:, 1:-1] - ux[:-2, 1:-1]) / (2.0 * hy)
        duy_dx = (uy[1:-1, 2:] - uy[1:-1, :-2]) / (2.0 * hx)
        duy_dy = (uy[2:, 1:-1] - uy[:-2, 1:-1]) / (2.0 * hy)

        lap_ux = (ux[1:-1, 2:] - 2 * ux[1:-1, 1:-1] + ux[1:-1, :-2]) / hx**2 + (
            ux[2:, 1:-1] - 2 * ux[1:-1, 1:-1] + ux[:-2, 1:-1]
        ) / hy**2
        lap_uy = (uy[1:-1, 2:] - 2 * uy[1:-1, 1:-1] + uy[1:-1, :-2]) / hx**2 + (
            uy[2:, 1:-1] - 2 * uy[1:-1, 1:-1] + uy[:-2, 1:-1]
        ) / hy**2

        ux_s[1:-1, 1:-1] = ux[1:-1, 1:-1] + dt * (
            -ux[1:-1, 1:-1] * dux_dx - uy[1:-1, 1:-1] * dux_dy + nu * lap_ux
        )
        uy_s[1:-1, 1:-1] = uy[1:-1, 1:-1] + dt * (
            -ux[1:-1, 1:-1] * duy_dx - uy[1:-1, 1:-1] * duy_dy + nu * lap_uy
        )

        # 2. Proyección (Poisson para presión)
        div = np.zeros((ny, nx), dtype=np.float64)
        div[1:-1, 1:-1] = (ux_s[1:-1, 2:] - ux_s[1:-1, :-2]) / (2.0 * hx) + (
            uy_s[2:, 1:-1] - uy_s[:-2, 1:-1]
        ) / (2.0 * hy)
        rhs_p = -(div.ravel()) / dt
        rhs_p[0] = 0.0
        p = lu_p.solve(rhs_p).reshape((ny, nx))

        # 3. Corrección
        ux[1:-1, 1:-1] = ux_s[1:-1, 1:-1] - dt * (p[1:-1, 2:] - p[1:-1, :-2]) / (
            2.0 * hx
        )
        uy[1:-1, 1:-1] = uy_s[1:-1, 1:-1] - dt * (p[2:, 1:-1] - p[:-2, 1:-1]) / (
            2.0 * hy
        )
        ux[-1, :] = 1.0

        ke_history.append(0.5 * float(np.sum(ux**2 + uy**2) * hx * hy))

    return {"ux": ux, "uy": uy, "ke": ke_history}


def plot_navier_stokes_unsteady(output_path: Path) -> None:
    """Grafica los resultados de Navier-Stokes no estacionario (IMEX y Chorin-Temam)."""
    res_imex = solve_ns_imex(n_div=20, nu=0.1, dt=0.005, steps=100)
    res_chorin = solve_ns_chorin(nx=24, ny=24, nu=0.1, dt=0.002, steps=250)

    n_u = res_imex["p2_nodes"].shape[0]
    n_side = int(np.sqrt(n_u))
    ux_i = res_imex["u"][:n_u].reshape((n_side, n_side))
    uy_i = res_imex["u"][n_u:].reshape((n_side, n_side))
    speed_i = np.sqrt(ux_i**2 + uy_i**2)

    speed_c = np.sqrt(res_chorin["ux"] ** 2 + res_chorin["uy"] ** 2)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)

    im1 = ax1.imshow(speed_i, origin="lower", extent=[0, 1, 0, 1], cmap="viridis")
    xs_i = np.linspace(0, 1, n_side)
    ax1.streamplot(xs_i, xs_i, ux_i, uy_i, color="white", density=1.0, linewidth=0.8)
    ax1.set_title("NS No Estacionario: IMEX (t=0.5)")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    fig.colorbar(im1, ax=ax1, label="|u|")

    im2 = ax2.imshow(speed_c, origin="lower", extent=[0, 1, 0, 1], cmap="viridis")
    xs_c = np.linspace(0, 1, res_chorin["ux"].shape[1])
    ax2.streamplot(
        xs_c,
        xs_c,
        res_chorin["ux"],
        res_chorin["uy"],
        color="white",
        density=1.0,
        linewidth=0.8,
    )
    ax2.set_title("NS No Estacionario: Chorin-Temam (t=0.5)")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    fig.colorbar(im2, ax=ax2, label="|u|")

    t_imex = np.linspace(0.005, 0.5, len(res_imex["ke"]))
    t_chorin = np.linspace(0.002, 0.5, len(res_chorin["ke"]))
    ax3.plot(t_imex, res_imex["ke"], "o-", markersize=3, label="IMEX (P2/P1)")
    ax3.plot(t_chorin, res_chorin["ke"], "-", label="Chorin-Temam (FDM)")
    ax3.set_title("Evolución de energía cinética")
    ax3.set_xlabel("Tiempo t")
    ax3.set_ylabel("Energía cinética")
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


if __name__ == "__main__":
    plot_navier_stokes_unsteady(
        Path(__file__).resolve().parents[1] / "figures" / "navier_stokes_unsteady.png"
    )


def animate_ns_unsteady(
    output_path: Path,
    n_div: int = 20,
    nu: float = 0.1,
    dt: float = 0.005,
    steps: int = 100,
) -> None:
    """Genera un GIF animado de Navier-Stokes no estacionario (IMEX)."""
    p2_nodes, p2_tris, p1_nodes, p1_tris = build_taylor_hood_mesh(n_div)
    n_u = p2_nodes.shape[0]
    n_p = p1_nodes.shape[0]
    n_side = int(np.sqrt(n_u))

    A_visc, B = assemble_stokes_operators(p2_nodes, p2_tris, p1_nodes, p1_tris, nu)
    M_u = assemble_p2_mass(p2_nodes, p2_tris, p1_nodes, p1_tris)
    F_imex = (M_u / dt + A_visc).tocsr()

    F_ff, B_ff, rhs_u_bc, rhs_p_bc, u_dir = apply_cavity_bc(F_imex, B, p2_nodes, n_p)
    K_blk = sp.bmat([[F_ff, B_ff.T], [B_ff, None]], format="csr")
    lu_blk = splu(K_blk.tocsc())

    x, y = p2_nodes[:, 0], p2_nodes[:, 1]
    on_b = (x < 1e-12) | (x > 1.0 - 1e-12) | (y < 1e-12) | (y > 1.0 - 1e-12)
    free_u_mask = ~np.concatenate([on_b, on_b])

    u = u_dir.copy()
    frames = []
    for _ in range(steps):
        C_n = assemble_convection(p2_nodes, p2_tris, p1_nodes, p1_tris, u)
        rhs_u = rhs_u_bc + ((M_u / dt - C_n) @ u)[free_u_mask]
        sol = lu_blk.solve(np.concatenate([rhs_u, rhs_p_bc]))
        u = u_dir.copy()
        u[free_u_mask] = sol[: F_ff.shape[0]]
        ux = u[:n_u].reshape((n_side, n_side))
        uy = u[n_u:].reshape((n_side, n_side))
        frames.append(np.sqrt(ux**2 + uy**2))

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=110)
    im = ax.imshow(
        frames[0],
        origin="lower",
        extent=[0, 1, 0, 1],
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )
    fig.colorbar(im, ax=ax, label="|u|")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    title = ax.set_title("Navier-Stokes IMEX — t = 0.020")

    def update(frame_idx: int):
        im.set_data(frames[frame_idx])
        title.set_text(f"Navier-Stokes IMEX — t = {(frame_idx + 1) * dt:.3f}")
        return [im, title]

    anim = FuncAnimation(fig, update, frames=len(frames), interval=120, blit=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(output_path, writer=PillowWriter(fps=8))
    plt.close(fig)
