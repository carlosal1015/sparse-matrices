"""Navier-Stokes estacionario 2D con elementos Taylor-Hood (P2/P1).

Resuelve el problema de la cavidad impulsada (lid-driven cavity) en [0, 1]^2
comparando tres métodos sobre matrices dispersas:
1. Punto Fijo (Picard) directo sobre el sistema de punto silla.
2. Método de Uzawa con factorización LU dispersa (splu).
3. Complemento de Schur con LinearOperator y GMRES.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, gmres, splu, spsolve


def gauss_quadrature_tri_7() -> tuple[np.ndarray, np.ndarray]:
    """Regla de Gauss de 7 puntos en el triángulo de referencia (exacta grado 5)."""
    a1 = 0.059715871789770
    b1 = 0.470142064105115
    a2 = 0.797426985353087
    b2 = 0.101286507323456
    pts = np.array(
        [
            [1.0 / 3.0, 1.0 / 3.0],
            [a1, b1],
            [b1, a1],
            [b1, b1],
            [a2, b2],
            [b2, a2],
            [b2, b2],
        ],
        dtype=np.float64,
    )
    w0 = 0.225 / 2.0
    w1 = 0.132394152788506 / 2.0
    w2 = 0.125939180544827 / 2.0
    weights = np.array([w0, w1, w1, w1, w2, w2, w2], dtype=np.float64)
    return pts, weights


def p1_basis(xi: float, eta: float) -> tuple[np.ndarray, np.ndarray]:
    """Funciones de forma P1 y sus derivadas respecto a (xi, eta)."""
    l1 = 1.0 - xi - eta
    l2 = xi
    l3 = eta
    phi = np.array([l1, l2, l3], dtype=np.float64)
    dphi = np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]], dtype=np.float64)
    return phi, dphi


def p2_basis(xi: float, eta: float) -> tuple[np.ndarray, np.ndarray]:
    """Funciones de forma P2 (6 nodos) y sus derivadas respecto a (xi, eta)."""
    l1 = 1.0 - xi - eta
    l2 = xi
    l3 = eta
    phi = np.array(
        [
            l1 * (2.0 * l1 - 1.0),
            l2 * (2.0 * l2 - 1.0),
            l3 * (2.0 * l3 - 1.0),
            4.0 * l1 * l2,
            4.0 * l2 * l3,
            4.0 * l3 * l1,
        ],
        dtype=np.float64,
    )
    dl1 = np.array([-1.0, -1.0])
    dl2 = np.array([1.0, 0.0])
    dl3 = np.array([0.0, 1.0])
    dphi = np.column_stack(
        [
            (4.0 * l1 - 1.0) * dl1,
            (4.0 * l2 - 1.0) * dl2,
            (4.0 * l3 - 1.0) * dl3,
            4.0 * (l1 * dl2 + l2 * dl1),
            4.0 * (l2 * dl3 + l3 * dl2),
            4.0 * (l3 * dl1 + l1 * dl3),
        ]
    )
    return phi, dphi


def build_taylor_hood_mesh(
    n_div: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Genera malla P2/P1 en [0, 1]^2.

    Devuelve (p2_nodes, p2_tris, p1_nodes, p1_tris).
    """
    # Malla P2 equivale a una grilla de (2*n_div + 1) x (2*n_div + 1) nodos
    n2 = 2 * n_div + 1
    xs2 = np.linspace(0.0, 1.0, n2)
    ys2 = np.linspace(0.0, 1.0, n2)
    X2, Y2 = np.meshgrid(xs2, ys2)
    p2_nodes = np.column_stack([X2.ravel(), Y2.ravel()])

    # Malla P1 (vértices)
    n1 = n_div + 1
    xs1 = np.linspace(0.0, 1.0, n1)
    ys1 = np.linspace(0.0, 1.0, n1)
    X1, Y1 = np.meshgrid(xs1, ys1)
    p1_nodes = np.column_stack([X1.ravel(), Y1.ravel()])

    p2_tris = []
    p1_tris = []
    for j in range(n_div):
        for i in range(n_div):
            # Índices P1
            v00 = j * n1 + i
            v10 = v00 + 1
            v01 = v00 + n1
            v11 = v01 + 1
            p1_tris.append([v00, v10, v11])
            p1_tris.append([v00, v11, v01])

            # Índices P2 (paso 2 en la grilla fina)
            i2, j2 = 2 * i, 2 * j
            p00 = j2 * n2 + i2
            p20 = p00 + 2
            p02 = p00 + 2 * n2
            p22 = p02 + 2
            p10 = p00 + 1
            p21 = p20 + n2
            p11 = p00 + n2 + 1
            p01 = p00 + n2
            p12 = p02 + 1

            # Triángulo 1: vértices (p00, p20, p22), medios (p10, p21, p11)
            p2_tris.append([p00, p20, p22, p10, p21, p11])
            # Triángulo 2: vértices (p00, p22, p02), medios (p11, p12, p01)
            p2_tris.append([p00, p22, p02, p11, p12, p01])

    return (
        p2_nodes,
        np.array(p2_tris, dtype=np.int32),
        p1_nodes,
        np.array(p1_tris, dtype=np.int32),
    )


def assemble_stokes_operators(
    p2_nodes: np.ndarray,
    p2_tris: np.ndarray,
    p1_nodes: np.ndarray,
    p1_tris: np.ndarray,
    nu: float,
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Ensambla la matriz viscosa A_visc (2*n_u x 2*n_u) y divergencia B (n_p x 2*n_u)."""
    n_u = p2_nodes.shape[0]
    n_p = p1_nodes.shape[0]
    q_pts, q_w = gauss_quadrature_tri_7()

    rows_a, cols_a, vals_a = [], [], []
    rows_b, cols_b, vals_b = [], [], []

    for e in range(p1_tris.shape[0]):
        t1 = p1_tris[e]
        t2 = p2_tris[e]
        coords = p1_nodes[t1]  # 3x2
        J = np.column_stack([coords[1] - coords[0], coords[2] - coords[0]])
        detJ = abs(np.linalg.det(J))
        invJT = np.linalg.inv(J).T

        ke = np.zeros((6, 6), dtype=np.float64)
        bx_e = np.zeros((3, 6), dtype=np.float64)
        by_e = np.zeros((3, 6), dtype=np.float64)

        for (xi, eta), w in zip(q_pts, q_w):
            phi1, _ = p1_basis(xi, eta)
            _, dphi2_ref = p2_basis(xi, eta)
            dphi2 = invJT @ dphi2_ref  # 2x6
            weight = w * detJ

            ke += weight * nu * (dphi2.T @ dphi2)
            bx_e -= weight * np.outer(phi1, dphi2[0])
            by_e -= weight * np.outer(phi1, dphi2[1])

        for a_loc in range(6):
            ia = t2[a_loc]
            for b_loc in range(6):
                ib = t2[b_loc]
                v = ke[a_loc, b_loc]
                rows_a.extend([ia, ia + n_u])
                cols_a.extend([ib, ib + n_u])
                vals_a.extend([v, v])

        for p_loc in range(3):
            ip = t1[p_loc]
            for u_loc in range(6):
                iu = t2[u_loc]
                rows_b.extend([ip, ip])
                cols_b.extend([iu, iu + n_u])
                vals_b.extend([bx_e[p_loc, u_loc], by_e[p_loc, u_loc]])

    A_visc = sp.coo_matrix((vals_a, (rows_a, cols_a)), shape=(2 * n_u, 2 * n_u)).tocsr()
    B = sp.coo_matrix((vals_b, (rows_b, cols_b)), shape=(n_p, 2 * n_u)).tocsr()
    return A_visc, B


def assemble_convection(
    p2_nodes: np.ndarray,
    p2_tris: np.ndarray,
    p1_nodes: np.ndarray,
    p1_tris: np.ndarray,
    u_vec: np.ndarray,
) -> sp.csr_matrix:
    """Ensambla la matriz convectiva C(u) en formato CSR."""
    n_u = p2_nodes.shape[0]
    ux = u_vec[:n_u]
    uy = u_vec[n_u:]
    q_pts, q_w = gauss_quadrature_tri_7()

    rows, cols, vals = [], [], []
    for e in range(p1_tris.shape[0]):
        t1 = p1_tris[e]
        t2 = p2_tris[e]
        coords = p1_nodes[t1]
        J = np.column_stack([coords[1] - coords[0], coords[2] - coords[0]])
        detJ = abs(np.linalg.det(J))
        invJT = np.linalg.inv(J).T

        ux_loc = ux[t2]
        uy_loc = uy[t2]
        ce = np.zeros((6, 6), dtype=np.float64)

        for (xi, eta), w in zip(q_pts, q_w):
            phi2, dphi2_ref = p2_basis(xi, eta)
            dphi2 = invJT @ dphi2_ref
            vx = float(phi2 @ ux_loc)
            vy = float(phi2 @ uy_loc)
            adv_phi = vx * dphi2[0] + vy * dphi2[1]
            ce += (w * detJ) * np.outer(phi2, adv_phi)

        for a_loc in range(6):
            ia = t2[a_loc]
            for b_loc in range(6):
                ib = t2[b_loc]
                v = ce[a_loc, b_loc]
                rows.extend([ia, ia + n_u])
                cols.extend([ib, ib + n_u])
                vals.extend([v, v])

    return sp.coo_matrix((vals, (rows, cols)), shape=(2 * n_u, 2 * n_u)).tocsr()


def apply_cavity_bc(
    F: sp.csr_matrix,
    B: sp.csr_matrix,
    p2_nodes: np.ndarray,
    n_p: int,
) -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Aplica condiciones de Dirichlet en la cavidad y fija p[0]=0."""
    n_u = p2_nodes.shape[0]
    x, y = p2_nodes[:, 0], p2_nodes[:, 1]
    eps = 1e-12
    on_boundary = (x < eps) | (x > 1.0 - eps) | (y < eps) | (y > 1.0 - eps)
    on_top = y > 1.0 - eps

    u_dir = np.zeros(2 * n_u, dtype=np.float64)
    u_dir[:n_u][on_top] = 1.0  # ux = 1 en y = 1

    free_u = np.where(~np.concatenate([on_boundary, on_boundary]))[0]
    free_p = np.arange(1, n_p)  # p[0] = 0

    rhs_u = -(F @ u_dir)[free_u]
    rhs_p = -(B @ u_dir)[free_p]

    F_ff = F[free_u][:, free_u].tocsr()
    B_ff = B[free_p][:, free_u].tocsr()
    return F_ff, B_ff, rhs_u, rhs_p, u_dir


def solve_navier_stokes_methods(
    n_div: int = 8, nu: float = 0.1, max_picard: int = 12, tol: float = 1e-7
):
    """Resuelve Navier-Stokes estacionario 2D por Punto Fijo, Uzawa y Schur."""
    p2_nodes, p2_tris, p1_nodes, p1_tris = build_taylor_hood_mesh(n_div)
    n_u = p2_nodes.shape[0]
    n_p = p1_nodes.shape[0]
    A_visc, B = assemble_stokes_operators(p2_nodes, p2_tris, p1_nodes, p1_tris, nu)

    # 1. Punto Fijo (Picard) directo
    u_picard = np.zeros(2 * n_u, dtype=np.float64)
    p_picard = np.zeros(n_p, dtype=np.float64)
    picard_res = []
    K_last = None

    for _ in range(max_picard):
        C = assemble_convection(p2_nodes, p2_tris, p1_nodes, p1_tris, u_picard)
        F = (A_visc + C).tocsr()
        F_ff, B_ff, rhs_u, rhs_p, u_dir = apply_cavity_bc(F, B, p2_nodes, n_p)

        K_blk = sp.bmat([[F_ff, B_ff.T], [B_ff, None]], format="csr")
        sol = spsolve(K_blk, np.concatenate([rhs_u, rhs_p]))

        u_new = u_dir.copy()
        free_u_mask = np.ones(2 * n_u, dtype=bool)
        x, y = p2_nodes[:, 0], p2_nodes[:, 1]
        on_b = (x < 1e-12) | (x > 1.0 - 1e-12) | (y < 1e-12) | (y > 1.0 - 1e-12)
        free_u_mask[np.concatenate([on_b, on_b])] = False

        u_new[free_u_mask] = sol[: F_ff.shape[0]]
        p_new = np.zeros(n_p, dtype=np.float64)
        p_new[1:] = sol[F_ff.shape[0] :]

        diff = float(np.linalg.norm(u_new - u_picard) / (np.linalg.norm(u_new) + 1e-12))
        picard_res.append(diff)
        u_picard, p_picard = u_new, p_new
        K_last = K_blk
        if diff < tol:
            break

    # Para Uzawa y Schur usamos la matriz F(u_picard) linealizada en el punto fijo
    C_final = assemble_convection(p2_nodes, p2_tris, p1_nodes, p1_tris, u_picard)
    F_final = (A_visc + C_final).tocsr()
    F_ff, B_ff, rhs_u, rhs_p, u_dir = apply_cavity_bc(F_final, B, p2_nodes, n_p)
    lu_F = splu(F_ff.tocsc())

    # 2. Método de Uzawa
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

    # 3. Complemento de Schur: S p = B F^{-1} rhs_u - rhs_p
    def schur_matvec(v: np.ndarray) -> np.ndarray:
        return B_ff @ lu_F.solve(B_ff.T @ v)

    S_op = LinearOperator(
        (B_ff.shape[0], B_ff.shape[0]), matvec=schur_matvec, dtype=np.float64
    )
    schur_rhs = B_ff @ lu_F.solve(rhs_u) - rhs_p
    schur_res = []
    p_sc, _ = gmres(
        S_op,
        schur_rhs,
        rtol=1e-9,
        atol=1e-12,
        callback=lambda rk: schur_res.append(float(rk)),
        callback_type="pr_norm",
    )

    u_schur = u_dir.copy()
    u_schur[free_u_mask] = lu_F.solve(rhs_u - B_ff.T @ p_sc)
    p_schur = np.zeros(n_p, dtype=np.float64)
    p_schur[1:] = p_sc

    return {
        "p2_nodes": p2_nodes,
        "p1_nodes": p1_nodes,
        "K_blk": K_last,
        "u_picard": u_picard,
        "p_picard": p_picard,
        "u_uzawa": u_uzawa,
        "p_uzawa": p_uzawa,
        "u_schur": u_schur,
        "p_schur": p_schur,
        "picard_res": picard_res,
        "uzawa_res": uzawa_res,
        "schur_res": schur_res,
    }


def plot_navier_stokes_th(output_path: Path) -> None:
    """Genera la figura de Navier-Stokes Taylor-Hood (spy, campo y convergencia)."""
    res = solve_navier_stokes_methods(n_div=8, nu=0.1)
    p2 = res["p2_nodes"]
    n_u = p2.shape[0]
    n_side = int(np.sqrt(n_u))

    ux = res["u_picard"][:n_u].reshape((n_side, n_side))
    uy = res["u_picard"][n_u:].reshape((n_side, n_side))
    speed = np.sqrt(ux**2 + uy**2)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)

    ax1.spy(res["K_blk"], markersize=0.6, color="#2c3e50")
    ax1.set_title("Matriz bloque Taylor-Hood (P2/P1)")
    ax1.set_xlabel("Columna")
    ax1.set_ylabel("Fila")

    im = ax2.imshow(speed, origin="lower", extent=[0, 1, 0, 1], cmap="viridis")
    xs = np.linspace(0, 1, n_side)
    ax2.streamplot(xs, xs, ux, uy, color="white", density=1.1, linewidth=0.8)
    ax2.set_title("Cavidad impulsada (|u| y líneas de corriente)")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    fig.colorbar(im, ax=ax2, label="|u|")

    ax3.semilogy(res["picard_res"], "o-", label="Punto Fijo (Picard)")
    ax3.semilogy(res["uzawa_res"], "-", label="Uzawa")
    ax3.semilogy(res["schur_res"], "--", label="Schur (GMRES)")
    ax3.set_title("Convergencia de los métodos")
    ax3.set_xlabel("Iteración")
    ax3.set_ylabel("Residuo / Cambio relativo")
    ax3.grid(True, which="both", alpha=0.3)
    ax3.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


if __name__ == "__main__":
    plot_navier_stokes_th(
        Path(__file__).resolve().parents[1] / "figures" / "navier_stokes_th.png"
    )
