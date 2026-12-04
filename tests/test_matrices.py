"""Pruebas unitarias para los ejemplos de matrices dispersas."""

import sys
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heat_fem import solve_heat_fem
from laplace_fdm import solve_laplace_2d
from memory_comparison import (
    build_2d_laplacian_csr,
    csr_memory_bytes,
    dense_memory_bytes,
)
from navier_stokes_th import solve_navier_stokes_methods
from navier_stokes_unsteady import solve_ns_chorin, solve_ns_imex
from poisson_fdm import solve_poisson_2d
from stokes_th import solve_stokes_methods
from transport_fvm import solve_transport_fvm, solve_transport_unsteady


class TestSparseMatrices(unittest.TestCase):
    def test_memory_2gib_vs_few_mib(self):
        n = 128 * 128  # 16,384
        dense_gib = dense_memory_bytes(n) / (1024**3)
        self.assertAlmostEqual(dense_gib, 2.0, places=6)

        mat = build_2d_laplacian_csr(128)
        sparse_mib = csr_memory_bytes(mat) / (1024**2)
        self.assertLess(sparse_mib, 2.0)

    def test_laplace_fdm(self):
        A, u = solve_laplace_2d(20, 20)
        self.assertTrue(sp.issparse(A))
        self.assertEqual(A.shape, (400, 400))
        self.assertTrue(np.all(np.isfinite(u)))
        self.assertGreaterEqual(u.min(), -1e-12)
        self.assertLessEqual(u.max(), 1.0 + 1e-12)

    def test_poisson_fdm_accuracy(self):
        A, u, max_err = solve_poisson_2d(30, 30)
        self.assertTrue(sp.issparse(A))
        self.assertTrue(np.all(np.isfinite(u)))
        self.assertLess(max_err, 5e-3)

    def test_heat_fem(self):
        A_sys, nodes, u = solve_heat_fem(n_div=15, dt=0.005, steps=10)
        self.assertTrue(sp.issparse(A_sys))
        self.assertEqual(A_sys.shape[0], nodes.shape[0])
        self.assertTrue(np.all(np.isfinite(u)))
        self.assertGreaterEqual(u.min(), -1e-12)

    def test_transport_fvm_nonsymmetric(self):
        A, u = solve_transport_fvm(20, 20)
        self.assertTrue(sp.issparse(A))
        self.assertEqual(A.shape, (400, 400))
        self.assertTrue(np.all(np.isfinite(u)))
        # La matriz FVM con upwind es no simétrica
        diff_sym = np.abs((A - A.T).data).max()
        self.assertGreater(diff_sym, 0.0)

    def test_navier_stokes_taylor_hood_methods(self):
        res = solve_navier_stokes_methods(n_div=4, nu=0.1, max_picard=10)
        self.assertTrue(sp.issparse(res["K_blk"]))
        diff_uzawa = np.linalg.norm(res["u_picard"] - res["u_uzawa"]) / np.linalg.norm(
            res["u_picard"]
        )
        diff_schur = np.linalg.norm(res["u_picard"] - res["u_schur"]) / np.linalg.norm(
            res["u_picard"]
        )
        self.assertLess(diff_uzawa, 1e-2)
        self.assertLess(diff_schur, 1e-6)

    def test_stokes_taylor_hood_cg(self):
        res = solve_stokes_methods(n_div=4, nu=0.1)
        self.assertTrue(sp.issparse(res["K_blk"]))
        diff_uzawa = np.linalg.norm(res["u_direct"] - res["u_uzawa"]) / np.linalg.norm(
            res["u_direct"]
        )
        diff_schur = np.linalg.norm(res["u_direct"] - res["u_schur"]) / np.linalg.norm(
            res["u_direct"]
        )
        self.assertLess(diff_uzawa, 1e-2)
        self.assertLess(diff_schur, 1e-6)

    def test_navier_stokes_unsteady_imex_and_chorin(self):
        res_imex = solve_ns_imex(n_div=4, nu=0.1, dt=0.02, steps=5)
        self.assertTrue(np.all(np.isfinite(res_imex["u"])))
        self.assertGreater(res_imex["ke"][-1], 0.0)

        res_chorin = solve_ns_chorin(nx=12, ny=12, nu=0.1, dt=0.002, steps=10)
        self.assertTrue(np.all(np.isfinite(res_chorin["ux"])))
        self.assertGreater(res_chorin["ke"][-1], 0.0)

    def test_transport_unsteady(self):
        frames = solve_transport_unsteady(nx=20, ny=20, dt=0.02, steps=10)
        self.assertEqual(len(frames), 11)
        self.assertTrue(np.all(np.isfinite(frames[-1])))
        self.assertGreater(frames[-1].max(), 0.0)


if __name__ == "__main__":
    unittest.main()
