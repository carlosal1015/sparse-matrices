"""Script maestro para generar todas las gráficas del tutorial."""

from pathlib import Path

from heat_fem import animate_heat_fem, plot_heat_fem
from laplace_fdm import plot_laplace
from memory_comparison import plot_memory_comparison
from navier_stokes_th import plot_navier_stokes_th
from navier_stokes_unsteady import animate_ns_unsteady, plot_navier_stokes_unsteady
from poisson_fdm import plot_poisson
from stokes_th import plot_stokes_th
from transport_fvm import animate_transport_unsteady, plot_transport_fvm


def main() -> None:
    figures_dir = Path(__file__).resolve().parents[1] / "figures"
    plot_memory_comparison(figures_dir / "memory_comparison.png")
    plot_laplace(figures_dir / "laplace_fdm.png")
    plot_poisson(figures_dir / "poisson_fdm.png")
    plot_heat_fem(figures_dir / "heat_fem.png")
    plot_transport_fvm(figures_dir / "transport_fvm.png")
    plot_navier_stokes_th(figures_dir / "navier_stokes_th.png")
    plot_stokes_th(figures_dir / "stokes_th.png")
    plot_navier_stokes_unsteady(figures_dir / "navier_stokes_unsteady.png")
    animate_heat_fem(figures_dir / "heat_fem.gif")
    animate_ns_unsteady(figures_dir / "navier_stokes_unsteady.gif")
    animate_transport_unsteady(figures_dir / "transport_unsteady.gif")
    print(f"Figuras generadas correctamente en: {figures_dir}")


if __name__ == "__main__":
    main()
