"""Non-neighbour connections in the OPM static graph (synthetic grid, no _data needed)."""
import numpy as np
import pytest

pytest.importorskip("torch_geometric")
from resflow.io.opm.reader import DARCY_METRIC  # noqa: E402
from resflow.io.opm.static import build_static  # noqa: E402


def _grid(nx=3, ny=2, nz=2, nnc=None):
    xs, ys = np.arange(nx + 1) * 10.0, np.arange(ny + 1) * 10.0
    coord = np.array([[x, y, 0.0, x, y, 100.0] for y in ys for x in xs]).ravel()
    tops = np.arange(nz + 1) * 2.0 + 1000.0
    z = np.concatenate([np.full(4 * nx * ny, tops[k + f]) for k in range(nz) for f in (0, 1)])
    n = nx * ny * nz
    init = {k: np.full(n, v) for k, v in dict(PORV=20.0, DEPTH=1001.0, PORO=0.2, PERMX=100.0, PERMY=100.0,
                                                PERMZ=10.0, NTG=1.0, TRANX=1.0, TRANY=2.0, TRANZ=3.0).items()}
    return dict(nx=nx, ny=ny, nz=nz, actnum=np.ones(n, bool), coord=coord, zcorn=z, init=init, nnc=nnc)


def test_nnc_adds_edges_and_merges_neighbours():
    base, _ = build_static(_grid())
    # cell 0 -> cell 7 (i=1, j=0, k=1): not a neighbour; cell 0 -> cell 1: already an I neighbour
    nnc = dict(cell1=np.array([0, 0]), cell2=np.array([7, 1]), tran=np.array([0.5, 0.25]))
    g, n = build_static(_grid(nnc=nnc))
    assert n == 12 and g.num_edges == base.num_edges + 2
    ei, t = g.edge_index.numpy(), g.edge_tran.numpy().ravel()
    fwd = {(a, b): v for a, b, v in zip(ei[0], ei[1], t)}
    assert fwd[(0, 7)] == pytest.approx(0.5 / DARCY_METRIC, rel=1e-5)
    assert fwd[(0, 1)] == pytest.approx(1.25 / DARCY_METRIC, rel=1e-5)
    assert np.isfinite(g.edge_dist_mod.numpy()).all()
