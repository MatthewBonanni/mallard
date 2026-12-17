"""The shock tube of the cookbook's Python recipes (docs/guide/api_cookbook.md), built with typed configs: 64 by 4
cells over 1 m unless given, at rest, at 1 atm and 288.15 K unless the initial state is given."""
import mallard
from mallard import config


def tube(t_stop=(0.4, "ms"), rho="x < 0.5 ? 1.0 : 0.125", p="x < 0.5 ? 1e5 : 1e4", Nx=64, Ny=4):
    case = (mallard.Case.from_toml("")
            .set(config.Run(t_stop=t_stop, cfl=0.8))
            .set(config.Mesh(type="cartesian", Nx=Nx, Ny=Ny, Lx=(1.0, "m"), Ly=(62.5, "mm")))
            .set(config.Physics(type="euler", gamma=1.4, p_ref=(1, "atm"), T_ref=(288.15, "K"), rho_ref=1.225))
            .set(config.Initialize(type="analytical", u=[0.0, 0.0], rho=config.Expression(rho),
                                   p=config.Expression(p))))
    for i, zone in enumerate(["left", "right", "bottom", "top"]):
        case = case.set(config.Boundaries(i, name=zone, type="symmetry"))
    return case
