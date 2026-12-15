# Single-droplet evaporation

A droplet in a gas that its vapor does not saturate evaporates. Once its temperature has
settled, the heat that reaches it from the gas exactly supplies the latent heat of the vapor
that leaves, and its squared diameter falls linearly in time: the d² law, d² = d0² − K t. This
tutorial evaporates one water droplet at rest in dry air, the suspended droplet that Ranz &
Marshall measured in 1952. It checks the rate K and the droplet's temperature against the
d² law computed independently with Cantera, the measurements against both, and the heat-up of
a droplet released colder. Each run takes about a second on a laptop.

You will use: Lagrangian droplets in a gas mixture, a liquid's properties and its saturation
curve, the d² law, particle probes, and an explicit time step sized to the physics of interest.
Files: [`tutorials/droplet_evaporation/`](../../tutorials/droplet_evaporation). Setup:
[Tutorials](index.md).

## 1. The problem and the d² law

A water droplet of d0 = 1.05 mm hangs in dry air at rest at 298 K and 1 atm. Its surface holds
water vapor at the saturation pressure of its temperature; the vapor diffuses away through a
film of gas, which carries heat in. At rest the Sherwood and Nusselt numbers are 2, and

    mdot = 2π d ρ_f D_f ln(1 + B_M),    Q = 2π d k_f (T − T_s),    B_M = (Y_s − Y) / (1 − Y_s),

with the film's properties at the 1/3 rule (one third of the way from the surface to the gas).
The droplet warms or cools until Q = mdot L(T_s): that is the **wet-bulb temperature**, and
there d² falls at

    K = 8 ρ_f D_f ln(1 + B_M) / ρ_l.

[Evaporating droplets](../guide/particles.md#evaporating-droplets) has the model in full.
[`plot_droplet.py`](../../tutorials/droplet_evaporation/plot_droplet.py) solves for the wet-bulb
temperature with Cantera's thermodynamics and mixture-averaged transport of the same mechanism
Mallard uses, which gives T_wb = 281.45 K and K = 1.375 × 10⁻³ mm²/s, a lifetime of 801.5 s.
Ranz & Marshall's droplet was at 282 K.

## 2. Input file

[`input.toml`](../../tutorials/droplet_evaporation/input.toml):

| Table | In this case |
|---|---|
| `[run]` | `dt = 0.5` s up to 850 s, past the droplet's life |
| `[mesh]` | A generated periodic square of 4 × 4 cells, 2 km wide (below) |
| `[initialize]` | Dry air at rest, 298 K and 1 atm: `X = {O2 = 0.21, N2 = 0.79}` |
| `[physics]` | `navier_stokes`, `gas = "mixture"`, `mechanism = "../../mechanisms/h2o2.yaml"` (which holds H2O, the vapor), `transport = "mixture_averaged"` |
| `[particles]` | `type = "droplet"`, one droplet at rest (`points`, `velocity = [0.0, 0.0]`) of 1.05 mm at 282 K, `evaporation = "d2_law"` |
| `[particles.liquid]` | Water: the vapor species `H2O`, density and specific heat near room temperature, the latent heat at the boiling point, and the saturation pressure from Antoine's equation (`antoine`) |
| `[[particles.probes]]` | The droplet's diameter `D_P` and temperature `T_P`, every step |

**The gas only holds the droplet.** The droplet is one-way coupled (the default): it reads the
gas around it and gives nothing back, so the air stays uniform and at rest, and the size of the
domain and its cells do not matter. They do matter for the time step: an explicit solver's step
is bounded by the time sound takes to cross a cell, so cells 500 m wide allow steps of 0.72 s,
and `dt = 0.5` is short against the droplet's heat-up (tens of seconds) and its life. With a box
of 2 m the same run would take 1,000 times as many steps. `mallard check input.toml` reports the
step's CFL number before the run, here 0.69 against SSPRK3's limit of 1.2; a run above it warns
([`W-HEALTH-CFL-LIMIT`](../guide/output.md#w-health-cfl-limit)).

**The saturation curve.** Without `antoine`, the saturation pressure is Clausius-Clapeyron's
through the boiling point, with the latent heat there. Near room temperature it is then 30% too
high (1,465 Pa at 282 K instead of 1,130 Pa), and the droplet would settle 2.2 K cooler and
evaporate 13% faster. Antoine's equation, `log10(p / Pa) = A − B / (T / K + C)`, fits the water
data from 274 to 373 K. A [named liquid](../guide/particles.md#named-liquids) (`fluid = "water"`,
in builds with CoolProp) gives the measured curve and the temperature dependence of every
property.

## 3. Run

```bash
mkdir -p run/droplet_evaporation && cd run/droplet_evaporation
cp $MALLARD/tutorials/droplet_evaporation/input.toml .
$MALLARD/build/src/mallard -i input.toml --kokkos-num-threads=2
```

The 1,700 steps take under a second (0.12 ms each on two threads). The probe writes `particle_probe_drop.csv`: per step, the
count of droplets (1 while it lives, 0 after) and the mean, spread and extremes of `D_P` and
`T_P` over them.

A droplet released at another temperature first heats or cools to the wet bulb. To watch it,
run the same droplet released at 275 K next to the first:

```bash
mkdir -p ../droplet_cold && cd ../droplet_cold
sed 's/^temperature = 282.0/temperature = 275.0/' ../droplet_evaporation/input.toml > input.toml
$MALLARD/build/src/mallard -i input.toml --kokkos-num-threads=2
cd ..
```

## 4. Compare

```bash
python3 $MALLARD/tutorials/droplet_evaporation/plot_droplet.py droplet_evaporation --cold droplet_cold --out .
```

prints each comparison with its tolerance (`--check` turns a miss into an error, as CI runs it):

```text
model: wet bulb 281.449 K, K = 1.3750e-03 mm^2/s; experiment: K = 1.3601e-03 mm^2/s, RMS scatter about its own line 0.0130 mm^2
wet-bulb temperature (K)               Mallard 281.45     reference 281.45     off by 3.41e-13  (tolerance 0.05) ok
d^2 slope against the model            Mallard 0.001375   reference 0.001375   off by 1.99e-10  (tolerance 0.005) ok
lifetime against the model             Mallard 801.5      reference 801.5      off by 2.65e-06  (tolerance 0.005) ok
d^2 slope against the experiment       Mallard 0.001375   reference 0.0013601  off by 0.011     (tolerance 0.05) ok
RMS d^2 against the experiment (mm^2)  Mallard 0.018062   reference 0          off by 0.0181    (tolerance 0.025) ok
heat-up time against the model         Mallard 29.652     reference 29.652     off by 1.48e-05  (tolerance 0.02) ok
cold lifetime against the model        Mallard 805        reference 804.84     off by 0.000198  (tolerance 0.005) ok
temperature against the model (K)      Mallard 2.7569e-05 reference 0          off by 2.76e-05  (tolerance 0.1) ok
released at 275 K: within 0.1 K of the wet bulb after 29.7 s, evaporated after 805.0 s against 801.5 s
```

The model it compares with is the d² law of section 1, solved for the wet bulb and integrated
in time (scipy) from each droplet's release, with Cantera's properties: none of Mallard's code.
At the wet bulb, the droplet's temperature and its slope of d² agree with it to round-off, since
Mallard's thermodynamics and transport are those of the mechanism.

![Squared diameter against time: Mallard's droplet, the d² law at the wet bulb and Ranz & Marshall's measurements on one straight line, and below, their differences from the line, within 0.04 mm² for the measurements](../images/tutorials/droplet_evaporation_diameter-light.svg#gh-light-mode-only)
![Squared diameter against time: Mallard's droplet, the d² law at the wet bulb and Ranz & Marshall's measurements on one straight line, and below, their differences from the line, within 0.04 mm² for the measurements](../images/tutorials/droplet_evaporation_diameter-dark.svg#gh-dark-mode-only)

**Against the experiment.** Ranz & Marshall's d² falls at 1.360 × 10⁻³ mm²/s, 1.1% below the d²
law's rate. Their points scatter by 0.013 mm² (RMS) about their own straight line, which also
starts 0.019 mm² lower, at d0 = 1.041 mm instead of the 1.05 mm the input gives; with both,
Mallard's d² is within 0.018 mm² (RMS) of the measurements. The data are those of the replots of
[Yu & Zhang (2021)](../references.md#yu-zhang-2021) and [Huang et al. (2021)](../references.md#huang-zhao-xu-li-zhang-2021),
read from their vector figures, which agree to 5 s and 0.011 mm²
([`ranz_marshall_1952.csv`](../../tutorials/droplet_evaporation/ranz_marshall_1952.csv)).

![The droplets' temperatures over the first two minutes: the one released at 275 K heats to the wet bulb within 0.1 K in 30 s, the one at 282 K cools slightly to it, both on the model's points](../images/tutorials/droplet_evaporation_heat_up-light.svg#gh-light-mode-only)
![The droplets' temperatures over the first two minutes: the one released at 275 K heats to the wet bulb within 0.1 K in 30 s, the one at 282 K cools slightly to it, both on the model's points](../images/tutorials/droplet_evaporation_heat_up-dark.svg#gh-dark-mode-only)

**The heat-up.** Released at 275 K, the droplet heats to within 0.1 K of the wet bulb in 29.7 s,
on the model's curve to 3 × 10⁻⁵ K. Colder, it evaporates more slowly at first, and lives 805.0 s
instead of 801.5 s; in the lower panel above, its d² stays 0.005 mm² above the line. The droplet
released at 282 K, 0.55 K above the wet bulb, cools to within 0.1 K of it in 12 s.

## 5. Things to try

- **Hot air.** Set `T = 1000.0` in `[initialize]`: the wet bulb rises to 345 K and the droplet
  lives about 11 s; lower `dt` and `t_stop` to resolve its heat-up, and compare the sign of the
  heat-up with this run's. The [guide's figure](../guide/particles.md#evaporating-droplets) shows a 50 µm droplet
  in air at 1000 K.
- **Abramzon & Sirignano.** `evaporation = "abramzon_sirignano"` (the default) adds the film
  corrections of the Stefan flow. Here B_M is 0.007 and the slopes of the two agree to 0.3%; in
  hot air they differ by about 20%.
- **Humid air.** Add water vapor to `X` in `[initialize]`: B_M falls, the wet bulb rises, and at
  saturation the droplet stops evaporating.
- **A moving droplet.** Give the droplet a `velocity`: the Ranz-Marshall Sherwood and Nusselt
  numbers grow with its Reynolds number while drag slows it to the gas. One-way coupled, the gas
  still does not move.
- **Two-way coupling.** `coupling = "two-way"` and a `weight` return the vapor and the cooling to
  the gas ([Two-way coupling](../guide/particles.md#two-way-coupling)); now the cells matter.
