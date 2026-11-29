# How variable is the average loop?

Imagine 40 independent runs of an imaging experiment. Each run returns a noisy
outline of an object. We want to estimate the mean persistence landscape of the
population of outlines and see where that estimate is uncertain. The simulation
uses noisy rings whose radii vary between runs.

## From 40 outlines to 40 diagrams

```@example landscape_study
using PersistenceInference, TDARipserer, Random

rng = Xoshiro(42)
function sample_outline(rng, n)
    radius = 0.78 + 0.44rand(rng)
    [let θ = 2π * rand(rng)
        (radius*cos(θ) + 0.035randn(rng), radius*sin(θ) + 0.035randn(rng))
    end for _ in 1:n]
end

outlines = [sample_outline(rng, 48) for _ in 1:40]
diagrams = [ripserer(points; dim_max=1, modulus=2)[2] for points in outlines]
@assert length(diagrams) == 40
```

We use Euclidean Vietoris–Rips persistence over F₂ and take H₁ from each run.
The independent units are the 40 outlines. Each yields exactly one diagram,
with as many intervals as its filtration produces.

## Estimate the mean and its simultaneous band

```@example landscape_study
grid = range(0, 2.5; length=101)
band = confidence_band(diagrams; grid, alpha=0.05, studentize=true,
                       n_boot=399, rng=Xoshiro(43))
@assert band.n_samples == length(outlines)
@assert all(band.lower .<= band.estimate .<= band.upper)
nothing # hide
```

The top row shows the outlines with the smallest, 20th and largest average
distance from the center. The thin curves below are the first landscapes of
all 40 diagrams. Their
pointwise mean is the solid line. The shaded ribbon uses the 399 Gaussian
multiplier replicates to calibrate a single band over the 101 grid points.

```@example landscape_study
using CairoMakie
using TDAPersistenceDiagrams: birth, death

landscape_value(d, t) = maximum(
    (max(0.0, min(t - birth(bar), death(bar) - t)) for bar in d if isfinite(death(bar)));
    init=0.0,
)
curves = [[landscape_value(d, t) for t in band.grid] for d in diagrams]
@assert reduce(+, curves) ./ length(curves) ≈ band.estimate

fig = Figure(size=(780, 540), backgroundcolor=:white)
by_radius = sortperm(outlines; by=points -> sum(hypot(x, y) for (x, y) in points) / length(points))
for (col, (title, i)) in enumerate(zip(("Small outline", "Middle outline", "Large outline"),
                                      by_radius[[1, 20, 40]]))
    ax = Axis(fig[1, col]; title, aspect=DataAspect())
    limits!(ax, -1.35, 1.35, -1.35, 1.35)
    hidedecorations!(ax)
    hidespines!(ax)
    scatter!(ax, first.(outlines[i]), last.(outlines[i]);
             color=(:slateblue, 0.8), markersize=7)
end
ax = Axis(fig[2, 1:3]; xlabel="Filtration distance", ylabel="First landscape height",
          xgridvisible=false, ygridcolor=(:gray, 0.18))
for curve in curves
    lines!(ax, band.grid, curve; color=(:slateblue, 0.14))
end
ribbon = band!(ax, band.grid, band.lower, band.upper; color=(:mediumpurple, 0.36))
estimate = lines!(ax, band.grid, band.estimate; color=:indigo, linewidth=3)
axislegend(ax, [estimate, ribbon], ["Sample mean", "95% simultaneous band"]; position=:rt)
rowgap!(fig.layout, 12)
fig
```

Runs with larger rings tend to have longer-lived loops, so their landscape
peaks are spread across filtration distances. The ribbon quantifies uncertainty
about the **mean landscape at the supplied grid points**. The thin curves show
the spread of individual landscapes. Studentization allows the width to vary
with the estimated variability along the grid. At coordinates constant in this
sample, the implementation gives the band zero width.

The nominal level relies on the independent-sampling assumptions and the
bootstrap approximation. For the calibration formula and finite-sample limits,
read [Functional confidence bands](../functional_inference.md) and
[Practical choices and validation](../practical.md). For a single observed
outline, see [Point-cloud inference](../point_clouds.md).
