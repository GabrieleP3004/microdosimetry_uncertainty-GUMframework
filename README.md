# microdosimetry_uncertainty-GUMframework

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24584276.svg)](https://doi.org/10.5281/zenodo.24584276)

Set of Python functions to handle the propagation of uncertainties in microdosimetry following a GUM-framework approach.

The package implements **two independent uncertainty propagation methods** for experimental and simulated
microdosimetric spectra, both compliant with the BIPM *Guide to the expression of Uncertainty in Measurement*
(GUM) and its Supplement 1:

| Method | Module | Principle |
|---|---|---|
| **GUM uncertainty framework** (GUM-UF) | `udos_gumuf.py` | Law of Propagation of Uncertainty (LPU): sensitivity coefficients derived analytically and combined in quadrature. |
| **Numerical Propagation of Uncertainty** (NPU) | `udos_MCunc.py` | Monte Carlo: each input quantity is sampled from its pdf, the measurement model is applied to every trial, and the output pdf is built numerically. |

The GUM framework is fast and yields a full uncertainty budget, but it linearises the measurement model and
assumes a normally (or *t*-) distributed output. The NPU makes neither approximation and is therefore used as
the **reference against which the GUM framework is validated**. Both engines share the exact same measurement
model (`udos.py`), so the comparison is strictly like-for-like.

> The method presented here is called *NPU* rather than "Monte Carlo" throughout, to avoid confusion with the
> Monte Carlo particle-transport simulations that often produce the input spectra.

### What is in this release

This is the **library**: the two engines, the validation stage and the figures, with the regression tests that
verify every sensitivity coefficient. It is self-contained and has no data files.

A **worked example driver** — one way to organise the two stages around real spectra, with the calibration
look-up for a set of detectors — is being prepared for a later release. Until then, the [Quick start](#quick-start)
below is the reference for calling the package, and `tests/test_gum_coefficients.py` exercises every branch.

---

## Citing this work

If you use this code, please cite:

> G. Parisi and G. Schettino, *Analytical uncertainty propagation in microdosimetry: a GUM-based approach*,
> **submitted to Measurement, the Journal of the International Measurement Confederation**.

and the archived software itself:

> G. Parisi, *microdosimetry_uncertainty-GUMframework*. Zenodo.
> [doi:10.5281/zenodo.24584276](https://doi.org/10.5281/zenodo.24584276)

That DOI is the **concept DOI**: it always resolves to the latest release. Each release also carries its own
version DOI, shown on its Zenodo record -- use that one if you need to pin the exact code behind a result.

That paper presents the framework implemented here and validates it against the numerical (Monte Carlo)
propagation of uncertainty. It is the reference for the derivations, the validation procedure and the
results; this repository is its implementation. The NPU (`udos_MCunc.py`) is the reference against which the
GUM framework is validated there, and `gum_validation.py` performs exactly that comparison — see the paper
for the details rather than re-deriving them from the code.

This work was started during G. Parisi's PhD and was therefore also treated in his PhD thesis
([doi:10.15126/thesis.900923](https://doi.org/10.15126/thesis.900923)). **The paper carries the latest,
improved and fully correct version**, and it is the one to cite and to compare against: the expressions
implemented here are the paper's, not the thesis'.

A `CITATION.cff` file is included, so GitHub's *Cite this repository* button gives the same reference.

> **The sensitivity coefficients in the code are the paper's.**
>
> `udos_gumuf.py` implements **table 4** (simulated spectra), **table 5** (single linearisation) and
> **table 6** (double linearisation) of the paper. **Table 3** lists the input quantities and the pdf
> assigned to each; it is reproduced under [Input quantities](#input-quantities) below. The quadratic
> calibration is **not tabulated in the paper**: its coefficients are derived here with the same method, and
> are covered by the same numerical-Jacobian test as every other branch.
>
> The expressions implemented are differentiated all the way down to the statistically independent input
> quantities (`N_i`, `a_i`, `m`, `q`, `mB`, `k`, and `l̄` where it applies), so the independent-inputs form of
> the LPU applies exactly and no covariance term is needed.

---

## Authorship

This package was **conceived, derived and implemented by Gabriele Parisi** (ORCID [0000-0001-5777-1269](https://orcid.org/0000-0001-5777-1269)). The uncertainty formalism, the
analytical derivation of every sensitivity coefficient, both propagation engines and the validation
procedure are his work.

Parts of the documentation and the code comments were prepared with the assistance of Claude (Anthropic).
All scientific content, every derivation and every implementation decision are the author's. The
sensitivity coefficients do not rest on that assistance either way.

---

## The formalism in brief

### Measurement model

For a lineal-energy histogram of `M` bins, with bin centre `y_i`, bin width `dy_i` and count yield `N_i`
(manuscript, section 2.4.1):

```
rho_i = N_i / dy_i                     density distribution
f_i   = rho_i / sum_j(N_j)             frequency distribution        sum(f*dy) = 1
yF    = sum_i(y_i * f_i * dy_i)        frequency-mean lineal energy
d_i   = (y_i / yF) * f_i               dose distribution             sum(d*dy) = 1
yD    = sum_i(y_i * d_i * dy_i)        dose-mean lineal energy
```

### Measurement function of the lineal-energy axis

For experimental data, `y_i` is not measured directly: it is reconstructed from the measured pulse amplitude
`a_i` through the linearisation coefficients of the acquisition chain and the edge-calibration coefficient `k`.

**Single linearisation** (manuscript, table 5):

```
y_i = k * (m * a_i + q) / l̄
```

**Double linearisation** (manuscript, table 6) — two straight lines joined continuously at the
transition amplitude `aT`:

```
y_i = k * (m  * a_i + q)                   / l̄    for a_i <= aT   (subset A)
y_i = k * (mB * a_i + q + (m - mB) * aT)   / l̄    for a_i >  aT   (subset B)
```

`m` is the slope of the first branch (`m_A` in the manuscript), `mB` the slope of the second (`m_B` in the manuscript),
`aT` the transition amplitude (`a_T` in the manuscript).

`l̄` is the **mean chord/path length**, and it appears only when you pass it (`mcl`). Left unset — the default,
and the right choice whenever the detector was calibrated directly in lineal energy — the division is not
performed and both reduce to the `k * (m * a_i + q)` form, in which `k` already maps amplitude straight to
lineal energy. See [the mean chord/path length](#the-mean-chordpath-length--pass-it-only-when-the-calibration-was-in-deposited-energy)
below before deciding.

**Quadratic calibration** (not tabulated in the paper; derived with its method) — one second-order polynomial in place of a linearisation
followed by an edge calibration:

```
y_i = k0 + k1 * a_i + k2 * a_i**2
```

There is no separate `k` here: the polynomial *is* the whole amplitude-to-lineal-energy map, so `m`, `q`, `mB`
and `k` do not appear in this model, and `k0`, `k1`, `k2` take their place. The mean chord/path length does
not appear either — this model is calibrated in lineal energy by construction, so `u(l̄)` is inside
`u(k0)`, `u(k1)`, `u(k2)`, and `mcl`/`umcl` are not accepted by the quadratic branch.

> **⚠ The quadratic calibration has not been validated against the NPU.**
>
> Its sensitivity coefficients *are* verified: all 17 of them are checked against a central-difference
> Jacobian of the measurement model in `tests/test_gum_coefficients.py`, to ~1e-9. What has **not** been done
> is the GUM-vs-NPU validation of [§7](#7-validating-the-gum-framework-against-the-npu) on real data, which
> the two linearisations have passed and this branch has not been put through.
>
> There is also a known reason to expect trouble. Calibration coefficients fitted to a second-order
> polynomial often carry a large relative uncertainty on the quadratic term — in the one dataset tried,
> `u(k2)/k2 ≈ 70 %`. At that level a sizeable fraction of Monte Carlo trials draw `k2 < 0`, which makes
> `y(a)` non-monotonic and can push bins to negative lineal energy. The LPU, being a first-order
> approximation about the best estimate, sees none of this, so GUM and NPU can diverge badly on `yD` even
> though every coefficient is correct.
>
> Use it, but **run the NPU alongside and check `n_dig` yourself** before quoting an uncertainty from this
> branch — and look at `u(k2)/k2` first.


> One property of this model shapes its sensitivity coefficients. Its local slope
>
> ```
> dy/da = k1 + 2 * k2 * a
> ```
>
> is **amplitude-dependent**, so it differs from bin to bin even though `k0`, `k1`, `k2` are single, global
> coefficients. In the two linear models `dy/da = k·m` is the same in every bin, which makes `∂d_i/∂a_k`
> indifferent to whether the slope is taken at bin `i` or bin `k`. Here it is not: that coefficient has to
> carry the slope of the *perturbed* bin `k`. With the real TEPC coefficients the slope varies by a factor 2
> across the acquired range, so getting it wrong is a ~100 % error on those coefficients.

For **simulated** data there is no digital sampling and no calibration, so `u(y_i) ≈ 0` and counting statistics
is the only source propagated.

### Input quantities

| Input quantity | pdf | Standard uncertainty | Argument name |
|---|---|---|---|
| count yield `N_i` | Poisson | `sqrt(N_i)` | (from `N`) |
| pulse amplitude `a_i` | Rectangular | `dss / (2*sqrt(3))` | `dss` |
| linearisation slope `m` | Gaussian | fit uncertainty | `um` |
| linearisation intercept `q` | Gaussian | fit uncertainty | `uq` |
| second-branch slope `mB` | Gaussian | fit uncertainty | `umB` |
| edge calibration `k` | Gaussian | calibration uncertainty | `uk` |
| calibration coefficients `k0`, `k1`, `k2` | Gaussian | calibration uncertainty | `uk0`, `uk1`, `uk2` |
| mean chord/path length `l̄` **(optional)** | Rectangular | `umcl` | `mcl`, `umcl` |

(manuscript, table 3; the `k0, k1, k2` row is specific to the quadratic calibration, which the paper does
not tabulate.) The models
are mutually exclusive: a single or double linearisation uses `m`, `q`, `k` (and `mB`), a quadratic
calibration uses `k0`, `k1`, `k2`.

#### The mean chord/path length — pass it only when the calibration was in deposited energy

Lineal energy is `y = ε / l̄`, deposited energy over mean chord/path length, so `l̄` enters the measurement
function directly. It is a detector property — the thickness of a solid-state device, the internal dimension
and gas pressure of a TEPC — and a type B quantity with a rectangular pdf.

Whether its uncertainty is propagated **here** depends entirely on how the calibration was carried out, and
getting it wrong double-counts the contribution:

| Calibration carried out in… | What `k` delivers | `u(l̄)` | What to do |
|---|---|---|---|
| **deposited energy** `ε` | amplitude → `ε`; you still divide by `l̄` | not accounted for anywhere | **pass `mcl` and `umcl`** |
| **lineal energy** `y` *(the common case)* | amplitude → `y` directly | **already inside `u(k)`** | **leave both unset** |

This is the manuscript's footnote to tables 3, 5 and 6: *"`l̄` must not be considered (i.e. `c_l̄ = 0`) if its
uncertainty is already included in the calibration coefficient's."*

Both default to `None`, so the common case needs nothing done. **With `mcl`/`umcl` unset, every result is
bit-for-bit what it was before the quantity existed** — the coefficient is not formed and no term is added to
the quadrature sum. In the NPU both must be given for the quantity to enter the model at all; the trials are
drawn from a rectangle of half-width `umcl*sqrt(3)`, so that its standard deviation is `umcl`.

Note that `d(y)` is **invariant** to `l̄` — and to `k`. Both scale the whole lineal-energy axis, and `d_i` is
normalised by that same axis, so the factor cancels: `c_l̄ = c_k = 0` in the `d_i` block of tables 5 and 6,
whether or not `mcl` was supplied.

Note two points that matter when reading the code:

* `dss` is the **full width** of the rectangular interval (the digital sampling sensitivity, or the bin width if
  the acquisition already delivers a histogram), *not* the standard uncertainty. The conversion
  `u(a) = dss/(2*sqrt(3))` is done internally.
* The lineal energies `y_i` are **not** treated as independent input quantities. Every `y_i` is built from the
  same calibration coefficients, so they are correlated; the propagation is carried out on `a_i`, `N_i` and
  those coefficients, which *are* mutually independent, and the LPU for independent quantities applies
  correctly.
* Bin widths `dy_i` are defined by the analysis, not measured, so they are not input quantities and carry no
  uncertainty.

---

## Repository contents

```
udos.py                      Measurement model (microdosimetric quantities). Base class of both engines.
udos_gumuf.py                GUM uncertainty framework (LPU) + uncertainty budget.
udos_MCunc.py                Numerical Propagation of Uncertainty (Monte Carlo) for microdosimetry.
genericMC.py                 Generic pseudo-random draw engine (Poisson / Gaussian / rectangular).
genericMCuncertainty.py      Generic MC summary: mean, std, cumulative distribution, coverage intervals.
gum_validation.py            Validation stage: compares a GUM-UF result against an NPU result (library).
plot_functions.py            Every figure the package draws: convergence diagnostics, uncertainty-budget
                             charts and sensitivity-coefficient comparisons (library).
tests/                       Regression tests (numerical Jacobian of the sensitivity coefficients).
```

### Validation: `gum_validation.py`

`validate_main(mca, gum, ...)` compares a GUM-UF result against an NPU result that both already hold their
results, and runs neither engine. That separation is the point: the Monte Carlo is the expensive part, so run
it **once**, save it with `saveMCU`, and reload it for as many coverage probabilities and plots as you like.
Every number you publish then refers to one fixed sample rather than to a fresh draw.

| | Cost |
|---|---|
| running the NPU and saving it (`mca.runMC(...)`, `mca.saveMCU(path)`) | minutes to hours — 1e6–1e8 trials |
| computing the GUM-UF result (`gum.calculate(...)`) | milliseconds, analytical |
| the comparison (`validate_main(mca, gum, ...)`) | seconds |
| the figures (`plot_functions.*`) | seconds |

There is no tolerance argument. Rather than fix `delta` up front and return pass/fail, `validate_main`
**inverts** the comparison and reports the largest number of significant digits of `u(y)` at which the
framework still validates, so one run answers the question for every tolerance at once. See
[§7](#7-validating-the-gum-framework-against-the-npu) for the arithmetic.

#### Running the NPU on several cores

The trials of a Monte Carlo run are independent by construction, so splitting them over processes costs
nothing statistically — each worker only needs its own random stream. Measured against a single-core run of
the same size and seed, `u(yF)` and `u(yD)` agree to within 0.05 % and 0.25 % (Monte Carlo noise), at a
3.5x–3.7x speed-up on 4 cores.

The package does not ship a ready-made parallel driver — one comes with the example driver in a later release
— but it is a short thing to write, and these are the four points that are easy to get wrong:

```python
import os, numpy as np
from concurrent.futures import ProcessPoolExecutor
from udos_MCunc import microdosimetryMCU

def _worker(args):
    seed, local_M, kw = args
    mca = microdosimetryMCU(y, N, dy, False, local_M, seed=seed, lin_method='single')
    mca.runMC(printProg=False, **kw)
    return mca.yFD                                   # (local_M, 2)

if __name__ == "__main__":                           # REQUIRED — see below
    numT    = min(4, os.cpu_count())
    local_M = int(np.ceil(M / numT))
    seeds   = np.random.SeedSequence(12345).spawn(numT)
    master  = np.empty((numT * local_M, 2))          # preallocate, fill by slice
    with ProcessPoolExecutor(max_workers=numT) as ex:
        for i, chunk in enumerate(ex.map(_worker, [(s, local_M, kw) for s in seeds])):
            master[i*local_M:(i+1)*local_M] = chunk
    master = master[:M].copy()                       # trim; .copy() frees the buffer
```

* **The `if __name__ == "__main__":` guard is mandatory.** A worker re-imports the calling module on every
  start method except `fork` — `spawn` on macOS and Windows, and `forkserver`, which becomes the Linux default
  in CPython 3.14. Without the guard the worker re-runs the call and the pool recurses. Check yours with
  `import multiprocessing as mp; mp.get_start_method()`.

  Better still, put the whole driver inside a function called under the guard. Guarding only the pool stops
  the recursion but not the module-level work above it, so every worker still re-reads every data file;
  moving it all into a function confines that to the parent, and leaves the module importable.
* **`u(f)` and `u(d)` cannot be aggregated this way.** `yFD`, and hence `yF`, `uyF`, `yD`, `uyD`, carry across
  workers — everything `validate_main` needs — but the distribution-level results are computed per chunk and
  do not combine, so do not copy `af`, `ad`, `uf`, `ud` or `uydy` out of a worker. Run single-core when you
  need the distributions.
* **Pass a seed for anything reproducible, and record the worker count with it.**
  `np.random.SeedSequence(seed).spawn(numT)` is deterministic given the seed and guarantees the children are
  independent. But the seed fixes the *streams* while `numT` fixes how the trials are *split*, so the same
  seed on a different worker count gives a different — equally valid — sample. That includes implicitly, if
  you clamp `numT` to `os.cpu_count()` on a smaller machine.
* **`numT` need not divide `M`.** Give each worker `ceil(M/numT)` trials, write each `(local_M, 2)` result
  straight into a slice of a preallocated master, and trim at the end. `np.append` in the loop would
  reallocate the whole array on every worker and transiently hold two copies of it.

Spectra are expected as CSVs with columns `y`, `deltay`, `counts` (raw, non-normalised counts — `sqrt(N)` is
used as their uncertainty, so a rescaled histogram gives a wrong counting-statistics contribution).

Dependency graph:

```
udos.py ──────────────┬─> udos_gumuf.py            (GUM framework) ─┐
                      │                                            │
genericMC.py ─> genericMCuncertainty.py ─┐                          ├─> gum_validation.py
                      │                  ├──────> udos_MCunc.py ───┘     (validation)
udos.py ──────────────┴──────────────────┘            (NPU)              │
                                                                         v
                                                                 plot_functions.py
                                                                      (figures)
```

### Requirements

* Python 3.8+
* `numpy`
* `pandas` (used for the uncertainty budget)
* `matplotlib` — only for the figures, i.e. only for `plot_functions.py`

  Nothing else needs it: the library modules (`udos`, `udos_gumuf`, `udos_MCunc`, `genericMC*`) and
  `gum_validation.py` import `numpy` and `pandas` only. **`scipy` is not a dependency.**

There is no package installer: the modules import each other by plain name, so **run your scripts from the
repository directory**, or add it to `sys.path` / `PYTHONPATH`:

```python
import sys
sys.path.insert(0, "/path/to/microdosimetry_uncertainty-GUMframework")
```

---

## Quick start

Throughout the examples:

* `y`  — lineal energy of each bin (bin centres), 1-D array of length `M`;
* `N`  — **raw, non-normalised** count yield of each bin (`sqrt(N)` is used as its uncertainty, so a rescaled
  histogram would give a wrong counting-statistics contribution);
* `dy` — bin widths (bins need not be uniform; logarithmic binning is fully supported);
* `a`  — measured pulse amplitude of each bin, i.e. the abscissa *before* linearisation and calibration.

### 1. GUM framework — experimental data, single linearisation

```python
import numpy as np
from udos_gumuf import microdosimetryGUMUF

gum = microdosimetryGUMUF(y, N, dy, issim=False, lin_method='single', verbose=0)
gum.calculate(a=a, m=m, q=q, k=k, dss=dss, um=um, uq=uq, uk=uk)

print(gum.yF,  gum.uyF)     # frequency-mean lineal energy and its standard uncertainty
print(gum.yD,  gum.uyD)     # dose-mean lineal energy and its standard uncertainty
gum.uf                       # u(f_i), bin by bin
gum.ud                       # u(d_i), bin by bin
```

`calculate` is bound at construction time to the builder matching `issim` and `lin_method`, so **its signature
depends on the case selected** (see the table below). The best estimates `yF`, `yD`, `af`, `ad` are computed by
the constructor; `calculate` only adds the uncertainties.

If — and only if — the detector was calibrated in **deposited energy**, add the mean chord/path length so that
its uncertainty is propagated too:

```python
gum.calculate(a=a, m=m, q=q, k=k, dss=dss, um=um, uq=uq, uk=uk,
              mcl=mcl, umcl=umcl)        # ONLY for a deposited-energy calibration
```

For a calibration carried out directly in lineal energy — the common case — omit them: `u(l̄)` is already
inside `u(k)` and passing it here would count it twice. Both arguments also exist on `build_dl` (double
linearisation) and on the NPU's `runMC`.

### 2. GUM framework — experimental data, double linearisation

```python
gum = microdosimetryGUMUF(y, N, dy, issim=False, lin_method='double')
gum.calculate(a=a, m=m, q=q, mB=mB, aT=aT, k=k,
              dss=dss, um=um, uq=uq, umB=umB, uk=uk)
# ... plus mcl=mcl, umcl=umcl for a deposited-energy calibration only
```

### 3. GUM framework — experimental data, quadratic calibration

```python
gum = microdosimetryGUMUF(y, N, dy, issim=False, lin_method='quadratic')
gum.calculate(a=a, k0=k0, k1=k1, k2=k2, dss=dss, uk0=uk0, uk1=uk1, uk2=uk2)
```

Note the different argument set — no `m`, `q`, `k`. If your stored spectra hold only the calibrated `y` axis,
invert the polynomial to recover the amplitudes the propagation needs:

```python
a = (np.sqrt(k1**2 - 4*k2*(k0 - y)) - k1) / (2*k2)      # the '+' root
```

The example driver released separately does exactly this for each of the paper's set-ups, returning `a` alongside the
coefficients.

### 4. GUM framework — simulated data

```python
gum = microdosimetryGUMUF(y, N, dy, issim=True)
gum.calculate()          # no arguments: only counting statistics is propagated
```

### 5. Uncertainty budget

`getContributions` returns a `pandas.DataFrame` with, for every input quantity, its sensitivity coefficient and
its **fractional contribution to the combined variance** of `yF` and `yD` (the contributions sum to 1):

```python
gum.calculate(a=a, m=m, q=q, k=k, dss=dss, um=um, uq=uq, uk=uk)
budget = gum.getContributions()      # no arguments, whatever the model
print(budget.to_string(index=False))
```

**`getContributions` takes no arguments.** The budget is assembled by `calculate()`, from the calibration
inputs that call already had, and cached on the object — so it is the same for every model and needs nothing
passed to it. It returns the cached object itself rather than a copy, so `.copy()` before modifying it.
Calling it before `calculate()` prints a message and returns `0`; `gum.wasCalculated` is the flag to test.

```
     uyF_c   uyF_contribution      uyD_c   uyD_contribution      Xi
 6.029e-05          3.227e-06   2.826e-04          6.311e-06   av_Ni
 1.246e-06          4.725e-08   1.104e-06          4.368e-09  min_Ni
 1.329e-04          2.248e-05   9.576e-04          1.159e-05  max_Ni
      -1.0          1.936e-04        -1.0          3.786e-04  all_Ni
 2.356e-03          7.265e-07   3.312e-03          3.488e-07    av_a
 5.341e-06          8.725e-13   7.796e-05          5.154e-11   min_a
 1.883e-02          1.084e-05   3.258e-02          9.003e-06   max_a
      -1.0          4.359e-05        -1.0          2.093e-05   all_a
 1.929e+02          6.024e-02   3.928e+02          6.925e-02       m
      0.93          3.888e-02  -6.511e-02          5.284e-05       q
 3.333e+01          9.006e-01   6.433e+01          9.303e-01       k
```

Four conventions to keep in mind when reading it:

* the **rows are the independent input quantities** — `N_i`, `a_i`, and whichever calibration coefficients the
  model uses: `m`, `q`, `k` (plus `mB` for the double linearisation), or `k0`, `k1`, `k2` for the quadratic
  calibration;
* the bin-wise quantities (`Ni`, `a`) cannot be listed one row each, so they are summarised as
  `av_ / min_ / max_`, plus an `all_` row holding the **summed** contribution of the whole group;
* **`all_Ni + all_a` plus the coefficient rows is the complete budget and must come out as 1** — that is
  `+ m + q + k` (`+ mB`), or `+ k0 + k1 + k2` for the quadratic calibration. That is a free
  check that the coefficients and `u(yF)`/`u(yD)` are mutually consistent — in the table above it sums to
  `1.000000` for both quantities. The `av_/min_/max_` rows are descriptive only and must *not* be added in.
  For a simulation, `N_i` is the only input quantity, so `all_Ni` alone is the whole budget and equals 1;
* a coefficient reported as `-1` is a *not-applicable* marker (the `all_` rows), not a value;
* the four numeric columns are `float64` and need **no cast**. They are built with `numpy.c_` on their own and
  the string column `Xi` is attached afterwards, precisely so that `Xi` does not upcast the whole array to a
  string dtype. The consequence is that **`Xi` is the last column, not the first** — select by name
  (`budget['uyF_c']`), never by position. (Up to and including commit `a97568a` the label did go through
  `numpy.c_`, so every column really was a string there; a script that still carries a defensive
  `.astype(float)` is harmless, one that indexes by position is not.)

Two notes on signs, which matter as soon as you plot the table:

* `av_*`, `min_*` and `max_*` summarise the **absolute value** of the bin-wise coefficients, so
  `min <= av <= max` always holds, even where the signed coefficient changes sign across the spectrum. That is
  what makes `av - min` and `max - av` usable directly as error bars;
* the **scalar rows keep their sign**, and some are genuinely negative — `c_q` for `yD` in the table above.
  Take the absolute value before putting them on a shared or logarithmic axis.
  `plot_functions.plotSensitivityCoeffHist` does exactly that.

### 6. NPU (Monte Carlo)

```python
from udos_MCunc import microdosimetryMCU

mcu = microdosimetryMCU(y, N, dy, issim=False,
                        number_of_trials=2e5, seed=12345, lin_method='single')
mcu.runMC(a=a, m=m, q=q, k=k, dss=dss, um=um, uq=uq, uk=uk)

print(mcu.yF, mcu.uyF)
print(mcu.yD, mcu.uyD)

yFlow, yFhigh, yDlow, yDhigh = mcu.getCoverageInterval(0.95)
```

`runMC` takes the same arguments as the corresponding `calculate` of the GUM class (plus `mB` and `aT` for the
double linearisation), which makes it easy to run both engines on the same inputs. Always pass a `seed` when
producing results you need to reproduce.

**Choosing the number of trials.** GUM Supplement 1 suggests `M` at least `1e4` times larger than `1/(1-p)`,
i.e. `M = 2e5` for a 95 % coverage interval. Check convergence *a posteriori* with

```python
par_yf, par_uyf, par_yfL, par_yfH, par_yd, par_uyd, par_ydL, par_ydH = mcu.getPartials(0.95)
# plot par_uyf against mcu.xpartials to see whether the result has stabilised
```

The coverage-interval endpoints come back as **`NaN` at checkpoints too short to resolve the requested
quantile** — below `2/(1-p)` trials for a probabilistically symmetric interval (741 at `p = 0.9973`), or
`1/(1-p)` for the shortest one. That is deliberate: those points would otherwise be the extreme sorted value,
a placeholder rather than an estimate. `NaN` leaves a gap in the plot instead of a misleading number, so the
convergence curve simply starts at the first usable checkpoint.

**Saving a run.** The NPU is the expensive half of the comparison, so a converged run is worth keeping:

```python
mcu.saveMCU("runs/dataset01")                   # whole object -> runs/dataset01.pkl
mcu.saveMCU("runs/dataset01", save_csv=True)    # yF/yD trials only -> runs/dataset01.csv

reloaded = microdosimetryMCU.loadMCU_class("runs/dataset01")   # exact round-trip
```

`loadMCU_class` restores the object bit-for-bit; `loadMCU_run` reads the CSV back onto an existing instance
and populates only `yFD`/`ntrials_total`, which is enough for `getCoverageInterval` and `getPartials`. Prefer
the CSV for archiving or sharing — a pickle is only loadable by a compatible version of the package, and
unpickling executes code, so never load one from an untrusted source.

For very large `M`, use the cycle-based variant, which keeps only one cycle in memory at a time:

```python
from udos_MCunc import microdosimetryMCU_long

mcu = microdosimetryMCU_long(y, N, dy, issim=False, number_of_trials=1e7,
                             ntrials_cycle=1e5, seed=12345, lin_method='single')
mcu.runMC(a=a, m=m, q=q, k=k, dss=dss, um=um, uq=uq, uk=uk)
```

Note that this variant aggregates **only `yF` and `yD`** over the cycles: `uf` and `ud` left on the object after
the run refer to the last cycle only. Keep the default `use_cum=False` (see *Known limitations*).

> **Both NPU classes keep every trial in one `(M, 2)` array, `yFD`** — column 0 is `yF`, column 1 is `yD`.
> A finished `microdosimetryMCU_long` run is indistinguishable from a finished `microdosimetryMCU` one: the
> per-cycle buffer is accumulated into `yFDcum` during the run, and `yFD` is rebound to the whole result at
> the end.

To spread the trials over several CPU cores instead, see
*Running the NPU on several cores*.

### 7. Validating the GUM framework against the NPU

This is the comparison the publication is built on (manuscript, section 2.3; JCGM 101:2008, 8). Use `validate_main`, which does
all of it and prints the verdict:

```python
from gum_validation import validate_main

results = validate_main(mcu, gum, p='all', refName='dataset01')
```

It needs two objects that already hold their results (`gum.calculate(...)` and `mcu.runMC(...)` done, or the
NPU reloaded with `loadMCU_class`). `p='all'` loops over every coverage probability of the GUM Annex G table;
`saveFlag=True` *also* writes `<refName>_ValidationResults.csv`. The returned frame has one row per coverage
probability, with columns `CoverageProbability`, `n_dig_yF`, `n_dig_yD`.

**There is no tolerance argument.** Rather than fix `delta` up front and return pass/fail, `validate_main`
inverts the comparison and reports the largest `n_dig` that still validates, so one run answers the question
for every tolerance at once instead of being re-run per candidate `delta`.

What it computes, for each quantity and each coverage probability:

```python
# 1. GUM expanded uncertainty, assuming the output quantity is normally
#    distributed. p and k_p are read off the SAME row of the Annex G table.
p, k_p = 0.95, 1.960
U = k_p * gum.uyF

# 2. NPU probabilistically symmetric coverage interval for the SAME p
yFlow, yFhigh, _, _ = mcu.getCoverageInterval(p, symmetric_interval=True)

# 3. d_low and d_high: the deviations between the interval extremes of the two
#    methods (manuscript, section 2.3)
d_low  = abs(gum.yF - U - yFlow)
d_high = abs(gum.yF + U - yFhigh)

# 4. the numerical tolerance that those deviations just satisfy. JCGM 101:2008
#    clauses 3.20 and 7.9.2 write the standard uncertainty as u(y) = U x 10^m,
#    with U an n_dig-digit integer, and set delta = 10^m / 2. Inverting it:
#        delta > d_max  ->  10^m / 2 > d_max  ->  m > log10(2 d_max)
d_max = max(d_low, d_high)
m     = np.ceil(np.log10(2 * d_max))

# 5. the significant digits of u(y) that this leaves, clamped at 0
n_dig = max(int(np.floor(np.log10(gum.uyF)) - m) + 1, 0)
```

The GUM framework is validated at `n_dig` significant digits of `u(y)`; `n_dig = 0` means it does not validate
at any significant digit (the pass/fail form of the same comparison).

Two details of that arithmetic are worth stating, because both are easy to get wrong:

* **the digits are counted on `u(y)`, not on `y`.** JCGM 101 clause 8.2 defines the tolerance against the
  standard uncertainty. Counting on `y` instead inflates every count by `log10(y/u(y))` digits — 3 rather
  than 2 in the example below — and, worse, inflates it *unevenly*: simulations have a far smaller `u/y` than
  experiments, so a table mixing the two would not be comparable.
* **the digit count is done with exponents, not by counting characters.** `len(str(round(u / 10**m)))` gains a
  spurious digit whenever the leading mantissa of `u` exceeds 9.5 and `round` carries it across a power of ten
  — about 0.5 % of cases, always exactly one digit too many. The `floor(log10(...))` form above is exact.

Three degenerate inputs are currently **unguarded**: `d_max == 0` (the two intervals agreeing to the last bit)
and `u(y) == 0` (a spectrum with a single non-empty bin) both make a `log10` infinite and the `int()` cast
raise `OverflowError`; and there is no cap, so a freak `d_max` of `1e-12` is reported as `n_dig = 11`.

> **Be careful with the coverage factor if you roll your own comparison — the test is far more sensitive to
> it than you might expect.** `validate_main` already protects you; this matters when you bypass it.
>
> The criterion compares an interval built as `y ± k·u(y)` against an NPU interval evaluated at a coverage
> probability `p`, so `k` must be the normal quantile for *that* `p`. Any mismatch `Δk` shifts **both**
> `d_low` and `d_high` by `|Δk|·u(y)` — a systematic offset that says nothing about whether the framework
> actually works, but that the test cannot distinguish from a genuine failure.
>
> What makes this sharper than usual is that `delta` is normally much smaller than `u(y)`, so the tolerance on
> `k` is only about `|Δk| < delta / u(y)` — i.e. **`k` to roughly three decimal places**. The habitual
> shortcut of `k = 2` for "95 %" is really the 95.45 % factor (`Δk = 0.040`): it would add eight to twelve
> times `delta`, enough to fail the test on its own. The tolerance also tightens as `u(y)` grows, so the
> quantity with the *largest* uncertainty is the one that constrains `k` hardest.
>
> **`gum_validation.py` removes this failure mode by construction.** `p` and `k` are read off the same row of
> the GUM Annex G table, so they cannot be mismatched, and a `p` that is not in the table is refused rather
> than silently paired with the wrong factor. The admissible pairs are:
>
> | `p` | 0.6827 | 0.90 | 0.95 | 0.9545 | 0.99 | 0.9973 |
> |---|---|---|---|---|---|---|
> | `k` | 1.0 | 1.645 | 1.960 | 2.0 | 2.576 | 3.0 |
>
> Each agrees with the exact normal quantile to better than `2e-4`, comfortably inside the tolerance above.
> Note that `k = 2` *is* admissible here — paired with its true probability, `p = 0.9545`, rather than with
> 0.95.
>
> If you do write your own comparison, either take a pair from this table or compute the factor as
> `scipy.stats.norm.ppf((1+p)/2)`.

Worked example on a **synthetic** single-linearisation spectrum, illustrating the procedure rather than the
framework's performance on real data. Reproducible as written:

```python
nb = 60
a  = np.linspace(10.0, 1800.0, nb)       # pulse amplitude (channels)
m, q, k         = 0.152, 1.8, 0.93
dss, um, uq, uk = 1.0, 0.0021, 0.35, 0.047
y  = k * (m * a + q)
dy = np.gradient(y)
N  = np.round(2.5e5 * np.exp(-y / 30.0) + 15.0)
# ... then calculate() and runMC(M = 2e5, seed = 12345) with these inputs
```

| | GUM-UF | NPU |
|---|---|---|
| `yF` | 30.9984 ± 1.6507 | 30.9996 ± 1.6503 |
| `yD` | 59.8268 ± 3.1347 | 59.8331 ± 3.1331 |

The standard uncertainties agree to **0.03 %** on `yF` and **0.05 %** on `yD`. Applying the criterion:

| p | `k` | `yF` `d_low` / `d_high` | `n_dig_yF` | `yD` `d_low` / `d_high` | `n_dig_yD` |
|---|---|---|---|---|---|
| 0.6827 | 1.0 | 0.0052 / 0.0002 | 2 | 0.0000 / 0.0023 | 3 |
| 0.95 | 1.960 | 0.0328 / 0.0247 | 2 | 0.0396 / 0.0412 | 2 |
| 0.9973 | 3.0 | 0.0900 / 0.0672 | 1 | 0.1862 / 0.1295 | 1 |

So the framework validates to two significant digits of `u(y)` at `p ≤ 0.95` and one at `p = 0.9973`. (Counted
on `y` instead of `u(y)` the same numbers would read 3, 3, 2 and 4, 3, 2 — one digit more throughout, which is
why the two conventions must not be mixed in one table.)

**A low `n_dig` is not by itself evidence of a wrong coefficient.** There are two quite different reasons the
digits run out, and they are worth separating before concluding anything.

* **Monte Carlo noise sets a ceiling.** The deviations above grow with `p` partly because the interval
  endpoints sit further into the tails, where a finite sample resolves them less well. The standard error of
  a quantile estimate scales with `u(y)`, so the trials needed to resolve an endpoint to within `delta` go as
  `(u(y)/delta)²` — about 7 times more at `p = 0.95` than at `p = 0.68`, and 60 times more at `p = 0.997`.
  No amount of agreement between the two methods beats that ceiling.

  The documented way to quantify it is the **stabilisation test of JCGM 101:2008 clause 7.9**: *"a numerical
  result is deemed to have stabilized if twice the standard deviation associated with it is less than the
  numerical tolerance"*. **This check is not implemented yet** — see *Known limitations*.

  As a rule of thumb, at `M = 2e8` the ceiling is 4–6 digits for any plausible `u(y)/y`, so a reported
  `n_dig` of 1 or 2 from a full run is *not* noise-limited.

* **Above that ceiling, the limit is the normality assumption.** `y ± k·u(y)` is symmetric by construction,
  while the NPU distribution need not be. The leading correction to a quantile of a slightly skewed
  distribution is the Cornish–Fisher term, so the endpoint gap grows as

  ```
  d  ≈  (|γ| / 6) · |k² − 1| · u(y)
  ```

  with `γ` the skewness of the output quantity. Note that this **vanishes at `k = 1`, i.e. exactly at
  `p = 0.6827`**, and then grows as `k²`. A quantity that validates well at `p = 0.6827` and loses a digit at
  every higher `p` is therefore showing skewness, not a coefficient error — and that is a textbook GUM-UF
  limitation (JCGM 100 §5.1.2, G.6.6), which is precisely what Supplement 1 exists to detect.

  `yD` is the usual culprit: it is dominated by a handful of sparse high-`y` bins whose low Poisson counts are
  themselves strongly skewed (`γ = 1/√N`).

* **Where the variance comes from matters too.** Experimental spectra are harder to validate than simulated
  ones for a purely statistical reason: when a calibration input such as `k` carries 90–99 % of the variance,
  `u(y)` is large in absolute terms, and the `(u(y)/delta)²` above can demand one to two orders of magnitude
  more trials than a simulated spectrum of the same spectral shape. That is a property of the test, not a
  defect of the framework.

To watch the endpoints settle, call `plot_functions.plotConvergence(mca, gum, p, refName)` on the same
two objects, or use `getPartials` directly. Note that a checkpoint cannot resolve a symmetric interval at all
below `2/(1-p)` trials — 741 at `p = 0.9973` — and those points come back as `NaN`. A per-checkpoint increment
is a convergence *diagnostic*, not the clause 7.9 stabilisation test described above: consecutive checkpoints
are nested prefixes of one sample and so are strongly correlated, whereas clause 7.9 needs independent
sequences.

## API summary

### `udos.fmicrodosimetry(y, N, dy)`

The measurement model. Everything is computed in `__init__`.

| Attribute | Meaning |
|---|---|
| `ay`, `aN`, `ady` | the inputs `y`, `N`, `dy` |
| `af`, `ad` | frequency `f(y)` and dose `d(y)` distributions |
| `aydy` | `y*d(y)`, the ordinate of the conventional semi-log microdosimetric plot |
| `yF`, `yD` | frequency- and dose-mean lineal energy |

Naming convention used across the package: `a` prefix = 1-D array (one element per bin), `m` prefix = bin×bin
matrix, `c` prefix = sensitivity coefficient, `u` prefix = standard uncertainty; suffix `i` = coefficient with
respect to the quantity of the *same* bin, suffix `k` = with respect to the *other* bins.

### `udos_gumuf.microdosimetryGUMUF(y, N, dy, issim, lin_method='single', verbose=0)`

`calculate` and `getContributions` are bound at construction time:

| `issim` | `lin_method` | `calculate` signature |
|---|---|---|
| `True` | (ignored) | `calculate()` |
| `False` | `'single'` | `calculate(a, m, q, k, dss, um, uq, uk, mcl=None, umcl=None)` |
| `False` | `'double'` | `calculate(a, m, q, mB, aT, k, dss, um, uq, umB, uk, mcl=None, umcl=None)` |
| `False` | `'quadratic'` | `calculate(a, k0, k1, k2, dss, uk0, uk1, uk2)` |

`mcl`/`umcl` (mean chord/path length and its standard uncertainty) are optional and default to `None`, in
which case nothing about the calculation changes. Pass them **only** for a calibration carried out in
deposited energy — see [Input quantities](#input-quantities).

Results: `uf`, `ud` (arrays), `uyF`, `uyD` (scalars), plus `uN = sqrt(N)`. Also `nuyF`, `nuyD` — the effective
degrees of freedom — but those are **under development and not ready for use**; see *Known limitations*.

`lin_method` is only consulted when `issim=False`; leave it at the default for a simulated spectrum.

### `udos_MCunc.microdosimetryMCU(y, N, dy, issim, number_of_trials, seed=None, lin_method='single')`

| Method | Purpose |
|---|---|
| `runMC(...)` | run the trials; same arguments as the matching `calculate`, plus `printProg` |
| `getCoverageInterval(p, symmetric_interval=True)` | `(yFlow, yFhigh, yDlow, yDhigh)` for coverage probability `p`; `False` gives the shortest interval instead of the probabilistically symmetric one |
| `getPartials(p, symmetric_interval=True)` | convergence study: result vs. number of trials, at the checkpoints in `xpartials`. Endpoints are `NaN` at checkpoints too short to resolve the quantile |
| `saveMCU(path, save_csv=False)` | save the run — pickle of the whole object, or `yF`/`yD` trials as CSV |
| `loadMCU_class(path)` | *classmethod*; rebuild a complete instance from a pickle (exact round-trip) |
| `loadMCU_run(path)` | read a CSV back onto an existing instance (`yFD`, `ntrials_total` only) |

Results: `yF`, `uyF`, `yD`, `uyD`, `af`, `uf`, `ad`, `ud`, `aydy`, `uydy`, and the per-trial samples in
`yFD`, shape `(M, 2)` — column 0 `yF`, column 1 `yD`. `getCoverageInterval` also caches the two cumulative
distributions as `GyF`/`GyD` on first use, via `calculateCumulatives()`, so asking for several coverage
probabilities sorts each sample once rather than once per probability.

### `gum_validation.validate_main(mca, gum, p='all', refName='', saveFlag=False)`

Compares an NPU run (`mca`) against a GUM-UF result (`gum`) that both already hold their results; runs
neither engine. `p` must be `'all'` or one row of the Annex G table. Prints the report, and with
`saveFlag=True` also writes `<refName>_ValidationResults.csv`.

Returns a `pandas.DataFrame` with columns `['CoverageProbability', 'n_dig_yF', 'n_dig_yD']`, one row per
coverage probability: the largest number of significant digits of `u(yF)` / `u(yD)` at which the framework
still validates, `0` meaning it validates at none. There is **no tolerance argument** — see
[§7](#7-validating-the-gum-framework-against-the-npu).

### `plot_functions.plotConvergence(mca, gum, p='all', refName='')`

The convergence diagnostics for the same two objects; runs neither engine and validates nothing. `p='all'`
produces **13 figures**: one shared `<refName>_deltaConvergence` carrying `d_low`/`d_high` against the number
of trials for every coverage probability, plus `<refName>_yfConvergence_<p>` and `_ydConvergence_<p>` per
probability holding the relative increment between consecutive checkpoints. Calls `plt.show()` itself, so it
blocks. Returns `None`.

> In `_deltaConvergence`, **line style** says which deviation (solid `yF` low, dashed `yF` high, dotted `yD`
> low, dash-dotted `yD` high) and **colour** says which coverage probability, in Annex G table order. Only the
> first probability's curves are labelled, so with `p='all'` the figure holds 24 curves against 4 legend
> entries, and there is no key mapping colour to `p`. Both axes are logarithmic, so a deviation of exactly
> zero is dropped rather than drawn and reads as a gap in the curve.

### `plot_functions.plotContribPies(gum_list, datasets_names, Y)`

One two-ring polar chart per dataset, showing where the combined variance of `Y` (`'yF'` or `'yD'`) comes
from. Takes **finished GUM-UF objects and matching labels** — a single object and a single string are accepted
and wrapped internally — and reads each budget with `getContributions()`. Does not call `plt.show()`.

> The rings are **not** a hierarchy: the outer is the whole budget, the inner the same categories with the
> largest dropped and rescaled to a full turn, each in the light twin of its outer colour. The legend labels
> the outer ring. The inner ring is a zoom, because one quantity routinely takes 90 % or more of the variance.

### `plot_functions.plotSensitivityCoeffHist(gum_list, datasets_names)`

Grouped bar chart comparing the sensitivity coefficients across datasets — one group per input quantity, one
bar per dataset. Creates **four** figures: `yF_sc_linear`, `yF_sc_log`, `yD_sc_linear`, `yD_sc_log`. Both
scales are produced because the coefficients span decades, so a linear axis hides the small ones while a
logarithmic one drops any that are exactly zero. Does not call `plt.show()`.

> Coefficients are plotted as **absolute values** — several are genuinely negative and a shared axis cannot
> show a sign. The row order adapts to the models present in `gum_list`, so `mB` appears only if a double
> linearisation is among them, and `k0`/`k1`/`k2` only if a quadratic calibration is.

Both budget routines print a warning and draw **nothing** if any object has not had `calculate()` run, or is a
simulation (`lin_method == 'NA/simulation'`), whose only input quantity is the count yield. The check runs
over the whole list first, so one bad entry suppresses all the figures rather than half of them.

## Known limitations

Everything in this section is **known**, and each item is also flagged inline in the source.

### Not implemented yet — do not use

* **`u(y*d(y))`** — `uydy` in `udos_gumuf`. Every builder calls the `TBI` placeholder, which prints
  `"... - TO BE IMPLEMENTED"` and returns `None`. The attribute exists but is always `None`. The NPU
  (`udos_MCunc`) *does* compute it, so it is available there.
* **Multi-gain propagation** — removed from the code and parked. A merged multi-gain spectrum needs the
  per-gain coefficients treated as separate input quantities, and the merging weights carry an uncertainty
  of their own; neither is handled here. Development notes exist but are not part of this release.
* **`genericMC.MCcalculation.xUserFun`** — a generator for a user-supplied pdf; commented-out stub. Only
  Poisson, Gaussian and rectangular pdfs are available, which covers the uncertainty budget of the paper
  (table 3) but not triangular / U-shaped / trapezoidal inputs.
* **Effective degrees of freedom** — removed from the code and parked. `fuyFD_*` still return
  `(u, nueff)` and the class still carries `nuyF`/`nuyD`, so the plumbing survives, but `nueff` is always
  `0` — not a plausible value for any real budget, so code that tries to use it fails loudly. Development notes, with the derivation, exist but are not part of this release.
* **The JCGM 101 clause 7.9 stabilisation check** — not implemented. This is the documented way to quantify
  how much of a low `n_dig` is Monte Carlo noise rather than a real GUM-UF/NPU discrepancy.
### Memory is not released immediately — call `gc.collect()` in a loop

A finished engine object holds its trial arrays, which at large `M` is a lot: roughly 92 MiB at `M = 2e6`
and 8.9 GiB at `M = 2e8`, per object. Those objects contain an internal reference cycle, so dropping the last
name that refers to one is not enough to free it — CPython's reference counting cannot reclaim a cycle, and
the cyclic collector is triggered by object *counts* rather than bytes, so an object that is enormous in
bytes and tiny in object count can be held for a very long time. `del obj` does **not** help: it drops your
reference, not the object's reference to itself.

In a one-shot script this does not matter. **If you loop over several datasets, call `gc.collect()` at the
end of each iteration**, after dropping the engine objects:

```python
for spectrum in spectra:
    mca = microdosimetryMCU(...); mca.runMC(...)
    gum = microdosimetryGUMUF(...); gum.calculate(...)
    validate_main(mca, gum, ...)
    del mca, gum
    gc.collect()                 # without this, memory grows by ~92 MiB per iteration at M = 2e6
```

### Multi-core NPU — no `u(f)` / `u(d)`

A multi-core run can aggregate only the `yF` and `yD` trial samples across workers, so the resulting object
has `yFD`, `yF`, `uyF`, `yD`, `uyD` and nothing else. The distribution-level results (`af`, `ad`,
`aydy`, `uf`, `ud`, `uydy`) are computed inside each worker on its own chunk and are **deliberately deleted**
rather than left on the object: `af`/`ad`/`aydy` would otherwise survive from the constructor as the
*deterministic model* values, which look plausible but are not Monte Carlo results. Use a single-core run
when you need `u(f)` or `u(d)`. The same limitation applies to `microdosimetryMCU_long` on its own.

### Minor notes

* `fCoverageInterval` works in probabilities rather than in ranks, so it is correct for **any** sample length
  rather than only for the one the class was built with. `getPartials` passes prefixes and
  `microdosimetryMCU_long` passes a whole multi-cycle run, so this matters: the partial coverage intervals
  from `getPartials` are **exact for their own prefix**, not merely indicative.
* **The `n_dig` inversion in `validate_main` has three unguarded degenerate inputs.** `d_max == 0` (the two
  intervals agreeing to the last bit) and `u(y) == 0` (a spectrum with a single non-empty bin) both make a
  `log10` infinite and the `int()` cast raise `OverflowError`; and there is no cap, so a freak `d_max` of
  `1e-12` is reported as `n_dig = 11`. None of these arises on real data, which is why they are listed here
  rather than fixed.
* **`plotContribPies` supports at most ten input quantities.** It pairs each category's dark `tab20` colour
  with its light twin, and `tab20` holds ten such pairs; beyond that the indices run past the end of the map
  and several categories silently share the last colour. The current models need at most six rows, so this is
  a limit to remember when adding a model rather than a present defect.
* Neither engine handles **mutually dependent input quantities** through the full LPU with covariance terms
  (manuscript, appendix B eq. (26); JCGM 100:2008, 5.2.2). The model is deliberately formulated in terms of uncorrelated inputs (`a_i`, `m`,
  `q`, `mB`, `k`, `N_i`) so that the independent-inputs form suffices; if you extend the model, check that this
  still holds.

---

## Contributing / extending

A few things worth knowing before modifying the code:

* **Keep the two engines on the same model.** Both inherit from `udos.fmicrodosimetry`; if you change a
  measurement function, change it there so that the GUM/NPU comparison stays meaningful.
* **Sensitivity coefficients are derived analytically**, not numerically. If you add an output quantity, derive
  its coefficients (manuscript, eq. (8); JCGM 100:2008, 5.1.2) and add them as a `c*` method next to the existing ones, following the
  naming convention above. A cheap correctness check is to perturb one input quantity numerically and compare
  the resulting change in the output against `c_i * delta_x_i`.
* **Re-validate after any change** by re-running the GUM/NPU comparison of §7 on a representative spectrum: the
  NPU makes no approximation, so a disagreement beyond the numerical tolerance points at a wrong coefficient.
* `fmicrodosimetry` computes everything in `__init__` and is effectively immutable afterwards — the NPU relies
  on this, creating one instance per trial.

---

## Licence

**BSD 3-Clause** — see [`LICENSE`](LICENSE).

In short: you may use, modify and redistribute this code freely, including in
commercial and closed-source products, provided you keep the copyright notice and the licence text with it.
There is no warranty.

The third clause is worth spelling out, because it is narrower than it first looks. It says the author's name
may not be used **to endorse or promote** a derived product without written permission. It does *not* restrict
describing where your code came from:

* **Fine** — "implements the GUM-based microdosimetry framework of Parisi & Schettino", "includes code from
  `microdosimetry_uncertainty-GUMframework` (BSD-3-Clause)", citing the paper in your documentation. Clause 1
  in fact *requires* the copyright notice to travel with the code.
* **Not fine** — "endorsed by", "approved by", "developed in partnership with", or using the author's name in
  a product name or marketing headline in a way that implies he vouched for your product.

The licence governs reuse of the code. If you use it in published work, please also **cite the paper** — see
[Citing this work](#citing-this-work).

---

## Contact

**Gabriele Parisi** — g.parisi3004@gmail.com — ORCID [0000-0001-5777-1269](https://orcid.org/0000-0001-5777-1269)

Bug reports and improvements are best raised on the repository's issue tracker, which keeps them with the
code; the address above is for correspondence about the method or the paper. It is a personal address
deliberately — it does not change with affiliation, and it is the one given as corresponding author on the
publication.
