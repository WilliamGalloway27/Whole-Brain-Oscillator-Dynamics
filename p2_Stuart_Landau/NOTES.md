# Project 2 — The Stuart-Landau oscillator and the supercritical Hopf bifurcation

## Why this model and not another

A Kuramoto oscillator has only a phase. Real oscillators also have an amplitude,
and amplitude can do something a phase cannot: collapse to zero. An oscillation
can stop existing.

The Stuart-Landau equation is the **normal form** of the supercritical Hopf
bifurcation — the simplest system in which an oscillation is born. Any smooth
dynamical system passing through a supercritical Hopf looks like this near the
transition, after a change of variables. It is not one model among many; it is
the canonical one, which is why whole-brain modelling keeps arriving at it.

## The equation

    dz/dt = (a + iw) z - |z|^2 z ,        z in C

`a` is the bifurcation parameter, `w` the intrinsic angular frequency. Writing
z = x + iy:

    dx/dt = (a - x^2 - y^2) x - w y
    dy/dt = (a - x^2 - y^2) y + w x

## Polar form: the structural fact that makes everything work

Put z = r e^{i@}:

    dr/dt = (a - r^2) r
    d@/dt = w

**Radius and phase decouple completely.** The phase winds at constant rate w no
matter what the amplitude is doing, and all the interesting behaviour lives in a
single scalar equation. This is why the model is analytically tractable, and it
is the property that survives into the network case in a usable form.

## The bifurcation

    dr/dt = a r - r^3 = r (a - r^2)

Fixed points: r = 0 always, plus r = sqrt(a) when a > 0.
Stability from d/dr [a r - r^3] = a - 3 r^2:

| point | eigenvalue | stable when |
|---|---|---|
| r = 0 | a | a < 0 |
| r = sqrt(a) | -2a | a > 0 |

At a = 0 the origin loses stability and a stable limit cycle of radius sqrt(a)
appears. That is a supercritical Hopf bifurcation.

**The sqrt(a) is universal.** Amplitude proportional to the square root of the
distance past the bifurcation holds for every supercritical Hopf, not just this
equation. If you ever measure an amplitude growing like sqrt of a control
parameter, this is what you are looking at.

## The radial equation has an exact solution

Substitute u = r^2. Then du/dt = 2r dr/dt = 2r(ar - r^3) = 2au - 2u^2 — the
logistic equation. So

    u(t) = a u0 e^{2at} / (a + u0 (e^{2at} - 1))

    r(t) = sqrt( a r0^2 e^{2at} / (a + r0^2 (e^{2at} - 1)) )

Check it: at t = 0 this gives r0. For a > 0 and large t it tends to sqrt(a). For
a < 0 it tends to 0. At exactly a = 0 take the limit: r(t) = r0 / sqrt(1 + 2 r0^2 t),
a power law rather than an exponential — critical slowing down made explicit.

This is a **stronger test than project 1 had**. There the analytic result was a
single steady-state number per coupling strength. Here you can check the
integrator against the entire trajectory, at every timestep, for any starting
amplitude.

Near r = 0 with a < 0, linearising gives dr/dt ~ a r, so r(t) ~ r0 e^{at}:
exponential decay at rate |a|. Another independent check.

**One wrinkle worth noticing.** The formula above overflows for a > 0 and large
t, because e^{2at} runs away even though the ratio does not. `radius_analytic`
divides top and bottom by e^{2at} when a > 0 and uses the direct form when
a < 0. An exact formula can still be the wrong thing to evaluate.

## The regime the brain model actually uses

This matters more than anything above. The target paper sets a_j = **-0.02** —
*below* the bifurcation. There is no limit cycle anywhere in that model. Every
node sits at a stable fixed point and would be silent if left alone. What keeps
it alive is noise.

    dz = [(a + iw) z - |z|^2 z] dt + sigma dW

For a < 0 and small sigma, |z| stays small, the cubic term is negligible, and the
system linearises to a complex Ornstein-Uhlenbeck process:

    dz ~ (a + iw) z dt + sigma dW

Two exact consequences follow, and both are load-bearing later.

### Stationary variance

With X = (x, y), the Jacobian at the origin is

    J = [[a, -w],
         [w,  a]]

and the stationary covariance K solves the **Lyapunov equation**

    J K + K J^T + sigma^2 I = 0

Because J + J^T = 2a I, try K = k I:  2 a k + sigma^2 = 0, so

    K = (sigma^2 / (2 |a|)) I

Variance per component is sigma^2 / (2|a|) — **independent of w**, and diverging
as a approaches 0 from below. That divergence is what "operating close to the
bifurcation" buys you: large fluctuations from small noise.

### Power spectrum

The same linear system gives a Lorentzian spectrum centred at w with half-width
|a|. This is why w can be read off the peak frequency of an empirical BOLD
signal, as the paper does, and why a controls how sharp that peak is.

## Why this is really a project about project 4

The Lyapunov equation above **is the entire method of the target paper, at N = 1**.
In project 4 the same equation is solved for a 2M x 2M Jacobian assembled from a
connectome, and the stationary covariance becomes the model's functional
connectivity. Nothing conceptual is added there — only size.

So the point of this project is not the pretty limit cycle. It is to solve that
equation by hand for one oscillator, and confirm the answer three ways: the
closed form above, a stochastic simulation, and scipy's numerical solver. If
those three agree at N = 1, project 4 is bookkeeping.

## Numerics: one new requirement

**RK4 is for ODEs and does not transfer to SDEs.** In a stochastic equation the
noise accumulates as sqrt(dt), not dt, so the Taylor expansion that RK4 is built
on does not apply; using it with noise gives a plausible-looking trajectory with
the wrong statistics. Use Euler-Maruyama:

    X_{n+1} = X_n + f(X_n) dt + sigma sqrt(dt) * xi ,    xi ~ N(0, 1) per component

Note the sqrt(dt). It is only order 1/2 in the strong sense, so smaller timesteps
are needed than intuition suggests — check convergence rather than assuming.

Use RK4 for the deterministic runs and Euler-Maruyama for the noisy ones. Do not
mix them up.

---

# Two exact results that were not in the first draft of these notes

Everything above this line was written before any code ran. The two sections
below came out of validating the test suite, and both change what project 4
has to worry about. They are the reason this project is worth more than a
pretty bifurcation diagram.

## 1. What Euler-Maruyama actually simulates

An earlier draft of the test suite asserted that the measured stationary
variance is independent of w, comparing w = 0.5 against w = 10.0 at a = -1,
sigma = 0.1, dt = 0.005. It failed by 33%: 0.004981 against 0.006722.

The equation really is w-independent. **The scheme is not.** For the linearised
drift the Euler-Maruyama step is exactly

    z_{n+1} = z_n (1 + (a + iw) dt) + sigma sqrt(dt) (xi1 + i xi2)

Take |.|^2, demand stationarity, and use E|xi1 + i xi2|^2 = 2:

    E|z|^2 = A E|z|^2 + 2 sigma^2 dt ,    A = |1 + (a + iw) dt|^2
                                            = 1 + 2a dt + (a^2 + w^2) dt^2

so the per-component variance the simulation converges to is

    sigma^2 dt / (1 - A)                             [EXACT for the EM map]

Three things follow.

* **Relative bias** over the continuum answer is approximately
  `(a^2 + w^2) dt / (2|a|)`. At a = -1, w = 10, dt = 0.005 that is 25% to first
  order and 34% exactly — which is the failure above, to within sampling error.
* **Stability limit:** the scheme needs A < 1, i.e. `dt < 2|a| / (a^2 + w^2)`.
  Past that it diverges exponentially.
* **w enters the error but not the answer.** A measured frequency dependence of
  the variance is an artefact of dt. It is a convincing artefact: it is smooth,
  reproducible, and scales sensibly.

The fix was not a looser tolerance. It was to put the exact expression in
`stationary_variance_euler_maruyama` and test against *that*, which is a tighter
test than the original and a correct one. Confirmed in `run_noise.py` panel (c):

| dt | measured, w=1 | exact, w=1 | measured, w=4 | exact, w=4 |
|---|---|---|---|---|
| 0.04 | +3.8% | +4.2% | +52.6% | +51.5% |
| 0.02 | +1.5% | +2.0% | +20.2% | +20.5% |
| 0.01 | +0.9% | +1.0% | +10.3% | +9.3% |
| 0.005 | -0.1% | +0.5% | +4.6% | +4.4% |

**The transferable lesson, which is the same one as project 1:** when numerics
and theory disagree, the first question is whether you are comparing against the
right theory. Here the honest comparison was not "simulation vs equation" but
"simulation vs the thing the simulation is actually solving".

## 2. The full nonlinear system is also exactly solvable

Drop nothing, and write the (x, y) drift as

    b = -grad V + w (-y, x) ,       V(r) = -a r^2 / 2 + r^4 / 4

The rotational piece is divergence-free *and* everywhere orthogonal to grad V,
so it slides probability along contours of V without changing the density. The
stationary distribution is therefore exactly Boltzmann:

    p(x, y) ~ exp(-2 V(r) / sigma^2)

and in terms of u = |z|^2,

    p(u) ~ exp( (a u - u^2 / 2) / sigma^2 )

E[u] is then a one-dimensional quadrature — exact for any a, any sigma, above or
below the bifurcation. That is `stationary_variance_nonlinear`, and it is a much
stronger test target than the linearised sigma^2/(2|a|).

Note the stationary density **does not contain w at all** — not just to leading
order. Frequency cannot touch the amplitude statistics of one uncoupled
oscillator. The decoupling of r and @ in the polar form is doing all the work.

### The validity condition for the linear noise approximation

The ratio of the exact variance to the linearised one depends on **one
dimensionless number**:

    epsilon = sigma^2 / a^2

| epsilon | exact / linearised |
|---|---|
| 0.0025 | 0.995 |
| 0.01 | 0.981 |
| 0.04 | 0.933 |
| 0.25 | 0.746 |
| 1.0 | 0.525 |

5% error at **epsilon ≈ 0.028**. Verified against simulation in
`run_lna_validity.py`, which also confirms the collapse onto a single curve: a
= -1, sigma = 0.3 and a = -0.5, sigma = 0.15 give the same answer.

## What both of these mean for project 4

The paper's whole numerical method is a linear noise approximation: assemble J,
solve a Lyapunov equation, read FC off the covariance. So the condition above is
not a footnote, it is the validity condition of the method being replicated.

**Taken naively**, at a = -0.02 the single-oscillator bound says sigma must be
below **0.0034** for 5% accuracy. That is small, and if the paper uses a noise
amplitude near 0.02 the single-oscillator LNA would be wrong by a factor of two.

**Do not conclude from this that the paper is wrong.** In the network model the
Jacobian's diagonal block is `diag(a - S) + C`, where S is the row sum of the
coupling. The effective decay rate at node i is not |a| = 0.02 but |a - S_i|,
which is larger — possibly much larger — so the approximation is correspondingly
safer, and epsilon = sigma^2 / (a - S_i)^2 is the quantity to evaluate. **That
evaluation is a project 4 task and it is cheap: one number per node, computed
straight from the connectome and G.** Do it before trusting any fitted G.

Two concrete things to carry forward:

1. **Compute epsilon per node in project 4 and report its distribution.** If it
   is small everywhere, say so and move on with confidence. If it is not small
   for some nodes, that is a finding about the method, not a bug in the code.
2. **If you validate the Lyapunov FC against a stochastic simulation** — which
   the plan calls for — the timestep requirement bites. The paper's frequencies
   are 0.008–0.08 Hz, i.e. w = 0.05–0.50 rad/s. At a = -0.02 with no coupling,
   stability needs dt < 0.16 s and 1% bias needs **dt < 0.0016 s**: roughly
   760,000 steps for a 1200 s run, times M = N x n oscillators. Coupling raises
   the effective |a| and relaxes this a lot, which is worth checking rather than
   assuming in either direction. Either way, this is a large part of why the
   paper solves a Lyapunov equation instead of integrating.

## A blind spot this project cannot cover

At N = 1 the Lyapunov solution is isotropic, K = k I, so the equation only ever
sees `J + J^T = 2a I`. Passing `J^T` instead of `J` therefore returns **exactly
the same answer**. This was found by mutation testing: transposing J leaves all
43 tests passing, and no test at N = 1 could do better, because the error is
mathematically invisible here rather than merely missed.

It stops being invisible in project 4. There `Jxy = -Jyx = diag(w)` is
antisymmetric, so `J + J^T` loses it; on a small trial Jacobian, transposing
changed the covariance by 5%. `test_lyapunov_solver_convention_is_pinned_on_an_asymmetric_example`
pins scipy's convention on a 2x2 case with a hand-computable answer instead.

**Write down, before project 4 starts, how the assembled J will be checked.**
Candidates: compare against a short direct stochastic simulation on a small
network; check `J K + K J^T + Q = 0` residual directly; check that the covariance
is symmetric positive definite; and verify the N = 1 limit by zeroing C.

---

## Success criteria

- [ ] r(t) matches the exact logistic solution across a whole trajectory, for a > 0 and a < 0
- [ ] the a = 0 power law is reproduced too (the case where linearisation says nothing)
- [ ] RK4 converges at fourth order: halving dt cuts the error by ~16
- [ ] limit-cycle radius equals sqrt(a) across a range of a
- [ ] period equals 2*pi/w, independent of a
- [ ] decay rate equals |a| for a < 0 near the origin
- [ ] running K oscillators as an array gives exactly what running them singly gives
- [ ] Jacobian matches a finite difference of the full vector field at the origin
- [ ] scipy's Lyapunov solver reproduces sigma^2/(2|a|) to machine precision
- [ ] Euler-Maruyama stationary variance matches the **exact discrete-map** formula
- [ ] the apparent w-dependence of that variance shrinks with dt as predicted
- [ ] at larger sigma the variance matches the **exact nonlinear** density, not the linearised value

All twelve are encoded in `test_stuart_landau.py` (43 tests). Passing them is the
success criterion. A plot that looks plausible is not.

## Reference numbers from a correct implementation

Use these to check yourself; they come from a validated reference, not from the
code you are about to write.

| quantity | value |
|---|---|
| max radius error vs closed form, dt = 0.005, t ≤ 25 | < 5e-10 (all four cases) |
| RK4 convergence ratio on halving dt | 16.48, 16.27, 16.14, 16.07 |
| Euler (sigma = 0) convergence ratio | 1.98, 1.99 |
| worst \|measured − sqrt(a)\| for a > 0, bifurcation sweep | 9.0e-05 |
| max \|z\| on the attractor for a < 0 | 2.5e-05 |
| Lyapunov vs closed form | machine precision (rel ~1e-16) |
| 5% LNA error threshold | epsilon = sigma^2/a^2 ≈ 0.028 |
| → at a = -0.02, uncoupled | sigma < 0.0034 |

## Files

| file | what it is |
|---|---|
| `stuart_landau.py` | five functions to implement; five analytic references given |
| `test_stuart_landau.py` | 43 tests, the specification |
| `plotstyle.py` | shared figure style, fixed palette |
| `run_bifurcation.py` | sqrt(a) scaling and phase portraits → `figures/p2_bifurcation.png` |
| `run_trajectory.py` | trajectory vs closed form, error, convergence → `figures/p2_trajectory.png` |
| `run_noise.py` | noise-sustained regime, 1/\|a\| divergence, the dt artefact → `figures/p2_noise.png` |
| `run_lna_validity.py` | when the linear noise approximation is allowed → `figures/p2_lna_validity.png` |
