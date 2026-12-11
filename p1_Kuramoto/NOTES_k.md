# Project 1 — The Kuramoto model: derivations

The maths behind `kuramoto.py`. Results and how to reproduce them are in `README.md`.

## The model

N phase oscillators, each with its own natural frequency, coupled all-to-all:

    dθ_i/dt = ω_i + (K/N) Σ_j sin(θ_j − θ_i)

- θ_i is a phase (an angle), not a position. The state of oscillator i is one number.
- ω_i is its natural frequency, drawn from a distribution g(ω).
- K ≥ 0 is the global coupling strength, the parameter swept.
- The 1/N keeps the coupling term finite as N grows.

The sine coupling pulls each oscillator towards the others: if θ_j is ahead of θ_i,
sin(θ_j − θ_i) > 0 and i speeds up. Spread in ω fights this. The competition between
the two is the whole story.

## The order parameter

Define a complex number by treating each oscillator as a unit vector in the plane and
averaging:

    z = r·e^{iψ} = (1/N) Σ_j e^{iθ_j}

- r ∈ [0, 1] is the **modulus** — how aligned the oscillators are.
  r = 1: all phases identical. r ≈ 0: phases scattered around the circle.
- ψ is the **mean phase** — where the cluster is pointing.

r is the thing we measure. It is the order parameter of a phase transition.

### Finite-size floor

For N incoherent oscillators, phases are effectively random, so z is a sum of N random
unit vectors divided by N — a 2D random walk. Its typical magnitude is ~1/√N, not 0.
So measured r never reaches zero: with N = 1000, r ≈ 0.03 in the incoherent state.
That floor is a finite-size artefact, not partial synchronisation, and its 1/√N
scaling is checked in the test suite.

## The mean-field form is exact here

Expand the coupling sum:

    Σ_j sin(θ_j − θ_i) = Σ_j [sin θ_j cos θ_i − cos θ_j sin θ_i]
                       = cos θ_i Σ_j sin θ_j − sin θ_i Σ_j cos θ_j

and Σ_j sin θ_j = N·r·sin ψ, Σ_j cos θ_j = N·r·cos ψ, so

    (K/N) Σ_j sin(θ_j − θ_i) = K·r·[sin ψ cos θ_i − cos ψ sin θ_i]
                             = K·r·sin(ψ − θ_i)

giving

    dθ_i/dt = ω_i + K·r·sin(ψ − θ_i)

Two things follow.

1. **Numerically.** The naive double sum is O(N²) per timestep. Computing z once and
   using the second form is O(N) — a 2000× saving at N = 2000.

2. **Conceptually, each oscillator is coupled only to the mean field (r, ψ).** For
   all-to-all coupling this is not an approximation — it is algebraically identical.
   (For the structured networks of project 3, it stops being exact, and that is exactly
   where network topology starts to matter.)

## The analytic result

Kuramoto's self-consistency argument: assume a steady state with constant r, move to the
frame where ψ = 0. Oscillators with |ω_i| < K·r lock to the mean field at
sin θ_i = ω_i/(K·r); the rest drift. Summing the locked contributions,

    r = K·r ∫_{−π/2}^{+π/2} cos²θ · g(K·r·sin θ) dθ

Take r → 0⁺ (the onset) and the integral becomes g(0)∫cos²θ dθ = g(0)·π/2, so

    **K_c = 2 / (π · g(0))**

For a **Cauchy (Lorentzian)** distribution with half-width-at-half-maximum γ, centred at 0,

    g(ω) = (1/π) · γ / (ω² + γ²)    so    g(0) = 1/(πγ)

    **K_c = 2γ**

and for Cauchy the self-consistency integral solves exactly for all K, not just at onset:

    **r(K) = √(1 − K_c/K)   for K > K_c,    r = 0 for K ≤ K_c**

This is the validation target. Any implementation produces an S-shaped curve of r
against K; matching √(1 − K_c/K) quantitatively is the result.

## Why Cauchy rather than Gaussian

Cauchy gives a closed form for r at every K. Gaussian only gives the onset
(K_c = 2/(π g(0)) = σ·2√(2π)/π ≈ 1.5958·σ), with r above onset requiring numerics.
Cauchy therefore gives a whole curve to test against, not a single point.

Cauchy has heavy tails and no finite variance: a draw of 2000 frequencies contains a
few enormous outliers that never lock at any realistic K. That is correct behaviour, so
the distribution is not clipped.

## Method

1. Natural frequencies ω from Cauchy(0, γ); initial phases θ(0) uniform on [0, 2π).
2. Fixed-step RK4. The system is smooth, non-stiff and noiseless, so no stochastic
   integrator is needed. The timestep is heavily over-converged: changing dt by 16×
   (0.04 to 0.0025) changes r by less than 10⁻⁵.
3. Discard a transient, then **time-average r** over a window; r fluctuates, so a
   single final value is noise.

Near K_c the relaxation time diverges (critical slowing down), so a transient that is
long enough at K = 3·K_c can be too short at K = 1.05·K_c. In practice the result showed
no trend for transients from 10 to 320 time units.

## Sampling the frequencies

The analytic result assumes the continuous Cauchy distribution. A random draw of N
frequencies only approximates it, and the density near zero — which sets the locking
threshold — varies from draw to draw. At N = 100 that moves r by s.d. 0.040 between
draws, and because one draw is reused across a sweep its error shifts the whole curve
together (error correlation 0.74 between couplings). A few draws therefore look like a
systematic offset when there is none.

Taking the frequencies at N evenly spaced quantiles instead,

    ω_j = γ·tan(π(q_j − ½)),    q_j = (j + ½)/N,

gives an empirical distribution that matches the target exactly, removing the
draw-to-draw variation by construction rather than averaging it down. With this
sample the deviation from theory is +0.00003 at N = 800, K/K_c = 3.5, and under
0.0003 for all K/K_c ≥ 1.5. This is `quantile_cauchy` in `kuramoto.py`.
