PROJECT 1

Kuramoto Model - coupled phase oscillators, synchronisation transition and order parameter.
reduced N oscillators to a single phase, each with a natural frequency, coupled to all: dθ_i/dt = ω_i + (K/N) Σ_j sin(θ_j − θ_i)
coupling pulled each oscillator towards the others, the natural frequencies pulled them apart. The winner is set by 'K' 
collective behaviour measured by the order parameter, formed by treating oscillators as a unit vector in the plane and averaging. 
z = r·e^{iψ} = (1/N) Σ_j e^{iθ_j}
r = 1 means every phase is identical. r = 0 means they are scattered. 
then validated against a Cauchy distribution of half width γ, the steady state order parameter has a closed form: K_c = 2γ        r(K) = √(1 − K_c/K) for K > K_c, else 0
the first sweep showed measured values that did not sit exactly on the analytic curve, and most of the time spent on this project was working out why this was the case.
N = 400 deviated systematically, repeating the sweep across independent frequency draws removed the pattern.
a 1/N finite-size term plus a constant offset. fitting that model across three values of N gave plausible parameters. It seemingly overfit, the three noisy points cannot distinguish A/N from A/√N, and both fit within one standard error. 
doubling the transient did not change the results.
each random draw shifts the whole curve together (error correlation between couplings 0.74), so a handful of draws looks like a systematic offset when there isn't one.
fix was not more seeds but a different experiment. sampled the Cauchy at N evenly
spaced quantiles, γ·tan(π(q − ½)) at q = (j+½)/N, rather than drawing at random.
empirical distribution then matches the target exactly - sampling noise gone by
construction.

deviation at N = 800 then +0.00003, reproduces theory to 5 dp. rules out all three
hypotheses at once, plus RK4 error and averaging bias.

figures: ../figures/p1_kuramoto_sweep.png  (coupling sweep + r(t) traces)
         ../figures/p1_scaling.png         (random vs quantile sampling)

run: python -m pytest test_kuramoto.py -v   (16 tests, ~2 min)
     python run_sweep.py                    (~3 min, --quick for faster)
     python run_scaling.py                  (~1 min)
