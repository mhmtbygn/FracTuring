# FracTuring

A Turing machine whose tape forgets by a power law. This repository contains the source code, the experiments and the tests.

Repository: https://github.com/mhmtbygn/FracTuring

## Contents

- `fracturing/`: `theory.py` (bounds and closed forms), `loss.py` (kinds of loss, capacities, exact block errors), `message.py` (the tape as one noisy symbol per cell), `complete.py` (the complete machine: design inequalities, transition function, interpreter, compiled runs, number of control states), `memory.py` (design of the addressed memory), `machine.py` and `programs.py` (palindrome, binary counter and busy beaver programs).
- `csrc/`: C sources, built with gcc on first use.
- `experiments/`: one script for each experiment; results are written to `results/`, which is created by the user (`mkdir results`).
- `tests/`: unit tests.

| Script | Content |
|---|---|
| e1 | capacity and growth of the bound and of the sweeping memory |
| e2, e3, e14 | programs on the addressed memory (event level), flat, two-level and fractal unit |
| e4 | one register on the cart |
| e5 | mixtures of exponential stores: half-spread and true relative error |
| e7, e23 | exact enumeration of the information bound; e23 has longer records and designed machines |
| e9 | message in place of the tape: comparison of the two laws (all records enumerated, decay rates integrated by a 60-point quadrature), Monte Carlo averages with standard errors, protocol runs |
| e10, e11, e19, e20 | sweeping memory: kinds of loss, failure curves, single decodings, biased coin |
| e12, e17 | complete machine: reduced redundancy and designed redundancy |
| e13 | number of control states and discrete crossover sizes |
| e15, e16, e18 | worked examples, gap factors, halves problem |
| e21, e22 | orders near the critical one; biased silent loss near one-sided decay |
| e24 | small addressed memory simulated port step by port step |

## Use

```
mkdir -p results
pip install -r requirements.txt
python -m pytest -q tests
for e in $(ls -v experiments/e[0-9]*.py); do python "$e"; done
```

The unit tests need no stored results. The scripts read results of earlier scripts, for example e16 those of e1, so run them in the order above. e12, e17 and e23 take longest. A single run of e17 at order 0.9 needs 3 x 10^10 head steps.

## Changes of the complete machine in this version

- One set of design inequalities (`complete.sizes`) is used by the code and by the derivation.
- The cart of the transition function starts one cell to the right of the main head, as in the compiled version. A test compares the first accesses of the two versions one by one.
- The output is produced by a sweep that uses the registers on the cart. No external counter takes part.
- Both versions use one criterion of a correct run: the machine halts, the number of simulated steps is right and all reported bits are right.

Versions used: Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, Matplotlib 3.11.2, pytest 9.2.0, gcc 13.3.0. Seeds are set in the scripts.
