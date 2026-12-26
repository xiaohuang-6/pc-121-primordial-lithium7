# PC-121 — Primordial Lithium-7 Discrepancy (Partial Result)

This repository contains a self-contained, deterministically verified **partial result** for Physics Commons founding open problem **[PC-121 · Primordial lithium-7 discrepancy](https://openrsi.foundation/openrsi-physics/#commons/p/PC-000121)** (`PC-000121`).

## Honest Scope

The full open problem asks why standard Big Bang nucleosynthesis (SBBN) predicts roughly triple the primordial $^7\mathrm{Li/H}$ inferred from old, metal-poor stellar atmospheres while matching deuterium ($\mathrm{D/H}$) and helium-4 ($Y_{\rm p}$). Uniquely resolving this discrepancy in Nature requires independent, depletion-free primordial $^7\mathrm{Li}$ measurements (additional low-metallicity interstellar/intergalactic probes or CMB recombination lines) and/or decisive tests of stellar transport vs. late-time beyond-the-Standard-Model (BSM) relics (e.g., $\Delta N_{\rm eff}$ from Simons Observatory/CMB-S4 and future Galactic supernova neutrino/photon signals).

Accordingly, this repository is strictly labeled a **partial result** delivering:

1. **Two independent self-contained 9-species, 17-channel stiff BBN reaction-network solvers** — Python/SciPy `Radau` with exact analytical Jacobian (`scripts/bbn_network.py`) and independent C99 `BDF2` with partial-pivoting Gaussian elimination (`scripts/bbn_verify.c`, executed on Slurm `-A m5446 -C cpu`) — matching each other to $<0.5\%$ across all five light elements ($Y_{\rm p}$, $\mathrm{D/H}$, ${}^3\mathrm{He}+\mathrm{T}$, ${}^7\mathrm{Li}/{}^7\mathrm{Be}$, ${}^6\mathrm{Li}$) with baryon conservation $<2\times 10^{-13}$.
2. **Five certified analytic theorems (`scripts/prove_theorem_1.py`–`prove_theorem_5.py`)** combining SymPy symbolic proofs, 80-decimal-digit `python-flint` (`arb`) interval arithmetic, `mpmath` Coulomb wavefunctions, and the Slurm-verified BBN suite (full 20-parameter Jacobian, $\eta_{10}$ scan, thermal neutron-injection no-go curves, narrow-resonance $3\times$-depletion exclusion curves, and 10,000-draw Monte Carlo error propagation).
3. **A verbatim primary-source errata audit (`scripts/audit_literature.py`, `data/audit_results.json`)** covering **46 open-access primary sources** (45 arXiv e-prints plus the full 16-page PDG 2026 BBN review, including 4/5 sources listed on the `PC-121` card), documenting **11 verified errata** including factor-of-10 errors in RMP 2016 (`1505.01076`), PDG 2026, and `astro-ph/0302431`, a missing minus sign causing a $160\times$ error in Serpico et al. (2004) $d(p,\gamma){}^3\mathrm{He}$, and a dimensional inconsistency plus propagated Table 6 column swap in Clara & Martins (2020) / `arXiv:2611.26691`.

## Contents

- `proof.md` — Full self-contained mathematical derivations, numerical results, primary-source audit table, and citations.
- `scripts/bbn_network.py` — Self-contained stiff Python/SciPy `Radau` BBN solver.
- `scripts/bbn_verify.c` — Independent self-contained C99 `BDF2` BBN solver + MC/scan suite.
- `scripts/prove_theorem_1.py` … `scripts/prove_theorem_5.py` — Theorem certification scripts.
- `scripts/audit_literature.py` — Verbatim primary-source errata audit (no redistributed `.tex`/PDFs).
- `scripts/check_all.py` — Master deterministic verifier with **18 adversarial tamper tests**, hygiene checks, and SHA-256 manifest verification.
- `data/*.json` — Certified theorem outputs, Slurm BBN suite results, and audit records.
- `trace/events.jsonl` — Redacted `pc-trace/1` provenance log.
- `log.md` — Chronological development and debugging log.
- `verify.sh` — One-command reproduction entry point.
- `manifest.json` — SHA-256 inventory of repository files.
- `check_output.txt` — Captured output of `./verify.sh`.

## Reproducing

Requires Python 3.10+ with `numpy`, `scipy`, `sympy`, `mpmath`, and `python-flint`. From the repository root:

```bash
./verify.sh
```

To recompile and re-run the independent C99 BBN solver (completes in a few seconds on 1 CPU core):

```bash
gcc -O2 -std=c99 -Wall -Wextra -o bbn_verify scripts/bbn_verify.c -lm
./bbn_verify baseline
```

## License

- Text and data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Code and scripts: [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)

## Contributor

Xiao Huang | Duke University | https://orcid.org/0000-0002-8680-7029 | xiaohuang-6 | solver
