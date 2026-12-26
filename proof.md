# Primordial Lithium-7 Discrepancy (PC-121): Certified Analytic Bounds, Independent BBN Network Verification, and Primary-Source Errata Audit

**Status:** Partial result toward [PC-121 (`PC-000121`)](https://openrsi.foundation/openrsi-physics/#commons/p/PC-000121).  
**Scope:** Standard Big Bang nucleosynthesis (SBBN) predicts ${}^7\mathrm{Li/H} \approx (4.7\text{--}5.5)\times 10^{-10}$ at the CMB baryon density ($\eta_{10} \approx 6.12$), exceeding metal-poor halo star abundances (${}^7\mathrm{Li/H} = (1.45\pm 0.25)\times 10^{-10}$, PDG 2026) and the low-metallicity Small Magellanic Cloud (SMC) interstellar measurement ($A({}^7\mathrm{Li})\approx 2.20$, Molaro et al. 2024) by a factor of $3.26\text{--}3.8\times$ ($0.51\text{--}0.58\;\mathrm{dex}$), while matching $\mathrm{D/H}$ and $Y_{\rm p}$. Uniquely establishing whether stellar depletion, nuclear subtleties, or late-time beyond-the-Standard-Model (BSM) physics accounts for the full gap requires additional depletion-free primordial ${}^7\mathrm{Li}$ probes and decisive cosmological/astrophysical tests (e.g., $\Delta N_{\rm eff}$ and Galactic supernova observations). Here we deliver: (i) two independent self-contained 9-species, 17-channel stiff BBN reaction-network solvers cross-checked on Perlmutter CPU Slurm (`63965935`), (ii) five certified theorems spanning nuclear sensitivity, resonance exclusions, stellar transport, BSM bounds, and 2003–2026 statistical tensions, and (iii) a verbatim errata audit of 46 open-access primary sources.

---

## 1. Self-Contained Stiff BBN Reaction-Network Solvers

Two completely independent solvers evolve the nine species $(n, p, d, t, {}^3\mathrm{He}, {}^4\mathrm{He}, {}^6\mathrm{Li}, {}^7\mathrm{Li}, {}^7\mathrm{Be})$ across 17 nuclear channels plus exact weak $n\leftrightarrow p$ interconversion normalized to $\tau_n = 878.4\;\mathrm{s}$ (PDG 2026), exact $e^\pm$ Fermi–Dirac thermodynamics via Gauss–Legendre quadrature ($T_\nu/T_\gamma \to (4/11)^{1/3} = 0.71377$), and exact detailed-balance reverse rates from AME2020 mass excesses and nuclear spin degeneracies:

1. **Python/SciPy solver (`scripts/bbn_network.py`):** Two-stage evolution ($T_9: 30 \to 2.5$ weak-only `RK45`, then $T_9: 2.5 \to 0.01$ full stiff network with exact analytical $9\times 9$ Jacobian and `Radau`).
2. **Independent C99 solver (`scripts/bbn_verify.c`):** 2nd-order `BDF2` integrator with exact analytical $9\times 9$ Jacobian and partial-pivoting Gaussian elimination, executed on Perlmutter CPU Slurm job `63965935` (`-A m5446 -C cpu -q shared`, node `nid004089`, 49 s wall time, empty stderr, 0 compiler warnings under `-Wall -Wextra`).

Nuclear rate inputs use Serpico et al. (2004, `astro-ph/0408076`) with the corrected $d(p,\gamma){}^3\mathrm{He}$ exponential sign (Audit **F2**), Cyburt & Davids (2008, `0809.3240`) for ${}^3\mathrm{He}(\alpha,\gamma){}^7\mathrm{Be}$, and Damone et al. (2018, `1806.03050`, n\_TOF) for ${}^7\mathrm{Be}(n,p){}^7\mathrm{Li}$.

### Baseline SBBN Cross-Check ($\eta_{10} = 6.12$, $\tau_n = 878.4\;\mathrm{s}$, $N_{\rm eff} = 3.044$)

| Observable | Python `Radau` | C99 `BDF2` (`n=1600`) | Rel. Diff. | 10,000-Draw MC (C99) | PDG 2026 / YOF 2023 Ref. |
| --- | :---: | :---: | :---: | :---: | :---: |
| $Y_{\rm p}$ | `0.245391` | `0.245397` | `2.57e-5` | `0.24541 +/- 0.00012` | `0.2467` (incl. $+0.0017$ RC+FM) |
| $\mathrm{D/H}\times 10^5$ | `2.5718` | `2.5650` | `2.67e-3` | `2.512 +/- 0.040` (`1.59%`) | `2.508 +/- 0.029` (PDG obs.) |
| $({}^3\mathrm{He}+\mathrm{T})/\mathrm{H}\times 10^5$ | `1.0248` | `1.0233` | `1.44e-3` | `1.012 +/- 0.022` (`2.13%`) | `1.041` (YOF 2023) |
| ${}^7\mathrm{Li/H}\times 10^{10}$ | `4.8598` | `4.8822` | `4.58e-3` | `5.072 +/- 0.388` (`7.66%`) | `4.72 +/- 0.70` (PDG) / `4.937` (YOF) |
| ${}^6\mathrm{Li/H}\times 10^{14}$ | `1.1117` | `1.1088` | `2.65e-3` | — | `1.20` (PRIMAT 2018) |
| Baryon error $|\sum A_i Y_i - 1|$ | `2.22e-16` | `1.74e-13` | — | — | Exact: `0` |

*Note:* The baseline tree+Coulomb $Y_{\rm p} = 0.24539$ sits cleanly below precision codes ($0.2467\text{--}0.2472$) by the well-known finite-nucleon-mass and finite-temperature QED correction ($\Delta Y_{\rm p}\approx +0.0014\text{--}0.0018$; Pitrou et al. 2018). Switching ${}^7\mathrm{Be}(n,p){}^7\mathrm{Li}$ from Serpico (2004) to n\_TOF 2018 shifts ${}^7\mathrm{Li/H}$ by `-7.3823%` (matching Damone et al. 2018's upper bound of $\le 12\%$ reduction); switching ${}^3\mathrm{He}(\alpha,\gamma){}^7\mathrm{Be}$ from Serpico (2004) to Cyburt & Davids (2008) shifts ${}^7\mathrm{Li/H}$ by `+15.9627%`. Step refinement in C99 converges smoothly (`n=800 -> 1600 -> 3200`: ${}^7\mathrm{Li/H} = 4.9608 \to 4.8822 \to 4.8651 \times 10^{-10}$, approaching Python `Radau` `4.8598`).

---

## 2. Theorem 1 — Exact Quasi-Steady-State Mass-7 Jacobian, $\eta$-Scaling No-Go, and Thermal Neutron-Injection Wall

**Statement.** In the ${}^7\mathrm{Be}$-dominated high-$\eta$ regime ($\eta_{10} = 6.00 \implies f_{{}^7\mathrm{Be}} = 93.18\%$; $50\%$ crossover at $\eta_{10} = 3.093$; valley minimum ${}^7\mathrm{Li/H} = 1.1307\times 10^{-10}$ at $\eta_{10} = 2.50$), the mass-7 quasi-steady-state balance
$$\dot Y_7 = n_b \langle\sigma v\rangle_{34} Y_3 Y_4 - \bigl(n_b \langle\sigma v\rangle_{7n} Y_n + n_b \langle\sigma v\rangle_{7d} Y_d\bigr) Y_7 = 0$$
cancels $n_b$ identically, yielding
$$Y_7^{\rm QSS} = \frac{\langle\sigma v\rangle_{34} Y_3 Y_4}{\langle\sigma v\rangle_{7n} Y_n + \langle\sigma v\rangle_{7d} Y_d}.$$
In the neutron-dominated limit ($\langle\sigma v\rangle_{7d} Y_d \to 0$), SymPy certifies exact logarithmic sensitivities
$$\frac{\partial\ln Y_7^{\rm QSS}}{\partial\ln \langle\sigma v\rangle_{34}} = +1, \quad \frac{\partial\ln Y_7^{\rm QSS}}{\partial\ln \langle\sigma v\rangle_{7n}} = -1, \quad \frac{\partial\ln Y_7^{\rm QSS}}{\partial\ln Y_3} = +1, \quad \frac{\partial\ln Y_7^{\rm QSS}}{\partial\ln Y_n} = -1.$$

**Full C99 Logarithmic Jacobian ($\partial\ln O / \partial\ln p$ at $\eta_{10} = 6.12$):**

| Parameter $p$ | $Y_{\rm p}$ | $\mathrm{D/H}$ | ${}^3\mathrm{He}+\mathrm{T}$ | ${}^7\mathrm{Li}$ | Literature Check (YOF 2023 / PRIMAT / PArthENoPE) |
| --- | :---: | :---: | :---: | :---: | --- |
| $\eta_{10}$ | `+0.0390` | `-1.6165` | `-0.5977` | `+2.1362` | YOF: `+0.040, -1.634, -0.570, +2.117` |
| $\tau_n$ | `+0.7332` | `+0.4119` | `+0.1471` | `+0.4235` | YOF: `+0.730, +0.413, +0.127, +0.431` |
| $N_{\rm eff}$ | `+0.1649` | `+0.4037` | `+0.1441` | `-0.2930` | YOF: `+0.163, +0.405, +0.138, -0.285` |
| $p(n,\gamma)d$ | `+0.0046` | `-0.1942` | `+0.0760` | `+1.3373` | PArthENoPE D: `-0.20` |
| $d(p,\gamma){}^3\mathrm{He}$ | `+0.0002` | `-0.3305` | `+0.3749` | `+0.6143` | PRIMAT D: `-0.32`; PArthENoPE D: `-0.31` |
| $d(d,n){}^3\mathrm{He}$ | `+0.0062` | `-0.5546` | `+0.1982` | `+0.7146` | PRIMAT D: `-0.54`; PArthENoPE D: `-0.51` |
| $d(d,p)t$ | `+0.0050` | `-0.4467` | `-0.2492` | `+0.0730` | PRIMAT D: `-0.46` (sum `-1.00`; ours `-1.001`) |
| ${}^3\mathrm{He}(d,p){}^4\mathrm{He}$ | `+0.0001` | `-0.0113` | `-0.7753` | `-0.7709` | — |
| ${}^3\mathrm{He}(\alpha,\gamma){}^7\mathrm{Be}$ | `0.0000` | `0.0000` | `0.0000` | `+0.9663` | QSS bound: `+1.00` |
| ${}^7\mathrm{Be}(n,p){}^7\mathrm{Li}$ | `0.0000` | `0.0000` | `0.0000` | `-0.7159` | QSS bound: `-1.00` (attenuated by finite $Y_n$/$d$ burn) |
| ${}^7\mathrm{Be}(n,\alpha){}^4\mathrm{He}$ | `0.0000` | `0.0000` | `0.0000` | `-0.0123` | Negligible at standard rate |
| ${}^7\mathrm{Be}(d,p)2\alpha$ | `0.0000` | `0.0000` | `0.0000` | `-0.0082` | Negligible at standard rate |
| ${}^7\mathrm{Li}(p,\alpha){}^4\mathrm{He}$ | `0.0000` | `0.0000` | `0.0000` | `-0.0553` | Direct ${}^7\mathrm{Li}$ fraction $\approx 6.5\%$ |

**Corollary 1A ($\eta$-only no-go).** Lowering ${}^7\mathrm{Li}$ by $R_{\rm Li} = 4.72/1.45 = 3.2552$ via $\eta$ alone amplifies $\mathrm{D/H}$ by $R_{\rm Li}^{\alpha_D / \alpha_7}$. With YOF 2023 exponents ($\alpha_D = 1.634$, $\alpha_7 = 2.117$), $\eta_{10}$ must fall to `3.5045`, boosting $\mathrm{D/H}$ to `6.2367e-5` — a **`+128.58 sigma`** violation of PDG 2026 $\mathrm{D/H} = (2.508\pm 0.029)\times 10^{-5}$.

**Corollary 1B (Thermal neutron-injection wall).** Converting ambient protons into thermal neutrons (mimicking energetic $\bar\nu_e p \to n e^+$ without electromagnetic cascades) destroys ${}^7\mathrm{Be}$ via ${}^7\mathrm{Be}(n,p){}^7\mathrm{Li}(p,\alpha){}^4\mathrm{He}$ but feeds $p(n,\gamma)d$. In our Slurm C99 scan:
- At $t_{\rm inj} = 1000\;\mathrm{s}$: reaching ${}^7\mathrm{Li/H} = 2.35\times 10^{-10}$ (Sbordone $2\sigma$) needs $\delta Y_n = 9.1\times 10^{-6}$ and raises $\mathrm{D/H}$ by **`+23.22%`**; reaching $1.95\times 10^{-10}$ (PDG $2\sigma$) needs $\delta Y_n = 1.19\times 10^{-5}$ and raises $\mathrm{D/H}$ by **`+30.13%`**.
- At $t_{\rm inj} = 3000\;\mathrm{s}$: reaching $2.35\times 10^{-10}$ raises $\mathrm{D/H}$ by **`+130.8%`**; reaching $1.95\times 10^{-10}$ raises $\mathrm{D/H}$ by **`+297.1%`**.

This directly reproduces from first principles the Coc et al. (2014) / PDG 2026 / Ovchynnikov (2026) no-go wall requiring subsequent electromagnetic deuterium destruction.

---

## 3. Theorem 2 — Narrow-Resonance Breit–Wigner Rate, Wigner Single-Particle Bound, and ${}^7\mathrm{Be}$ Exclusion Audit

**Statement.** For an isolated narrow resonance with partial widths $\Gamma_i, \Gamma_f, \Gamma_{\rm other}$, SymPy certifies the exact Breit–Wigner integral $\int_{-\infty}^{\infty} [(E-E_R)^2 + \Gamma^2/4]^{-1}\,dE = 2\pi/\Gamma$ and the exact Maxwellian rate identity
$$\langle\sigma v\rangle_R = \left(\frac{2\pi}{\mu k_B T}\right)^{3/2}\hbar^2\,\omega\gamma\,e^{-E_R/(k_B T)}, \qquad \omega\gamma = \omega\frac{\Gamma_i\Gamma_f}{\Gamma_i+\Gamma_f+\Gamma_{\rm other}}.$$
By AM–GM, at fixed $\Gamma_{\rm tot} = \Gamma_i+\Gamma_f$, $\omega\gamma$ is uniquely maximized at $\Gamma_i = \Gamma_f = \Gamma_{\rm tot}/2$ ($\omega\gamma_{\max} = \omega\Gamma_{\rm tot}/4$), and $\partial(\omega\gamma)/\partial\Gamma_{\rm other} = -\omega\Gamma_i\Gamma_f/(\Gamma_i+\Gamma_f+\Gamma_{\rm other})^2 < 0$. Combining with the Wigner single-particle limit $\Gamma_i \le 2 P_\ell(E_R, R)\gamma_W^2$, $\gamma_W^2 = 3\hbar^2/(2\mu R^2)$, yields $\omega\gamma \le \omega P_0(E_R, R)\gamma_W^2$.

**Exact ${}^7\mathrm{Be}(d,p)2\alpha$ Wigner Bounds vs. Slurm C99 $3\times$-Depletion Requirement** ($r_0 = 1.4\;\mathrm{fm}$, $\omega = 1/2$; Gamow peak at $T_9 = 0.5$: $E_0 = 0.2248\;\mathrm{MeV}$, $\Delta = 0.2864\;\mathrm{MeV}$):

| $E_R$ [MeV] | $P_{\ell=0}$ | $\Gamma_{d,W}^{(\ell=0)}$ [keV] | $\omega\gamma_{\rm Wigner}^{\max}$ [keV] | $\omega\gamma_{3\times}^{\rm C99}$ [keV] | Min. $\theta_d^2$ | Allowed? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.05` | `6.0e-8` | `0.0003` | `0.0001` | `0.2947` | `4569.8` | No |
| `0.12` | `1.497e-4` | `0.6079` | `0.1520` | `2.9928` | `19.69` | No |
| `0.16` | `9.646e-4` | `3.9175` | `0.9794` | `9.7621` | `9.97` | No |
| `0.20` | `3.375e-3` | `13.705` | `3.4263` | `30.533` | `8.91` | No |
| `0.25` | `1.011e-2` | `41.050` | `10.263` | `122.67` | `11.95` | No |
| `0.30` | `2.222e-2` | `90.233` | `22.558` | `480.97` | `21.32` | No |
| `0.36` | `4.451e-2` | `180.75` | `45.188` | `2426.7` | `53.70` | No |

Thus, independent of laboratory exclusions, **no single narrow ${}^7\mathrm{Be}(d,p)2\alpha$ resonance** with standard channel radius $r_0 = 1.4\;\mathrm{fm}$ can reduce ${}^7\mathrm{Li}$ by $3\times$ without violating the Wigner limit by factors of `8.91`–`4570`. Adding Rijal et al. (2019, `1808.07893`)'s isolated $E_R = 0.36\;\mathrm{MeV}$, $\omega\gamma = 1.7\;\mathrm{keV}$ peak atop Serpico/CF88 drops ${}^7\mathrm{Li}$ by only `0.269%` in our solver (their full multi-level $R$-matrix rate including sub-threshold states and broad $(d,\alpha)+(d,p)$ continuum reports $9\text{--}16\%$, still far short of $3\times$). For $Z_1 Z_2 = 8$ channels at $0.30\;\mathrm{MeV}$, exact `mpmath` Coulomb penetrabilities fall to $P_0 = 1.360\times 10^{-5}$ (${}^7\mathrm{Be}+{}^3\mathrm{He}$) and $P_0 = 5.865\times 10^{-6}$ (${}^7\mathrm{Be}+\alpha$), i.e., $1634\times$ and $3789\times$ below ${}^7\mathrm{Be}+d$ — reinforcing Hammache et al. (2013, `1312.0894`), Kirsebom & Davids (2011, `1109.4690`), Barbagallo et al. (2016, `1606.09420`), and Damone et al. (2018, `1806.03050`).

---

## 4. Theorem 3 — Stellar Depletion, Exact Turbulent-Diffusion Closed Form, and ${}^6\mathrm{Li}/{}^7\mathrm{Li}$ Survival Inequality

**Statement.** Under pure nuclear burning with rate ratio $\kappa = \lambda_6(T)/\lambda_7(T)$, depleting ${}^7\mathrm{Li}$ by $D_7 = \ln(c_7(0)/c_7)$ modifies the isotopic ratio identically as
$$\frac{d}{dD_7}\ln\frac{c_6/c_7}{(c_6/c_7)_0} = 1 - \kappa.$$
Using 80-digit `arb` Gamow exponents ($\mu_{6p}/\mu_{7p} = 48/49$, $S_0({}^6\mathrm{Li}+p) = 3.0\;\mathrm{MeV\,b}$, $S_0({}^7\mathrm{Li}+p) = 0.055\;\mathrm{MeV\,b}$), at $T = 2.2\;\mathrm{MK}$ we obtain $\kappa = 86.229$. Consequently, if cosmic-ray ${}^6\mathrm{Li}$ production caps total ${}^6\mathrm{Li}$ depletion at a factor of $50$ (Fields & Olive 2022, `2204.03167`), **pure nuclear burning permits at most $D_7 \le \ln(50)/\kappa = 0.04537$ (`1.0464x`, or `4.64%` ${}^7\mathrm{Li}$ depletion)** — far below the required $3.26\text{--}3.46\times$ ($0.51\text{--}0.54\;\mathrm{dex}$).

By contrast, pure-H gravitational settling has force-balance factor $A_i - Z_i/2$ ($5.5$ vs. $4.5$) and drag $\propto \mu_{ip}^{1/2}$, giving
$$\frac{v_7}{v_6} = \frac{11}{9}\sqrt{\frac{48}{49}} = 1.2097,$$
which is $\sim 70\times$ less isotopically selective than burning. For a Richard–Michaud–Richer (2005, `astro-ph/0409672`) turbulent diffusivity $D_T/D_{\rm Li} = \omega (\rho_0/\rho)^3$ across an exponential density span $\rho/\rho_0 = e^{L z}$ ($L = \ln 100$), the steady-flux depletion integral admits the exact closed form
$$\Delta\ln c = \frac{\mathrm{Pe}}{3 L}\ln\left(\frac{e^{3L}+\omega}{1+\omega}\right),$$
verified against 400-point trapezoidal quadrature to $|\mathrm{err}| \le 2.1\times 10^{-7}$ across $\omega \in \{0, 50, 400, 1000, 4000\}$ (yielding `0.651, 0.466, 0.369, 0.326, 0.261 dex` for $\mathrm{Pe} = 1.5$). Meanwhile 3D NLTE spectroscopy removes the putative ${}^6\mathrm{Li}$ plateau (Lind et al. 2013, `1305.6564`; Wang et al. 2021, `2110.03822`: $2\sigma$ upper limits $0.7\%, 0.6\%, 1.7\%$), leaving the low-metallicity SMC interstellar datum $A({}^7\mathrm{Li})\approx 2.20$ (Molaro et al. 2024, `2407.10818`) as a key depletion-free test of purely stellar explanations.

---

## 5. Theorem 4 — Exact BSM Bounds: Varying Constants, Sterile Neutrinos, Photon Cascades, and Leptonic Q-Balls

1. **Varying fundamental constants (`2001.01787`):** Using the verbatim Table 1 linear-response matrix of Clara & Martins (2020), pure $B_D$ weakening to remove the $3.26\times$ PDG 2026 ${}^7\mathrm{Li}$ gap ($\Delta B_D/B_D = -13.4\%$) forces $\mathrm{D/H} = 3.65\times 10^{-5}$ (`+39.42 sigma` violation of PDG 2026; even reaching $1.95\times 10^{-10}$ violates $\mathrm{D/H}$ heavily). Pure $\alpha$ variation fails similarly, and pure $N_{\rm eff}$ reduction of ${}^7\mathrm{Li}$ by $3\times$ requires $N_{\rm eff} \approx 141.7$, destroying $Y_{\rm p}$ and $\mathrm{D/H}$. Moreover, Auditing `2001.01787` exposes both a dimensional inconsistency in Table 2 (Audit **F4**) and a column swap in Table 6 propagated into `2611.26691` Table S2 (Audit **F5**).
2. **Sterile neutrino decoupling (PDG 2026 Sec. 24.6):** From $T_{\nu_R}/T_{\nu_L} = [(43/4)/g_*(T_d)]^{1/3}$, enforcing $\Delta N_{\rm eff} < 1$ requires $T_{\nu_R}/T_{\nu_L} < 3^{-1/4} = 0.7598$ and $g_*(T_d) > 24.505$; tightening to $\Delta N_{\rm eff} < 0.25$ raises this to $g_*(T_d) > 69.31$.
3. **Non-thermal photon cascade window (`1502.01250`):** From AME2020 mass excesses, $B_{{}^7\mathrm{Be}} = 1.5871\;\mathrm{MeV}$ and $B_D = 2.2246\;\mathrm{MeV}$ (with solar $p(d,{}^3\mathrm{He})a$ threshold $Q = 5.4935\;\mathrm{MeV}$). The pair-production cutoff $E_c(T_\gamma) = m_e^2/(22 T_\gamma)$ lies in $[B_{{}^7\mathrm{Be}}, B_D]$ strictly for $T_\gamma \in [5.335, 7.478]\;\mathrm{keV}$, corresponding to cosmic time $t \in [2.638\times 10^4, 5.182\times 10^4]\;\mathrm{s}$ ($g_*(T\ll m_e) = 3.383$).
4. **Decaying relics & leptonic Q-balls (`2611.26691`):** Independent 80-digit `arb` decay-width checks verify the Table 1 lifetimes of $Z'_{L_e-L_\tau}$ (`8483 s` vs. `8500 s`), $Z'_{B-3L_e}$ (`7855 s` vs. `8100 s`; exact at $g = 2.954\times 10^{-14}$), and the Majorana dipole HNL (`8681 s` vs. `8900 s`; exact at $d_e = 1.580\times 10^{-13}\;\mathrm{GeV}^{-1}$). SymPy certifies the Q-ball surface-evaporation ODE residual equals `0`, $dM_Q/dQ = \omega_Q$, and the exact closed-form charge-distribution normalization $\mathcal{N} = \sqrt{2}/\Gamma(1/4) = 0.3900622510894068$ ($\int_{10^{-6}}^{10^{-2}} W\,d\ln x = 0.07723$, matching `"8%"` in `2611.26691`). Crucially, integrating partial evaporation $1-(1-t_c/\tau_Q)^{3/5}$ shows that **57.44%** of Q-ball population 1's total energy ($\tau_{\rm peak} = 12.4\;\mathrm{ks}$) and **60.83%** of population 3's ($\tau_{\rm peak} = 10.4\;\mathrm{ks}$) are released before $t_c = 3000\;\mathrm{s}$ (while ${}^7\mathrm{Li}(p,\alpha){}^4\mathrm{He}$ is active), versus only **29.74%** for a single exponential decay ($\tau_X = 8.5\;\mathrm{ks}$) — explaining quantitatively why evaporating Q-ball populations outperform single decaying species at fixed $\mathrm{D/H}$.

---

## 6. Theorem 5 — 80-Digit Statistical Tension Audit (2003–2026)

Recomputing the 12 quasar $\mathrm{D/H}$ systems of **PDG 2026 Table 24.1** in 80-digit `arb`:
- Symmetrized-average errors: $\mathrm{D/H}\times 10^6 = 25.0776 \pm 0.2686$, $\chi^2/11 = 1.1723$, Birge factor $S = 1.0827$, inflated $\pm 0.2908$.
- Asymmetric-side errors: $\mathrm{D/H}\times 10^6 = 25.0839 \pm 0.2688$, $\chi^2/11 = 1.1307$, $S = 1.0633$, inflated $\pm 0.2859$.
Both bracket PDG 2026 Eq. (24.2) verbatim ($25.08 \pm 0.27 \times 1.08 = 25.08 \pm 0.29$, $\chi^2/11 = 1.160$). For ${}^7\mathrm{Li}$, PDG 2026 Eq. (24.10) vs. Eq. (24.4) gives $4.72/1.45 = 3.2552\times$ (`0.5126 dex`, `4.3993 sigma`); across 2003–2026 (`astro-ph/0302431`, `1203.3551`, `1505.01076`, `1801.08023`, `1912.01132`, `2011.11320`, `2303.04140`, `2611.26691`), the discrepancy persists at $3.0\text{--}3.8\times$ ($0.47\text{--}0.58\;\mathrm{dex}$), while $\mathrm{D/H}$ agrees to $\le 0.9\sigma$ in PArthENoPE/YOF and shows a $-1.47\sigma$ ($-1.84\sigma$ vs. Cooke et al. 2018) deficit in PRIMAT 2021 due to $d+d$ fit differences, and $Y_{\rm p}$ agrees to $\le 1.1\sigma$ across all codes.

---

## 7. Primary-Source Verbatim Errata Audit (46 OA Sources; 11 Findings)

All findings (`data/audit_results.json`) were checked verbatim against unpacked OA arXiv `.tex` sources or the rendered PDG 2026 PDF (zero source files redistributed):

| ID | Source | Location | Severity | Summary & Correction |
| --- | --- | --- | --- | --- |
| **F1** | `1505.01076` (RMP 2016) | L1272 | Major (`10x`) | Prints `${}^3\mathrm{He/H} = (10.039\pm 0.090)\times 10^{-5}$`; should be $(1.0039\pm 0.0090)\times 10^{-5}$ (cf. Table I L429). |
| **F2** | `astro-ph/0408076` | L3683 | Major (`160x`) | Missing minus sign in $f_{dp\gamma}$: $\exp(+1.29043/T_9^{1/3})$ inflates rate $160\times$ at $T_9=0.1$ ($37\times$ at $0.5$); must be $\exp(-1.29043/T_9^{1/3})$. |
| **F3** | `astro-ph/0408076` | L4230, L4378 | Minor | Leaked FORTRAN literals `1.68d0` and `5.612d0` inside LaTeX formulas (line-wrapped `\frac\n43` is valid LaTeX). |
| **F4** | `2001.01787` | Table 2 | Major (dim.) | Inverts $\Delta m_N/m_N = 0.052\,\Delta m_q/m_q$ without subtracting $\Delta\Lambda_{\rm QCD}/\Lambda_{\rm QCD}=R$; subtracting $R$ flips $z_D$ (`+36.6 -> -65.4`) and $z_{{}^7\mathrm{Li}}$ (`-200.9 -> +237.4`). |
| **F5** | `2001.01787` & `2611.26691` | Table 6 / Table S2 | Major (swap) | Unification (`R=36, S=160`) and Dilaton (`R=109.4, S=0`) columns are swapped on $Y_{\rm p}$ and ${}^3\mathrm{He/H}$ vs. Table 2; `2611.26691` Table S2 L615 propagates `unification: Y_p=0.254+/-0.002`. |
| **F6** | PDG 2026 Sec. 24 | p. 7 right | Major (`10x`) | Prints Planck CMB-only nucleon fraction $Y_{\rm p} = 0.240^{+0.24}_{-0.25}$; should be $0.240^{+0.024}_{-0.025}$. |
| **F7** | PDG 2026 Sec. 24 | p. 2, p. 10, p. 12 | Moderate | `${}^3\mathrm{He}({}^4\mathrm{He},\gamma){}^7\mathrm{Li}$` (should be `${}^3\mathrm{H}$`); `$2.92^{+0.36}_{+0.37}$` (sign typo); `"heading"` for `"heating"`; Ref. [33] article number `012` instead of `064614` (`PRC 78, 064614`). |
| **F8** | `astro-ph/0302431` | L525, L529 | Major (`10x`) | Prints $Y_{\rm p} = 0.2491^{+0.004}_{-0.005}$ (should be $^{+0.0004}_{-0.0005}$) and omits $h^2$ in $\Omega_b = 0.024\pm 0.001$. |
| **F9** | `1203.3551` | Fig. 1 L415, L739 | Moderate | Labels reaction 11 as `${}^4\mathrm{He}(\alpha,\gamma){}^7\mathrm{Be}$` (must be `${}^3\mathrm{He}(\alpha,\gamma){}^7\mathrm{Be}$`); plus `\eta_{\rm mwap}` and copy typos. |
| **F10** | `1502.01250` | L127 vs. L133 | Moderate | Defines RHS $= \ln(Y_i/Y_f)$ but asks to equate RHS to `1/3` instead of $\ln 3 = 1.098612$ (also notes Cyburt et al. 2002 $\gamma+{}^7\mathrm{Be}$ error). |
| **F11** | `1801.08023` | L1283 | Minor (sign) | Prints $-25\alpha/(4\pi) \simeq 0.01452$; should be $-0.01452$ (other 6 errata from `2011.11320` are already patched in the latest arXiv source). |

---

## 8. Verification Summary

`./verify.sh` recomputes all five theorem scripts and `audit_literature.py` deterministically, validates equality with `data/*.json`, verifies Python–C99 cross-agreement and Slurm `bbn_slurm_suite.json` invariants, confirms `PYC_COUNT=0`, `LEAK_HITS=0`, balanced math delimiters, zero redistributed source files, SHA-256 `manifest.json` integrity, and passes **18/18 adversarial tamper tests**.
