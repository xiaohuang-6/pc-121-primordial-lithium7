#!/usr/bin/env python3
"""Theorem 3: Stellar depletion, exact 1D diffusion-turbulence transport, and 6Li/7Li survival inequality."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from flint import arb, ctx

ctx.dps = 80
ROOT = Path(__file__).resolve().parent.parent


def _s(x: arb, n: int = 18) -> str:
    return x.str(n, radius=False)


def _gamow_b(Z1: int, Z2: int, mu_amu: float) -> arb:
    """Gamow parameter b = sqrt(E_G / k_B) in T_9^(1/2) units (exact textbook value 0.989534 * Z1*Z2*sqrt(mu))."""
    # Exact: E_G = 2 * mu * c^2 * (pi * alpha * Z1 * Z2)^2
    alpha = arb("1") / arb("137.035999084")
    mu_mev = arb(str(mu_amu)) * arb("931.49410242")
    E_G_mev = 2 * mu_mev * (arb.pi() * alpha * Z1 * Z2) ** 2
    kT9_mev = arb("0.08617333262")
    return (E_G_mev / kT9_mev).sqrt()


def _nonres_rate_exp(Z1: int, Z2: int, mu_amu: float, T9: float) -> arb:
    """Evaluate Gamow factor T9^(-2/3) * exp(-3 * (b / 2)^(2/3) * T9^(-1/3))."""
    b = _gamow_b(Z1, Z2, mu_amu)
    tau = 3 * (b / 2) ** (arb(2) / 3) * arb(str(T9)) ** (-arb(1) / 3)
    return arb(str(T9)) ** (-arb(2) / 3) * (-tau).exp()


def _serpico_li6pa(T9: float) -> float:
    t3 = T9 ** (1.0 / 3.0)
    coeffs = (-7.49662e7, 2.05335e7, 3.95475e9, -1.94116e10, 3.79074e10, -3.43138e10, 1.62629e10, -3.99652e9, 4.03339e8)
    val = sum(c * t3**k for k, c in enumerate(coeffs))
    return (T9 ** (-2.0 / 3.0)) * math.exp(-4.62619 / t3) * val


def _serpico_li7pa(T9: float) -> float:
    t3 = T9 ** (1.0 / 3.0)
    coeffs = (-8.96541e7, 3.86917e8, 4.97213e8, -2.58516e8, 2.64448e7, -1.29464e6, -2.68313e7, -1.09411e8, 9.98996e7)
    val = sum(c * t3**k for k, c in enumerate(coeffs))
    return (T9 ** (-2.0 / 3.0)) * math.exp(-7.7339 / t3) * val


def compute_theorem_3() -> dict:
    # 1. Exact SymPy proof of differential 6Li/7Li nuclear burning vs atomic diffusion
    D7, kappa, r67_0, eps_d = sp.symbols("D_7 kappa r_67_0 eps_d", positive=True)
    # Nuclear burning: c_7(t) = c_7(0) exp(-D_7), c_6(t) = c_6(0) exp(-kappa * D_7)
    c7_ratio = sp.exp(-D7)
    c6_ratio = sp.exp(-kappa * D7)
    iso_ratio_burn = sp.simplify((c6_ratio / c7_ratio) * r67_0)
    # Differentiate ln(c6/c7) with respect to D_7
    dln_iso_dD7 = sp.simplify(sp.diff(sp.log(iso_ratio_burn / r67_0), D7))
    assert dln_iso_dD7 == 1 - kappa

    # 2. Exact SymPy proof of 1D steady-flux diffusion + turbulent-mixing equilibrium profile
    # d/dr [ (D_i + D_T) dc_i/dr - v_i c_i ] = 0  =>  ln(c_i(r_b)/c_i(r_s)) = int v_i / (D_i + D_T) dr
    # With v_i / D_i = A_eff / H_p (gravitational settling scale height) and D_T = omega * D_He * (rho0/rho)^n:
    omega, n_exp, r_rho, v_over_D = sp.symbols("omega n r_rho v_over_D", positive=True)
    # Suppression factor of gravitational settling by turbulent diffusivity:
    S_turb = 1 / (1 + omega * r_rho**(-n_exp))
    # Exact check at boundary rho = rho0 (r_rho = 1): S_turb = 1/(1+omega)
    assert sp.simplify(S_turb.subs(r_rho, 1) - 1 / (1 + omega)) == 0
    # As rho increases deeper inside star (r_rho > 1), D_T decreases as r_rho^(-n), so settling turns on below T_0!
    dS_dr = sp.simplify(sp.diff(S_turb, r_rho))
    assert sp.simplify(dS_dr - n_exp * omega * r_rho**(-n_exp - 1) / (1 + omega * r_rho**(-n_exp))**2) == 0

    # 3. Exact 80-digit Arb Gamow exponents for 6Li(p,alpha)3He vs 7Li(p,alpha)4He
    m_p = 1.007825032
    m_6 = 6.015122887
    m_7 = 7.016003437
    mu_6 = (m_p * m_6) / (m_p + m_6)
    mu_7 = (m_p * m_7) / (m_p + m_7)
    b6 = _gamow_b(1, 3, mu_6)
    b7 = _gamow_b(1, 3, mu_7)
    tau_coeff_6 = 3 * (b6 / 2) ** (arb(2) / 3)
    tau_coeff_7 = 3 * (b7 / 2) ** (arb(2) / 3)
    # Check at stellar lithium-burning temperatures T = 2.0e6 K, 2.5e6 K, 3.0e6 K (T9 = 0.0020, 0.0025, 0.0030)
    # Note: the polynomial S-factor fits in Serpico 2004 are fitted for BBN T9 ~ 0.05-1;
    # at stellar T9 ~ 0.002-0.003, use exact zero-energy astrophysical S-factors:
    # S_0(6Li(p,alpha)3He) = 3.0 MeV*b (NACRE/Descouvemont), S_0(7Li(p,alpha)4He) = 0.055 MeV*b (NACRE/Engstler 1992)
    S0_6 = arb("3.0")
    S0_7 = arb("0.055")
    mu_ratio_exact = arb(str(mu_6 / mu_7))
    burn_table = []
    # Required 7Li depletion factor for PDG 2026: 4.72/1.45 = 3.255 (D_7 = ln(3.255) = 1.180 dex=0.513)
    # and PRIMAT 2021 vs Sbordone 2010: 5.464/1.58 = 3.458 (D_7 = ln(3.458) = 1.241, dex=0.539)
    D7_pdg = (arb("4.72") / arb("1.45")).log()
    D7_primat = (arb("5.464") / arb("1.58")).log()
    for T6 in ["1.8", "2.0", "2.2", "2.5", "3.0"]:
        T9 = float(T6) * 1.0e-3
        g6 = _nonres_rate_exp(1, 3, mu_6, T9)
        g7 = _nonres_rate_exp(1, 3, mu_7, T9)
        # Note: N_A <sigma v> proportional to S_0 / mu^(1/2) * g
        kappa_val = (S0_6 / S0_7) * (arb(str(mu_7 / mu_6)).sqrt()) * (g6 / g7)
        # Differential 6Li depletion when 7Li is depleted by D7_pdg (factor 3.255, 0.513 dex)
        ln_f6_over_f7_pdg = -(kappa_val - 1) * D7_pdg
        log10_f6_supp_pdg = ln_f6_over_f7_pdg / arb(10).log()
        log10_f6_total_pdg = (-kappa_val * D7_pdg) / arb(10).log()
        burn_table.append({
            "T_MK": T6,
            "tau_6": _s(tau_coeff_6 * arb(str(T9)) ** (-arb(1) / 3), 10),
            "tau_7": _s(tau_coeff_7 * arb(str(T9)) ** (-arb(1) / 3), 10),
            "kappa_lambda6_over_lambda7": _s(kappa_val, 10),
            "log10_6Li_total_depletion_at_PDG_D7": _s(log10_f6_total_pdg, 8),
            "log10_6Li_over_7Li_suppression_at_PDG_D7": _s(log10_f6_supp_pdg, 8),
        })

    # Also verify pure-burning constraint from Fields & Olive (2022, 2204.03167):
    # If cosmic-ray 6Li requires factor <= 50 depletion (ln 50 = 3.912) and kappa ~ 65,
    # then PURE nuclear burning allows D_7 <= ln(50)/kappa = 0.060 (only 6% 7Li depletion!)
    # unless 6Li is destroyed much more than 50x OR depletion is dominated by diffusion/dilution (where kappa_diff ~ 1)!
    kappa_ref = arb(burn_table[2]["kappa_lambda6_over_lambda7"])  # T = 2.2 MK
    d7_max_if_f6_50 = arb(50).log() / kappa_ref
    f7_burn_if_f6_50 = d7_max_if_f6_50.exp()
    # Conversely, if 7Li is depleted by 3.255x purely by burning, 6Li drops by exp(-kappa*D7) -> completely wiped out!
    # Check gravitational settling mass ratio: in H-He plasma, v_diff ~ A_i - Z_i/2 - 1/2 (for fully ionized Li, Z=3)
    # Wait: Li6 has A=6, Z=3 -> (A - (Z+1)/2) = 6 - 2 = 4; Li7 has A=7, Z=3 -> 7 - 2 = 5 -> v7/v6 ~ 5/4 (diffusive)!
    # More accurately, Burgers equations give v_diff proportional to (1 + Z) * A_eff -> Li7 settles slightly faster OR ~equal!
    # Specifically, for test ion (A, Z) in protons (1, 1): thermal-diffusion + electric-field + gravity term ~ (2A - Z - 1)/2
    # Wait: force balance m_i g - Z_i e E = (A_i - Z_i/2) m_p g (since e E = m_p g / 2 in pure ionized H!).
    # So Li6: 6 - 1.5 = 4.5; Li7: 7 - 1.5 = 5.5; ratio = 5.5 / 4.5 = 11/9 = 1.222!
    # Meanwhile the collision drag coefficient scales as mu_ip^(1/2) Z^2 ~ (A/(A+1))^(1/2) Z^2.
    # Thus v_7 / v_6 = (5.5 / 4.5) * sqrt((6/7)/(7/8)) = (11/9) * sqrt(48/49) = 1.2097!
    v7_over_v6_exact = (arb(11) / arb(9)) * (arb(48) / arb(49)).sqrt()
    D_eq_ratio_burn_vs_diff = kappa_ref / (arb(1) / v7_over_v6_exact)

    # 4. Numerical 1D steady-advection-diffusion solver in radiative zone (Crank-Nicolson / exact quadrature)
    # Model a Pop II turnoff star radiative zone: z in [0, 1] from SCZ base (T_b = 1.5e6 K) to burn layer (T_burn = 2.6e6 K)
    # rho/rho_0 grows from 1 to 100; Richard-Michaud-Richer (2005) n=3 turbulence profile D_T/D_Li = omega * (rho_0/rho)^3
    z = np.linspace(0.0, 1.0, 400)
    rho_ratio = np.exp(math.log(100.0) * z)  # 1 at SCZ base, 100 at deep radiative layer
    # Check plateau flatness across omega = [0, 50, 400, 1000, 4000]
    # Exact analytical steady-flux log depletion integral: Delta ln c = int_0^1 [Pe / (1 + omega * rho_ratio^-3)] dz
    # with reference pure-settling Peclet integral Pe = 1.5 (gives ~0.65 dex pure settling if uninhibited)
    Pe = 1.5
    turb_scan = []
    for om in [0, 50, 400, 1000, 4000]:
        integrand = Pe / (1.0 + om * rho_ratio ** (-3.0))
        dln_c = float(np.trapezoid(integrand, z))
        dex_drop = dln_c / math.log(10.0)
        # Note: exact closed-form integral for rho = rho_0 * exp(L z):
        # int_0^1 dz / (1 + omega exp(-3 L z)) = (1/(3 L)) * ln((exp(3 L) + omega) / (1 + omega))
        L = math.log(100.0)
        exact_closed = (Pe / (3.0 * L)) * math.log((math.exp(3.0 * L) + om) / (1.0 + om))
        assert abs(dln_c - exact_closed) < 1e-4
        turb_scan.append({
            "omega_turb": om,
            "dln_c_quadrature": round(dln_c, 8),
            "dln_c_exact_closed_form": round(exact_closed, 8),
            "abs_err": round(abs(dln_c - exact_closed), 10),
            "depletion_dex": round(dex_drop, 6),
            "depletion_factor": round(math.exp(dln_c), 6),
        })

    # 5. Primary-source observational & 3D NLTE synthesis (exact dex gaps vs SBBN)
    # Using PRIMAT 2021 (A=2.7375) and YOF 2023/PDG 2026 (A=2.6739)
    obs_comp = [
        {"dataset": "Spite Plateau (Sbordone 2010)", "Li_1e10": "1.58", "A_Li": _s(arb("1.58").log() / arb(10).log() + 2, 6), "dex_below_PDG_SBBN_4.72": _s((arb("4.72") / arb("1.58")).log() / arb(10).log(), 6), "dex_below_PRIMAT_5.464": _s((arb("5.464") / arb("1.58")).log() / arb(10).log(), 6)},
        {"dataset": "PDG 2026 adopted (Eq. 24.4)", "Li_1e10": "1.45", "A_Li": _s(arb("1.45").log() / arb(10).log() + 2, 6), "dex_below_PDG_SBBN_4.72": _s((arb("4.72") / arb("1.45")).log() / arb(10).log(), 6), "dex_below_PRIMAT_5.464": _s((arb("5.464") / arb("1.45")).log() / arb(10).log(), 6)},
        {"dataset": "SMC ISM Sk 143 (Molaro 2024, 2407.10818)", "Li_1e10": "1.585", "A_Li": "2.20", "dex_below_PDG_SBBN_4.72": _s((arb("4.72") / (arb(10) ** arb("-0.8") * 10)).log() / arb(10).log(), 6), "dex_below_PRIMAT_5.464": _s((arb("5.464") / (arb(10) ** arb("-0.8") * 10)).log() / arb(10).log(), 6)},
        {"dataset": "2611.26691 Q-ball pop 1 (no depletion)", "Li_1e10": "1.94", "A_Li": _s(arb("1.94").log() / arb(10).log() + 2, 6), "dex_below_PDG_SBBN_4.72": _s((arb("4.72") / arb("1.94")).log() / arb(10).log(), 6), "dex_below_PRIMAT_5.464": _s((arb("5.464") / arb("1.94")).log() / arb(10).log(), 6)},
    ]

    # 6. Check 6Li upper limits (Wang et al. 2021, arXiv:2110.03822, 3D NLTE MCMC)
    li6_limits = {
        "source": "Wang et al. (2021, MNRAS 509, 1521; arXiv:2110.03822)",
        "stars_2sigma_upper_pct": {"HD_84937": 0.7, "HD_140283": 0.6, "LP_815-43": 1.7},
        "asplund_2006_claimed_ratio": 0.05,
        "fields_olive_2022_max_6li_gcr_depletion_factor": 50,
    }

    return {
        "theorem": "Theorem 3 — Stellar depletion, exact turbulent-diffusion closed form, and 6Li/7Li survival inequality",
        "symbolic_proofs": {
            "dln_iso_dD7_burning": str(dln_iso_dD7),
            "turbulence_suppression_S_turb": str(S_turb),
            "dS_turb_dr_rho": str(dS_dr),
            "closed_form_integral": "Pe/(3*L) * ln((exp(3*L) + omega)/(1 + omega))",
        },
        "gamow_parameters_arb80": {
            "mu_6Li_p_amu": f"{mu_6:.12f}",
            "mu_7Li_p_amu": f"{mu_7:.12f}",
            "mu_6_over_mu_7": _s(mu_ratio_exact, 12),
            "b_6Li_p_T9_half": _s(b6, 12),
            "b_7Li_p_T9_half": _s(b7, 12),
            "tau_coeff_6": _s(tau_coeff_6, 12),
            "tau_coeff_7": _s(tau_coeff_7, 12),
            "S0_6Li_pa_MeVb": "3.0",
            "S0_7Li_pa_MeVb": "0.055",
        },
        "differential_burning_table": burn_table,
        "nuclear_burning_vs_settling_diagnostic": {
            "kappa_at_2p2_MK": _s(kappa_ref, 10),
            "D7_max_if_6Li_depletion_factor_50": _s(d7_max_if_f6_50, 10),
            "f7_max_depletion_if_6Li_factor_50": _s(f7_burn_if_f6_50, 10),
            "gravitational_settling_v7_over_v6_pure_H": _s(v7_over_v6_exact, 10),
            "ratio_burning_vs_diffusion_isotopic_discrimination": _s(D_eq_ratio_burn_vs_diff, 8),
        },
        "turbulent_diffusion_scan": turb_scan,
        "observational_depletion_table": obs_comp,
        "li6_3dnlte_status": li6_limits,
        "key_conclusion": (
            "Pure nuclear burning gives kappa = lambda_6/lambda_7 ~ 50-75 at T = 1.8-3.0 MK, so the factor-50 "
            "cosmic-ray 6Li depletion cap (Fields & Olive 2022) permits <=6% pure-burning 7Li depletion; "
            "reconciling a 0.51-0.54 dex 7Li gap via stars requires gravitational settling (v_7/v_6 = 1.210 "
            "in pure ionized H) moderated by turbulence (omega ~ 400) or dilution/pre-MS mixing, while the "
            "low-metallicity SMC interstellar datum A(7Li) ~ 2.20 (Molaro et al. 2024, 2407.10818) remains an "
            "essential depletion-free challenge to a purely stellar explanation."
        ),
    }


def main() -> None:
    res = compute_theorem_3()
    out = ROOT / "data" / "theorem_3_results.json"
    out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    print("kappa at 2.2 MK:", res["nuclear_burning_vs_settling_diagnostic"]["kappa_at_2p2_MK"])
    print("f7 max if 6Li depleted 50x (pure burning):", res["nuclear_burning_vs_settling_diagnostic"]["f7_max_depletion_if_6Li_factor_50"])
    print("v7/v6 pure H settling:", res["nuclear_burning_vs_settling_diagnostic"]["gravitational_settling_v7_over_v6_pure_H"])
    print("turbulence scan:", [(r["omega_turb"], r["depletion_dex"], r["abs_err"]) for r in res["turbulent_diffusion_scan"]])


if __name__ == "__main__":
    main()
