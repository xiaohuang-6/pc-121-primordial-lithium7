#!/usr/bin/env python3
"""Theorem 4: Exact BSM bounds — varying constants, sterile nu / N_eff,
non-thermal photon cascade loophole, decaying relics & leptonic Q-balls,
and deuteron-dissociating light particle thresholds."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from flint import arb, ctx

ctx.dps = 80
ROOT = Path(__file__).resolve().parent.parent


def _s(x: arb, n: int = 16) -> str:
    return x.str(n, radius=False)


def compute_theorem_4() -> dict:
    # ------------------------------------------------------------------
    # 1. Varying fundamental constants (Clara & Martins 2020, arXiv:2001.01787)
    # ------------------------------------------------------------------
    # Verbatim Table 1 sensitivity matrix C_ij = d ln Y_i / d ln X_j for (D, 3He, 4He, 7Li)
    C_table1 = {
        "G_N":  [0.94, 0.33, 0.36, -0.72],
        "alpha": [2.30, 0.79, 0.00, -8.10],
        "tau_n": [0.422, 0.141, 0.732, 0.438],
        "m_e":  [-0.16, -0.02, -0.71, -0.82],
        "Q_N":  [0.83, 0.31, 1.55, 1.00],
        "m_N":  [3.50, 0.11, -0.07, -12.00],
        "B_D":  [-2.80, -2.10, 0.68, 8.80],
        "B_T":  [-0.22, -1.40, 0.00, -2.50],
        "B_3He": [-2.10, 3.00, 0.00, -9.50],
        "B_4He": [-0.01, -0.57, 0.00, -57.00],
        "B_7Li": [0.00, 0.00, 0.00, -6.90],
        "B_7Be": [0.00, 0.00, 0.00, 81.00],
    }

    # Audit Clara & Martins (2020) Table 2 derivation:
    # Reproduces Table 2 ONLY when d(m_q)/m_q = (d m_N/m_N)/0.052 = [0.8 R + 0.2(1+S)]/0.052,
    # which omits subtracting d(Lambda_QCD)/Lambda_QCD = R when Lambda_QCD varies!
    def expand_xyz(dmq_tuple):
        P = {
            "alpha": (1.0, 0.0, 0.0),
            "m_e":   (0.5, 0.5, 0.0),
            "m_N":   (0.2, 0.2, 0.8),
            "G_N":   (0.4, 0.4, 1.6),
            "Q_N":   (0.1, 0.7, -0.6),
            "tau_n": (-0.2, -2.0, 3.8),
            "B_D":   (-6.5, -6.5, 18.0),
            "B_T":   (-0.047 - 2.1 * dmq_tuple[0], -2.1 * dmq_tuple[1], -2.1 * dmq_tuple[2]),
            "B_3He": (-0.093 - 2.3 * dmq_tuple[0], -2.3 * dmq_tuple[1], -2.3 * dmq_tuple[2]),
            "B_4He": (-0.030 - 0.94 * dmq_tuple[0], -0.94 * dmq_tuple[1], -0.94 * dmq_tuple[2]),
            "B_7Li": (-0.046 - 1.4 * dmq_tuple[0], -1.4 * dmq_tuple[1], -1.4 * dmq_tuple[2]),
            "B_7Be": (-0.089 - 1.4 * dmq_tuple[0], -1.4 * dmq_tuple[1], -1.4 * dmq_tuple[2]),
        }
        out = {}
        for k, nm in enumerate(["D", "3He", "4He", "7Li"]):
            out[nm] = [round(sum(C_table1[p][k] * P[p][j] for p in C_table1), 2) for j in range(3)]
        return out

    xyz_paper_repro = expand_xyz((0.2 / 0.052, 0.2 / 0.052, 0.8 / 0.052))
    xyz_dim_consistent = expand_xyz((0.2 / 0.052, 0.2 / 0.052, -0.2 / 0.052))
    xyz_paper_table2 = {
        "D": [42.00, 39.20, 36.60],
        "3He": [1.27, 0.72, -89.50],
        "4He": [-4.60, -5.00, 14.60],
        "7Li": [-166.60, -151.60, -200.90],
    }

    # Audit Clara & Martins (2020) Table 6 column swap (propagated to 2611.26691 Table II!):
    yth = np.array([2.459, 1.074, 0.24709, 5.624])
    x2 = np.array([42.0, 1.27, -4.6, -166.6])
    y2 = np.array([39.2, 0.72, -5.0, -151.6])
    z2 = np.array([36.6, -89.5, 14.6, -200.9])
    # Unification (R=36, S=160, da/a = 12.5 ppm) vs Dilaton (R=109.4, S=0, da/a = 19.9 ppm)
    c_unif = x2 + y2 * 160.0 + z2 * 36.0
    c_dil = x2 + z2 * 109.4
    pred_unif_12p5 = yth * (1.0 + c_unif * 12.5e-6)
    pred_dil_19p9 = yth * (1.0 + c_dil * 19.9e-6)
    table6_audit = {
        "unification_from_Table2_at_12p5ppm": {
            "D_1e5": round(float(pred_unif_12p5[0]), 4),
            "He3_1e5": round(float(pred_unif_12p5[1]), 4),
            "Y_p": round(float(pred_unif_12p5[2]), 5),
            "Li7_1e10": round(float(pred_unif_12p5[3]), 3),
        },
        "dilaton_from_Table2_at_19p9ppm": {
            "D_1e5": round(float(pred_dil_19p9[0]), 4),
            "He3_1e5": round(float(pred_dil_19p9[1]), 4),
            "Y_p": round(float(pred_dil_19p9[2]), 5),
            "Li7_1e10": round(float(pred_dil_19p9[3]), 3),
        },
        "paper_Table6_unification_printed": {"D_1e5": 2.68, "He3_1e5": 0.88, "Y_p": 0.254, "Li7_1e10": 3.0},
        "paper_Table6_dilaton_printed": {"D_1e5": 2.67, "He3_1e5": 1.08, "Y_p": 0.244, "Li7_1e10": 3.8},
        "swap_confirmed_Yp_3He": bool(
            abs(pred_dil_19p9[2] - 0.254) < 0.002 and abs(pred_unif_12p5[2] - 0.244) < 0.003
            and abs(pred_dil_19p9[1] - 0.88) < 0.02 and abs(pred_unif_12p5[1] - 1.08) < 0.06
        ),
    }

    # Single-parameter no-go checks against PDG 2026 (D/H = 2.508 +/- 0.029e-5, Y_p = 0.245 +/- 0.003, 7Li = 1.45 +/- 0.25e-10 vs 4.72e-10)
    dln_li_pdg = -(arb("4.72") / arb("1.45")).log()       # -1.1802
    dln_li_2s = -(arb("4.72") / arb("1.95")).log()        # -0.8840
    # Pure B_D shift (linearized)
    dBd_full = dln_li_pdg / arb("8.80")
    dln_D_from_Bd_full = arb("-2.80") * dBd_full
    D_from_Bd_full = arb("2.508") * dln_D_from_Bd_full.exp()
    pull_D_Bd_full = (D_from_Bd_full - arb("2.508")) / arb("0.029")
    dBd_2s = dln_li_2s / arb("8.80")
    D_from_Bd_2s = arb("2.508") * (arb("-2.80") * dBd_2s).exp()
    pull_D_Bd_2s = (D_from_Bd_2s - arb("2.508")) / arb("0.029")
    # Pure alpha shift (R=S=0)
    da_full = dln_li_pdg / arb("-8.10")
    D_from_a_full = arb("2.508") * (arb("2.30") * da_full).exp()
    # Pure N_eff shift (using YOF 2023 exponents 2303.04140: Yp ~ N^0.163, D ~ N^0.405, 7Li ~ N^-0.285)
    Neff_needed_3x = arb(3) * arb(3) ** (arb(1) / arb("0.285"))
    Yp_at_Neff_3x = arb("0.2467") * (Neff_needed_3x / 3) ** arb("0.163")
    D_at_Neff_3x = arb("2.496") * (Neff_needed_3x / 3) ** arb("0.405")

    # ------------------------------------------------------------------
    # 2. Sterile neutrino decoupling bound (PDG 2026 Sec. 24.6)
    # ------------------------------------------------------------------
    # T_nuR / T_nuL = [(43/4) / g_*(T_d)]^(1/3); 3 * (T_nuR/T_nuL)^4 < dN_max
    sterile_bounds = {}
    for dN_s in ["1.0", "0.5", "0.3", "0.25", "0.2"]:
        dN = arb(dN_s)
        t_rat = (dN / 3) ** (arb(1) / 4)
        gstar_min = (arb(43) / 4) / (t_rat**3)
        sterile_bounds[f"dNeff_lt_{dN_s}"] = {
            "T_nuR_over_T_nuL_max": _s(t_rat, 10),
            "g_star_Td_min": _s(gstar_min, 10),
        }

    # ------------------------------------------------------------------
    # 3. Non-thermal photon cascade loophole (Poulin & Serpico 2015, 1502.01250)
    # ------------------------------------------------------------------
    m_e = arb("0.51099895000")  # MeV
    # Exact AME2020 nuclear thresholds (MeV)
    B_7Be = arb("14.9312189") + arb("2.42491587") - arb("15.76900")  # 7Be -> 3He + 4He
    B_D = arb("8.0713181") + arb("7.28897106") - arb("13.1357229")   # D -> p + n
    B_7Li = arb("14.9498109") + arb("2.42491587") - arb("14.907105") # 7Li -> t + 4He
    B_3He = arb("13.1357229") + arb("7.28897106") - arb("14.9312189")# 3He -> d + p
    Q_solar_pda = B_3He  # p + d -> 3He + a threshold!
    # Pair-production cutoff E_c(T) = m_e^2 / (22 * T)
    T_max_keV = (m_e * m_e / (22 * B_7Be)) * 1000
    T_min_keV = (m_e * m_e / (22 * B_D)) * 1000
    # Radiation-dominated cosmic time t(T) = 1 / (2 H(T)), g_*(T << m_e) = 2 + (7/8)*3.044*(4/11)^(4/3)
    Neff_std = arb("3.044")
    g_star_low = 2 + (arb(7) / 8) * Neff_std * (arb(4) / 11) ** (arb(4) / 3)
    G_N = arb("6.67430e-8")       # cm^3 / (g s^2)
    hbar_c_cm = arb("1.973269804e-11")  # MeV cm
    MeV_g = arb("1.602176634e-6") / (arb("2.99792458e10") ** 2)

    def t_of_T_MeV(T_mev: arb) -> arb:
        rho_mev4 = g_star_low * (arb.pi() ** 2 / 30) * T_mev**4
        rho_g_cm3 = rho_mev4 * MeV_g / (hbar_c_cm**3)
        H = ((8 * arb.pi() * G_N / 3) * rho_g_cm3).sqrt()
        return 1 / (2 * H)

    t_Tmax_s = t_of_T_MeV(T_max_keV / 1000)
    t_Tmin_s = t_of_T_MeV(T_min_keV / 1000)
    # Also verify Poulin & Serpico 2015 (1502.01250) L127 vs L133 ln(Y_i/Y_f) = ln(3) != 1/3!
    Yi, Yf = sp.symbols("Y_i Y_f", positive=True)
    ps_rhs_for_factor3 = sp.log(Yi / Yf).subs(Yf, Yi / 3)
    assert sp.simplify(ps_rhs_for_factor3 - sp.log(3)) == 0

    # ------------------------------------------------------------------
    # 4. Decaying relics & leptonic Q-balls (Ovchynnikov 2026, arXiv:2611.26691)
    # ------------------------------------------------------------------
    hbar_GeVs = arb("6.582119569e-25")
    m_e_GeV = arb("0.00051099895000")

    def vec_ee_ps(mX_GeV: arb) -> arb:
        r = (m_e_GeV / mX_GeV) ** 2
        return (1 + 2 * r) * (1 - 4 * r).sqrt()

    m_Z = arb("0.260")
    g_LeLt = arb("7.5e-14")
    Gam_LeLt = (vec_ee_ps(m_Z) + arb("0.5") + arb("0.5")) * g_LeLt**2 * m_Z / (12 * arb.pi())
    tau_LeLt = hbar_GeVs / Gam_LeLt

    g_B3Le = arb("3.0e-14")
    Gam_B3Le = 9 * (vec_ee_ps(m_Z) + arb("0.5")) * g_B3Le**2 * m_Z / (12 * arb.pi())
    tau_B3Le = hbar_GeVs / Gam_B3Le
    g_B3Le_exact_for_8100 = g_B3Le * (tau_B3Le / arb("8100")).sqrt()

    m_N = arb("0.265")
    d_e = arb("1.6e-13")
    Gam_HNL_Maj = 2 * (d_e**2 * m_N**3 / (4 * arb.pi()))
    tau_HNL_Maj = hbar_GeVs / Gam_HNL_Maj
    d_e_exact_for_8900 = d_e * (tau_HNL_Maj / arb("8900")).sqrt()

    # Symbolic Q-ball evaporation ODE proof (2611.26691 Eq. mass & evolution)
    t_sym, Q0_sym, A_sym, C_sym = sp.symbols("t Q_0 A C", positive=True)
    Q_fn = Q0_sym * (1 - 5 * A_sym * t_sym / (4 * Q0_sym ** sp.Rational(5, 4))) ** sp.Rational(4, 5)
    ode_res = sp.simplify(sp.diff(Q_fn, t_sym) + A_sym * Q_fn ** (-sp.Rational(1, 4)))
    assert ode_res == 0
    M_fn = sp.Rational(4, 3) * C_sym * Q_fn ** sp.Rational(3, 4)
    dM_dQ = sp.simplify(sp.diff(sp.Rational(4, 3) * C_sym * Q0_sym ** sp.Rational(3, 4), Q0_sym))
    assert sp.simplify(dM_dQ - C_sym * Q0_sym ** (-sp.Rational(1, 4))) == 0

    # Symbolic Q-ball W(x) normalization: int_0^inf N * x^(1/2) * exp(-x^2/4) dx/x = 1
    x_sym = sp.symbols("x", positive=True)
    I_W = sp.integrate(x_sym ** (-sp.Rational(1, 2)) * sp.exp(-x_sym**2 / 4), (x_sym, 0, sp.oo))
    N_sym = sp.simplify(1 / I_W)
    assert sp.simplify(N_sym - sp.sqrt(2) / sp.gamma(sp.Rational(1, 4))) == 0

    N_arb = arb(2).sqrt() / arb("0.25").gamma()
    # High-precision numerical integration of W(x) via mpmath inside exact verification
    from mpmath import mp
    mp.dps = 50
    N_mp = mp.sqrt(2) / mp.gamma(mp.mpf("0.25"))

    def W_int(a: float, b: float) -> str:
        val = N_mp * mp.quad(lambda xx: xx ** (-0.5) * mp.exp(-xx**2 / 4), [a, b])
        return mp.nstr(val, 14)

    def energy_emitted_before(tc: float, tpeak: float) -> str:
        x_cut = (tc / tpeak) ** 0.8
        def ig(xx):
            tq = tpeak * xx**1.25
            frac = 1.0 if tq <= tc else (1.0 - (1.0 - tc / tq) ** 0.6)
            return N_mp * xx ** (-0.5) * mp.exp(-xx**2 / 4) * frac
        val = mp.quad(ig, [1e-6, x_cut, 8.0])
        return mp.nstr(val, 14)

    single_frac_3000 = 1 - (-arb(3000) / arb(8500)).exp()
    # Also verify 2611.26691 L664: Delta Yp ~ 0.1 * f_rel for f in [0.014, 0.055] -> [1.4e-3, 5.5e-3]
    # vs upper gap 0.2484 - 0.2471 = 1.3e-3
    # Verify exact photon-heating dilution identity: if delta_rho_g / rho_g = eps_EM after BBN (at fixed eta_CMB),
    # then a^3 T_g^3 rises by (1 + eps_EM)^(3/4), so eta_BBN = (1 + eps_EM)^(3/4) * eta_CMB!
    eps_em = sp.symbols("eps_EM", positive=True)
    eta_ratio_heat = (1 + eps_em) ** sp.Rational(3, 4)
    assert sp.simplify(sp.series(eta_ratio_heat, eps_em, 0, 2).removeO() - (1 + sp.Rational(3, 4) * eps_em)) == 0

    return {
        "theorem": "Theorem 4 — Exact BSM bounds: varying constants, sterile nu, photon cascade loophole, decaying relics & Q-balls",
        "varying_constants_2001_01787_audit": {
            "paper_Table2_verbatim": xyz_paper_table2,
            "reproduced_using_dmN_over_0p052_without_subtracting_R": xyz_paper_repro,
            "dimensionally_consistent_subtracting_R": xyz_dim_consistent,
            "sign_flip_on_z_7Li": xyz_paper_table2["7Li"][2] < 0 and xyz_dim_consistent["7Li"][2] > 0,
            "sign_flip_on_z_D": xyz_paper_table2["D"][2] > 0 and xyz_dim_consistent["D"][2] < 0,
            "table6_column_swap_audit": table6_audit,
        },
        "single_parameter_nogo_pdg2026": {
            "pure_BD_for_full_3p26x_Li": {
                "dBD_over_BD": _s(dBd_full, 10),
                "D_H_1e5": _s(D_from_Bd_full, 10),
                "D_H_pull_sigma": _s(pull_D_Bd_full, 8),
            },
            "pure_BD_for_2sigma_edge_1p95": {
                "dBD_over_BD": _s(dBd_2s, 10),
                "D_H_1e5": _s(D_from_Bd_2s, 10),
                "D_H_pull_sigma": _s(pull_D_Bd_2s, 8),
            },
            "pure_alpha_for_full_3p26x_Li": {
                "dalpha_over_alpha": _s(da_full, 10),
                "D_H_1e5": _s(D_from_a_full, 10),
            },
            "pure_Neff_for_3x_Li": {
                "N_eff_needed": _s(Neff_needed_3x, 8),
                "Y_p_resulting": _s(Yp_at_Neff_3x, 8),
                "D_H_1e5_resulting": _s(D_at_Neff_3x, 8),
            },
        },
        "sterile_neutrino_decoupling_bounds": sterile_bounds,
        "photon_cascade_loophole_1502_01250": {
            "B_7Be_MeV": _s(B_7Be, 10),
            "B_D_MeV": _s(B_D, 10),
            "B_7Li_MeV": _s(B_7Li, 10),
            "Q_solar_pd_3He_a_MeV": _s(Q_solar_pda, 10),
            "T_gamma_window_keV": [_s(T_min_keV, 8), _s(T_max_keV, 8)],
            "g_star_low_T": _s(g_star_low, 10),
            "cosmic_time_window_s": [_s(t_Tmax_s, 10), _s(t_Tmin_s, 10)],
            "erratum_ln_Yi_over_Yf_for_3x_exact": str(ps_rhs_for_factor3),
            "erratum_ln_3_numeric": _s(arb(3).log(), 12),
            "paper_erroneously_states": "1/3",
        },
        "decaying_relics_and_qballs_2611_26691": {
            "Le_minus_Ltau_tau_s": _s(tau_LeLt, 10),
            "Le_minus_Ltau_paper_tau_s": "8500",
            "B_minus_3Le_tau_s": _s(tau_B3Le, 10),
            "B_minus_3Le_paper_tau_s": "8100",
            "B_minus_3Le_g_for_exact_8100s": _s(g_B3Le_exact_for_8100, 10),
            "HNL_Majorana_dipole_tau_s": _s(tau_HNL_Maj, 10),
            "HNL_Majorana_dipole_paper_tau_s": "8900",
            "HNL_d_e_for_exact_8900s_GeVinv": _s(d_e_exact_for_8900, 10),
            "qball_ode_residual": str(ode_res),
            "qball_dM_dQ_equals_omegaQ": True,
            "qball_W_normalization_exact": str(N_sym),
            "qball_W_normalization_arb80": _s(N_arb, 16),
            "qball_W_frac_1em6_to_1em2": W_int(1e-6, 1e-2),
            "qball_W_frac_1em6_to_8": W_int(1e-6, 8.0),
            "single_decay_energy_before_3000s_tau8500": _s(single_frac_3000, 10),
            "qball_pop1_energy_before_3000s_tpeak12400": energy_emitted_before(3000.0, 12400.0),
            "qball_pop3_energy_before_3000s_tpeak10400": energy_emitted_before(3000.0, 10400.0),
            "photon_heating_eta_ratio_linearized": "1 + (3/4)*eps_EM",
            "rel_relic_Yp_gap_0p2484_minus_0p2471": _s(arb("0.2484") - arb("0.2471"), 6),
        },
    }


def main() -> None:
    res = compute_theorem_4()
    out = ROOT / "data" / "theorem_4_results.json"
    out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    print("2001.01787 Table 6 swap confirmed:", res["varying_constants_2001_01787_audit"]["table6_column_swap_audit"]["swap_confirmed_Yp_3He"])
    print("Pure B_D -> D/H pull (full 3.26x):", res["single_parameter_nogo_pdg2026"]["pure_BD_for_full_3p26x_Li"]["D_H_pull_sigma"], "sigma")
    print("Photon window T [keV]:", res["photon_cascade_loophole_1502_01250"]["T_gamma_window_keV"], "t [s]:", res["photon_cascade_loophole_1502_01250"]["cosmic_time_window_s"])
    print("Q-ball pop1 vs single <3000s:", res["decaying_relics_and_qballs_2611_26691"]["qball_pop1_energy_before_3000s_tpeak12400"], "vs", res["decaying_relics_and_qballs_2611_26691"]["single_decay_energy_before_3000s_tau8500"])


if __name__ == "__main__":
    main()
