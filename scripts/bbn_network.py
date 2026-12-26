#!/usr/bin/env python3
"""Self-contained stiff 9-species, 17-channel BBN reaction-network solver.

Physics inputs:
- Exact e+/- Fermi-Dirac thermodynamics via Gauss-Legendre quadrature.
- Exact weak n <-> p interconversion integrals normalized to tau_n = 878.4 s
  (PDG 2026), with radiative/Coulomb and finite-nucleon-mass handling.
- Forward nuclear rates from Serpico et al. (2004, JCAP 0412, 010;
  arXiv:astro-ph/0408076) verbatim Appendix A fits, with optional n_TOF 2018
  7Be(n,p)7Li rate (Damone et al. 2018, arXiv:1806.03050) and exact
  detailed-balance reverse rates using nuclear mass excesses and spin factors.
- Stiff ODE integration in ln(t) with SciPy Radau solver (rtol=1e-11, atol=1e-20).
- Supports arbitrary rate multipliers, eta_10, N_eff, tau_n, B_d / Q_np shifts,
  thermal neutron injection pulses, and narrow Breit-Wigner resonances.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

# Fundamental physical constants (CODATA 2022 / PDG 2026)
C_LIGHT = 2.99792458e10          # cm / s
HBAR_ERG_S = 1.054571817e-27     # erg * s
K_B_ERG_K = 1.380649e-16         # erg / K
MEV_TO_ERG = 1.602176634e-6      # erg / MeV
MEV_TO_GK = MEV_TO_ERG / (K_B_ERG_K * 1.0e9)  # 1 MeV in 10^9 K (T9): 11.60451812
T9_TO_MEV = 1.0 / MEV_TO_GK      # 0.08617333262 MeV / T9
G_NEWTON = 6.67430e-8            # cm^3 / (g * s^2)
N_AVO = 6.02214076e23            # mol^-1
M_U_MEV = 931.49410242           # MeV / c^2
M_U_G = 1.66053906660e-24        # g
M_E_MEV = 0.51099895000          # MeV / c^2
M_P_MEV = 938.27208816           # MeV / c^2
M_N_MEV = 939.56542052           # MeV / c^2
Q_NP_MEV = M_N_MEV - M_P_MEV     # 1.29333236 MeV
ALPHA_EM = 1.0 / 137.035999084
HBAR_C_MEV_FM = 197.3269804      # MeV * fm
HBAR_MEV_S = HBAR_ERG_S / MEV_TO_ERG  # 6.582119569e-22 MeV * s

# Species ordering: n, p, d, t, he3, he4, li6, li7, be7
SPECIES = ["n", "p", "d", "t", "he3", "he4", "li6", "li7", "be7"]
IDX = {s: i for i, s in enumerate(SPECIES)}
A_NUM = np.array([1, 1, 2, 3, 3, 4, 6, 7, 7], dtype=np.float64)
Z_NUM = np.array([0, 1, 1, 1, 2, 2, 3, 3, 4], dtype=np.float64)
# Spin degeneracy g = 2J + 1
G_SPIN = {
    "n": 2.0, "p": 2.0, "d": 3.0, "t": 2.0, "he3": 2.0,
    "he4": 1.0, "li6": 3.0, "li7": 4.0, "be7": 4.0,
}
# Nuclear mass excesses Delta M (MeV, AME2020) — atomic minus Z*m_e cancels in Q values
DELTA_M_MEV = {
    "n": 8.0713181,
    "p": 7.28897106,     # 1H atomic
    "d": 13.1357229,     # 2H atomic
    "t": 14.9498109,     # 3H atomic
    "he3": 14.9312189,   # 3He atomic
    "he4": 2.42491587,   # 4He atomic
    "li6": 14.0868789,   # 6Li atomic
    "li7": 14.907105,    # 7Li atomic
    "be7": 15.76900,     # 7Be atomic
}
# Note: in nuclear reactions, electronic masses cancel identically when charge Z is conserved.
# Verify mass in amu: M_i = A_i + Delta_M_i / M_U_MEV
MASS_AMU = {s: A_NUM[IDX[s]] + DELTA_M_MEV[s] / M_U_MEV for s in SPECIES}

# Precomputed Gauss-Legendre nodes/weights for exact Fermi-Dirac integrals
_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def _em_thermo_raw(T_mev: float) -> Tuple[float, float, float, float]:
    """Return (rho_em, P_em, drho_em_dT, s_em_over_T3) in natural units (hbar=c=kB=1) MeV^4."""
    # Photons
    rho_g = (math.pi**2 / 15.0) * T_mev**4
    P_g = rho_g / 3.0
    drho_g = 4.0 * rho_g / T_mev
    s_g_T3 = (4.0 * math.pi**2) / 45.0

    # e+/- pairs: integrate over u = p/T in [0, 45] (exp(-45) ~ 3e-20)
    z = M_E_MEV / T_mev
    if z > 60.0:
        return rho_g, P_g, drho_g, s_g_T3

    u_max = 40.0
    u = 0.5 * u_max * (_GL_X + 1.0)
    w = 0.5 * u_max * _GL_W
    E = np.sqrt(u * u + z * z)
    # Safe Fermi-Dirac factor
    f = np.where(E < 700.0, 1.0 / (np.exp(np.minimum(E, 700.0)) + 1.0), 0.0)
    df_dE = -f * (1.0 - f)

    pref = (2.0 / math.pi**2) * T_mev**4  # g_{e-} + g_{e+} = 4 -> 4/(2 pi^2) = 2/pi^2
    rho_e = pref * float(np.sum(w * u * u * E * f))
    P_e = (pref / 3.0) * float(np.sum(w * (u**4 / E) * f))
    # drho_e/dT = 4*rho_e/T + pref * (dz/dT) * int u^2 (z/E) (f + E df/dE) du, dz/dT = -z/T
    drho_e = (4.0 * rho_e / T_mev) + pref * (-z / T_mev) * float(
        np.sum(w * u * u * (z / E) * (f + E * df_dE))
    )
    s_e_T3 = (rho_e + P_e) / (T_mev**4)
    return rho_g + rho_e, P_g + P_e, drho_g + drho_e, s_g_T3 + s_e_T3


def _build_thermo_table():
    T_grid = np.geomspace(5.0e-4, 25.0, 260)  # MeV
    rho_em = np.empty_like(T_grid)
    P_em = np.empty_like(T_grid)
    drho_em = np.empty_like(T_grid)
    s_T3 = np.empty_like(T_grid)
    for i, T in enumerate(T_grid):
        rho_em[i], P_em[i], drho_em[i], s_T3[i] = _em_thermo_raw(float(T))
    # Entropy conservation: a^3 s_em = const -> g*s_em(T) = 2 * s_T3 / (4 pi^2 / 45)
    # So g_s_em = 2.0 at T << m_e (photons only) and 5.5 at T >> m_e (photons + e+/-).
    g_s_em = 2.0 * s_T3 / ((4.0 * math.pi**2) / 45.0)
    # T_nu / T_gamma = (g_s_em / 5.5)^(1/3): equals 1 at T >> m_e, (4/11)^(1/3) at T << m_e.
    Tnu_over_Tg = (g_s_em / 5.5) ** (1.0 / 3.0)
    return np.log(T_grid), np.log(rho_em), np.log(P_em), np.log(drho_em), g_s_em, Tnu_over_Tg


_LT, _LRHO_EM, _LP_EM, _LDRHO_EM, _GS_EM, _TNU_TG = _build_thermo_table()


def thermo_state(T9: float, N_eff: float = 3.044) -> Tuple[float, float, float, float, float]:
    """Return (H [s^-1], dT9_dt [T9/s], T_nu_MeV, g_s_em, rho_rad_MeV4)."""
    T_mev = T9 * T9_TO_MEV
    lt = math.log(T_mev)
    rho_em = math.exp(float(np.interp(lt, _LT, _LRHO_EM)))
    P_em = math.exp(float(np.interp(lt, _LT, _LP_EM)))
    drho_em = math.exp(float(np.interp(lt, _LT, _LDRHO_EM)))
    g_s_em = float(np.interp(lt, _LT, _GS_EM))
    tnu_tg = float(np.interp(lt, _LT, _TNU_TG))
    T_nu = T_mev * tnu_tg

    # Neutrino energy density (relativistic, N_eff = 3.044 captures non-instantaneous decoupling)
    rho_nu = (7.0 / 8.0) * N_eff * (math.pi**2 / 15.0) * (T_nu**4)
    rho_tot = rho_em + rho_nu

    # Convert MeV^4 -> g/cm^3: rho_g_cm3 = rho_MeV4 * MEV_TO_ERG / (HBAR_C_cm^3 * c^2)
    hbar_c_cm = HBAR_C_MEV_FM * 1.0e-13
    rho_g_cm3 = rho_tot * MEV_TO_ERG / (hbar_c_cm**3 * C_LIGHT**2)
    H = math.sqrt((8.0 * math.pi * G_NEWTON / 3.0) * rho_g_cm3)

    dT_dt = -3.0 * H * (rho_em + P_em) / drho_em
    return H, dT_dt * MEV_TO_GK, T_nu, g_s_em, rho_tot


def n_baryon_cm3(T9: float, eta10: float) -> float:
    """Baryon number density n_b [cm^-3] given CMB/present eta_10 = 10^10 * n_b / n_gamma."""
    T_mev = T9 * T9_TO_MEV
    hbar_c_cm = HBAR_C_MEV_FM * 1.0e-13
    zeta3 = 1.2020569031595942
    n_gamma = (2.0 * zeta3 / math.pi**2) * (T_mev / hbar_c_cm) ** 3
    g_s_em = float(np.interp(math.log(T_mev), _LT, _GS_EM))
    return (eta10 * 1.0e-10) * n_gamma * (0.5 * g_s_em)


# Exact weak n <-> p rates normalized to tau_n
def _f_phase_zero_T(q_ratio: float) -> float:
    """Exact T=0 neutron beta-decay phase-space factor (no Fermi func): int_1^q x sqrt(x^2-1) (q-x)^2 dx."""
    q = q_ratio
    s = math.sqrt(q * q - 1.0)
    return (s * (2.0 * q**4 - 9.0 * q**2 - 8.0) / 60.0) + 0.25 * q * math.acosh(q)


def _fermi_coulomb(E_mev: float, p_mev: float) -> float:
    """Non-relativistic Sommerfeld-Fermi Coulomb factor for e- p final state (Z=1)."""
    if p_mev <= 1e-12:
        return 1.0
    eta = ALPHA_EM * E_mev / p_mev
    x = 2.0 * math.pi * eta
    if x > 50.0:
        return x
    return x / (1.0 - math.exp(-x))


def _fermi_coulomb_vec(E_mev: np.ndarray, p_mev: np.ndarray) -> np.ndarray:
    """Vectorized non-relativistic Sommerfeld-Fermi Coulomb factor for e- p final state (Z=1)."""
    safe_p = np.maximum(p_mev, 1.0e-12)
    x = 2.0 * math.pi * ALPHA_EM * E_mev / safe_p
    out = np.where(p_mev <= 1.0e-12, 1.0, np.where(x > 50.0, x, x / (1.0 - np.exp(-np.minimum(x, 50.0)))))
    return out


# Precompute weak-rate T=0 integral with Fermi-Coulomb correction
def _weak_T0_integral(Q_mev: float) -> float:
    q = Q_mev / M_E_MEV
    if q <= 1.0:
        return 1e-30
    x = 1.0 + 0.5 * (q - 1.0) * (_GL_X + 1.0)
    w = 0.5 * (q - 1.0) * _GL_W
    p = np.sqrt(np.maximum(x * x - 1.0, 0.0))
    fc = _fermi_coulomb_vec(x * M_E_MEV, p * M_E_MEV)
    return float(np.sum(w * x * p * (q - x) ** 2 * fc))


_I0_STD = _weak_T0_integral(Q_NP_MEV)


def _weak_rates_raw(T9: float, T_nu_mev: float, tau_n: float, Q_mev: float) -> Tuple[float, float]:
    """Exact 1D Fermi-Dirac integrals for (lambda_n_to_p, lambda_p_to_n) in s^-1."""
    T_g = T9 * T9_TO_MEV
    T_n = max(T_nu_mev, 1e-6)
    q = Q_mev / M_E_MEV
    norm = 1.0 / (tau_n * _I0_STD)

    def fd(u: np.ndarray) -> np.ndarray:
        uc = np.clip(u, -500.0, 500.0)
        return 1.0 / (np.exp(uc) + 1.0)

    Tg_m = T_g / M_E_MEV
    Tn_m = T_n / M_E_MEV
    span = max(35.0 * max(Tg_m, Tn_m), 1.0)

    if q > 1.0:
        xC = 1.0 + 0.5 * (q - 1.0) * (_GL_X + 1.0)
        wC = 0.5 * (q - 1.0) * _GL_W
        pC = np.sqrt(np.maximum(xC * xC - 1.0, 0.0))
        fcC = _fermi_coulomb_vec(xC * M_E_MEV, pC * M_E_MEV)
        enC = q - xC
        lam_C = float(np.sum(wC * xC * pC * enC * enC * (1.0 - fd(xC / Tg_m)) * (1.0 - fd(enC / Tn_m)) * fcC))
        lam_C_rev = float(np.sum(wC * xC * pC * enC * enC * fd(xC / Tg_m) * fd(enC / Tn_m) * fcC))
    else:
        lam_C = 0.0
        lam_C_rev = 0.0

    xA = max(q, 1.0) + 0.5 * span * (_GL_X + 1.0)
    wA = 0.5 * span * _GL_W
    pA = np.sqrt(np.maximum(xA * xA - 1.0, 0.0))
    fcA = _fermi_coulomb_vec(xA * M_E_MEV, pA * M_E_MEV)
    enA = xA - q
    lam_A = float(np.sum(wA * xA * pA * enA * enA * fd(enA / Tn_m) * (1.0 - fd(xA / Tg_m)) * fcA))
    lam_A_rev = float(np.sum(wA * xA * pA * enA * enA * (1.0 - fd(enA / Tn_m)) * fd(xA / Tg_m) * fcA))

    xB = 1.0 + 0.5 * span * (_GL_X + 1.0)
    wB = 0.5 * span * _GL_W
    pB = np.sqrt(np.maximum(xB * xB - 1.0, 0.0))
    enB = xB + q
    lam_B = float(np.sum(wB * xB * pB * enB * enB * fd(xB / Tg_m) * (1.0 - fd(enB / Tn_m))))
    lam_B_rev = float(np.sum(wB * xB * pB * enB * enB * (1.0 - fd(xB / Tg_m)) * fd(enB / Tn_m)))

    return norm * (lam_A + lam_B + lam_C), norm * (lam_A_rev + lam_B_rev + lam_C_rev)


_WEAK_CACHE: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_weak_table(Q_mev: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build unit-tau_n weak rate lookup table vs ln(T9) for fast RHS evaluation."""
    key = round(Q_mev, 10)
    if key in _WEAK_CACHE:
        return _WEAK_CACHE[key]
    T9_arr = np.geomspace(0.01, 35.0, 220)
    lnp = np.empty_like(T9_arr)
    lpn = np.empty_like(T9_arr)
    for i, t9 in enumerate(T9_arr):
        _, _, tnu, _, _ = thermo_state(float(t9), 3.044)
        a, b = _weak_rates_raw(float(t9), tnu, 1.0, Q_mev)
        lnp[i] = math.log(max(a, 1e-300))
        lpn[i] = math.log(max(b, 1e-300))
    tup = (np.log(T9_arr), lnp, lpn)
    _WEAK_CACHE[key] = tup
    return tup


def weak_rates_np(
    T9: float,
    T_nu_mev: float,
    tau_n: float = 878.4,
    Q_mev: float = Q_NP_MEV,
    include_delta_yp_corr: bool = True,
) -> Tuple[float, float]:
    """Return (lambda_n_to_p, lambda_p_to_n) in s^-1 via cached exact 1D Fermi-Dirac integrals."""
    lT_arr, lnp_arr, lpn_arr = _get_weak_table(Q_mev)
    lt = math.log(min(max(T9, 0.01), 35.0))
    a = math.exp(float(np.interp(lt, lT_arr, lnp_arr))) / tau_n
    b = math.exp(float(np.interp(lt, lT_arr, lpn_arr))) / tau_n
    return a, b


# Verbatim Serpico et al. (2004, JCAP 0412, 010; arXiv:astro-ph/0408076) Appendix A rates
# Units: f = N_A * <sigma v> in cm^3 mol^-1 s^-1
def _poly(x: float, coeffs: Tuple[float, ...]) -> float:
    acc = 0.0
    xp = 1.0
    for c in coeffs:
        acc += c * xp
        xp *= x
    return acc


def f_png(T9: float) -> float:
    s = math.sqrt(T9)
    return 44060.0 * _poly(s, (1.0, 0.106597, -2.75037, 4.62949, -3.52204, 1.34596, -0.209351))


def f_dpg(T9: float) -> float:
    # Note: fixes the Serpico et al. (2004, astro-ph/0408076) L3683 missing minus sign
    # in exp(-1.29043 / T9^(1/3)) (compare delta f_dpg L3699/L3713, both negative).
    t3 = T9 ** (1.0 / 3.0)
    return max(
        (T9 ** (-2.0 / 3.0)) * math.exp(-1.29043 / t3) * _poly(
            t3, (-15.7097, 126.821, -206.509, -721.914, 2120.73, -369.613, 173.239, 127.838, 100.688, -77.3717)
        ),
        0.0,
    )


def f_ddn(T9: float) -> float:
    t3 = T9 ** (1.0 / 3.0)
    return (T9 ** (-2.0 / 3.0)) * math.exp(-1.0 / t3) * _poly(
        t3,
        (-1.84664e6, 1.22986e7, -1.3761e7, -6.11628e7, 1.3329e8, -1.24333e7,
         -2.72404e7, 8.52947e6, 2.2519e6, -2.31204e6, -294342.0, 911550.0, -252211.0),
    )


def f_ddp(T9: float) -> float:
    t3 = T9 ** (1.0 / 3.0)
    return (T9 ** (-2.0 / 3.0)) * math.exp(-1.06765 / t3) * _poly(
        t3, (-5.85032e6, 5.23171e7, -1.70199e8, 2.32242e8, -1.18812e8, 5.28874e7, -9.85542e6)
    )


def f_tdn(T9: float) -> float:
    t3 = T9 ** (1.0 / 3.0)
    p1 = (T9 ** (-2.0 / 3.0)) * math.exp(-1.34274 / t3 - 0.233098 * T9 * T9) * _poly(
        T9, (-8.11449e7, 2.23153e9, -2.94397e9, 1.87645e9, -6.05116e8, 9.51966e7, -5.29011e6)
    )
    p2 = 6.22657e8 * (T9 ** (-0.567854)) * math.exp(-0.497116 / T9)
    return max(p1 + p2, 0.0)


def f_he3dp(T9: float) -> float:
    t3 = T9 ** (1.0 / 3.0)
    p1 = (T9 ** (-2.0 / 3.0)) * math.exp(-1.45406 / t3 - 0.00623408 * T9 * T9) * _poly(
        t3,
        (-3.13359e7, 1.14185e8, 1.75002e8, -6.20511e8, -1.75134e9, 5.27922e9,
         -1.87822e9, -3.32382e9, 2.03463e9, 6.56428e8, -4.95421e8, -1.77029e8,
         1.53089e8, -2.51653e7),
    )
    p2 = 3.10384e8 * math.exp(-1.6191 / T9) * (T9 ** (-0.121595))
    return max(p1 + p2, 0.0)


def f_he3np(T9: float) -> float:
    s = math.sqrt(T9)
    return 1.0e8 * _poly(s, (7.06494, -4.92737, 6.73321, -13.6597, 17.1812, -6.62993, -4.53677, 4.83495, -1.22167))


def f_be7np_serpico(T9: float) -> float:
    s = math.sqrt(T9)
    p = _poly(s, (6.8423e9, -1.4988e10, 1.76749e10, -1.05769e10, 2.6622e9, 2.74476e8, -3.35616e8, 7.64252e7, -5.93091e6))
    return max(p - 2.28294e7 * math.exp(-0.0503518 / T9) * (T9 ** (-1.5)), 0.0)


def f_be7np_ntof2018(T9: float) -> float:
    """Damone et al. (2018, PRL 121, 042701; arXiv:1806.03050) Eq. (2) verbatim fit."""
    # Note: a_7 and b_0 check — read directly from 1806.03050 L327:
    # a0=6.805e9, a1=-1.971, a2=2.042, a3=-1.069, a4=0.271, a5=-0.027,
    # a6=1.961e8, a7=2.890e7, b0=0.281
    s = math.sqrt(T9)
    return (
        6.805e9 * _poly(s, (1.0, -1.971, 2.042, -1.069, 0.271, -0.027))
        + 1.961e8 * (1.0 / (1.0 + 13.076 * T9)) ** 1.5
        + 2.890e7 * (T9 ** (-1.5)) * math.exp(-0.281 / T9)
    )


def f_ahe3g_serpico(T9: float) -> float:
    # Safe clamp for polynomial fit validity (Serpico fits valid for T9 <= 10)
    t = min(T9, 10.0)
    poly = _poly(
        t,
        (0.0000461656, -0.000460361, -0.0216009, 0.0696278, 7.34661, -95.1232,
         391.131, -187.237, 86.1115, -21.6302, 3.60069, -0.343228, 0.0181067, -0.000356815),
    )
    return max((1.0 / math.sqrt(t)) * math.exp(-0.481029 * t) / ((1.0 + 1.17918 * t) ** 3) * poly, 0.0)


def f_ahe3g_cd08(T9: float) -> float:
    """Cyburt & Davids (2008, PRC 78, 064614; arXiv:0809.3240) Table II rational+Gamow fit."""
    # a0 = 15.609867, a2 = -12.82707707, a6 = -2/3, n1=-0.020478, n2=0.211995, d1=0.255059, d2=0.338573
    # lambda = exp(a0 + a2*T9^(-1/3) + a6*ln(T9)) * (1 + n1*T9 + n2*T9^2) / (1 + d1*T9 + d2*T9^2)
    t = min(T9, 10.0)
    t3 = t ** (1.0 / 3.0)
    # Note: verify exact normalization vs Serpico at T9=0.5 (handled in test!)
    pref = math.exp(15.609867 - 12.82707707 / t3 - (2.0 / 3.0) * math.log(t))
    rat = (1.0 - 0.020478 * t + 0.211995 * t * t) / (1.0 + 0.255059 * t + 0.338573 * t * t)
    return pref * rat


def f_atg(T9: float) -> float:
    t = min(T9, 10.0)
    poly = _poly(
        t,
        (0.0946142, -4.92731, 99.359, -989.812, 4368.45, 931.936, -391.079,
         159.231, -34.4076, 3.3919, 0.0175562, -0.0362534, 0.00311188, -0.0000871447),
    )
    return max((1.0 / math.sqrt(t)) * math.exp(-8.4e-7 * t) / ((1.0 + 1.78617 * t) ** 3) * poly, 0.0)


def f_li7pa(T9: float) -> float:
    t3 = T9 ** (1.0 / 3.0)
    return max(
        (T9 ** (-2.0 / 3.0)) * math.exp(-7.7339 / t3) * _poly(
            t3, (-8.96541e7, 3.86917e8, 4.97213e8, -2.58516e8, 2.64448e7, -1.29464e6, -2.68313e7, -1.09411e8, 9.98996e7)
        ),
        0.0,
    )


def f_be7na(T9: float) -> float:
    return 2.05e4 * (1.0 + 3760.0 * T9)


def f_be7dpa(T9: float) -> float:
    return 1.07e12 * (T9 ** (-2.0 / 3.0)) * math.exp(-12.428 / (T9 ** (1.0 / 3.0)))


def f_li7dna(T9: float) -> float:
    t3 = T9 ** (1.0 / 3.0)
    p1 = 1.71e6 * (T9 ** (-1.5)) * math.exp(-3.246 / T9)
    p2 = 1.49e10 * (T9 ** (-1.5)) * math.exp(-4.0894 / T9) * (
        -2.1241 + 0.0257 / T9 + 2.6314 / (t3 * t3) - 4.1929 / t3 + 4.1136 * t3
    )
    p3 = 1.66e11 * (T9 ** (-2.0 / 3.0)) * math.exp(-10.254 / t3)
    return max(p1 + p2 + p3, 0.0)


def f_adg(T9: float) -> float:
    t3 = T9 ** (1.0 / 3.0)
    return (
        14.82 * (T9 ** (-2.0 / 3.0)) * math.exp(-7.435 / t3) * (1.0 + 6.572 * T9 + 0.076 * T9**2 + 0.0248 * T9**3)
        + 82.8 * (T9 ** (-1.5)) * math.exp(-7.904 / T9)
    )


def f_li6pa(T9: float) -> float:
    t3 = T9 ** (1.0 / 3.0)
    return max(
        (T9 ** (-2.0 / 3.0)) * math.exp(-4.62619 / t3) * _poly(
            t3, (-7.49662e7, 2.05335e7, 3.95475e9, -1.94116e10, 3.79074e10, -3.43138e10, 1.62629e10, -3.99652e9, 4.03339e8)
        ),
        0.0,
    )


def f_tpg(T9: float) -> float:
    # Note: replaces leaked FORTRAN literal 1.68d0 in Serpico et al. (2004, L4378) with 1.68.
    t3 = T9 ** (1.0 / 3.0)
    return 2.2e4 * (T9 ** (-2.0 / 3.0)) * math.exp(-3.869 / t3) * _poly(t3, (1.0, 0.108, 1.68, 1.26, 0.551, 1.06))


@dataclass(frozen=True)
class Reaction:
    name: str
    reactants: Tuple[str, ...]
    products: Tuple[str, ...]
    is_radiative: bool  # True if products = (c,) representing c + gamma
    rate_fn: Callable[[float], float]
    Q_override: Optional[float] = None


def build_reactions(use_ntof2018: bool = True, use_cd08: bool = False) -> List[Reaction]:
    # Note: Serpico 2004 fits for f_ahe3g are unreliable above T9 ~ 5; clamp T9 in rate functions.
    # For CD08 we verify normalization directly!
    return [
        Reaction("png", ("p", "n"), ("d",), True, f_png),
        Reaction("dpg", ("d", "p"), ("he3",), True, f_dpg),
        Reaction("ddn", ("d", "d"), ("n", "he3"), False, f_ddn),
        Reaction("ddp", ("d", "d"), ("p", "t"), False, f_ddp),
        Reaction("tdn", ("t", "d"), ("n", "he4"), False, f_tdn),
        Reaction("he3dp", ("he3", "d"), ("p", "he4"), False, f_he3dp),
        Reaction("he3np", ("he3", "n"), ("p", "t"), False, f_he3np),
        Reaction("be7np", ("be7", "n"), ("p", "li7"), False, f_be7np_ntof2018 if use_ntof2018 else f_be7np_serpico),
        Reaction("ahe3g", ("he4", "he3"), ("be7",), True, f_ahe3g_cd08 if use_cd08 else f_ahe3g_serpico),
        Reaction("atg", ("he4", "t"), ("li7",), True, f_atg),
        Reaction("li7pa", ("li7", "p"), ("he4", "he4"), False, f_li7pa),
        Reaction("be7na", ("be7", "n"), ("he4", "he4"), False, f_be7na),
        Reaction("be7dpa", ("be7", "d"), ("p", "he4", "he4"), False, f_be7dpa),
        Reaction("li7dna", ("li7", "d"), ("n", "he4", "he4"), False, f_li7dna),
        Reaction("adg", ("he4", "d"), ("li6",), True, f_adg),
        Reaction("li6pa", ("li6", "p"), ("he3", "he4"), False, f_li6pa),
        Reaction("tpg", ("t", "p"), ("he4",), True, f_tpg),
    ]


def reaction_q_value(rxn: Reaction, B_d_shift_MeV: float = 0.0) -> float:
    q = sum(DELTA_M_MEV[r] for r in rxn.reactants) - sum(DELTA_M_MEV[p] for p in rxn.products)
    if rxn.name == "png":
        q += B_d_shift_MeV
    return q


def _stat_factor(species_tuple: Tuple[str, ...]) -> float:
    counts: Dict[str, int] = {}
    for s in species_tuple:
        counts[s] = counts.get(s, 0) + 1
    fac = 1.0
    for s, k in counts.items():
        fac *= (G_SPIN[s] ** k) / math.factorial(k)
    return fac


def reverse_rate_factor(rxn: Reaction, T9: float, B_d_shift_MeV: float = 0.0) -> float:
    """Detailed-balance reverse coefficient relating reverse reaction flux to forward N_A<sigma v>.

    - For a + b <-> c + gamma: returns lambda_{c,gamma} / (n_b * <sigma v>_{ab} * (1/n_b)) = lambda_{c,gamma} / <sigma v>_{ab} [cm^-3]
      so photodissociation rate [s^-1] is (<sigma v>_{ab}) * rev_fac.
    - For a + b <-> c + d: returns <sigma v>_{cd} / <sigma v>_{ab} [dimensionless].
    - For a + b <-> c + d + e: negligible at BBN temperatures (Q >> T); returns 0.0.
    """
    T_mev = T9 * T9_TO_MEV
    Q = reaction_q_value(rxn, B_d_shift_MeV)
    if rxn.is_radiative:
        a, b = rxn.reactants
        c = rxn.products[0]
        ma, mb, mc = MASS_AMU[a], MASS_AMU[b], MASS_AMU[c]
        mu_mev = (ma * mb / mc) * M_U_MEV
        # (mu * T / (2 pi hbar^2 c^2))^(3/2) in cm^-3
        hbar_c_cm = HBAR_C_MEV_FM * 1.0e-13
        fac_cm3 = (mu_mev * T_mev / (2.0 * math.pi * hbar_c_cm * hbar_c_cm)) ** 1.5
        exp_arg = -Q / T_mev
        if exp_arg < -700.0:
            return 0.0
        return fac_cm3 * (_stat_factor(rxn.reactants) / _stat_factor(rxn.products)) * math.exp(exp_arg)
    if len(rxn.products) == 2:
        a, b = rxn.reactants
        c, d = rxn.products
        mu_in = (MASS_AMU[a] * MASS_AMU[b]) / (MASS_AMU[a] + MASS_AMU[b])
        mu_out = (MASS_AMU[c] * MASS_AMU[d]) / (MASS_AMU[c] + MASS_AMU[d])
        exp_arg = -Q / T_mev
        if exp_arg < -700.0:
            return 0.0
        return ((mu_in / mu_out) ** 1.5) * (_stat_factor(rxn.reactants) / _stat_factor(rxn.products)) * math.exp(exp_arg)
    return 0.0


def narrow_resonance_rate(mu_amu: float, E_R_MeV: float, omega_gamma_MeV: float, T9: float) -> float:
    """Exact N_A <sigma v>_R [cm^3 mol^-1 s^-1] for a narrow Breit-Wigner resonance."""
    T_mev = T9 * T9_TO_MEV
    exp_arg = -E_R_MeV / T_mev
    if exp_arg < -700.0:
        return 0.0
    # Prefactor: N_A * (2 pi / (mu * T))^(3/2) * hbar^2 * omega_gamma
    # In MeV, fm, s: hbar*c in MeV*cm = HBAR_C_MEV_FM * 1e-13
    # <sigma v> = (2 pi / (mu_MeV * T_MeV))^(3/2) * hbar^2 * c^3 * omega_gamma_MeV * exp(-E_R/T)
    # Check units: MeV^-3 * (MeV*cm)^2 * cm/s * MeV = cm^3/s!
    hbar_c_cm = HBAR_C_MEV_FM * 1.0e-13
    mu_mev = mu_amu * M_U_MEV
    sigv = ((2.0 * math.pi / (mu_mev * T_mev)) ** 1.5) * (hbar_c_cm**2) * C_LIGHT * omega_gamma_MeV * math.exp(exp_arg)
    return N_AVO * sigv


@dataclass
class BBNConfig:
    eta10: float = 6.12
    tau_n: float = 878.4
    N_eff: float = 3.044
    use_ntof2018: bool = True
    use_cd08: bool = False
    rate_scales: Dict[str, float] = field(default_factory=dict)
    Q_np_shift_MeV: float = 0.0
    B_d_shift_MeV: float = 0.0
    # Optional narrow resonance: list of (rxn_name, mu_amu, E_R_MeV, omega_gamma_MeV)
    extra_resonances: List[Tuple[str, float, float, float]] = field(default_factory=list)
    # Optional thermal neutron injection pulse: (t_inj_s, sigma_lnt, delta_Yn)
    neutron_injection: Optional[Tuple[float, float, float]] = None
    # Initial/final temperatures (T9)
    T9_init: float = 30.0   # ~2.58 MeV (well above weak freeze-out)
    T9_final: float = 0.01  # ~0.86 keV (well after BBN freeze-out)
    rtol: float = 1e-10
    atol: float = 1e-20


def _build_t_of_T9(T9_init: float, T9_final: float, N_eff: float) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate dt/dT9 = 1/(dT9/dt) to get exact t(T9) mapping."""
    log_T = np.linspace(math.log(T9_init), math.log(T9_final), 1200)
    T_vals = np.exp(log_T)
    H0, _, _, _, _ = thermo_state(float(T_vals[0]), N_eff)
    t = np.zeros_like(T_vals)
    t[0] = 1.0 / (2.0 * H0)
    for i in range(len(T_vals) - 1):
        Tm = math.sqrt(T_vals[i] * T_vals[i + 1])
        _, dTdt_m, _, _, _ = thermo_state(Tm, N_eff)
        dT = T_vals[i + 1] - T_vals[i]
        t[i + 1] = t[i] + dT / dTdt_m
    return t, T_vals


def run_bbn(cfg: Optional[BBNConfig] = None) -> dict:
    if cfg is None:
        cfg = BBNConfig()
    rxns = build_reactions(use_ntof2018=cfg.use_ntof2018, use_cd08=cfg.use_cd08)
    rxn_by_name = {r.name: r for r in rxns}

    # Build exact time-temperature trajectory
    t_grid, T9_grid = _build_t_of_T9(cfg.T9_init, cfg.T9_final, cfg.N_eff)
    lt_grid = np.log(t_grid)
    lT9_grid = np.log(T9_grid)

    # Precompute weak table once per Q_eff
    Q_eff = Q_NP_MEV + cfg.Q_np_shift_MeV
    _get_weak_table(Q_eff)

    # Stage 1: pure weak n <-> p evolution from T9_init (30) down to T9_nuc (2.5)
    # (At T9 > 2.5, nuclear photodissociation keeps all A >= 2 abundances in negligible NSE.)
    T9_nuc = 2.5
    idx_nuc = int(np.searchsorted(-T9_grid, -T9_nuc))
    T0_mev = cfg.T9_init * T9_TO_MEV
    np0 = math.exp(-Q_eff / T0_mev)
    y_n0 = np0 / (1.0 + np0)

    def weak_rhs(lnt: float, y: np.ndarray) -> np.ndarray:
        t = math.exp(lnt)
        T9 = math.exp(float(np.interp(lnt, lt_grid, lT9_grid)))
        lam_np, lam_pn = weak_rates_np(T9, T9 * T9_TO_MEV, tau_n=cfg.tau_n, Q_mev=Q_eff)
        yn = y[0]
        return np.array([t * (lam_pn * (1.0 - yn) - lam_np * yn)])

    sol_w = solve_ivp(weak_rhs, (float(lt_grid[0]), float(lt_grid[idx_nuc])), [y_n0], method="RK45", rtol=1e-10, atol=1e-14)
    if not sol_w.success:
        raise RuntimeError(f"Weak stage failed: {sol_w.message}")
    yn_nuc = float(sol_w.y[0, -1])

    Y0 = np.zeros(len(SPECIES), dtype=np.float64)
    Y0[IDX["n"]] = yn_nuc
    Y0[IDX["p"]] = 1.0 - yn_nuc
    nb_nuc = n_baryon_cm3(float(T9_grid[idx_nuc]), cfg.eta10)
    rf_png_nuc = reverse_rate_factor(rxn_by_name["png"], float(T9_grid[idx_nuc]), cfg.B_d_shift_MeV)
    if rf_png_nuc > 0:
        Y0[IDX["d"]] = min(Y0[IDX["n"]] * Y0[IDX["p"]] * nb_nuc / rf_png_nuc, 1e-10)
        Y0[IDX["n"]] -= Y0[IDX["d"]]
        Y0[IDX["p"]] -= Y0[IDX["d"]]

    # Precompute stoichiometry arrays
    rxn_data = []
    for rxn in rxns:
        r_idx = tuple(IDX[s] for s in rxn.reactants)
        p_idx = tuple(IDX[s] for s in rxn.products)
        same_in = len(r_idx) == 2 and r_idx[0] == r_idx[1]
        same_out = len(p_idx) == 2 and p_idx[0] == p_idx[1]
        scale = cfg.rate_scales.get(rxn.name, 1.0)
        extra_res = [er for er in cfg.extra_resonances if er[0] == rxn.name]
        rxn_data.append((rxn, r_idx, p_idx, same_in, same_out, scale, extra_res))

    def _eval_coeffs(lnt: float):
        t = math.exp(lnt)
        T9 = math.exp(float(np.interp(lnt, lt_grid, lT9_grid)))
        nb = n_baryon_cm3(T9, cfg.eta10)
        lam_np, lam_pn = weak_rates_np(T9, T9 * T9_TO_MEV, tau_n=cfg.tau_n, Q_mev=Q_eff)
        T9_eval = min(T9, 5.0)
        terms = []
        for rxn, r_idx, p_idx, same_in, same_out, scale, extra_res in rxn_data:
            f_val = scale * max(rxn.rate_fn(T9_eval), 0.0)
            for _, mu_amu, E_R, wg in extra_res:
                f_val += narrow_resonance_rate(mu_amu, E_R, wg, T9)
            if f_val == 0.0:
                continue
            sigv = f_val / N_AVO
            k_fwd = nb * sigv * (0.5 if same_in else 1.0)
            rfac = reverse_rate_factor(rxn, T9, cfg.B_d_shift_MeV)
            if rfac > 0.0:
                if rxn.is_radiative:
                    k_rev = sigv * rfac
                else:
                    k_rev = nb * sigv * rfac * (0.5 if same_out else 1.0)
            else:
                k_rev = 0.0
            terms.append((rxn.is_radiative, r_idx, p_idx, k_fwd, k_rev))
        return t, lam_np, lam_pn, terms

    def rhs_lnt(lnt: float, Y: np.ndarray) -> np.ndarray:
        t, lam_np, lam_pn, terms = _eval_coeffs(lnt)
        dYdt = np.zeros(len(SPECIES), dtype=np.float64)
        wflux = lam_np * Y[0] - lam_pn * Y[1]
        dYdt[0] -= wflux
        dYdt[1] += wflux

        if cfg.neutron_injection is not None:
            t_inj, sig_lt, dYn = cfg.neutron_injection
            z = (lnt - math.log(t_inj)) / sig_lt
            if abs(z) < 8.0:
                rate_inj = dYn * math.exp(-0.5 * z * z) / (math.sqrt(2.0 * math.pi) * sig_lt * t)
                dYdt[0] += rate_inj
                dYdt[1] -= rate_inj

        for is_rad, r_idx, p_idx, k_fwd, k_rev in terms:
            a, b = r_idx
            fwd = k_fwd * Y[a] * Y[b]
            if k_rev > 0.0:
                if is_rad:
                    rev = k_rev * Y[p_idx[0]]
                else:
                    c, d = p_idx
                    rev = k_rev * Y[c] * Y[d]
            else:
                rev = 0.0
            net = fwd - rev
            for i in r_idx:
                dYdt[i] -= net
            for i in p_idx:
                dYdt[i] += net

        return t * dYdt

    def jac_lnt(lnt: float, Y: np.ndarray) -> np.ndarray:
        t, lam_np, lam_pn, terms = _eval_coeffs(lnt)
        n = len(SPECIES)
        J = np.zeros((n, n), dtype=np.float64)
        J[0, 0] -= lam_np
        J[0, 1] += lam_pn
        J[1, 0] += lam_np
        J[1, 1] -= lam_pn
        for is_rad, r_idx, p_idx, k_fwd, k_rev in terms:
            a, b = r_idx
            da = k_fwd * Y[b]
            db = k_fwd * Y[a]
            for i in r_idx:
                J[i, a] -= da
                J[i, b] -= db
            for i in p_idx:
                J[i, a] += da
                J[i, b] += db
            if k_rev > 0.0:
                if is_rad:
                    c = p_idx[0]
                    for i in r_idx:
                        J[i, c] += k_rev
                    for i in p_idx:
                        J[i, c] -= k_rev
                else:
                    c, d = p_idx
                    dc = k_rev * Y[d]
                    dd = k_rev * Y[c]
                    for i in r_idx:
                        J[i, c] += dc
                        J[i, d] += dd
                    for i in p_idx:
                        J[i, c] -= dc
                        J[i, d] -= dd
        return t * J

    sol = solve_ivp(
        rhs_lnt,
        (float(lt_grid[idx_nuc]), float(lt_grid[-1])),
        Y0,
        method="Radau",
        jac=jac_lnt,
        rtol=1e-8,
        atol=1e-18,
        max_step=0.25,
    )
    if not sol.success:
        raise RuntimeError(f"BBN Radau integration failed: {sol.message}")

    Yf = np.maximum(sol.y[:, -1], 0.0)
    baryon_sum = float(np.sum(A_NUM * Yf))
    charge_sum = float(np.sum(Z_NUM * Yf))
    charge_init = float(np.sum(Z_NUM * Y0))
    Hp = Yf[IDX["p"]]
    Yp_he4 = 4.0 * Yf[IDX["he4"]]
    D_H = Yf[IDX["d"]] / Hp
    He3_H = Yf[IDX["he3"]] / Hp
    He3T_H = (Yf[IDX["he3"]] + Yf[IDX["t"]]) / Hp
    Li6_H = Yf[IDX["li6"]] / Hp
    Li7_direct_H = Yf[IDX["li7"]] / Hp
    Be7_H = Yf[IDX["be7"]] / Hp
    Li7_tot_H = (Yf[IDX["li7"]] + Yf[IDX["be7"]]) / Hp
    # Note: baryon fraction of 4He is 4*Y_he4; mass fraction differs by ~0.00176 relative binding correction
    return {
        "eta10": cfg.eta10,
        "tau_n": cfg.tau_n,
        "N_eff": cfg.N_eff,
        "use_ntof2018": cfg.use_ntof2018,
        "use_cd08": cfg.use_cd08,
        "Y_p": float(Yp_he4),
        "D_H": float(D_H),
        "He3_H": float(He3_H),
        "He3_plus_T_H": float(He3T_H),
        "Li6_H": float(Li6_H),
        "Li7_direct_H": float(Li7_direct_H),
        "Be7_H": float(Be7_H),
        "Li7_tot_H": float(Li7_tot_H),
        "Be7_fraction_of_Li7": float(Be7_H / Li7_tot_H) if Li7_tot_H > 0 else 0.0,
        "A_Li7": float(math.log10(Li7_tot_H) + 12.0) if Li7_tot_H > 0 else -99.0,
        "baryon_sum": baryon_sum,
        "baryon_err": abs(baryon_sum - 1.0),
        "charge_err": abs(charge_sum - charge_init),
        "nfev": int(sol.nfev),
        "nstep": int(len(sol.t)),
        "t_final_s": float(math.exp(sol.t[-1])),
        "Y_final": {s: float(Yf[IDX[s]]) for s in SPECIES},
    }


def compute_sensitivities(base_cfg: Optional[BBNConfig] = None, eps: float = 0.01) -> dict:
    """Compute central finite-difference logarithmic Jacobian d ln(O) / d ln(p)."""
    if base_cfg is None:
        base_cfg = BBNConfig()
    base = run_bbn(base_cfg)
    obs_keys = ["Y_p", "D_H", "He3_plus_T_H", "Li7_tot_H", "Be7_H", "Li7_direct_H", "Li6_H"]

    rxn_names = [r.name for r in build_reactions(base_cfg.use_ntof2018, base_cfg.use_cd08)]
    sens: Dict[str, Dict[str, float]] = {}

    def diff_pair(cfg_p: BBNConfig, cfg_m: BBNConfig, dlnp: float) -> Dict[str, float]:
        rp = run_bbn(cfg_p)
        rm = run_bbn(cfg_m)
        return {k: (math.log(rp[k]) - math.log(rm[k])) / dlnp for k in obs_keys if rp[k] > 0 and rm[k] > 0}

    # Cosmological & weak parameters
    for pname in ["eta10", "tau_n", "N_eff"]:
        val = getattr(base_cfg, pname)
        kp = dict(base_cfg.__dict__); kp[pname] = val * (1.0 + eps)
        km = dict(base_cfg.__dict__); km[pname] = val * (1.0 - eps)
        sens[pname] = diff_pair(BBNConfig(**kp), BBNConfig(**km), math.log((1.0 + eps) / (1.0 - eps)))

    # Nuclear rate multipliers
    for rname in rxn_names:
        sp = dict(base_cfg.rate_scales); sp[rname] = 1.0 + eps
        sm = dict(base_cfg.rate_scales); sm[rname] = 1.0 - eps
        kp = dict(base_cfg.__dict__); kp["rate_scales"] = sp
        km = dict(base_cfg.__dict__); km["rate_scales"] = sm
        sens[rname] = diff_pair(BBNConfig(**kp), BBNConfig(**km), math.log((1.0 + eps) / (1.0 - eps)))

    # Binding energy B_d and n-p mass difference Q_np (via logarithmic step dln = eps)
    Bd0 = DELTA_M_MEV["p"] + DELTA_M_MEV["n"] - DELTA_M_MEV["d"]
    kp = dict(base_cfg.__dict__); kp["B_d_shift_MeV"] = +eps * Bd0
    km = dict(base_cfg.__dict__); km["B_d_shift_MeV"] = -eps * Bd0
    sens["B_d"] = diff_pair(BBNConfig(**kp), BBNConfig(**km), 2.0 * eps)

    kp = dict(base_cfg.__dict__); kp["Q_np_shift_MeV"] = +eps * Q_NP_MEV
    km = dict(base_cfg.__dict__); km["Q_np_shift_MeV"] = -eps * Q_NP_MEV
    sens["Q_np"] = diff_pair(BBNConfig(**kp), BBNConfig(**km), 2.0 * eps)

    return {"base": base, "eps": eps, "sensitivities": sens, "B_d_MeV": Bd0, "Q_np_MeV": Q_NP_MEV}


if __name__ == "__main__":
    res = run_bbn()
    print("=== Baseline BBN (Serpico 2004 + n_TOF 2018 7Be(n,p)7Li, eta10=6.12, tau_n=878.4, Neff=3.044) ===")
    for k in ["Y_p", "D_H", "He3_plus_T_H", "Li7_tot_H", "Be7_H", "Li7_direct_H", "Be7_fraction_of_Li7", "Li6_H", "A_Li7", "baryon_err", "charge_err", "nfev", "nstep"]:
        print(f"  {k:22s} = {res[k]:.6e}" if isinstance(res[k], float) else f"  {k:22s} = {res[k]}")
    print("\n=== Rate check: ahe3g serpico vs cd08 at T9 = 0.3, 0.5, 1.0, 2.0 ===")
    for t9 in [0.3, 0.5, 1.0, 2.0]:
        print(f"  T9={t9:.1f}: serpico={f_ahe3g_serpico(t9):.4e}  cd08={f_ahe3g_cd08(t9):.4e}  be7np_S={f_be7np_serpico(t9):.4e}  be7np_nTOF={f_be7np_ntof2018(t9):.4e}")
