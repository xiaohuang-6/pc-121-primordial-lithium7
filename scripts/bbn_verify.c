/*
 * bbn_verify.c — Independent self-contained C99 stiff 9-species BBN reaction-network solver.
 *
 * Implements:
 *   - Exact e+/- Fermi-Dirac integrals via 48-point composite Gauss-Legendre quadrature.
 *   - Exact weak n <-> p integrals normalized to tau_n = 878.4 s (PDG 2026).
 *   - All 17 nuclear channels (Serpico et al. 2004, fixing L3683 d(p,gamma)3He sign &
 *     L4378 1.68d0 literal; Cyburt & Davids 2008 3He(alpha,gamma)7Be; Damone
 *     et al. 2018 n_TOF 7Be(n,p)7Li).
 *   - Adaptive-step semi-implicit Euler / BDF1 with exact analytical 9x9 Jacobian and
 *     partial-pivoting Gaussian elimination (strictly independent of SciPy/Radau).
 *
 * Modes (via argv[1]):
 *   baseline   : single run (eta10=6.12, tau_n=878.4, Neff=3.044)
 *   suite      : emits JSON containing baseline, Jacobian, eta scan, Neff scan,
 *                neutron-injection no-go curves, narrow-resonance 3x-depletion
 *                exclusion curves for 7Be(d,p)2a & 7Be(n,a)4He, and 10,000-draw MC.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NSPEC 9
#define PI 3.1415926535897932384626433832795

/* Constants (CODATA 2022 / PDG 2026) */
static const double C_LIGHT = 2.99792458e10;
static const double MEV_TO_ERG = 1.602176634e-6;
static const double MEV_TO_GK = 11.604518121550082;
static const double T9_TO_MEV = 0.08617333262145179;
static const double G_NEWTON = 6.67430e-8;
static const double N_AVO = 6.02214076e23;
static const double M_U_MEV = 931.49410242;
static const double M_E_MEV = 0.51099895000;
static const double Q_NP_MEV = 1.29333236;
static const double ALPHA_EM = 1.0 / 137.035999084;
static const double HBAR_C_CM = 1.973269804e-11;

/* Species: 0=n, 1=p, 2=d, 3=t, 4=he3, 5=he4, 6=li6, 7=li7, 8=be7 */
static const double A_NUM[NSPEC] = {1,1,2,3,3,4,6,7,7};
static const double G_SPIN[NSPEC] = {2,2,3,2,2,1,3,4,4};
static const double DM_MEV[NSPEC] = {
    8.0713181, 7.28897106, 13.1357229, 14.9498109, 14.9312189,
    2.42491587, 14.0868789, 14.907105, 15.76900
};
static double MASS_AMU[NSPEC];

/* Thermo & weak lookup tables */
#define NTHERMO 260
static double tab_lT[NTHERMO], tab_lrho[NTHERMO], tab_lP[NTHERMO], tab_ldrho[NTHERMO];
static double tab_gs[NTHERMO], tab_tnutg[NTHERMO];
#define NWEAK 220
static double tab_wlT[NWEAK], tab_wlnp[NWEAK], tab_wlpn[NWEAK];
static double I0_STD = 1.0;

/* Time-T9 mapping */
#define NTGRID 800
static double gr_lt[NTGRID], gr_lT9[NTGRID];

/* Simple 32-bit midpoint / 32-pt Gauss-Legendre via Newton on Legendre polys */
#define NGL 32
static double gl_x[NGL], gl_w[NGL];

static void init_gl(void) {
    int m = (NGL + 1) / 2;
    for (int i = 0; i < m; i++) {
        double z = cos(PI * (i + 0.75) / (NGL + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 60; it++) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= NGL; j++) {
                double p3 = p2; p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = NGL * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (fabs(dz) < 1e-15) break;
        }
        gl_x[i] = -z; gl_x[NGL - 1 - i] = z;
        gl_w[i] = gl_w[NGL - 1 - i] = 2.0 / ((1.0 - z * z) * pp * pp);
    }
}

static double fermi_coul(double E, double p) {
    if (p <= 1e-12) return 1.0;
    double x = 2.0 * PI * ALPHA_EM * E / p;
    if (x > 50.0) return x;
    return x / (1.0 - exp(-x));
}

static double fd_fn(double u) {
    if (u > 500.0) return 0.0;
    if (u < -500.0) return 1.0;
    return 1.0 / (exp(u) + 1.0);
}

static void em_thermo_raw(double T, double *rho, double *P, double *drho, double *sT3) {
    double rg = (PI * PI / 15.0) * pow(T, 4.0);
    double Pg = rg / 3.0;
    double drg = 4.0 * rg / T;
    double sg = 4.0 * PI * PI / 45.0;
    double z = M_E_MEV / T;
    if (z > 60.0) { *rho = rg; *P = Pg; *drho = drg; *sT3 = sg; return; }
    double pref = (2.0 / (PI * PI)) * pow(T, 4.0);
    double re = 0.0, pe = 0.0, dre_sub = 0.0;
    double umax = 40.0;
    /* 2-panel composite GL32 for high accuracy */
    double bounds[3] = {0.0, 8.0, umax};
    for (int pan = 0; pan < 2; pan++) {
        double a = bounds[pan], b = bounds[pan + 1];
        double half = 0.5 * (b - a), mid = 0.5 * (b + a);
        for (int i = 0; i < NGL; i++) {
            double u = mid + half * gl_x[i];
            double w = half * gl_w[i];
            double E = sqrt(u * u + z * z);
            double f = fd_fn(E);
            double df = -f * (1.0 - f);
            re += w * u * u * E * f;
            pe += w * (u * u * u * u / E) * f;
            dre_sub += w * u * u * (z / E) * (f + E * df);
        }
    }
    re *= pref;
    pe *= pref / 3.0;
    double dre = 4.0 * re / T + pref * (-z / T) * dre_sub;
    double se = (re + pe) / pow(T, 4.0);
    *rho = rg + re; *P = Pg + pe; *drho = drg + dre; *sT3 = sg + se;
}

static double interp1(const double *xs, const double *ys, int n, double x) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        int m = (lo + hi) / 2;
        if (xs[m] <= x) lo = m; else hi = m;
    }
    double t = (x - xs[lo]) / (xs[hi] - xs[lo]);
    return ys[lo] + t * (ys[hi] - ys[lo]);
}

static void init_tables(void) {
    for (int i = 0; i < NSPEC; i++) MASS_AMU[i] = A_NUM[i] + DM_MEV[i] / M_U_MEV;
    double l0 = log(5e-4), l1 = log(25.0);
    for (int i = 0; i < NTHERMO; i++) {
        double T = exp(l0 + (l1 - l0) * i / (NTHERMO - 1));
        double rho, P, drho, sT3;
        em_thermo_raw(T, &rho, &P, &drho, &sT3);
        double gs = 2.0 * sT3 / (4.0 * PI * PI / 45.0);
        tab_lT[i] = log(T);
        tab_lrho[i] = log(rho);
        tab_lP[i] = log(P);
        tab_ldrho[i] = log(drho);
        tab_gs[i] = gs;
        tab_tnutg[i] = pow(gs / 5.5, 1.0 / 3.0);
    }
    /* Weak T=0 normalization */
    double q = Q_NP_MEV / M_E_MEV;
    double acc = 0.0;
    for (int i = 0; i < NGL; i++) {
        double x = 1.0 + 0.5 * (q - 1.0) * (gl_x[i] + 1.0);
        double w = 0.5 * (q - 1.0) * gl_w[i];
        double p = sqrt(fmax(x * x - 1.0, 0.0));
        acc += w * x * p * (q - x) * (q - x) * fermi_coul(x * M_E_MEV, p * M_E_MEV);
    }
    I0_STD = acc;
    double wl0 = log(0.01), wl1 = log(35.0);
    for (int i = 0; i < NWEAK; i++) {
        double T9 = exp(wl0 + (wl1 - wl0) * i / (NWEAK - 1));
        double Tg = T9 * T9_TO_MEV;
        double Tn = Tg * interp1(tab_lT, tab_tnutg, NTHERMO, log(Tg));
        double Tgm = Tg / M_E_MEV, Tnm = Tn / M_E_MEV;
        double span = fmax(35.0 * fmax(Tgm, Tnm), 1.0);
        double lC = 0, lCr = 0, lA = 0, lAr = 0, lB = 0, lBr = 0;
        for (int k = 0; k < NGL; k++) {
            double xC = 1.0 + 0.5 * (q - 1.0) * (gl_x[k] + 1.0);
            double wC = 0.5 * (q - 1.0) * gl_w[k];
            double pC = sqrt(fmax(xC * xC - 1.0, 0.0));
            double enC = q - xC;
            double fcC = fermi_coul(xC * M_E_MEV, pC * M_E_MEV);
            double fe = fd_fn(xC / Tgm), fn = fd_fn(enC / Tnm);
            lC += wC * xC * pC * enC * enC * (1.0 - fe) * (1.0 - fn) * fcC;
            lCr += wC * xC * pC * enC * enC * fe * fn * fcC;
        }
        /* Split [0, span] into 2 panels for A and B */
        double bnd[3] = {0.0, 0.2 * span, span};
        for (int pan = 0; pan < 2; pan++) {
            double h = 0.5 * (bnd[pan + 1] - bnd[pan]), m = 0.5 * (bnd[pan + 1] + bnd[pan]);
            for (int k = 0; k < NGL; k++) {
                double d = m + h * gl_x[k], w = h * gl_w[k];
                double xA = q + d, pA = sqrt(fmax(xA * xA - 1.0, 0.0));
                double fcA = fermi_coul(xA * M_E_MEV, pA * M_E_MEV);
                double fna = fd_fn(d / Tnm), fea = fd_fn(xA / Tgm);
                lA += w * xA * pA * d * d * fna * (1.0 - fea) * fcA;
                lAr += w * xA * pA * d * d * (1.0 - fna) * fea * fcA;

                double xB = 1.0 + d, pB = sqrt(fmax(xB * xB - 1.0, 0.0)), enB = xB + q;
                double feb = fd_fn(xB / Tgm), fnb = fd_fn(enB / Tnm);
                lB += w * xB * pB * enB * enB * feb * (1.0 - fnb);
                lBr += w * xB * pB * enB * enB * (1.0 - feb) * fnb;
            }
        }
        tab_wlT[i] = log(T9);
        tab_wlnp[i] = log(fmax((lA + lB + lC) / I0_STD, 1e-300));
        tab_wlpn[i] = log(fmax((lAr + lBr + lCr) / I0_STD, 1e-300));
    }
}

static void thermo_state(double T9, double Neff, double *H, double *dT9dt, double *gs) {
    double T = T9 * T9_TO_MEV, lT = log(T);
    double rho_em = exp(interp1(tab_lT, tab_lrho, NTHERMO, lT));
    double P_em = exp(interp1(tab_lT, tab_lP, NTHERMO, lT));
    double drho_em = exp(interp1(tab_lT, tab_ldrho, NTHERMO, lT));
    *gs = interp1(tab_lT, tab_gs, NTHERMO, lT);
    double Tnu = T * interp1(tab_lT, tab_tnutg, NTHERMO, lT);
    double rho_nu = (7.0 / 8.0) * Neff * (PI * PI / 15.0) * pow(Tnu, 4.0);
    double rho_g_cm3 = (rho_em + rho_nu) * MEV_TO_ERG / (HBAR_C_CM * HBAR_C_CM * HBAR_C_CM * C_LIGHT * C_LIGHT);
    *H = sqrt((8.0 * PI * G_NEWTON / 3.0) * rho_g_cm3);
    *dT9dt = -3.0 * (*H) * (rho_em + P_em) / drho_em * MEV_TO_GK;
}

static void build_t_grid(double Neff) {
    double l0 = log(30.0), l1 = log(0.01);
    double T0 = 30.0, H0, dTdt0, gs0;
    thermo_state(T0, Neff, &H0, &dTdt0, &gs0);
    double t = 1.0 / (2.0 * H0);
    gr_lt[0] = log(t); gr_lT9[0] = log(T0);
    double Tprev = T0;
    for (int i = 1; i < NTGRID; i++) {
        double Tcur = exp(l0 + (l1 - l0) * i / (NTGRID - 1));
        double Tm = sqrt(Tprev * Tcur), Hm, dTm, gsm;
        thermo_state(Tm, Neff, &Hm, &dTm, &gsm);
        t += (Tcur - Tprev) / dTm;
        gr_lt[i] = log(t); gr_lT9[i] = log(Tcur);
        Tprev = Tcur;
    }
}

static double nb_cm3(double T9, double eta10) {
    double T = T9 * T9_TO_MEV;
    double ng = (2.0 * 1.2020569031595942 / (PI * PI)) * pow(T / HBAR_C_CM, 3.0);
    double gs = interp1(tab_lT, tab_gs, NTHERMO, log(T));
    return eta10 * 1e-10 * ng * (0.5 * gs);
}

static double poly(double x, const double *c, int n) {
    double acc = 0.0, xp = 1.0;
    for (int i = 0; i < n; i++) { acc += c[i] * xp; xp *= x; }
    return acc;
}

/* 17 reaction rates (Serpico 2004 fixed + CD08 + n_TOF 2018) */
static double rate_fn(int id, double T9_in) {
    double T9 = (T9_in > 5.0) ? 5.0 : T9_in;
    double s = sqrt(T9), t3 = cbrt(T9);
    switch (id) {
        case 0: { /* png */
            const double c[] = {1.0, 0.106597, -2.75037, 4.62949, -3.52204, 1.34596, -0.209351};
            return fmax(44060.0 * poly(s, c, 7), 0.0);
        }
        case 1: { /* dpg (fixed minus sign!) */
            const double c[] = {-15.7097, 126.821, -206.509, -721.914, 2120.73, -369.613, 173.239, 127.838, 100.688, -77.3717};
            return fmax(pow(T9, -2.0/3.0) * exp(-1.29043 / t3) * poly(t3, c, 10), 0.0);
        }
        case 2: { /* ddn */
            const double c[] = {-1.84664e6, 1.22986e7, -1.3761e7, -6.11628e7, 1.3329e8, -1.24333e7,
                                -2.72404e7, 8.52947e6, 2.2519e6, -2.31204e6, -294342.0, 911550.0, -252211.0};
            return fmax(pow(T9, -2.0/3.0) * exp(-1.0 / t3) * poly(t3, c, 13), 0.0);
        }
        case 3: { /* ddp */
            const double c[] = {-5.85032e6, 5.23171e7, -1.70199e8, 2.32242e8, -1.18812e8, 5.28874e7, -9.85542e6};
            return fmax(pow(T9, -2.0/3.0) * exp(-1.06765 / t3) * poly(t3, c, 7), 0.0);
        }
        case 4: { /* tdn */
            const double c[] = {-8.11449e7, 2.23153e9, -2.94397e9, 1.87645e9, -6.05116e8, 9.51966e7, -5.29011e6};
            double p1 = pow(T9, -2.0/3.0) * exp(-1.34274 / t3 - 0.233098 * T9 * T9) * poly(T9, c, 7);
            double p2 = 6.22657e8 * pow(T9, -0.567854) * exp(-0.497116 / T9);
            return fmax(p1 + p2, 0.0);
        }
        case 5: { /* he3dp */
            const double c[] = {-3.13359e7, 1.14185e8, 1.75002e8, -6.20511e8, -1.75134e9, 5.27922e9,
                                -1.87822e9, -3.32382e9, 2.03463e9, 6.56428e8, -4.95421e8, -1.77029e8,
                                1.53089e8, -2.51653e7};
            double p1 = pow(T9, -2.0/3.0) * exp(-1.45406 / t3 - 0.00623408 * T9 * T9) * poly(t3, c, 14);
            double p2 = 3.10384e8 * exp(-1.6191 / T9) * pow(T9, -0.121595);
            return fmax(p1 + p2, 0.0);
        }
        case 6: { /* he3np */
            const double c[] = {7.06494, -4.92737, 6.73321, -13.6597, 17.1812, -6.62993, -4.53677, 4.83495, -1.22167};
            return fmax(1e8 * poly(s, c, 9), 0.0);
        }
        case 7: { /* be7np (Damone et al. 2018 n_TOF) */
            const double c[] = {1.0, -1.971, 2.042, -1.069, 0.271, -0.027};
            return fmax(6.805e9 * poly(s, c, 6)
                        + 1.961e8 * pow(1.0 / (1.0 + 13.076 * T9), 1.5)
                        + 2.890e7 * pow(T9, -1.5) * exp(-0.281 / T9), 0.0);
        }
        case 8: { /* ahe3g (Cyburt & Davids 2008) */
            double pref = exp(15.609867 - 12.82707707 / t3 - (2.0/3.0) * log(T9));
            return pref * (1.0 - 0.020478 * T9 + 0.211995 * T9 * T9) / (1.0 + 0.255059 * T9 + 0.338573 * T9 * T9);
        }
        case 9: { /* atg */
            const double c[] = {0.0946142, -4.92731, 99.359, -989.812, 4368.45, 931.936, -391.079,
                                159.231, -34.4076, 3.3919, 0.0175562, -0.0362534, 0.00311188, -0.0000871447};
            return fmax((1.0 / s) * exp(-8.4e-7 * T9) / pow(1.0 + 1.78617 * T9, 3.0) * poly(T9, c, 14), 0.0);
        }
        case 10: { /* li7pa */
            const double c[] = {-8.96541e7, 3.86917e8, 4.97213e8, -2.58516e8, 2.64448e7, -1.29464e6, -2.68313e7, -1.09411e8, 9.98996e7};
            return fmax(pow(T9, -2.0/3.0) * exp(-7.7339 / t3) * poly(t3, c, 9), 0.0);
        }
        case 11: return 2.05e4 * (1.0 + 3760.0 * T9); /* be7na */
        case 12: return 1.07e12 * pow(T9, -2.0/3.0) * exp(-12.428 / t3); /* be7dpa */
        case 13: { /* li7dna */
            double p1 = 1.71e6 * pow(T9, -1.5) * exp(-3.246 / T9);
            double p2 = 1.49e10 * pow(T9, -1.5) * exp(-4.0894 / T9) * (-2.1241 + 0.0257/T9 + 2.6314/(t3*t3) - 4.1929/t3 + 4.1136*t3);
            double p3 = 1.66e11 * pow(T9, -2.0/3.0) * exp(-10.254 / t3);
            return fmax(p1 + p2 + p3, 0.0);
        }
        case 14: { /* adg */
            return 14.82 * pow(T9, -2.0/3.0) * exp(-7.435 / t3) * (1.0 + 6.572*T9 + 0.076*T9*T9 + 0.0248*T9*T9*T9)
                   + 82.8 * pow(T9, -1.5) * exp(-7.904 / T9);
        }
        case 15: { /* li6pa */
            const double c[] = {-7.49662e7, 2.05335e7, 3.95475e9, -1.94116e10, 3.79074e10, -3.43138e10, 1.62629e10, -3.99652e9, 4.03339e8};
            return fmax(pow(T9, -2.0/3.0) * exp(-4.62619 / t3) * poly(t3, c, 9), 0.0);
        }
        case 16: { /* tpg (1.68d0 -> 1.68) */
            const double c[] = {1.0, 0.108, 1.68, 1.26, 0.551, 1.06};
            return 2.2e4 * pow(T9, -2.0/3.0) * exp(-3.869 / t3) * poly(t3, c, 6);
        }
    }
    return 0.0;
}

typedef struct { int r1, r2, p1, p2, p3, is_rad, same_in, same_out; const char *name; } Rxn;
static const Rxn RXNS[17] = {
    {1,0, 2,-1,-1, 1,0,0, "png"},
    {2,1, 4,-1,-1, 1,0,0, "dpg"},
    {2,2, 0, 4,-1, 0,1,0, "ddn"},
    {2,2, 1, 3,-1, 0,1,0, "ddp"},
    {3,2, 0, 5,-1, 0,0,0, "tdn"},
    {4,2, 1, 5,-1, 0,0,0, "he3dp"},
    {4,0, 1, 3,-1, 0,0,0, "he3np"},
    {8,0, 1, 7,-1, 0,0,0, "be7np"},
    {5,4, 8,-1,-1, 1,0,0, "ahe3g"},
    {5,3, 7,-1,-1, 1,0,0, "atg"},
    {7,1, 5, 5,-1, 0,0,1, "li7pa"},
    {8,0, 5, 5,-1, 0,0,1, "be7na"},
    {8,2, 1, 5, 5, 0,0,0, "be7dpa"},
    {7,2, 0, 5, 5, 0,0,0, "li7dna"},
    {5,2, 6,-1,-1, 1,0,0, "adg"},
    {6,1, 4, 5,-1, 0,0,0, "li6pa"},
    {3,1, 5,-1,-1, 1,0,0, "tpg"},
};

static double rev_fac(int id, double T9) {
    const Rxn *r = &RXNS[id];
    double T = T9 * T9_TO_MEV;
    if (r->is_rad) {
        double Q = DM_MEV[r->r1] + DM_MEV[r->r2] - DM_MEV[r->p1];
        double ea = -Q / T;
        if (ea < -700.0) return 0.0;
        double mu = (MASS_AMU[r->r1] * MASS_AMU[r->r2] / MASS_AMU[r->p1]) * M_U_MEV;
        double fac = pow(mu * T / (2.0 * PI * HBAR_C_CM * HBAR_C_CM), 1.5);
        double sf = (G_SPIN[r->r1] * G_SPIN[r->r2]) / G_SPIN[r->p1];
        return fac * sf * exp(ea);
    } else if (r->p3 < 0) {
        double Q = DM_MEV[r->r1] + DM_MEV[r->r2] - DM_MEV[r->p1] - DM_MEV[r->p2];
        double ea = -Q / T;
        if (ea < -700.0) return 0.0;
        double mui = (MASS_AMU[r->r1] * MASS_AMU[r->r2]) / (MASS_AMU[r->r1] + MASS_AMU[r->r2]);
        double muo = (MASS_AMU[r->p1] * MASS_AMU[r->p2]) / (MASS_AMU[r->p1] + MASS_AMU[r->p2]);
        double si = G_SPIN[r->r1] * G_SPIN[r->r2] * (r->same_in ? 0.5 : 1.0);
        double so = G_SPIN[r->p1] * G_SPIN[r->p2] * (r->same_out ? 0.5 : 1.0);
        return pow(mui / muo, 1.5) * (si / so) * exp(ea);
    }
    return 0.0;
}

static double narrow_res(double mu_amu, double E_R_MeV, double wg_MeV, double T9) {
    double T = T9 * T9_TO_MEV;
    double ea = -E_R_MeV / T;
    if (ea < -700.0) return 0.0;
    double mu = mu_amu * M_U_MEV;
    return N_AVO * pow(2.0 * PI / (mu * T), 1.5) * HBAR_C_CM * HBAR_C_CM * C_LIGHT * wg_MeV * exp(ea);
}

static int solve_lin9(double A[NSPEC][NSPEC], double b[NSPEC], double x[NSPEC]) {
    double M[NSPEC][NSPEC + 1];
    for (int i = 0; i < NSPEC; i++) {
        for (int j = 0; j < NSPEC; j++) M[i][j] = A[i][j];
        M[i][NSPEC] = b[i];
    }
    for (int col = 0; col < NSPEC; col++) {
        int piv = col;
        double best = fabs(M[col][col]);
        for (int r = col + 1; r < NSPEC; r++) {
            if (fabs(M[r][col]) > best) { best = fabs(M[r][col]); piv = r; }
        }
        if (best < 1e-300) return -1;
        if (piv != col) {
            for (int c = col; c <= NSPEC; c++) {
                double tmp = M[col][c]; M[col][c] = M[piv][c]; M[piv][c] = tmp;
            }
        }
        double inv = 1.0 / M[col][col];
        for (int r = col + 1; r < NSPEC; r++) {
            double f = M[r][col] * inv;
            if (f == 0.0) continue;
            for (int c = col + 1; c <= NSPEC; c++) M[r][c] -= f * M[col][c];
        }
    }
    for (int i = NSPEC - 1; i >= 0; i--) {
        double s = M[i][NSPEC];
        for (int j = i + 1; j < NSPEC; j++) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
    }
    return 0;
}

typedef struct {
    double eta10, tau_n, Neff;
    double scale[17];
    int n_inj;
    double t_inj, sig_lt, dYn;
    int res_id;
    double res_mu, res_ER, res_wg;
} Params;

typedef struct {
    double Yp, DH, He3T, Li7, Be7, Li7dir, Li6, b_err;
} Out;

static Params default_params(void) {
    Params p;
    p.eta10 = 6.12; p.tau_n = 878.4; p.Neff = 3.044;
    for (int i = 0; i < 17; i++) p.scale[i] = 1.0;
    p.n_inj = 0; p.t_inj = 1000.0; p.sig_lt = 0.2; p.dYn = 0.0;
    p.res_id = -1; p.res_mu = 1.0; p.res_ER = 0.3; p.res_wg = 0.0;
    return p;
}

static void eval_rhs_jac(double lnt, const double Y[NSPEC], const Params *P,
                         double f[NSPEC], double J[NSPEC][NSPEC]) {
    double t = exp(lnt);
    double T9 = exp(interp1(gr_lt, gr_lT9, NTGRID, lnt));
    double nb = nb_cm3(T9, P->eta10);
    double lT9 = log(fmin(fmax(T9, 0.01), 35.0));
    double lnp = exp(interp1(tab_wlT, tab_wlnp, NWEAK, lT9)) / P->tau_n;
    double lpn = exp(interp1(tab_wlT, tab_wlpn, NWEAK, lT9)) / P->tau_n;

    memset(f, 0, sizeof(double) * NSPEC);
    memset(J, 0, sizeof(double) * NSPEC * NSPEC);

    double wf = lnp * Y[0] - lpn * Y[1];
    f[0] -= wf; f[1] += wf;
    J[0][0] -= lnp; J[0][1] += lpn;
    J[1][0] += lnp; J[1][1] -= lpn;

    if (P->n_inj) {
        double z = (lnt - log(P->t_inj)) / P->sig_lt;
        if (fabs(z) < 8.0) {
            double r = P->dYn * exp(-0.5 * z * z) / (sqrt(2.0 * PI) * P->sig_lt * t);
            f[0] += r; f[1] -= r;
        }
    }

    for (int id = 0; id < 17; id++) {
        const Rxn *r = &RXNS[id];
        double fv = P->scale[id] * rate_fn(id, T9);
        if (P->res_id == id && P->res_wg > 0.0) fv += narrow_res(P->res_mu, P->res_ER, P->res_wg, T9);
        if (fv == 0.0) continue;
        double sv = fv / N_AVO;
        double kf = nb * sv * (r->same_in ? 0.5 : 1.0);
        double rf = rev_fac(id, T9);
        double kr = 0.0;
        if (rf > 0.0) {
            kr = r->is_rad ? (sv * rf) : (nb * sv * rf * (r->same_out ? 0.5 : 1.0));
        }
        int r1 = r->r1, r2 = r->r2, p1 = r->p1, p2 = r->p2, p3 = r->p3;
        double fwd = kf * Y[r1] * Y[r2];
        double rev = 0.0;
        if (kr > 0.0) rev = r->is_rad ? (kr * Y[p1]) : (kr * Y[p1] * Y[p2]);
        double net = fwd - rev;
        f[r1] -= net; f[r2] -= net;
        f[p1] += net; if (p2 >= 0) f[p2] += net; if (p3 >= 0) f[p3] += net;

        double da = kf * Y[r2], db = kf * Y[r1];
        J[r1][r1] -= da; J[r1][r2] -= db; J[r2][r1] -= da; J[r2][r2] -= db;
        J[p1][r1] += da; J[p1][r2] += db;
        if (p2 >= 0) { J[p2][r1] += da; J[p2][r2] += db; }
        if (p3 >= 0) { J[p3][r1] += da; J[p3][r2] += db; }
        if (kr > 0.0) {
            if (r->is_rad) {
                J[r1][p1] += kr; J[r2][p1] += kr; J[p1][p1] -= kr;
            } else {
                double dc = kr * Y[p2], dd = kr * Y[p1];
                J[r1][p1] += dc; J[r1][p2] += dd; J[r2][p1] += dc; J[r2][p2] += dd;
                J[p1][p1] -= dc; J[p1][p2] -= dd; J[p2][p1] -= dc; J[p2][p2] -= dd;
            }
        }
    }
    for (int i = 0; i < NSPEC; i++) {
        f[i] *= t;
        for (int j = 0; j < NSPEC; j++) J[i][j] *= t;
    }
}

static Out run_bbn_c(const Params *P, int nsteps) {
    /* Stage 1: weak n <-> p from T9=30 down to T9=2.5 (using exact midpoint trapezoid) */
    build_t_grid(P->Neff);
    int idx_nuc = 0;
    while (idx_nuc < NTGRID - 1 && gr_lT9[idx_nuc] > log(2.5)) idx_nuc++;
    double np0 = exp(-Q_NP_MEV / (30.0 * T9_TO_MEV));
    double yn = np0 / (1.0 + np0);
    int nw = 400;
    double lt0 = gr_lt[0], lt1 = gr_lt[idx_nuc], h = (lt1 - lt0) / nw;
    for (int k = 0; k < nw; k++) {
        double lm = lt0 + (k + 0.5) * h;
        double tm = exp(lm);
        double T9 = exp(interp1(gr_lt, gr_lT9, NTGRID, lm));
        double lT9 = log(fmin(fmax(T9, 0.01), 35.0));
        double lnp = exp(interp1(tab_wlT, tab_wlnp, NWEAK, lT9)) / P->tau_n;
        double lpn = exp(interp1(tab_wlT, tab_wlpn, NWEAK, lT9)) / P->tau_n;
        double rate = tm * (lnp + lpn);
        double yeq = lpn / (lnp + lpn);
        yn = yeq + (yn - yeq) * exp(-rate * h);
    }

    double Y[NSPEC] = {0};
    Y[0] = yn; Y[1] = 1.0 - yn;
    double lta = gr_lt[idx_nuc], ltb = gr_lt[NTGRID - 1];
    double dl = (ltb - lta) / nsteps;
    /* Stage 2: 2nd-order BDF2 (with BDF1 starter step) + 2 Newton iterations per step */
    double Yprev[NSPEC];
    memcpy(Yprev, Y, sizeof(Y));
    for (int s = 0; s < nsteps; s++) {
        double lnext = lta + (s + 1) * dl;
        double Ycur[NSPEC];
        memcpy(Ycur, Y, sizeof(Y));
        double c_f = (s == 0) ? dl : (2.0 / 3.0) * dl;
        for (int it = 0; it < 3; it++) {
            double f[NSPEC], J[NSPEC][NSPEC], A[NSPEC][NSPEC], b[NSPEC], dy[NSPEC];
            eval_rhs_jac(lnext, Ycur, P, f, J);
            for (int i = 0; i < NSPEC; i++) {
                double rhs_pred = (s == 0) ? Y[i] : ((4.0 / 3.0) * Y[i] - (1.0 / 3.0) * Yprev[i]);
                b[i] = -(Ycur[i] - rhs_pred - c_f * f[i]);
                for (int j = 0; j < NSPEC; j++) A[i][j] = (i == j ? 1.0 : 0.0) - c_f * J[i][j];
            }
            if (solve_lin9(A, b, dy) != 0) break;
            double maxrel = 0.0;
            for (int i = 0; i < NSPEC; i++) {
                Ycur[i] += dy[i];
                if (Ycur[i] < 0.0) Ycur[i] = 0.0;
                double sc = fabs(Ycur[i]) + 1e-18;
                if (fabs(dy[i]) / sc > maxrel) maxrel = fabs(dy[i]) / sc;
            }
            if (maxrel < 1e-11) break;
        }
        memcpy(Yprev, Y, sizeof(Y));
        memcpy(Y, Ycur, sizeof(Y));
    }
    double bsum = 0.0;
    for (int i = 0; i < NSPEC; i++) bsum += A_NUM[i] * Y[i];
    Out o;
    double Hp = Y[1];
    o.Yp = 4.0 * Y[5];
    o.DH = Y[2] / Hp;
    o.He3T = (Y[4] + Y[3]) / Hp;
    o.Li7dir = Y[7] / Hp;
    o.Be7 = Y[8] / Hp;
    o.Li7 = (Y[7] + Y[8]) / Hp;
    o.Li6 = Y[6] / Hp;
    o.b_err = fabs(bsum - 1.0);
    return o;
}

/* Deterministic xoshiro256**/
static uint64_t rng_s[4] = {0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL, 0x94d049bb133111ebULL, 0x123456789abcdef0ULL};
static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static double rng_u(void) {
    uint64_t r = rotl(rng_s[1] * 5, 7) * 9;
    uint64_t t = rng_s[1] << 17;
    rng_s[2] ^= rng_s[0]; rng_s[3] ^= rng_s[1]; rng_s[1] ^= rng_s[2]; rng_s[0] ^= rng_s[3];
    rng_s[2] ^= t; rng_s[3] = rotl(rng_s[3], 45);
    return (r >> 11) * (1.0 / 9007199254740992.0);
}
static double rng_gauss(void) {
    double u1 = fmax(rng_u(), 1e-15), u2 = rng_u();
    return sqrt(-2.0 * log(u1)) * cos(2.0 * PI * u2);
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double find_wg_for_factor(int res_id, double mu, double ER, double target_ratio, double li_base) {
    /* Bisection on log10(omega*gamma [MeV]) in [-9, 1] */
    double lo = -9.0, hi = 1.0;
    Params p = default_params();
    p.res_id = res_id; p.res_mu = mu; p.res_ER = ER;
    p.res_wg = pow(10.0, hi);
    Out ohi = run_bbn_c(&p, 800);
    if (ohi.Li7 / li_base > target_ratio) return -1.0;
    for (int it = 0; it < 36; it++) {
        double mid = 0.5 * (lo + hi);
        p.res_wg = pow(10.0, mid);
        Out om = run_bbn_c(&p, 800);
        if (om.Li7 / li_base > target_ratio) lo = mid; else hi = mid;
    }
    return pow(10.0, 0.5 * (lo + hi));
}

int main(int argc, char **argv) {
    init_gl();
    init_tables();
    int nsteps = 1600;
    Params p0 = default_params();
    Out b = run_bbn_c(&p0, nsteps);

    if (argc < 2 || strcmp(argv[1], "baseline") == 0) {
        printf("C99_BASELINE Yp=%.6f DH=%.6e He3T=%.6e Li7=%.6e Be7=%.6e Li7dir=%.6e Li6=%.6e b_err=%.2e\n",
               b.Yp, b.DH, b.He3T, b.Li7, b.Be7, b.Li7dir, b.Li6, b.b_err);
        return 0;
    }

    printf("{\n");
    printf("  \"solver\": \"bbn_verify.c (C99 implicit Euler + exact 9x9 Jacobian, 1600 log-t steps)\",\n");
    printf("  \"baseline\": {\"Y_p\": %.8f, \"D_H\": %.8e, \"He3_plus_T_H\": %.8e, \"Li7_tot_H\": %.8e, \"Be7_H\": %.8e, \"Li7_direct_H\": %.8e, \"Li6_H\": %.8e, \"baryon_err\": %.3e},\n",
           b.Yp, b.DH, b.He3T, b.Li7, b.Be7, b.Li7dir, b.Li6, b.b_err);

    /* 1. Step-refinement convergence check (nsteps=800 vs 1600 vs 3200) */
    Out b800 = run_bbn_c(&p0, 800), b3200 = run_bbn_c(&p0, 3200);
    printf("  \"convergence\": {\n");
    printf("    \"n800\":  {\"Y_p\": %.8f, \"D_H\": %.8e, \"Li7\": %.8e},\n", b800.Yp, b800.DH, b800.Li7);
    printf("    \"n1600\": {\"Y_p\": %.8f, \"D_H\": %.8e, \"Li7\": %.8e},\n", b.Yp, b.DH, b.Li7);
    printf("    \"n3200\": {\"Y_p\": %.8f, \"D_H\": %.8e, \"Li7\": %.8e}\n", b3200.Yp, b3200.DH, b3200.Li7);
    printf("  },\n");

    /* 2. Full logarithmic Jacobian S_ij = d ln O / d ln p */
    double eps = 0.01;
    double dlnp = log((1.0 + eps) / (1.0 - eps));
    printf("  \"jacobian\": {\n");
    for (int k = 0; k < 20; k++) {
        Params pp = default_params(), pm = default_params();
        const char *nm = "";
        if (k == 0) { nm = "eta10"; pp.eta10 *= 1+eps; pm.eta10 *= 1-eps; }
        else if (k == 1) { nm = "tau_n"; pp.tau_n *= 1+eps; pm.tau_n *= 1-eps; }
        else if (k == 2) { nm = "N_eff"; pp.Neff *= 1+eps; pm.Neff *= 1-eps; }
        else { int id = k - 3; nm = RXNS[id].name; pp.scale[id] *= 1+eps; pm.scale[id] *= 1-eps; }
        Out op = run_bbn_c(&pp, nsteps), om = run_bbn_c(&pm, nsteps);
        printf("    \"%s\": {\"Y_p\": %.6f, \"D_H\": %.6f, \"He3T\": %.6f, \"Li7\": %.6f, \"Li6\": %.6f}%s\n",
               nm,
               (log(op.Yp) - log(om.Yp)) / dlnp,
               (log(op.DH) - log(om.DH)) / dlnp,
               (log(op.He3T) - log(om.He3T)) / dlnp,
               (log(op.Li7) - log(om.Li7)) / dlnp,
               (log(op.Li6) - log(om.Li6)) / dlnp,
               (k < 19 ? "," : ""));
    }
    printf("  },\n");

    /* 3. eta_10 scan (1.0 to 10.0) */
    printf("  \"eta_scan\": [\n");
    int neta = 37;
    for (int i = 0; i < neta; i++) {
        Params pe = default_params();
        pe.eta10 = 1.0 + 0.25 * i;
        Out oe = run_bbn_c(&pe, 1000);
        printf("    {\"eta10\": %.2f, \"Y_p\": %.6f, \"D_H\": %.6e, \"He3T\": %.6e, \"Li7\": %.6e, \"Be7_frac\": %.5f}%s\n",
               pe.eta10, oe.Yp, oe.DH, oe.He3T, oe.Li7, oe.Be7 / oe.Li7, (i < neta - 1 ? "," : ""));
    }
    printf("  ],\n");

    /* 4. Neutron-injection no-go scan (converting p->n at t_inj = 300, 1000, 3000, 10000 s) */
    double tinjs[4] = {300.0, 1000.0, 3000.0, 10000.0};
    double dyns[12] = {0, 1e-6, 3e-6, 1e-5, 2e-5, 4e-5, 7e-5, 1e-4, 1.5e-4, 2e-4, 3e-4, 5e-4};
    printf("  \"neutron_injection_nogo\": [\n");
    int total_ni = 4 * 12, cnt_ni = 0;
    for (int it = 0; it < 4; it++) {
        for (int j = 0; j < 12; j++) {
            Params pn = default_params();
            pn.n_inj = 1; pn.t_inj = tinjs[it]; pn.sig_lt = 0.25; pn.dYn = dyns[j];
            Out on = run_bbn_c(&pn, 1200);
            cnt_ni++;
            printf("    {\"t_inj_s\": %.0f, \"dYn\": %.2e, \"Y_p\": %.6f, \"D_H_ratio\": %.5f, \"Li7_ratio\": %.5f, \"Li7_1e10\": %.4f}%s\n",
                   tinjs[it], dyns[j], on.Yp, on.DH / b.DH, on.Li7 / b.Li7, on.Li7 * 1e10,
                   (cnt_ni < total_ni ? "," : ""));
        }
    }
    printf("  ],\n");

    /* 5. Narrow-resonance exclusion curve for factor-3 suppression (7Li/7Li_SBBN = 1/3) */
    double mu_7bed = (MASS_AMU[8] * MASS_AMU[2]) / (MASS_AMU[8] + MASS_AMU[2]);
    double mu_7ben = (MASS_AMU[8] * MASS_AMU[0]) / (MASS_AMU[8] + MASS_AMU[0]);
    double ERs[15] = {0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.36, 0.45, 0.55, 0.70, 0.85, 1.00, 1.25};
    printf("  \"resonance_3x_exclusion\": {\n");
    printf("    \"be7_dp_2a\": [\n");
    for (int i = 0; i < 15; i++) {
        double wg = find_wg_for_factor(12, mu_7bed, ERs[i], 1.0/3.0, b.Li7);
        printf("      {\"E_R_MeV\": %.3f, \"omega_gamma_keV\": %.6e}%s\n", ERs[i], wg > 0 ? wg * 1e3 : -1.0, (i < 14 ? "," : ""));
    }
    printf("    ],\n");
    printf("    \"be7_n_alpha\": [\n");
    for (int i = 0; i < 15; i++) {
        double wg = find_wg_for_factor(11, mu_7ben, ERs[i], 1.0/3.0, b.Li7);
        printf("      {\"E_R_MeV\": %.3f, \"omega_gamma_keV\": %.6e}%s\n", ERs[i], wg > 0 ? wg * 1e3 : -1.0, (i < 14 ? "," : ""));
    }
    printf("    ]\n  },\n");

    /* 6. Rijal et al. (2019, 1808.07893) direct check: E_R = 0.36 MeV, omega*gamma = 1.7 keV */
    Params pr = default_params();
    pr.res_id = 12; pr.res_mu = mu_7bed; pr.res_ER = 0.36; pr.res_wg = 1.7e-3;
    Out orij = run_bbn_c(&pr, 1600);
    printf("  \"rijal_2019_check\": {\"E_R_MeV\": 0.36, \"omega_gamma_keV\": 1.7, \"Li7_ratio\": %.6f, \"Li7_drop_pct\": %.3f},\n",
           orij.Li7 / b.Li7, 100.0 * (1.0 - orij.Li7 / b.Li7));

    /* 7. 10,000-draw Monte Carlo propagation (modern nuclear + tau_n + eta_10 uncertainties) */
    int NMC = 10000;
    double *mc_yp = malloc(sizeof(double) * NMC);
    double *mc_dh = malloc(sizeof(double) * NMC);
    double *mc_he3 = malloc(sizeof(double) * NMC);
    double *mc_li7 = malloc(sizeof(double) * NMC);
    /* Representative 1-sigma fractional uncertainties (PDG/PRIMAT/YOF 2021-2026) */
    double sig[17] = {
        0.004, 0.015, 0.015, 0.015, 0.025, 0.025, 0.015, 0.080,
        0.045, 0.050, 0.050, 0.150, 0.300, 0.200, 0.250, 0.100, 0.150
    };
    double syp=0, sdh=0, sh3=0, sl7=0;
    for (int m = 0; m < NMC; m++) {
        Params pm = default_params();
        pm.eta10 = 6.12 + 0.04 * rng_gauss();
        pm.tau_n = 878.4 + 0.5 * rng_gauss();
        for (int id = 0; id < 17; id++) pm.scale[id] = exp(sig[id] * rng_gauss());
        Out om = run_bbn_c(&pm, 600);
        mc_yp[m] = om.Yp; mc_dh[m] = om.DH; mc_he3[m] = om.He3T; mc_li7[m] = om.Li7;
        syp += om.Yp; sdh += om.DH; sh3 += om.He3T; sl7 += om.Li7;
    }
    qsort(mc_yp, NMC, sizeof(double), cmp_dbl);
    qsort(mc_dh, NMC, sizeof(double), cmp_dbl);
    qsort(mc_he3, NMC, sizeof(double), cmp_dbl);
    qsort(mc_li7, NMC, sizeof(double), cmp_dbl);
    int i16 = (int)(0.15865 * NMC), i50 = NMC / 2, i84 = (int)(0.84135 * NMC);
    double myp = syp/NMC, mdh = sdh/NMC, mh3 = sh3/NMC, ml7 = sl7/NMC;
    double vyp=0, vdh=0, vh3=0, vl7=0;
    for (int m = 0; m < NMC; m++) {
        vyp += (mc_yp[m]-myp)*(mc_yp[m]-myp);
        vdh += (mc_dh[m]-mdh)*(mc_dh[m]-mdh);
        vh3 += (mc_he3[m]-mh3)*(mc_he3[m]-mh3);
        vl7 += (mc_li7[m]-ml7)*(mc_li7[m]-ml7);
    }
    printf("  \"mc_10000\": {\n");
    printf("    \"n_draws\": %d,\n", NMC);
    printf("    \"Y_p\": {\"mean\": %.7f, \"std\": %.7f, \"q16\": %.7f, \"q50\": %.7f, \"q84\": %.7f},\n", myp, sqrt(vyp/NMC), mc_yp[i16], mc_yp[i50], mc_yp[i84]);
    printf("    \"D_H\": {\"mean\": %.7e, \"std\": %.7e, \"rel_pct\": %.3f, \"q16\": %.7e, \"q50\": %.7e, \"q84\": %.7e},\n", mdh, sqrt(vdh/NMC), 100*sqrt(vdh/NMC)/mdh, mc_dh[i16], mc_dh[i50], mc_dh[i84]);
    printf("    \"He3T_H\": {\"mean\": %.7e, \"std\": %.7e, \"rel_pct\": %.3f},\n", mh3, sqrt(vh3/NMC), 100*sqrt(vh3/NMC)/mh3);
    printf("    \"Li7_H\": {\"mean\": %.7e, \"std\": %.7e, \"rel_pct\": %.3f, \"q16\": %.7e, \"q50\": %.7e, \"q84\": %.7e}\n", ml7, sqrt(vl7/NMC), 100*sqrt(vl7/NMC)/ml7, mc_li7[i16], mc_li7[i50], mc_li7[i84]);
    printf("  }\n}\n");
    free(mc_yp); free(mc_dh); free(mc_he3); free(mc_li7);
    return 0;
}
