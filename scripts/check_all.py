#!/usr/bin/env python3
"""Master deterministic verifier and 18-case adversarial tamper suite for PC-121."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import flint
import sympy as sp

if not __debug__:
    raise SystemExit("Refusing to run under python -O (assertions disabled)")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import audit_literature  # noqa: E402
import prove_theorem_1  # noqa: E402
import prove_theorem_2  # noqa: E402
import prove_theorem_3  # noqa: E402
import prove_theorem_4  # noqa: E402
import prove_theorem_5  # noqa: E402

flint.ctx.dps = 80


def load_bundle(root: Path) -> dict:
    return {
        "t1": json.loads((root / "data" / "theorem_1_results.json").read_text(encoding="utf-8")),
        "t2": json.loads((root / "data" / "theorem_2_results.json").read_text(encoding="utf-8")),
        "t3": json.loads((root / "data" / "theorem_3_results.json").read_text(encoding="utf-8")),
        "t4": json.loads((root / "data" / "theorem_4_results.json").read_text(encoding="utf-8")),
        "t5": json.loads((root / "data" / "theorem_5_results.json").read_text(encoding="utf-8")),
        "audit": json.loads((root / "data" / "audit_results.json").read_text(encoding="utf-8")),
        "net": json.loads((root / "data" / "bbn_network_results.json").read_text(encoding="utf-8")),
        "suite": json.loads((root / "data" / "bbn_slurm_suite.json").read_text(encoding="utf-8")),
    }


def verify_t1(t1: dict, ref: dict | None = None) -> dict:
    sq = t1["symbolic_qss_proof"]
    assert sq["n_b_cancels_identically"] is True
    assert sq["dlnY7_dlns34_n_limit"] == "1"
    assert sq["dlnY7_dlns7n_n_limit"] == "-1"
    assert sq["dlnY7_dlnY3_n_limit"] == "1"
    assert sq["dlnY7_dlnYn_n_limit"] == "-1"
    assert t1["literature_dh_sensitivities_comparison"]["PRIMAT_2011_11320"]["dd_sum"] == -1.0
    rel = t1["python_vs_c99_solver_check"]
    assert rel is not None
    for k in ["Y_p", "D_H", "He3_plus_T_H", "Li7_tot_H", "Li6_H"]:
        assert rel[k] < 0.01, f"Python vs C99 diff too large on {k}: {rel[k]}"
    assert float(t1["eta_only_nogo_arb80"]["D_H_pull_vs_PDG2026_sigma"]) > 100.0
    assert t1["mass7_valley_info"]["Be7_frac_at_eta10_6p00"] > 0.90
    if ref is None:
        ref = prove_theorem_1.compute_theorem_1()
    assert t1 == ref
    return {
        "t1_eta_nogo_sigma": t1["eta_only_nogo_arb80"]["D_H_pull_vs_PDG2026_sigma"][:8],
        "t1_ntof18_shift_pct": f"{t1['ntof2018_7Li_shift_pct']:.3f}",
    }


def verify_t2(t2: dict, ref: dict | None = None) -> dict:
    sp_p = t2["symbolic_proofs"]
    assert sp_p["breit_wigner_integral_equals_2pi_over_Gamma"] is True
    assert sp_p["narrow_resonance_sigv_identity_residual"] == "0"
    cc = t2["coulomb_comparison_0p30_MeV"]
    assert cc["7Be+3He (Z1Z2=8)"]["P0"] < 1e-4
    assert cc["7Be+4He (Z1Z2=8)"]["P0"] < 1e-4
    assert cc["7Be+d (Z1Z2=4)"]["P0"] > 1e-3
    assert t2["lab_exclusions"]["7Be_dp_2a_Rijal2019_1808_07893"]["c99_solver_drop_pct"] is not None
    assert 0.1 < t2["lab_exclusions"]["7Be_dp_2a_Rijal2019_1808_07893"]["c99_solver_drop_pct"] < 5.0
    if ref is None:
        ref = prove_theorem_2.compute_theorem_2()
    assert t2 == ref
    return {
        "t2_rijal_drop_pct": f"{t2['lab_exclusions']['7Be_dp_2a_Rijal2019_1808_07893']['c99_solver_drop_pct']:.3f}",
        "t2_p0_7be3": f"{cc['7Be+3He (Z1Z2=8)']['P0']:.3e}",
    }


def verify_t3(t3: dict, ref: dict | None = None) -> dict:
    assert t3["symbolic_proofs"]["dln_iso_dD7_burning"] == "1 - kappa"
    diag = t3["nuclear_burning_vs_settling_diagnostic"]
    assert float(diag["kappa_at_2p2_MK"]) > 50.0
    assert float(diag["f7_max_depletion_if_6Li_factor_50"]) < 1.10
    assert abs(float(diag["gravitational_settling_v7_over_v6_pure_H"]) - (11.0 / 9.0) * math.sqrt(48.0 / 49.0)) < 1e-8
    for row in t3["turbulent_diffusion_scan"]:
        assert row["abs_err"] < 1e-5
    if ref is None:
        ref = prove_theorem_3.compute_theorem_3()
    assert t3 == ref
    return {
        "t3_kappa_2p2MK": diag["kappa_at_2p2_MK"][:8],
        "t3_v7_v6": diag["gravitational_settling_v7_over_v6_pure_H"][:8],
    }


def verify_t4(t4: dict, ref: dict | None = None) -> dict:
    vc = t4["varying_constants_2001_01787_audit"]
    assert vc["sign_flip_on_z_7Li"] is True
    assert vc["sign_flip_on_z_D"] is True
    assert vc["table6_column_swap_audit"]["swap_confirmed_Yp_3He"] is True
    assert float(t4["single_parameter_nogo_pdg2026"]["pure_BD_for_full_3p26x_Li"]["D_H_pull_sigma"]) > 25.0
    dr = t4["decaying_relics_and_qballs_2611_26691"]
    assert dr["qball_ode_residual"] == "0"
    assert dr["qball_dM_dQ_equals_omegaQ"] is True
    assert sp.simplify(sp.sympify(dr["qball_W_normalization_exact"]) - sp.sqrt(2) / sp.gamma(sp.Rational(1, 4))) == 0
    assert float(dr["qball_pop1_energy_before_3000s_tpeak12400"]) > 1.8 * float(dr["single_decay_energy_before_3000s_tau8500"])
    if ref is None:
        ref = prove_theorem_4.compute_theorem_4()
    assert t4 == ref
    return {
        "t4_BD_nogo_sigma": t4["single_parameter_nogo_pdg2026"]["pure_BD_for_full_3p26x_Li"]["D_H_pull_sigma"][:8],
        "t4_qball_early": dr["qball_pop1_energy_before_3000s_tpeak12400"][:8],
    }


def verify_t5(t5: dict, ref: dict | None = None) -> dict:
    pdg_avg = t5["pdg2026_table_24_1_dh_weighted_mean"]["recomputed_sym_avg"]
    assert pdg_avg["n_systems"] == 12
    assert pdg_avg["dof"] == 11
    assert abs(float(pdg_avg["mean_1e6"]) - 25.08) < 0.02
    assert abs(float(pdg_avg["birge_S"]) - 1.08) < 0.02
    ac = t5["pdg2026_arithmetic_checks"]
    assert abs(float(ac["pdg_24_4_vs_24_10_sigma"]) - 4.4) < 0.05
    assert float(ac["sterile_gstar_min_exact"]) > 24.0
    if ref is None:
        ref = prove_theorem_5.compute_theorem_5()
    assert t5 == ref
    return {
        "t5_pdg_dh_mean": pdg_avg["mean_1e6"][:8],
        "t5_pdg_li_sigma": ac["pdg_24_4_vs_24_10_sigma"][:6],
    }


def verify_audit(audit: dict, ref: dict | None = None) -> dict:
    assert audit["source_count"] >= 40
    assert audit["card_listed_sources_covered"] == 4
    assert audit["finding_count"] == 11
    ids = {f["id"] for f in audit["findings"]}
    assert ids == {f"F{i}" for i in range(1, 12)}
    if ref is None:
        ref = audit_literature.compute_audit()
    assert audit == ref
    return {"audit_sources": audit["source_count"], "audit_findings": audit["finding_count"]}


def verify_network(net: dict, suite: dict) -> dict:
    assert net["slurm_job_id"].isdigit()
    cb = suite["baseline"]
    assert cb["baryon_err"] < 1e-11
    assert 0.240 < cb["Y_p"] < 0.252
    assert 2.3e-5 < cb["D_H"] < 2.8e-5
    assert 4.0e-10 < cb["Li7_tot_H"] < 6.0e-10
    assert suite["mc_10000"]["n_draws"] == 10000
    assert len(suite["eta_scan"]) == 37
    assert len(suite["neutron_injection_nogo"]) == 48
    return {
        "slurm_job": net["slurm_job_id"],
        "c99_b_err": f"{cb['baryon_err']:.2e}",
        "mc_draws": suite["mc_10000"]["n_draws"],
    }


def check_hygiene(root: Path) -> dict:
    pyc_count = len(list(root.rglob("*.pyc"))) + len(list(root.rglob("__pycache__")))
    assert pyc_count == 0, f"Found {pyc_count} pyc/__pycache__ artifacts"
    forbidden_tokens = [
        "/global/" + "homes/",
        "/pscr" + "atch/",
        "answer_" + "keys",
        "xhu" + "ang6@",
        "gh" + "o_",
        "gh" + "p_",
    ]
    forbidden = re.compile("|".join(re.escape(tok) for tok in forbidden_tokens))
    leak_hits = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or ".git" in p.parts:
            continue
        if p.name in {"manifest.json", "check_output.txt"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if forbidden.search(txt):
            leak_hits += 1
    assert leak_hits == 0, f"Found {leak_hits} leak hits"
    # Verify balanced $ and $$ in all markdown files
    for md in sorted(root.glob("*.md")):
        txt = md.read_text(encoding="utf-8")
        no_code = re.sub(r"```.*?```", "", txt, flags=re.S)
        no_code = re.sub(r"`[^`]*`", "", no_code)
        dd_cnt = len(re.findall(r"\$\$", no_code))
        assert dd_cnt % 2 == 0, f"Unbalanced $$ in {md.name}: {dd_cnt}"
        no_dd = no_code.replace("$$", "")
        no_esc = no_dd.replace(r"\$", "")
        sd_cnt = no_esc.count("$")
        assert sd_cnt % 2 == 0, f"Unbalanced $ in {md.name}: {sd_cnt}"
    # Verify no .tex / .tar / .gz / .pdf redistributed
    bad_ext = [p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts and p.suffix in {".tex", ".tar", ".gz", ".pdf", ".bin"}]
    assert len(bad_ext) == 0, f"Found redistributed source files: {bad_ext}"
    return {"PYC_COUNT": pyc_count, "LEAK_HITS": leak_hits, "REDIST_SOURCE_FILES": len(bad_ext)}


def check_manifest(root: Path) -> int:
    mpath = root / "manifest.json"
    if not mpath.exists():
        return 0
    m = json.loads(mpath.read_text(encoding="utf-8"))
    for rel, info in m["files"].items():
        fp = root / rel
        assert fp.exists(), f"Missing manifest file: {rel}"
        raw = fp.read_bytes()
        assert len(raw) == info["bytes"], f"Byte mismatch: {rel}"
        assert hashlib.sha256(raw).hexdigest() == info["sha256"], f"SHA-256 mismatch: {rel}"
    return len(m["files"])


def run_tamper_suite(bundle: dict, refs: dict) -> int:
    cases = []

    def expect_fail(name: str, fn):
        try:
            fn()
        except AssertionError:
            cases.append((name, True))
            return
        raise AssertionError(f"Tamper case FAILED to trigger: {name}")

    # 18 adversarial tamper tests
    b = copy.deepcopy(bundle)
    b["t1"]["symbolic_qss_proof"]["n_b_cancels_identically"] = False
    expect_fail("T01_t1_nb_cancel_false", lambda: verify_t1(b["t1"], refs["t1"]))

    b = copy.deepcopy(bundle)
    b["t1"]["symbolic_qss_proof"]["dlnY7_dlns7n_n_limit"] = "+1"
    expect_fail("T02_t1_s7n_sign_flip", lambda: verify_t1(b["t1"], refs["t1"]))

    b = copy.deepcopy(bundle)
    b["t1"]["python_vs_c99_solver_check"]["Li7_tot_H"] = 0.05
    expect_fail("T03_t1_solver_mismatch", lambda: verify_t1(b["t1"], refs["t1"]))

    b = copy.deepcopy(bundle)
    b["t1"]["literature_dh_sensitivities_comparison"]["PRIMAT_2011_11320"]["dd_sum"] = -0.80
    expect_fail("T04_t1_primat_sum_rule", lambda: verify_t1(b["t1"], refs["t1"]))

    b = copy.deepcopy(bundle)
    b["t2"]["symbolic_proofs"]["narrow_resonance_sigv_identity_residual"] = "1"
    expect_fail("T05_t2_bw_identity_broken", lambda: verify_t2(b["t2"], refs["t2"]))

    b = copy.deepcopy(bundle)
    b["t2"]["coulomb_comparison_0p30_MeV"]["7Be+4He (Z1Z2=8)"]["P0"] = 0.5
    expect_fail("T06_t2_coulomb_barrier_bypass", lambda: verify_t2(b["t2"], refs["t2"]))

    b = copy.deepcopy(bundle)
    b["t2"]["lab_exclusions"]["7Be_dp_2a_Rijal2019_1808_07893"]["c99_solver_drop_pct"] = 70.0
    expect_fail("T07_t2_rijal_drop_inflated", lambda: verify_t2(b["t2"], refs["t2"]))

    b = copy.deepcopy(bundle)
    b["t3"]["symbolic_proofs"]["dln_iso_dD7_burning"] = "kappa - 1"
    expect_fail("T08_t3_burning_sign_flip", lambda: verify_t3(b["t3"], refs["t3"]))

    b = copy.deepcopy(bundle)
    b["t3"]["nuclear_burning_vs_settling_diagnostic"]["f7_max_depletion_if_6Li_factor_50"] = "3.2"
    expect_fail("T09_t3_6li_cap_violated", lambda: verify_t3(b["t3"], refs["t3"]))

    b = copy.deepcopy(bundle)
    b["t3"]["turbulent_diffusion_scan"][0]["abs_err"] = 0.01
    expect_fail("T10_t3_turb_quad_err", lambda: verify_t3(b["t3"], refs["t3"]))

    b = copy.deepcopy(bundle)
    b["t4"]["varying_constants_2001_01787_audit"]["table6_column_swap_audit"]["swap_confirmed_Yp_3He"] = False
    expect_fail("T11_t4_swap_suppressed", lambda: verify_t4(b["t4"], refs["t4"]))

    b = copy.deepcopy(bundle)
    b["t4"]["decaying_relics_and_qballs_2611_26691"]["qball_ode_residual"] = "t"
    expect_fail("T12_t4_qball_ode_broken", lambda: verify_t4(b["t4"], refs["t4"]))

    b = copy.deepcopy(bundle)
    b["t4"]["decaying_relics_and_qballs_2611_26691"]["qball_W_normalization_exact"] = "1/sqrt(pi)"
    expect_fail("T13_t4_qball_norm_tamper", lambda: verify_t4(b["t4"], refs["t4"]))

    b = copy.deepcopy(bundle)
    b["t4"]["single_parameter_nogo_pdg2026"]["pure_BD_for_full_3p26x_Li"]["D_H_pull_sigma"] = "1.2"
    expect_fail("T14_t4_BD_nogo_weakened", lambda: verify_t4(b["t4"], refs["t4"]))

    b = copy.deepcopy(bundle)
    b["t5"]["pdg2026_table_24_1_dh_weighted_mean"]["recomputed_sym_avg"]["dof"] = 12
    expect_fail("T15_t5_pdg_dof_tamper", lambda: verify_t5(b["t5"], refs["t5"]))

    b = copy.deepcopy(bundle)
    b["t5"]["pdg2026_arithmetic_checks"]["pdg_24_4_vs_24_10_sigma"] = "1.5"
    expect_fail("T16_t5_pdg_sigma_tamper", lambda: verify_t5(b["t5"], refs["t5"]))

    b = copy.deepcopy(bundle)
    b["audit"]["findings"] = b["audit"]["findings"][:-1]
    b["audit"]["finding_count"] = 10
    expect_fail("T17_audit_finding_dropped", lambda: verify_audit(b["audit"], refs["audit"]))

    b = copy.deepcopy(bundle)
    b["suite"]["baseline"]["baryon_err"] = 1e-4
    expect_fail("T18_network_baryon_nonconserved", lambda: verify_network(b["net"], b["suite"]))

    return len(cases)


def main() -> None:
    bundle = load_bundle(ROOT)
    refs = {
        "t1": prove_theorem_1.compute_theorem_1(),
        "t2": prove_theorem_2.compute_theorem_2(),
        "t3": prove_theorem_3.compute_theorem_3(),
        "t4": prove_theorem_4.compute_theorem_4(),
        "t5": prove_theorem_5.compute_theorem_5(),
        "audit": audit_literature.compute_audit(),
    }
    s1 = verify_t1(bundle["t1"], refs["t1"])
    s2 = verify_t2(bundle["t2"], refs["t2"])
    s3 = verify_t3(bundle["t3"], refs["t3"])
    s4 = verify_t4(bundle["t4"], refs["t4"])
    s5 = verify_t5(bundle["t5"], refs["t5"])
    sa = verify_audit(bundle["audit"], refs["audit"])
    sn = verify_network(bundle["net"], bundle["suite"])
    sh = check_hygiene(ROOT)
    n_manifest = check_manifest(ROOT)
    n_tamper = run_tamper_suite(bundle, refs)
    print(f"PC-121 VERIFY OK")
    print(f"T1={s1}")
    print(f"T2={s2}")
    print(f"T3={s3}")
    print(f"T4={s4}")
    print(f"T5={s5}")
    print(f"AUDIT={sa}")
    print(f"NETWORK={sn}")
    print(f"HYGIENE={sh}")
    print(f"MANIFEST_FILES_VERIFIED={n_manifest}")
    print(f"TAMPER_TESTS={n_tamper}/{n_tamper}")


if __name__ == "__main__":
    main()
