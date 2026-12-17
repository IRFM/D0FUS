"""Tests ported from the ``__main__`` self-check blocks of
``D0FUS_BIB/D0FUS_radial_build_functions.py`` that contain ``assert`` statements.

The blocks were removed from the source once ported. One section per former
block. Checks and tolerances are unchanged from the source.
"""
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from D0FUS_BIB.D0FUS_parameterization import μ0
from D0FUS_BIB.D0FUS_radial_build_functions import (
    F_CIRCE0D,
    J_non_Cu_Nb3Sn,
    J_non_Cu_NbTi,
    J_non_Cu_REBCO,
    Number_TF_coils,
    _bore_log_integral,
    calculate_E_mag_CS,
    calculate_E_mag_TF,
    f_CS_ACAD,
    f_CS_refined,
    f_J_coil_CS,
    f_J_coil_TF,
    f_sigma_theta_CS_bore,
    get_copper_properties,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ── TF coil count at the ITER geometry ───────────────────────────────────────
def test_number_tf_coils_iter():
    # D0FUS selects n = 19 against ITER's 18 (port segmentation, Mitchell
    # IEEE TAS 22 (2012)); the achieved ripple must respect δ_adm = 0.5 %.
    n, ripple, _L = Number_TF_coils(6.2, 2.0, 1.4, 0.005, 3.6)
    assert 16 <= n <= 20, n
    assert ripple <= 0.005 + 1e-12, ripple


# ── Superconductor Jc anchors ────────────────────────────────────────────────
def test_jc_nb3sn_iter_strand_class():
    # ITER TF strand spec ≥ 800 A/mm² at 12 T, 4.22 K [Devred SuST 27 (2014)].
    J = float(J_non_Cu_Nb3Sn(12., 4.2, Eps=-0.003)) / 1e6
    assert 700. < J < 1200., J


def test_jc_nbti_textbook():
    # Bottura fit, IEEE TAS 10 (2000) 1054: ≈ 3000 A/mm² at 5 T, 4.2 K.
    J = float(J_non_Cu_NbTi(5., 4.2)) / 1e6
    assert 2600. < J < 3400., J


def test_jc_rebco_senatore_anchor():
    # Fujikura_2019 anchored at Jc(19 T, 4.2 K) = 2000 A/mm² [Senatore 2024].
    J = float(J_non_Cu_REBCO(19., 4.2, dataset="Fujikura_2019")) / 1e6
    np.testing.assert_allclose(J, 2000., rtol=1e-3)


@pytest.mark.parametrize(
    "jc",
    [J_non_Cu_Nb3Sn,
     J_non_Cu_NbTi,
     lambda B, T: J_non_Cu_REBCO(B, T, dataset="Fujikura_2019")],
    ids=["Nb3Sn", "NbTi", "REBCO"],
)
def test_jc_decreasing_in_B_and_T(jc):
    assert float(jc(10., 4.2)) > float(jc(14., 4.2))
    assert float(jc(8., 4.2)) > float(jc(8., 6.5))


# ── Copper property anchors ──────────────────────────────────────────────────
def test_copper_properties():
    rho273, cv273 = get_copper_properties(273., 0., 100.)
    # ρ_Cu(273 K) = 1.543e-8 Ω·m [NIST Monograph 177 (1992)], 3 %.
    np.testing.assert_allclose(rho273, 1.543e-8, rtol=0.03)
    # RRR identity ρ(273 K)/ρ(4 K) = RRR, 2 %.
    rho4, _ = get_copper_properties(4.5, 0., 100.)
    np.testing.assert_allclose(rho273 / rho4, 100., rtol=0.02)
    # Volumetric heat capacity ≈ 3.45e6 J/(m³·K) [CRC Handbook], 5 %.
    np.testing.assert_allclose(cv273, 3.45e6, rtol=0.05)
    # Kohler magnetoresistance.
    assert get_copper_properties(4.5, 12., 100.)[0] > rho4


# ── J_coil identities ────────────────────────────────────────────────────────
def test_j_coil_alpha_identities():
    rng = np.random.default_rng(0)
    err_TF, err_CS = 0.0, 0.0
    for _ in range(500):
        R_ext = rng.uniform(1.0, 6.0)
        c_WP = rng.uniform(0.02, 0.6) * R_ext
        B = rng.uniform(4.0, 25.0)
        J_w = rng.uniform(20e6, 300e6)
        R_sep = R_ext - c_WP
        alpha = 2 * B * R_ext / (μ0 * J_w * (R_ext**2 - R_sep**2))
        err_TF = max(err_TF, abs(f_J_coil_TF(B, R_ext, c_WP, 0.0) / (alpha * J_w) - 1.0))
        d = rng.uniform(0.05, 1.5)
        B_CS = rng.uniform(4.0, 25.0)
        alpha = B_CS / (μ0 * J_w * d)
        err_CS = max(err_CS, abs(f_J_coil_CS(B_CS, d) / (alpha * J_w) - 1.0))
    assert err_TF < 1e-12, err_TF
    assert err_CS < 1e-12, err_CS


def test_j_coil_degenerate_geometry_returns_nan():
    assert np.isnan(f_J_coil_TF(10.0, 3.0, np.nan, 0.0))
    assert np.isnan(f_J_coil_TF(10.0, 3.0, 0.0, 0.0))
    assert np.isnan(f_J_coil_CS(10.0, 0.0))
    assert np.isnan(f_J_coil_CS(np.nan, 0.5))


# ── CIRCE0D vs Lamé thick cylinder ───────────────────────────────────────────
def test_circe0d_lame_identity():
    sr, st, _, r, _ = F_CIRCE0D(100, [1., 2.], [0.], [0.], 100e6, 0., [200e9], 0.3, [1])
    sr_lame = 100e6 * 1. / (4. - 1.) * (1 - 4. / r**2)
    st_lame = 100e6 * 1. / (4. - 1.) * (1 + 4. / r**2)
    assert np.max(np.abs(sr - sr_lame)) / 100e6 < 1e-10
    assert np.max(np.abs(st - st_lame)) / np.max(np.abs(st_lame)) < 1e-10


# ── CS bore hoop stress under the body force (Wilson 1983, Eq. 4.10) ──────────
def test_cs_bore_stress_body_force():
    # Equal to the single-layer CIRCE solution with the CS body-force profile,
    # and to P R_i / d in the thin-shell limit.
    for R_i, R_e, nu in ((1.3, 2.054, 0.29), (1.0, 1.61, 0.3), (2.0, 2.4, 0.3)):
        B = 12.0
        J = B / (μ0 * (R_e - R_i))
        _, st, _, _, _ = F_CIRCE0D(20, [R_i, R_e], [J], [B], 0., 0., [200e9], nu, [0])
        np.testing.assert_allclose(f_sigma_theta_CS_bore(J, B, R_i, R_e, nu), st[0],
                                   rtol=1e-9)
    R_i, d, B = 1.3, 0.005, 5.0
    J = B / (μ0 * d)
    np.testing.assert_allclose(f_sigma_theta_CS_bore(J, B, R_i, R_i + d, 0.3),
                               B**2 / (2 * μ0) * R_i / d, rtol=0.01)


# ── Stored magnetic energy anchors ───────────────────────────────────────────
def test_e_mag_cs_iter():
    # ITER CS: 6.4 GJ at 13 T [Schultz, 21st SOFE (2005)], 6 %.
    E_CS = calculate_E_mag_CS(13., 1.32, 2.07, 12.)
    np.testing.assert_allclose(E_CS, 6.4e9, rtol=0.06)


def test_bore_log_integral_rectangle_exact():
    R = np.array([2.6, 11.5, 11.5, 2.6])
    Z = np.array([-7., -7., 7., 7.])
    np.testing.assert_allclose(_bore_log_integral(R, Z), 14. * np.log(11.5 / 2.6), rtol=1e-12)


def test_e_mag_tf_iter():
    # ITER TF: 41 GJ [Mitchell IEEE TAS 18 (2008)], 10 %. Bore and winding
    # pack: c = 0.90 m (DDD), WP 0.633 m [Sborchia IEEE TAS 18 (2008),
    # Fig. 2] behind a 0.07 m cover (DDD), B0 R0 = 5.3 x 6.2 T m.
    E_TF = calculate_E_mag_TF(5.3 * 6.2 / 3.03, 2.0, 1.1, 6.2, 0.9, 1.59,
                              0.633, 0.07)
    np.testing.assert_allclose(E_TF, 41e9, rtol=0.10)


# ── Low-flux CS: thin winding, neither NaN nor a spurious thick root ─────────
def test_cs_low_flux_thin_winding():
    # MADE CS settings (Sarasola et al., IEEE TAS 30 (2020) 4200705): wedging,
    # R_CS,ext = 2.7 m, J_wost = 85 MA/m2. Before 04.12.2026 the Academic model
    # returned NaN below about 25 Wb, the Refined one a spurious thick CS
    # below about 4 Wb.
    from dataclasses import replace
    from D0FUS_BIB.D0FUS_parameterization import DEFAULT_CONFIG
    cfg = replace(DEFAULT_CONFIG, H_CS=17.92, f_swing_usable=1.0, Gap=0.10)
    args = (3.0, 1.2, 2.0, 9.0, 13.0, 50.0, 600e6, "Manual", 85e6, 4.75,
            "Wedging", 1.7, 6, 5.0, cfg)
    for f in (f_CS_ACAD, f_CS_refined):
        d = [float(f(0, 0, psi, 0, *args)[0]) for psi in (2.0, 10.0, 24.0, 60.0)]
        assert all(np.isfinite(d)), (f.__name__, d)
        assert all(0.0 < x < 0.05 for x in d), (f.__name__, d)
        assert all(np.diff(d) > 0), (f.__name__, d)


# ── ITER deck frozen radial-build anchors ────────────────────────────────────
ITER_DECK = os.path.join(REPO_ROOT, "D0FUS_INPUTS", "1_run_ITER.txt")


@pytest.mark.skipif(not os.path.exists(ITER_DECK), reason="ITER reference deck not present")
def test_iter_deck_frozen_radial_build():
    # Anti-drift guard on the frozen 2026-11 coil quantities (< 0.5 %).
    # d_CS and B_CS re-frozen 2026-12: crack-growth fatigue sizing with the
    # 30 000 design pulses and the JK2LB conduit data of the deck, and the
    # body-force bore stress, in place of the fatigue knockdown (0.7532 m,
    # 12.290 T before). The life of the CS meets the requirement.
    # Run in a fresh subprocess, as in the source block: in-process module
    # state can shift the CS sizing (see the note in the source).
    code = textwrap.dedent("""
        import sys; sys.path.insert(0, %r)
        import numpy as np
        from D0FUS_EXE.D0FUS_run import load_config_from_file, run
        res = run(load_config_from_file(%r), verbose=0)
        frozen = {44: 0.9455, 45: 0.5145, 46: 0.3610, 51: 0.4209, 1: 10.302}
        names = {44: 'c_TF', 45: 'c_WP', 46: 'c_Nose', 51: 'd_CS', 1: 'B_CS'}
        for i, v in frozen.items():
            np.testing.assert_allclose(float(res[i]), v, rtol=5e-3, err_msg=names[i])
        N_cycle, N_life = float(res[180]), float(res[181])
        assert N_cycle == 60000.0, N_cycle
        assert 2 * N_cycle <= N_life <= 1.01 * 2 * N_cycle, N_life
    """) % (REPO_ROOT, ITER_DECK)
    env = dict(os.environ, MPLBACKEND="Agg", D0FUS_NO_BANNER="1")
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=600, env=env)
    assert result.returncode == 0, result.stderr[-400:]
