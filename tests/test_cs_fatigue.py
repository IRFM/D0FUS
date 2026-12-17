"""CS fatigue: crack growth in the conductor jacket (f_CS_crack_life and the
other CS fatigue functions of D0FUS_radial_build_functions).

Reference case: the EU-DEMO CS conduit plate of Sarasola et al., IEEE TAS 30
(2020) 4200705, Fig. 3. The other tests check properties of the model:
monotonic life, crack closure, inversion, smoothness, jacket geometry and the
sizing of a CS.
"""
import math
from dataclasses import replace

import numpy as np
import pytest

from D0FUS_BIB.D0FUS_parameterization import DEFAULT_CONFIG
from D0FUS_BIB.D0FUS_radial_build_functions import (
    f_CS_crack_life,
    f_CS_fatigue_allowable,
    f_CS_fatigue_inputs,
    f_CS_fatigue_sizing,
    f_CS_jacket,
    f_CS_refined,
    f_CS_stress_cycles,
)

MPA = 1e6
FAT_316L = f_CS_fatigue_inputs(replace(DEFAULT_CONFIG, Chosen_Steel_CS='316L'))
FAT_N50H = f_CS_fatigue_inputs(replace(DEFAULT_CONFIG, Chosen_Steel_CS='N50H'))


# ── EU-DEMO conduit plate, Sarasola et al. (2020), Fig. 3 ────────────────────
def test_sarasola2020_eu_demo_plate():
    # 70 x 22 mm plate, 316LN, residual stress 240 MPa, 2 mm2 surface flaw
    # x 2, c/a = 3, K_IC / 1.5: 80 000 cycles (2 x 40 000) at 300 MPa.
    N = f_CS_crack_life(0.0, 300 * MPA, 0.022, 0.035, FAT_316L)
    assert abs(N / 80e3 - 1) < 0.05, N
    sigma = f_CS_fatigue_allowable(80e3, 0.0, 0.022, 0.035, FAT_316L)
    assert abs(sigma / (300 * MPA) - 1) < 0.02, sigma / MPA


# ── Model properties ─────────────────────────────────────────────────────────
@pytest.mark.parametrize("fat, sigma_min", [(FAT_316L, 0.0), (FAT_N50H, -300 * MPA)],
                         ids=["316L-wedging", "N50H-bucking"])
def test_life_decreases_with_stress(fat, sigma_min):
    # Up to stresses where K_IC ends the growth before the wall
    sigma_max = np.linspace(50.0, 900.0, 60) * MPA
    N = np.array([f_CS_crack_life(sigma_min, s, 0.009, 0.025, fat) for s in sigma_max])
    assert np.all(np.isfinite(N)) and np.all(N > 0)
    assert np.all(np.diff(N) < 0)


def test_closed_crack_gives_infinite_life():
    s_res = FAT_316L['sigma_res']
    # Peak hoop stress below -sigma_res: the crack never opens
    assert f_CS_crack_life(-1000 * MPA, -s_res - 1 * MPA, 0.009, 0.025, FAT_316L) == math.inf
    # Only the tensile part of the cycle counts
    N1 = f_CS_crack_life(-s_res, 100 * MPA, 0.009, 0.025, FAT_316L)
    N2 = f_CS_crack_life(-s_res - 500 * MPA, 100 * MPA, 0.009, 0.025, FAT_316L)
    assert N1 == N2
    # No stress cycle
    assert f_CS_crack_life(200 * MPA, 200 * MPA, 0.009, 0.025, FAT_316L) == math.inf


@pytest.mark.parametrize("N_target", [3e3, 3e4, 3e5, 3e6])
@pytest.mark.parametrize("sigma_min", [0.0, -300 * MPA, 150 * MPA])
def test_allowable_round_trip(N_target, sigma_min):
    # The life at the allowable peak hoop stress is the target, whether the
    # growth ends on the wall or on K_IC (short lives)
    sigma_fat = f_CS_fatigue_allowable(N_target, sigma_min, 0.009, 0.025, FAT_N50H)
    N = f_CS_crack_life(sigma_min, sigma_fat, 0.009, 0.025, FAT_N50H)
    np.testing.assert_allclose(N, N_target, rtol=1e-6)


def test_life_smooth_in_wall_thickness():
    # Integration in crack size with a fixed number of steps: the life grows
    # with the wall without the staircase of a fixed crack increment, whose
    # second differences change sign about a hundred times on this grid
    # (PROCESS scheme, 0.1 mm increment, same physics). The switch from
    # the embedded to the surface flaw near 10.8 mm is a kink, not a sign
    # change.
    t = np.linspace(0.004, 0.016, 241)
    lnN = np.log([f_CS_crack_life(0.0, 300 * MPA, ti, 0.03, FAT_316L) for ti in t])
    assert np.all(np.diff(lnN) > 0)
    d2 = np.diff(lnN, 2)
    assert np.sum(np.sign(d2[1:]) != np.sign(d2[:-1])) <= 2


def test_life_zero_for_flaw_through_the_wall():
    # Surface flaw of depth 0.92 mm: a thinner wall is already breached
    assert f_CS_crack_life(0.0, 300 * MPA, 0.0009, 0.03, FAT_316L) == 0.0


def test_jacket_round_trip():
    # The cell rebuilt from the wall has the non-steel fraction it was built from
    I_cond, J_wost = 45e3, 45e6
    r = math.sqrt(I_cond / J_wost / math.pi)
    for n in (0.5, 0.75, 1.0):
        for steel in (0.3, 0.5, 0.7):
            t, b = f_CS_jacket(I_cond, J_wost, steel, n)
            delta = t / min(1.0, n)
            cell = 4.0 * (r + delta) * (r + n * delta)
            np.testing.assert_allclose(math.pi * r**2 / cell, 1.0 - steel, rtol=1e-12)
            np.testing.assert_allclose(b, r + max(1.0, n) * delta, rtol=1e-12)


def test_stress_cycles():
    # Burn time of the plant life over the flat-top, two stress cycles per pulse
    N = f_CS_stress_cycles('Pulsed', 20.0, 0.8, 0.85, 0.9, 3600.0)
    np.testing.assert_allclose(N, 2 * 20.0 * 8760 * 0.8 * 0.85 * 0.9)
    assert f_CS_stress_cycles('Steady-State', 20.0, 0.8, 0.85, 0.9, 3600.0) == 0.0
    assert f_CS_stress_cycles('Pulsed', 20.0, 0.8, 0.85, 0.9, 3600.0, N_pulse=3e4) == 6e4


# ── CS sizing ────────────────────────────────────────────────────────────────
def test_cs_fatigue_sizing():
    # EU-DEMO-like wedged CS (Sarasola et al. 2020): 300 Wb, R_CS,ext = 2.7 m
    cfg = replace(DEFAULT_CONFIG, H_CS=17.92, f_swing_usable=1.0, Gap=0.10)
    args = (0, 0, 300.0, 0, 3.0, 1.2, 2.0, 9.0, 13.0, 50.0, 600e6, "Manual",
            85e6, 4.75, "Wedging", 1.7, 6, 5.0, cfg)
    static = f_CS_refined(*args)
    assert f_CS_refined(*args, sigma_fat=np.inf) == static
    t, b = f_CS_jacket(cfg.I_cond, static[6], static[4], cfg.n_shape_CS)
    N_static = f_CS_crack_life(static[7], static[8], t, b, FAT_316L)
    # Requirement met: static design kept
    out, _, N, sigma_fat = f_CS_fatigue_sizing(f_CS_refined, args, 0.5 * N_static,
                                               FAT_316L, cfg.I_cond, cfg.n_shape_CS)
    assert out == static and N == N_static and sigma_fat == np.inf
    # Requirement 4 times the static life: thicker CS, life within 1 % above
    N_req = 4.0 * N_static
    out, t, N, sigma_fat = f_CS_fatigue_sizing(f_CS_refined, args, N_req,
                                               FAT_316L, cfg.I_cond, cfg.n_shape_CS)
    assert out[0] > static[0]
    assert N_req <= N <= 1.01 * N_req
    assert sigma_fat < static[8]
    np.testing.assert_allclose(out[8], sigma_fat, rtol=1e-4)   # the cap binds
