"""
D0FUS Parameterization Module
==============================
Physical constants, material properties, and default parameters for tokamak design.

Created: December 2023
Author: Auclair Timothé
"""

#%% Imports

# When imported as a module (normal usage in production)
if __name__ != "__main__":
    from .D0FUS_import import *

# When executed directly (for testing and development)
else:
    import sys
    import os
    
    # Add parent directory to path to allow absolute imports
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    
    # Import using absolute paths for standalone execution
    from D0FUS_BIB.D0FUS_import import *

from dataclasses import fields

#%% D0FUS Physical Constants
"""
Fundamental physical constants. These values are fixed by nature
and must never be modified by the user.
"""

# ── Fundamental constants ──────────────────────────────────────────────────────
E_ELEM  = 1.602176634e-19    # Elementary charge [C]         (CODATA 2018)
M_E     = 9.10938370e-31     # Electron mass [kg]            (CODATA 2018)
M_I     = 2 * 1.6726e-27     # Ion mass (deuterium) [kg]
μ0      = 4.0 * np.pi * 1e-7 # Vacuum permeability [H/m]
EPS_0   = 8.854187817e-12    # Vacuum permittivity [F/m]     (CODATA 2018)
C_LIGHT = 2.99792458e8       # Speed of light [m/s]          (CODATA 2018)

# ── Fusion reaction energetics ─────────────────────────────────────────────────
E_ALPHA = 3.5168e6  * E_ELEM   # Alpha particle energy [J]
E_N     = 14.0671e6 * E_ELEM   # Neutron energy [J]

# D-D primary branches (no secondary T or 3He burn).
# Q-values from CODATA 2018 nuclear masses: Q(DDn) = 3.2689 MeV,
# Q(DDp) = 4.0327 MeV. Products share Q by momentum conservation
# (non-relativistic), as in PROCESS constants.py. NRL Plasma Formulary
# quotes 0.82 / 2.45 MeV and 1.01 / 3.02 MeV.
E_HE3_DD = 0.8195e6 * E_ELEM   # 3He from D(d,n)3He [J]
E_N_DD   = 2.4494e6 * E_ELEM   # Neutron from D(d,n)3He [J]
E_T_DD   = 1.0098e6 * E_ELEM   # Triton from D(d,p)T [J]
E_P_DD   = 3.0229e6 * E_ELEM   # Proton from D(d,p)T [J]

#%% D0FUS Global Configuration
"""
Centralised repository of all user-adjustable design parameters,
including primary scan variables (geometry, field, power) and
physical/engineering assumptions.
"""

# Valid values of the option fields of GlobalConfig. Any other value is
# rejected when the configuration is built (GlobalConfig.__post_init__), so a
# typo in an input deck stops the run with the list of valid options instead
# of silently selecting a default branch further down the code.
CONFIG_OPTIONS = {
    'Tbar_mode':              ('manual', 'greenwald'),
    'P_fus_mode':             ('manual', 'greenwald'),
    'Operation_mode':         ('Pulsed', 'Steady-State'),
    'Plasma_profiles':        ('L', 'H', 'Advanced', 'EU-DEMO', 'NT', 'Manual'),
    'Scaling_Law':            ('IPB98(y,2)', 'ITPA20', 'ITPA20-IL', 'DS03',
                               'L-mode', 'L-mode OK', 'ITER89-P',
                               'Auclair2026', 'Auclair2026-fGW'),
    'L_H_Scaling_choice':     ('TC26_Bt', 'TC26_Bpol', 'Martin'),
    'Bootstrap_choice':       ('Sauter-Redl', 'Segal'),
    'trapped_fraction_model': ('Sauter2002', 'ASTRA'),
    'Option_q95':             ('ITER_1989', 'Sauter'),
    'Option_Kappa':           ('Blend', 'Wenninger', 'Stambaugh', 'Freidberg',
                               'Manual'),
    'Triangularity':          ('positive', 'negative'),
    'q_profile_mode':         ('refined', 'academic'),
    'Plasma_geometry':        ('refined', 'Academic'),
    'kink_parameter':         ('q95', 'q_star'),
    'density_limit_model':    ('greenwald', 'giacomin', 'zanca'),
    'Fuel':                   ('DT', 'DD'),
    'detachment_impurity':    ('Ne', 'N', 'Ar', ''),
    'eta_model':              ('redl', 'sauter', 'spitzer', 'old'),
    'Chosen_Steel_TF':        ('316L', 'N50H', 'Manual'),
    'Chosen_Steel_CS':        ('316L', 'N50H', 'Manual'),
    'Radial_build_model':     ('refined', 'academic', 'CIRCE'),
    'Choice_Buck_Wedg':       ('Wedging', 'Bucking', 'Plug'),
    'Supra_choice':           ('Nb3Sn', 'NbTi', 'REBCO', 'Manual'),
    'Supra_choice_CS':        ('same', 'Nb3Sn', 'NbTi', 'REBCO', 'Manual'),
    'CD_source':              ('Academic', 'LHCD', 'ECCD', 'NBCD', 'Multi'),
    'cost_model':             ('Sheffield', 'Whyte', 'None'),
    # Must match the keys of BLANKET_CONCEPTS, defined further down.
    'Blanket_choice':         ('HCPB', 'HCLL', 'DCLL', 'SCLL', 'SCLV', 'F-LIB'),
}


@dataclass(frozen=True)
class GlobalConfig:
    """
    Complete configuration object for a D0FUS design point.

    All fields carry physically motivated default values corresponding
    to a conservative DEMO-class power plant baseline.

    Instances are frozen: a field cannot be changed after creation. Derive a
    variant with dataclasses.replace(), which builds a new, checked object.
    Every field is checked at creation (see __post_init__): numbers must be
    numbers, booleans must be booleans, and option fields must take one of
    the values listed in CONFIG_OPTIONS.

    Usage
    -----
    Full default run:
        cfg = GlobalConfig()

    Override selected parameters only (all others stay at default):
        cfg = GlobalConfig(R0=8.0, Bmax_TF=13.0, Supra_choice='REBCO')

    Create a variant from an existing config (useful for scans):
        from dataclasses import replace
        cfg2 = replace(cfg, R0=9.0)

    Notes
    -----
    Parameters are grouped into:
      1. Primary scan variables     – geometry, field, power, confinement
      2. Physics & operation mode   – profiles, bootstrap, scaling laws
      2a. Safety factor profile     – academic or refined q(ρ) and j(ρ)
      2b. Plasma geometry model     – Academic vs Miller (D0FUS) volume integrals
      3. Plasma stability limits    – beta, q, Greenwald
      4. Plasma composition         – Zeff, mass, radiation, impurities
      5. Magnetic flux model        – Ejima constant, resistivity
      6. Structural materials       – steel properties, CS fatigue
      7. TF coil engineering        – stress partition, backplate
      8. Central Solenoid           – clearance, sub-modules
      9. Superconductor conditions  – temperatures, fractions, quench
     10. Power conversion           – thermal efficiency, blanket multiplication
     11. Multi-source current drive – source powers, fractions, deposition radii
     12. Plasma-facing components   – divertor geometry
     13. Maintenance constraints    – ripple, port access
     14. Disruption RE diagnostic   – thermal quench parameters (indicative)
     15. Techno-economic cost model – Sheffield (2016) or Whyte (2024), post-convergence
     16. Component lifetimes        – blanket, divertor, availability
     17. Radial build sublayers     – SOL and first-wall shape factor
    """

    # ── 1. Primary scan variables ────────────────────────────────────────────
    R0    : float = 9.0            # Major plasma radius [m]
    a     : float = 3.0            # Minor plasma radius [m]
    b     : float = 1.2            # Breeding blanket + neutron shield radial thickness [m]
    delta_BB_IB : float = 0.50   # Requested inboard breeder zone [m]
    delta_BB_OB : float = 0.50   # Requested outboard breeder zone [m]
    delta_shield_IB : float = 0.30  # Requested inboard shielding, HT + LT halves [m]
    delta_shield_OB : float = 0.30  # Requested outboard shielding, HT + LT halves [m]
    Bmax_TF  : float = 12.0        # Peak magnetic field on TF conductor [T]
    Bmax_CS_adm  : float = 25.0    # Peak magnetic field allowed on the CS [T]
    P_fus : float = 2000.0         # Total fusion power [MW]
    Tbar  : float = 14.0           # Volume-averaged electron temperature T_e [keV]
    Tbar_mode : str = 'manual'
    # Temperature prescription mode:
    #   'manual'    : Tbar above is used directly (historical behaviour).
    #   'greenwald' : Tbar is SOLVED by scalar root-finding (brentq) so that
    #                 the converged operating point sits at the requested
    #                 Greenwald fraction f_GW_target = nbar_line / (Ip/pi a^2).
    #                 The search bracket is [Tbar_min, Tbar_max]; the solve
    #                 wraps the full run() (one design solve per iteration).
    f_GW_target : float = 0.85   # Target Greenwald fraction (Tbar_mode='greenwald') [-]
    Tbar_min    : float = 4.0    # Lower Tbar bracket for the f_GW solve [keV]
    Tbar_max    : float = 30.0   # Upper Tbar bracket for the f_GW solve [keV]
    P_fus_mode : str = 'manual'
    # Fusion power prescription mode:
    #   'manual'    : P_fus above is used directly.
    #   'greenwald' : P_fus is SOLVED (brentq on log10 P_fus) so that the
    #                 converged point sits at f_GW_target at the deck Tbar.
    #                 The deck P_fus is the initial guess, and the bracket is
    #                 expanded by decades. Exclusive with Tbar_mode='greenwald'.
    #                 Natural choice for D-D devices, where P_fus is an output.
    tau_i_e : float = 1.0          # Ion-to-electron temperature ratio T_i/T_e [-]
                                   # 1.0 -> single-temperature plasma (T_i = T_e).
                                   # Prescribed: T_i(rho) = tau_i_e * T_e(rho),
    H     : float = 1.0            # Confinement enhancement factor (H-factor) [-]

    # ── 2. Physics and operation ─────────────────────────────────────────────
    Operation_mode     : str   = 'Pulsed'       # 'Steady-State' or 'Pulsed'
    Temps_Plateau_input: float = 3600.0         # Flat-top duration (pulsed only) [s]
    P_aux_input        : float = 50.0           # Auxiliary heating power (pulsed only) [MW]
    Q_target           : float = None           # Pulsed only: P_aux = P_fus / Q_target [-],
                                                # overrides P_aux_input (Multi: source powers
                                                # rescaled in proportion). None = P_aux_input.
                                                # Reported Q includes P_Ohm, slightly lower.

    Plasma_profiles    : str   = 'H'            # Profile peaking: 'L', 'H', 'Advanced', 'EU-DEMO', 'NT', 'Manual'
    nu_n_manual        : float = 0.1            # Density peaking factor (Manual mode only) [-]
    nu_T_manual        : float = 1.0            # Temperature peaking factor (Manual mode only) [-]
    rho_ped    : float = 1.0                    # Pedestal radius, toroidal-flux label rho_tor (1.0 = no pedestal) [-]
    n_ped_frac : float = 0.0                    # n_ped / nbar [-]
    T_ped_frac : float = 0.0                    # T_ped / Tbar [-]

    Scaling_Law        : str   = 'ITPA20'       # Energy confinement scaling law: 'ITPA20',
                                                # 'IPB98(y,2)', 'ITPA20-IL', 'DS03', 'L-mode',
                                                # 'L-mode OK', 'ITER89-P', 'Auclair2026',
                                                # 'Auclair2026-fGW' (with Greenwald-fraction
                                                # correction, see f_Get_fGW_correction)
    L_H_Scaling_choice : str   = 'TC26_Bt'      # L-H threshold scaling: 'TC26_Bt', 'TC26_Bpol' (Delabie 2026), 'Martin'
    Bootstrap_choice    : str   = 'Sauter-Redl' # Bootstrap current model 'Segal' or 'Sauter-Redl'
    trapped_fraction_model : str = 'Sauter2002' # 'Sauter2002' (standard, NEOS/JINTRAC)
                                                # 'ASTRA' (Fable, used by PROCESS/ASTRA)

    # q₉₅ formula selector:
    #   'Sauter'    — uses LCFS values (κ_edge, δ_edge). Sauter, FED 112 (2016) Eq. 30.
    #   'ITER_1989' — uses ψ_N = 0.95 values (κ₉₅, δ₉₅). Uckan (1989), also Johner (2011).
    # Default changed from 'Sauter' to 'ITER_1989' (Aug 2026): checked against
    # published equilibrium values on ITER and SPARC, ITER-89 reproduces both
    # within 7 % where Sauter overshoots by 15 to 20 % (chap. 2 of the thesis).
    Option_q95         : str = 'ITER_1989'     # q₉₅ formula: 'ITER_1989' (default) or 'Sauter'
    Option_Kappa       : str = 'Blend'          # Elongation model: 'Blend' (default), 'Wenninger', 'Stambaugh', 'Freidberg', 'Manual'
    κ_manual           : float = 1.9            # Elongation (Manual mode only) [-]
    Triangularity      : str = 'positive'       # Triangularity sign: 'positive' (delta = +0.6*(kappa-1), TREND)
    #                                             or 'negative' (delta = -0.6*(kappa-1), negative-triangularity)
    Delta_manual       : float = None           # Imposed edge triangularity (signed, e.g. -0.5) [-]; None keeps the ±0.6*(kappa-1) TREND correlation

    # ── 2a. Safety factor and current density profiles ────────────────────────
    # Two strictly distinct philosophies for q(ρ) and j(ρ):
    #
    #   'academic' : Parametric ansatz j(ρ) ∝ (1 − ρ²)^alpha_J (PROCESS/Uckan).
    #                The user prescribes alpha_J as a pedagogical input.
    #                Cylindrical Ampère then yields q(ρ) analytically with
    #                q(ρ_95) = q95 imposed as edge normalisation.
    #                No coupling to bootstrap, CD, or Ohmic physics.
    #                Reference: Uckan IPDG89, Kovari Fus.Eng.Des. 89 (2014).
    #
    #   'refined'  : Self-consistent Picard iteration on q(ρ) itself.
    #                The composite j_total = j_Ohm(σ_neo, T) + j_CD(deposition)
    #                + j_bs(Sauter-Redl) is integrated through Ampère to yield
    #                q(ρ) at every iteration; q(ρ) feeds back into σ_neo and
    #                Sauter-Redl coefficients until convergence.
    #                No imposed shape, no parametric exponent.  Reversed shear
    #                allowed; q(ρ_95) ≠ q95 from f_q95 in general (the latter
    #                is an MHD-stability scaling, not a profile constraint).
    #
    # alpha_J is consumed only by the 'academic' branch.  Default 1.5 follows
    # the IPDG89 / PROCESS convention (Hender 1992) and gives l_i(3) ≈ 1.08.
    q_profile_mode : str   = 'refined'   # 'academic' or 'refined'
    alpha_J        : float = 1.5         # Current peaking exponent (academic mode)

    # ── 2b. Plasma geometry model ────────────────────────────────────────────
    # Controls volume integrals and cross-section area elements.
    # 'Academic' : Concentric ellipses (cylindrical weight 2ρ), volume to O(δ²),
    #              V = 2π²R₀κa²(1 − aδ/(4R₀) − δ²/8)
    # 'refined'  : Full Miller flux-surface parameterisation (Miller 1998).
    #              Numerically computed V'(ρ) with radial κ(ρ), δ(ρ) profiles.
    Plasma_geometry : str = 'refined'           # 'Academic' or 'refined'

    # ── 3. Plasma stability limits ───────────────────────────────────────────
    betaN_limit     : float = 2.8  # Troyon normalised beta limit [% m T/MA]
    # Kink safety factor limit.
    # Parameter used for the kink stability constraint.
    #   'q_star' — cylindrical safety factor q*.
    #   'q95'    — safety factor at 95% poloidal flux.
    kink_parameter  : str   = 'q95'  # 'q_star' or 'q95'
    # The constraint enforces q_kink > q_limit, where q_kink is either q* or
    # q95 depending on kink_parameter.
    #   kink_parameter='q_star' → q_limit ≈ 2.0–2.5  (Freidberg 2015: q*>2)
    #   kink_parameter='q95'    → q_limit ≈ 3.0–3.5  (ITER/EU-DEMO practice)
    q_limit         : float = 3.0  # Kink safety factor threshold [-]
    Greenwald_limit : float = 1.0  # Density-limit fraction (margin) applied to the
                                   # selected density-limit model [-]
    density_limit_model : str = 'greenwald'
    # Density-limit model used by the feasibility constraint (nbar_line < limit):
    #   'greenwald' : n_GW = Ip/(pi a^2)            [Greenwald, PPCF 44 (2002) R27]
    #   'giacomin'  : power-dependent edge limit    [Giacomin et al., PRL 128 (2022)
    #                 185003, Eq. 12], converted to a line-averaged cap through
    #                 n_sep = f_n_sep_line * nbar_line.
    #   'zanca'     : power-balance line-avg limit  [Zanca et al., NF 59 (2019)
    #                 126011, Eq. 20].
    alpha_giacomin : float = 3.3   # Giacomin fitted prefactor (3.3 +/- 0.3)
    f0_zanca       : float = 0.5   # Zanca effective neutral concentration [%]
    Ip_limit        : float = None # Upper bound on plasma current [MA]; None = no ceiling (GA)
    ms              : float = 0.3  # Vertical stability margin parameter [-]

    # ── 4. Plasma composition ────────────────────────────────────────────────
    Fuel        : str   = 'DT'  # Fuel mix: 'DT' (50/50 D-T) or 'DD' (pure D,
                                # Bosch-Hale D(d,n)3He + D(d,p)T, no secondary burn,
                                # ash = 3He from the neutron branch)
    Atomic_mass : float = 2.5   # Volume-averaged ionic mass [AMU]  (D-T: 2.5, D-D: 2.0)
    Zeff        : float = None   # Effective plasma charge [-].
                                 # None  -> computed self-consistently from the impurity
                                 #          inventory (impurity_species + f_imp_core) and the
                                 #          helium ash fraction (see _compute_Zeff_effective):
                                 #              Z_eff = 1 + 2 f_He - sum_j <Z_j> c_j
                                 #                                  + sum_j <Z_j>^2 c_j
                                 #          An empty impurity inventory therefore yields a clean
                                 #          D-T+He plasma with Z_eff ~ 1 + 2 f_He (~1.1).
                                 # float -> manual override (legacy behaviour, e.g. Zeff = 2.0).
    r_synch     : float = 0.5   # Synchrotron radiation wall reflectivity [-]
    C_Alpha     : float = 5.7   # Helium ash confinement ratio τ_He*/τ_E [-], calibrated deck by deck (default 5.7 = ITER calibration with the v2.8 ash balance, 4.3 % He; PROCESS provides only a lower bound, 5)
    # Impurity line radiation (0D bulk-plasma estimate).
    # Comma-separated species ('W', 'Ar', 'Ne', 'C', 'N', 'Kr') with matching
    # concentrations n_imp/n_e. Empty string = disabled (pure D-T).
    # Typical: W 1e-5–5e-4, Ar/Ne 1e-3–5e-3.
    impurity_species : str = ''     # Comma-separated species: 'W', 'W, Ne', '' = none
    detachment_impurity : str = 'Ne'
    # Seeding species used by the Lengyel detachment diagnostic ('N', 'Ne'
    # or 'Ar'; '' disables the diagnostic). The required SOL concentration
    # to radiate the two-point-model power-loss fraction f_pwr_loss_req is
    # reported in the run output (diagnostic only, no constraint).
    lengyel_T_target_eV : float = 25.0
    # Desired post-seeding target electron temperature [eV] for the Lengyel
    # integral lower bound (cfspopcon SPARC PRD convention: 25 eV). This is
    # the DESIRED detached/low-recycling target condition, deliberately
    # decoupled from the two-point-model operating T_et (which can be
    # sheath-limited at T_u when the operating point is unmitigated).
    f_imp_core       : str = ''     # Matching concentrations: '5e-5', '1e-5, 3e-3'
    # Core/edge radiation boundary for τ_E and P_sep convention.
    # ρ < rho_rad_core → subtracted from P_heat (core). ρ > → edge (divertor load).
    # Two canonical presets:
    #   0.6 (default) : PROCESS-aligned core-region radius, optimistic
    #                   (less radiation subtracted, lower required Ip).
    #   1.0           : conservative, all radiation subtracted from P_loss.
    #                   On the ITER example deck (f_GW = 0.85) it raises Ip
    #                   from 14.7 to 16.5 MA (release 3.3.4).
    # ITER-deck sensitivity 0.6 -> 0.85 (deck value): Ip +6 %, P_sep/P_LH
    # from 1.24 to 1.11 (release 3.3.4).
    rho_rad_core : float = 0.6  # Core/edge radiation boundary, toroidal-flux label rho_tor [-]
    # Fraction of computed core radiation (ρ < rho_rad_core) subtracted from
    # P_loss in the confinement power balance (τ_E, scaling-law inversion):
    # P_loss = P_α + P_aux + P_Ohm − coreradiationfraction × P_rad_core.
    # Default: 1.0, identical to PROCESS (f_p_plasma_core_rad_reduction,
    # formerly coreradiationfraction, default 1.0 in the PROCESS sources).
    # Beware: the PROCESS 0.6 often quoted is their core-region RADIUS
    # (radius_plasma_core_norm, ex coreradius), analogue of rho_rad_core.
    coreradiationfraction : float = 1.0

    # ── 5. Magnetic flux model ───────────────────────────────────────────────
    Ce        : float = 0.30     # Ejima constant (resistive ramp-up flux) [-]
                                 # Ψ_res = Ce * μ0 * R0 * Ip
                                 # Typical: ITER 0.45, EU-DEMO 0.30, CFETR 0.30
    f_heat_ramp : float = 0.0    # Fraction of current ramp-up driven non-inductively
                                 # by auxiliary heating/CD systems [-].
                                 # Reduces the CS volt-second requirement:
                                 # Ψ_RampUp_eff = (1 - f_heat_ramp) × Ψ_RampUp
    eta_model : str   = 'redl'   # Plasma resistivity model for R_eff and li
                                 # 'old' | 'spitzer' | 'sauter' | 'redl' (recommended)
                                 # Plasma initiation flux: Ψ_PI = 2π * R0 * E_BD
    E_BD      : float = 0.25     # Breakdown calibration parameter [V.s/m]
                                 # Product of E_phi [V/m] and t_BD [s].
                                 # Calibrated on ITER: Ψ_PI ~ 10 Wb => E_BD ~ 0.26.
                                 # Ref: Lloyd et al., Nucl. Fusion 31 (1991) 2031.
                                 
    # ── 6. Structural materials ──────────────────────────────────────────────
    Chosen_Steel_TF      : str   = '316L'   # TF structural steel: '316L', 'N50H', 'Manual'
    Chosen_Steel_CS      : str   = '316L'   # CS jacket steel: '316L', 'N50H', 'Manual'
    σ_manual_TF          : float = 1500.0   # TF steel allowable stress [MPa], used if Chosen_Steel_TF = 'Manual'
    σ_manual_CS          : float = 1500.0   # CS steel allowable stress [MPa], used if Chosen_Steel_CS = 'Manual'
    nu_Steel             : float = 0.29     # Steel Poisson's ratio [-] (CIRCE model, and the CS bore stress of the refined model)
    Young_modul_Steel    : float = 200e9    # Steel Young's modulus [Pa] (only used in CIRCE model)
    Young_modul_GF       : float = 90e9     # S-glass fiber Young's modulus [Pa] (only used in CIRCE model)
    # ── Steel allowable safety factors ───────────────────────────────────────
    # Dimensionless knockdown applied to the steel mechanical allowable inside
    # the TF and CS thickness solvers: σ_eff = σ_allowable / SF.
    # Captures effects not represented by the idealised CICC area model:
    #   – Realistic winding-pack filling factor: round/square cables inside a
    #     rectangular envelope leave 15–30% of the WP cross-section occupied
    #     by ground insulation, inter-pancake plates, helium manifolds,
    #     terminations and assembly clearances. The structural jacket carries
    #     the electromagnetic load through a section reduced by this factor.
    #   – Stress concentrations at jacket corners and transitions (K_t ≈ 1.2–1.5).
    #   – Weld efficiency on jacket seams (η_w ≈ 0.85–0.90).
    #   – Manufacturing thickness tolerances (≈ ±5%).
    # Default 1.0 preserves backward compatibility (raw material allowable used
    # directly). Realistic engineering value for both TF and CS large-magnet
    # CICC designs is ≈ 1.5 (composition of the four contributions above).
    # SF_CS acts on the static Tresca check only. CS fatigue is a separate
    # crack-growth check, below.
    SF_TF                : float = 1.0      # Safety factor on TF steel allowable [-] (suggested ≈ 1.5 for realistic CICC packing)
    SF_CS                : float = 1.0      # Safety factor on CS steel allowable [-] (suggested ≈ 1.5 for realistic CICC packing)
    # ── CS fatigue: crack growth in the conductor jacket (pulsed only) ───────
    # Paris law with Walker R-ratio correction and Newman-Raju (NASA TM-85793,
    # 1984) stress-intensity factors, under the ITER magnet structural design
    # criteria (Jong et al., IEEE SOFE 2007; ITER DDD 11-3, 2013), as applied
    # to the EU-DEMO CS by Sarasola et al., IEEE TAS 30 (2020) 4200705. A
    # surface and an embedded flaw grow in the jacket wall. The life must
    # exceed SF_cycles_CS x the stress cycles over the plant life, two per
    # pulse. Otherwise the CS is resized with a cap on its peak hoop stress.
    # Steel constants (Paris C and m at R = 0.1, Walker exponent, K_IC, weld
    # residual stress) follow Chosen_Steel_CS (Steel_crack_growth).
    sigma_res_CS         : float = None     # Weld residual stress in the CS jacket [MPa]. None = steel value:
                                            # N50H 465 (ITER MSDC: room-temperature yield of the weld, ITER DDD 11-3
                                            # Table 6-3), 316L 240 (Sarasola et al. 2020), 'Manual' 465
    A_flaw_surf_CS       : float = 2.0      # Initial surface flaw area, before SF_flaw_CS [mm²] (ITER CS conduit NDE
                                            # limit, ITER DDD 11-3 Table 6-37; Sarasola et al. 2020)
    A_flaw_emb_CS        : float = 5.0      # Initial embedded flaw area, before SF_flaw_CS [mm²] (same sources)
    c_a_flaw_CS          : float = 3.0      # Initial flaw aspect ratio c/a [-] (ITER MSDC, ITER DDD 11-3 p. 6-85)
    SF_flaw_CS           : float = 2.0      # Safety factor on the initial flaw area [-] (ITER MSDC, Jong et al. 2007)
    SF_KIC_CS            : float = 1.5      # Safety factor on the fracture toughness K_IC [-] (same)
    SF_cycles_CS         : float = 2.0      # Safety factor on the number of stress cycles [-] (same)
    N_pulse_CS           : float = None     # CS design pulses [-]. None = T_life [s] x Av x Util_factor x
                                            # Dwell_factor / Temps_Plateau_input, T_life in s with 8760 h per year.
                                            # Set it to benchmark a machine with a published design basis
                                            # (ITER: 30 000 pulses, ITER DDD 11-3)
    # Crack-growth constants of the 'Manual' CS steel, N50H values by default
    # (Wu et al., Appl. Sci. 15 (2025) 5201, mean fit at 4.2 K; CFETR K_IC requirement)
    C_Paris_manual_CS    : float = 8.79e-15 # Paris coefficient at R = 0.1 [m/cycle, ΔK in MPa m^0.5]
    m_Paris_manual_CS    : float = 4.19     # Paris exponent [-]
    gamma_W_manual_CS    : float = 0.5      # Walker exponent, 0 < gamma_W <= 1 [-]
    K_IC_manual_CS       : float = 150.0    # Fracture toughness at 4.2 K [MPa m^0.5]

    # ── 7. TF coil engineering ───────────────────────────────────────────────
    Radial_build_model   : str   = 'refined' # Stress model: 'academic', 'refined', 'CIRCE'
    Choice_Buck_Wedg     : str   = 'Wedging' # Mechanical config: 'Wedging', 'Bucking', 'Plug'
    Supra_choice         : str   = 'Nb3Sn'   # Superconductor: 'NbTi', 'Nb3Sn', 'REBCO', 'Manual'
    J_wost_Manual        : float = 100e6     # Engineering current density (Manual SC only) [A/m²]
    Supra_choice_CS      : str   = 'same'    # CS superconductor, 'same' = Supra_choice
    J_wost_Manual_CS     : float = None      # CS current density if Manual [A/m²], J_wost_Manual when None

    coef_inboard_tension : float = 0.5      # Inboard share of the total vertical TF force [-]
    F_CClamp             : float = 0.0      # C-clamp structural limit [N]
                                            # Typical: 30e6 (DDD ITER) to 60e6 N (Bachmann 2023, FED)
    n_shape_TF           : float = 1.0      # TF conductor shape factor (1 = square, 0 = optimal) [-]
    c_BP                 : float = 0.07     # Backplate thickness [m]
    TF_grading           : bool  = False    # TF WP conductor grading: α(R) varies to saturate Tresca [-]
    f_TF_steel_mass      : float = 1.0      # Multiplicative factor on total TF steel mass to account
                                            # for geometry approximations [-]

    # ── 8. Central Solenoid ──────────────────────────────────────────────────
    Gap      : float = 0.10      # CS–TF mechanical clearance [m]
    n_shape_CS   : float = 1.0   # CS conductor shape factor (1 = square, 0 = optimal) [-]
    N_sub_CS : int   = 6         # Number of CS sub-modules [-]
    H_CS : float = None          # CS total height [m]. None = TF winding-pack
                                 # inside height (f_H_CS). Set a number to force
                                 # it, e.g. a published allocation (EU-DEMO
                                 # Baseline 2018: 17.92 m).
    f_swing_usable : float = 0.75   # Fraction of the CS bipolar swing usable for the
                                    # inductive flux budget [-]. The CS hardware swings
                                    # over the full bipolar range (-I_max → +I_max) and
                                    # delivers a total flux capacity ΨCS^capacity. A
                                    # fraction (1 - f_swing_usable) of this capacity is
                                    # reserved for plasma control during the discharge
                                    # (vertical stabilization, error-field correction,
                                    # shape feedback). The plasma inductive budget is
                                    # therefore ΨCS^plasma = f_swing_usable × ΨCS^capacity,
                                    # equivalently the hardware capacity demand is
                                    #   ΨCS^capacity = ΨCS^plasma / f_swing_usable.
                                    # Default 0.75 = 25% reserve.
                                    # Set to 1.0 to reproduce existing-machine benchmarks
                                    # where published flux values already correspond to
                                    # the hardware full-swing capacity.

    # ── 9. Superconductor operating conditions ───────────────────────────────
    T_helium  : float = 4.2     # Liquid helium bath temperature [K]
    Marge_T_He: float = 0.3     # Temperature margin from 10-bar He operation [K]
    f_He_pipe : float = 0.10    # Helium cooling pipe/channel fraction in wost [-]
    f_void    : float = None    # Interstitial void fraction in strand bundle [-]
                                # None = auto: 0.33 (LTS) / 0.00 (REBCO).
                                # Set explicitly (e.g. 0.30) to override.
    # Insulation split over two levels after the MADMACS cross-check: turn
    # wrap around each conductor, and winding-pack insulation and clearances
    f_In_cable : float = 0.05   # Turn insulation area fraction in wost [-]
    f_In_WP    : float = 0.15   # WP insulation + clearance fraction in wost [-]

    # Temperature margins above T_helium defining T_operating [K]
    # Conservative baseline: Corato et al., "Common operating values for DEMO…" (2016)
    Marge_T_Nb3Sn : float = 1.5    # Nb₃Sn temperature margin [K]
    Marge_T_NbTi  : float = 1.7    # NbTi temperature margin [K]
    Marge_T_REBCO : float = 5.0    # REBCO temperature margin [K]

    # REBCO lift-factor fit, M. Fletcher (2026, own study, unpublished):
    # LF = numerator / (a0 + a1*T + (b0 + b1*T + b2*T**2)*B), T in K, B in T.
    # Shared between TF and CS (dimensionless result), reported only.
    LF_numerator : float = 0.062
    LF_a0        : float = 1.22e-2
    LF_a1        : float = 5.49e-4
    LF_b0        : float = 1.27e-3
    LF_b1        : float = -2.70e-5
    LF_b2        : float = 5.93e-6

    # Strand / tape operating parameters
    Eps : float = -6e-3  # Effective axial strain for Nb₃Sn [-]
                         # Ref: Corato et al. (2016)
    Tet : float = 0.0    # REBCO tape field angle [rad]  (0 = B⊥tape, π/2 = B∥ab-plane)

    # Quench protection
    I_cond                   : float = 50e3   # Nominal TF conductor current [A]
    I_cond_CS                : float = None   # Nominal CS conductor current [A], I_cond when None
    V_max                    : float = 10e3   # Maximum terminal voltage (= I × R_dump) [V]
    tau_h_LTS                : float = 3.0    # Detection + hold time, LTS magnets [s]
    tau_h_HTS                : float = 10.0   # Detection + hold time, HTS magnets [s]
    T_hotspot                : float = 250.0  # Maximum hot-spot temperature [K]
                                              # It is taken as an equivalent of 150 K real hotspot + external contributions
    RRR                      : float = 300.0  # Copper residual resistivity ratio [-]
                                              # Value of the stabilizer copper outside the strands / tapes
                                              # (annealed OFHC), which carries most of the copper. One RRR is
                                              # applied to all Cu: the in-tape electroplated Cu (RRR ~ 50) is
                                              # a minor share and is not distinguished.
                                              # Low sensitivity at 16 T / 250 K: 100 -> 300 gives +5 % on the
                                              # quench integral Z (Kohler magnetoresistance, phonon-limited above 50 K).
                                              # Refs: Boutboul et al., MT-24 (2015), ITER TF Nb3Sn strands RRR 100-240;
                                              # Lu et al., arXiv:2410.09919 (2024), REBCO electroplated Cu RRR ~ 50.
    Dump_resistor_subdivision: int   = 2      # TF coils per dump resistor [-] (ITER reference)

    # ── 10. Power conversion ─────────────────────────────────────────────────
    eta_T     : float = None   # Gross thermal-to-electric efficiency [-], blanket concept value when None
    M_blanket : float = None   # Blanket energy multiplication [-], blanket concept value when None
    eta_RF    : float = 0.4    # Wall-plug efficiency of the LHCD, ECCD, NBCD and Multi CD modes [-]

    # ── 11. Auxiliary heating and current drive ──────────────────────────────
    # Technology-specific models ('LHCD', 'ECCD', 'NBCD', 'Multi'): METIS efficiency models,
    # checked against METIS at ITER Q = 10 (docs, Verification, Plasma module)
    CD_source   : str   = 'Academic'  # CD model: 'Academic' | 'LHCD' | 'ECCD' | 'NBCD' | 'Multi'
    # ── Academic (technology-agnostic) heating/CD ────────────────────────────
    # I_CD = γ_CD_acad × P_aux / (R₀ × n̄_e);  P_wallplug = P_aux / η_WP_acad
    gamma_CD_acad : float = 0.20   # CD figure of merit [MA/(MW·m²)] (0.15–0.40 typical)
    eta_WP_acad   : float = 0.40   # Wall-plug efficiency [-] (0.30–0.60 typical)
    # --- Pulsed mode: fixed plasma power per source [MW] ---
    # Used when Operation_mode = 'Pulsed' and CD_source = 'Multi'.
    # P_CD_total = P_LH + P_ECRH + P_NBI + P_ICRH  (P_aux_input ignored).
    P_LH   : float = 0.0      # LHCD plasma power [MW]
    P_ECRH : float = 0.0      # ECRH plasma power [MW]
    P_NBI  : float = 0.0      # NBI injected power[MW]
    P_ICRH : float = 0.0      # ICRH plasma power [MW]   (heating only, no current drive)
    # --- Steady-State mode: power fractions per source [-] ---
    # Used when Operation_mode = 'Steady-State' and CD_source = 'Multi'
    # The solver determines P_CD_total from the current-drive requirement
    # individual powers are then P_i = (f_heat_i / Σf) * P_CD_total
    # ICRH fraction contributes to heating but not to current drive (γ_ICR = 0)
    f_heat_LH  : float = 0.25   # Heating fraction allocated to LHCD [-]
    f_heat_EC  : float = 0.25   # Heating fraction allocated to ECCD [-]
    f_heat_NBI : float = 0.25   # Heating fraction allocated to NBCD [-]
    f_heat_ICR : float = 0.25   # Heating fraction allocated to ICRH [-]
    # ECCD deposition and injection parameters
    rho_EC : float = 0.3      # Deposition radius, toroidal-flux label rho_tor [-]
    theta_EC_pol_deg : float = 0.0  # Poloidal angle of EC deposition [deg]
                                    # 0 = outboard midplane (LFS, conservative)
                                    # 90 = top of plasma
                                    # 180 = inboard midplane (HFS, best for CD)
    # NBCD deposition and beam parameters
    rho_NBI    : float = 0.3      # Deposition radius, toroidal-flux label rho_tor [-]
    A_beam     : int   = 2        # Beam ion mass number: 1 = H, 2 = D, 3 = T
    E_beam_keV : float = 500.0    # Beam injection energy [keV]
    angle_NBI_deg : float = 20.0  # NBI injection angle from tangential [deg]
                                  # 0 = fully tangential, 90 = perpendicular
                                  # ITER reference ~ 20 deg

    # ── 12. Plasma-facing components ─────────────────────────────────────────
    theta_deg : float = 2.7      # Divertor strike-point grazing angle [deg]

    # Refined divertor exhaust (two-point model, Stangeby 2018). All used only
    # in the post-convergence f_heat_two_point evaluation; they do not feed the
    # core power balance.
    f_n_sep       : float = 0.45  # n_sep / volume-average density n̄ [-].
                                  # Reactor-grade points with a dissipative divertor:
                                  # ITER 0.32-0.63 (n_e,sep = 3-6e19 m-3 at P_SOL = 100 MW,
                                  # Pitts et al., NME 20 (2019) 100696, sec. 3.1.2),
                                  # EU-DEMO 2017 0.46 (PROCESS nesep / dene),
                                  # BEST 0.54 (Europed inputs, BEST Research Plan 2025).
    f_cooling_div : float = 0.0   # SOL volumetric power-loss fraction [-] (2PM input)
    f_mom_div     : float = 0.0   # SOL volumetric momentum-loss fraction [-] (2PM input)
    q_dep_limit   : float = 5.0   # Tolerable deposited target heat flux [MW/m²]
    flux_expansion: float = 1.0   # Target/upstream flux expansion R_t/R_u [-]

    # ── 13. Maintenance constraints ──────────────────────────────────────────
    ripple_adm : float = 0.01    # Admissible toroidal field ripple [-]  (default 1%)
    L_min      : float = 3.00    # Minimum toroidal maintenance access width [m]

    # ── 14. Disruption RE diagnostic (indicative, post-convergence) ──────────
    tau_TQ       : float = 1e-3  # Thermal quench e-folding time [s] (0.1–3 ms typical)
    Te_final_eV  : float = 5.0   # Post-TQ residual Te [eV] (2–20 eV typical)
    pellet_dilution : float = 10.0   # SPI density multiplication [-] (1=unmitigated, 10–30=effective)
    pellet_dilution_cools : bool = False  # True: isobaric cooling before TQ (T ∝ 1/dilution)

    # ── 15. Techno-economic cost model (indicative, post-convergence) ────────
    # Sheffield & Milora, Fus. Sci. Technol. 70 (2016), the reference, or the
    # surface-proportional benchmark adapted from Whyte (2024).
    cost_model          : str   = 'Sheffield'  # 'Sheffield', 'Whyte' or 'None'
    # Financial parameters (Ref: Sheffield 2016, Section III.D)
    discount_rate       : float = 0.07   # Real discount rate [-]
    T_life              : int   = 40     # Plant operational lifetime [yr]
    T_build             : int   = 10     # Construction phase duration [yr]
    contingency         : float = 0.15   # Contingency fraction (owner's cost, risk) [-]
    # Availability & capacity factor
    Util_factor         : float = 0.85   # Utilisation factor [-]
    Dwell_factor        : float = 1.0    # Dwell factor (1.0 = SS, <1 for pulsed) [-]
    # Superconductor cost multiplier (1.5 Nb3Sn mature — 3.0 REBCO FOAK)
    Supra_cost_factor   : float = 2.0    # SC coil cost multiplier vs Cu [-]
    # Budget constraint (genetic algorithm)
    # Designs exceeding C_invest_max are penalised. Set to 1e6 to disable.
    C_invest_max        : float = 25e3   # Capital cost ceiling [M EUR]


    # ── Plant electrical balance and pulsed thermal storage ─────────────────
    # Cryogenics scaled on the magnet cold mass of EU-DEMO, from the PROCESS
    # output of the EU DEMO1 2017 baseline (IDM 2NDSKT v1.0, PROCESS 1.0.10,
    # May 2017), variable names in brackets. Coolant pumping on P_th. House
    # load from the PROCESS model (f_house_load): facilities on the floor area
    # of the plant buildings, tritium plant, vacuum pumps, TF power supplies.
    eta_store                 : float = 0.90     # Thermal storage round-trip efficiency (pulsed) [-]
    M_cold_DEMO_ref           : float = 6.47e6   # EU-DEMO TF + CS cold mass [kg], D0FUS run of
                                                 # run_EUDEMO2017 (f_TF_steel_mass = 1)
    P_cryo_cool_DEMO_ref      : float = 82.0     # EU-DEMO refrigeration load at 4.5 K [kW] (helpow)
    P_cryo_electric_DEMO_ref  : float = 40.4     # EU-DEMO cryoplant electrical power [MWe] (crypmw)
    P_plant_base              : float = 5.0      # Facility base load [MWe] (PROCESS p_plant_electric_base)
    pflux_plant_floor         : float = 150.0    # Facility load per effective floor area [W/m²]
                                                 # (PROCESS pflux_plant_floor_electric)
    P_tritium_plant           : float = 15.0     # Tritium plant, D-T fuel only [MWe] (PROCESS p_tritium_plant_electric_mw)
    P_vacuum_pumps            : float = 0.5      # Vacuum pumps [MWe] (PROCESS vachtmw)
    dr_TF_cryostat            : float = 2.37     # TF outer face to cryostat wall, PF coils included [m]
                                                 # (EU DEMO1 2017: cryostat radius rdewex 19.45 m,
                                                 # TF outer radius 17.08 m)
    f_BoP                     : float = None     # Coolant pumping load, fraction of P_th [-], blanket concept value when None
    # ── 17. Radial build sublayer widths ─────────────────────────────────────
    # b = total plasma→TF radial gap (drives all existing machinery).
    # Per-concept layer widths (SOL, FW, breeder, structure, shields, VV, gaps)
    # are defined in BLANKET_CONCEPTS[Blanket_choice]['radial_layers']; only the
    # SOL/FW elongation factor remains a global geometric parameter.
    f_kappa_SOL  : float = 0.25   # Elongation increase factor for SOL/FW shapes [-]

    # ── Blanket concept selection ─────────────────────────────────────────────
    # Selects the breeder/coolant/structure/multiplier combination and the
    # breeding-blanket (BB) sub-layer breakdown from BLANKET_CONCEPTS below.
    # Options: 'HCPB', 'HCLL', 'DCLL', 'SCLL', 'SCLV', 'F-LIB'
    # Ref: Clark et al., J. Plasma Phys. 91, E86 (2025),
    #      doi:10.1017/S002237782500039X
    Blanket_choice : str = 'HCPB'

    # ── Effective volumetric densities for radial-build mass estimates ────────
    # Plasma->TF radial_layers densities are derived per layer from their
    # 'composition' (volume fractions) and BLANKET_MATERIAL_DENSITIES; see
    # BLANKET_CONCEPTS[Blanket_choice]['radial_layers'].
    # Divertor density smeared over the divertor volume of the radial build,
    # calibrated on ITER: 54 cassettes of 7.9 t with their PFCs (F4E) give
    # 427 t for the 173 m³ of the D0FUS run of 1_run_ITER.txt. EU-DEMO 2017
    # (48 cassettes of 7.6 t, 365 t) is then overestimated by a factor 2.4.
    rho_divertor : float = 2460.0    # Divertor             [kg/m³]

    # ── 16. Component lifetime & availability model ───────────────────────────
    # Blanket lifetime: t_bl [fpy] = dpa_lim * A_FW / (0.8 * C_dpa * P_fus)
    # Ref: Gilbert et al. (2013); EUROfusion (2015)
    dpa_lim             : float = 70.0   # Blanket structural damage limit [dpa]
    C_dpa               : float = 12.0   # dpa rate per neutron wall load [dpa fpy⁻¹ / (MW m⁻²)]
    # Divertor lifetime: t_div [fpy] = epsilon_div * A_div / (f_peak * P_sep)
    # A_div = f_div_area_fraction * A_FW (first-wall area)
    # Ref: ITER Organization (2025); CEA IRFM (2017)
    epsilon_div         : float = 30.0   # Divertor integrated heat limit [MW yr / m²]
    f_peak              : float = 3.0    # Divertor heat flux peaking factor [-]
    f_div_area_fraction : float = 0.10   # A_div / A_FW ratio [-]
    # Replacement downtimes (performed in parallel if scheduled together)
    dt_rep_bl           : float = 0.5    # Blanket replacement downtime [yr]
    dt_rep_div          : float = 0.4    # Divertor replacement downtime [yr]

    def __post_init__(self):
        """
        Check every field when the configuration is created.

        The type expected for a field is the type of its default value.
        Numeric fields, including the optional ones (default None), must
        hold a number. Boolean fields must hold True or False. Option fields
        must hold one of the values listed in CONFIG_OPTIONS.

        Raises
        ------
        TypeError
            Wrong type, e.g. a deck line "R0 = 6.2m" or "TF_grading = Flase".
        ValueError
            Option value not in CONFIG_OPTIONS, e.g. "Tbar_mode = greenwlad".
        """
        for key in ('delta_BB_IB', 'delta_BB_OB', 'delta_shield_IB', 'delta_shield_OB'):
            value = getattr(self, key)
            if not isinstance(value, (int, float, np.integer, np.floating)) or isinstance(value, bool) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be a finite nonnegative thickness [m].")
        for f in fields(self):
            value = getattr(self, f.name)
            default = f.default
            if isinstance(default, bool):
                if not isinstance(value, bool):
                    raise TypeError(f"{f.name} = {value!r}: expected True or False.")
            elif default is None or isinstance(default, (int, float)):
                is_number = (isinstance(value, (int, float, np.integer, np.floating))
                             and not isinstance(value, bool))
                if not (is_number or (default is None and value is None)):
                    raise TypeError(f"{f.name} = {value!r}: expected a number.")
            if f.name in CONFIG_OPTIONS and value not in CONFIG_OPTIONS[f.name]:
                valid = ', '.join(repr(v) for v in CONFIG_OPTIONS[f.name])
                raise ValueError(f"{f.name} = {value!r} is not a valid option. "
                                 f"Valid options: {valid}.")


# Module-level default instance — import and reuse rather than reinstantiating
DEFAULT_CONFIG = GlobalConfig()

# =============================================================================
#  Shared input-deck value coercion
# =============================================================================
# Single source of truth for converting a raw "key = value" token read from a
# text input deck into the correctly typed Python value for the matching
# GlobalConfig field. The three loaders (load_config_from_file in D0FUS_run,
# load_input_file in D0FUS_genetic, load_scan_parameters in D0FUS_scan) all call
# this helper, so they can never again disagree on how a token is interpreted.
#
# The GlobalConfig field default acts as the type oracle:
#   - boolean field  : "True"/"False" (any case, also 1/0/yes/no/on/off) -> bool
#   - optional field : "None"/"null" -> None, otherwise a number
#   - string field   : kept verbatim, so a string sentinel such as
#                       cost_model = "None" is preserved instead of being
#                       turned into the Python None
#   - numeric field  : float, narrowed to int when integral
# Keys that are not GlobalConfig fields (e.g. GA or scan hyperparameters) keep
# the historical float-or-verbatim-string behaviour so their dedicated
# downstream handling is left untouched.

_CONFIG_FIELD_KINDS = None


def _config_field_kinds():
    """Build and cache a {field_name: kind} map from the GlobalConfig defaults."""
    global _CONFIG_FIELD_KINDS
    if _CONFIG_FIELD_KINDS is None:
        from dataclasses import fields as _dc_fields
        kinds = {}
        for _f in _dc_fields(GlobalConfig):
            _d = _f.default
            if isinstance(_d, bool):
                kinds[_f.name] = 'bool'
            elif _d is None:
                kinds[_f.name] = 'optional'
            elif isinstance(_d, str):
                kinds[_f.name] = 'str'
            else:
                kinds[_f.name] = 'numeric'
        _CONFIG_FIELD_KINDS = kinds
    return _CONFIG_FIELD_KINDS


# Deprecated input-deck keys, mapped onto their current GlobalConfig name.
# Kept so that decks written against an earlier version keep running, with a
# visible warning instead of a silent fallback to the field default.
_DEPRECATED_KEYS = {
    'f_In':  'f_In_cable',   # renamed in v2.6 to mark the conductor level
    'f_gap': 'f_In_WP',      # renamed in v2.6: WP-level insulation allowance,
}                            #                  not a generic manufacturing gap

# Keys whose meaning also changed. Up to release 2.2, f_In was the whole
# insulation fraction. Release 2.3 split it into turn insulation (f_In, 0.05)
# and WP insulation (f_gap, 0.15), so a 2.2 deck with f_In = 0.15 now counts
# 0.15 + 0.15 (ITER-calibrated split: 0.05 + 0.15).
_DEPRECATED_NOTES = {
    'f_In': (" Up to release 2.2 f_In was the whole insulation fraction:"
             " f_In_WP (default 0.15) now adds to it."),
}


def resolve_deprecated_key(key):
    """Map a deprecated input-deck key onto its current GlobalConfig name.

    A warning line is printed whenever an alias is hit, so that replaying an
    old deck against a newer code version can never change the physics
    silently. A DeprecationWarning alone is hidden by default.

    Parameters
    ----------
    key : str
        Raw key read from an input deck.

    Returns
    -------
    str
        The current GlobalConfig field name, or ``key`` itself when the key
        is not a known alias.
    """
    new_key = _DEPRECATED_KEYS.get(key)
    if new_key is None:
        return key
    message = (f"Input-deck key '{key}' is deprecated and was read as "
               f"'{new_key}'.{_DEPRECATED_NOTES.get(key, '')} Please update the deck.")
    print(f"  [warn]   {message}")
    import warnings
    warnings.warn(message, DeprecationWarning, stacklevel=2)
    return new_key


# Old single keys, now split into one key per coil system. The old value is
# given to every current key that the deck does not set itself, so that an
# old deck keeps its meaning: the CS took the TF steel before the split.
LEGACY_SPLIT_KEYS = {
    'Chosen_Steel': ('Chosen_Steel_TF', 'Chosen_Steel_CS'),
    'σ_manual':     ('σ_manual_TF', 'σ_manual_CS'),
}


def apply_legacy_split_keys(values):
    """
    Expand the old keys of LEGACY_SPLIT_KEYS onto their current keys.

    Parameters
    ----------
    values : dict
        Key-value pairs read from an input deck.

    Returns
    -------
    dict
        Copy of `values` without the old keys. Each current key that the deck
        does not set takes the old value, typed for that key. A warning names
        the keys that received it.
    """
    out = dict(values)
    for old, new_keys in LEGACY_SPLIT_KEYS.items():
        if old not in out:
            continue
        value = out.pop(old)
        filled = [k for k in new_keys if k not in out]
        for k in filled:
            out[k] = coerce_input_value(k, str(value))
        target = ' and '.join(filled) if filled else 'no key (both set in the deck)'
        print(f"  [warn]   '{old}' is an old key: its value {value!r} is applied "
              f"to {target}. Please update the deck.")
    return out


def coerce_input_value(key, raw_value):
    """Coerce a raw input-deck token to the right type for GlobalConfig[key].

    See the module comment above for the coercion rules. Already-typed (non
    string) inputs are returned unchanged, so the function is safe to call on
    values that have already been parsed.
    """
    if not isinstance(raw_value, str):
        return raw_value

    raw = raw_value.strip()
    low = raw.lower()
    kind = _config_field_kinds().get(key, 'numeric')

    if kind == 'bool':
        if low in ('true', '1', 'yes', 'on'):
            return True
        if low in ('false', '0', 'no', 'off'):
            return False
        return raw  # malformed boolean: keep visible rather than guess

    if kind == 'optional':
        if low in ('none', 'null', ''):
            return None
        try:
            v = float(raw)
            return int(v) if v.is_integer() else v
        except ValueError:
            return raw

    if kind == 'str':
        return raw  # preserve string sentinels (e.g. "None", "Sheffield")

    # Numeric GlobalConfig field, or a non-config key (hyperparameter):
    # historical float-or-verbatim-string behaviour.
    try:
        v = float(raw)
        return int(v) if v.is_integer() else v
    except ValueError:
        return raw



# ─────────────────────────────────────────────────────────────────────────────
# Two named presets are exposed as top-level factories.  They each return a
# fresh GlobalConfig with a coherent set of sub-mode choices.  Users obtain
# the desired baseline with one line and may then surcharge any field by
# composing dataclasses.replace() over the result.
#
#     cfg = preset_refined()
#     cfg = replace(cfg, R0=9.0, a=2.5, Bmax_TF=12.0)
#
# The presets adjust only the sub-mode selectors that distinguish the two
# philosophies; all engineering, geometric and economic defaults are
# inherited from GlobalConfig and remain user-controllable.
# ─────────────────────────────────────────────────────────────────────────────

# Sub-modes overridden by each preset (single source of truth).
_PRESET_ACADEMIC_SUBMODES = dict(
    # Geometry: closed forms on concentric ellipses (no Miller), volume to O(δ²).
    Plasma_geometry        = 'Academic',
    Radial_build_model     = 'academic',
    # Profiles: L-mode parabolic shapes, no pedestal.
    Plasma_profiles        = 'L',
    # Bootstrap: Segal-Cerfon-Freidberg analytical fit (Nucl. Fusion 2021).
    Bootstrap_choice       = 'Segal',
    # Trapped fraction: simple closed-form expression (Fable / ASTRA).
    trapped_fraction_model = 'ASTRA',
    # q95 formula: Uckan (1989) ITER-89 shape correction (GlobalConfig default).
    Option_q95             = 'ITER_1989',
    # Resistivity: pure Spitzer, no neoclassical trapped-particle correction.
    eta_model              = 'spitzer',
    # Heating and current drive: technology-agnostic figure-of-merit gamma_CD.
    CD_source              = 'Academic',
    # q-profile: parametric ansatz j ∝ (1 − ρ²)^alpha_J with alpha_J prescribed.
    q_profile_mode         = 'academic',
    alpha_J                = 1.5,
)

_PRESET_REFINED_SUBMODES = dict(
    # Geometry: full Miller flux-surface parameterisation with PCHIP profiles.
    Plasma_geometry        = 'refined',
    Radial_build_model     = 'refined',
    # Profiles: H-mode pedestal-aware shapes.
    Plasma_profiles        = 'H',
    # Bootstrap: Sauter (1999/2002) structure with Redl (2021) refitted
    # coefficients — improved accuracy in the pedestal and with impurities.
    Bootstrap_choice       = 'Sauter-Redl',
    # Trapped fraction: Sauter (2002) numerical fit, valid for shaped flux
    # surfaces.
    trapped_fraction_model = 'Sauter2002',
    # q95 formula: ITER-89 (Uckan 1990), within 7 % of the published ITER and
    # SPARC equilibria where the Sauter (2016) fit overshoots by 15 to 20 %
    # (docs, Verification, Plasma module). 'Sauter' stays selectable.
    Option_q95             = 'ITER_1989',
    # Resistivity: Sauter (1999) + Redl (2021) refitted neoclassical fit.
    eta_model              = 'redl',
    # Heating and current drive: physics-based combined LH/EC/NB/IC; the user
    # selects the actual technology mix via P_LH, P_ECRH, P_NBI, P_ICRH (or
    # f_heat_* fractions in steady-state mode).  Setting any of those to 0
    # disables the corresponding source.
    CD_source              = 'Multi',
    # q-profile: Picard self-consistency on q(ρ) from j_Ohm + j_CD + j_bs.
    # alpha_J is unused in this mode (kept at default for cross-mode symmetry).
    q_profile_mode         = 'refined',
)


def preset_academic(**overrides) -> 'GlobalConfig':
    """
    Build a GlobalConfig configured for the pedagogical 'academic' mode.

    All sub-mode selectors are set to their analytical / closed-form
    counterparts; engineering, geometric and economic fields keep their
    GlobalConfig defaults.  Pass keyword arguments to surcharge any field
    after the preset has been applied.

    Returns
    -------
    GlobalConfig
        Fresh instance with academic sub-modes.

    Examples
    --------
    >>> cfg = preset_academic()
    >>> cfg = preset_academic(R0=6.2, a=2.0, Bmax_TF=11.8)
    >>> cfg = preset_academic(eta_model='redl')   # surcharge a sub-mode
    """
    # Merge: overrides take precedence over the preset defaults so the user
    # can change any single sub-mode without bypassing the preset entirely.
    return GlobalConfig(**{**_PRESET_ACADEMIC_SUBMODES, **overrides})


def preset_refined(**overrides) -> 'GlobalConfig':
    """
    Build a GlobalConfig configured for the physically detailed 'refined'
    mode.

    All sub-mode selectors are set to their best-verified physics-based
    counterparts; engineering, geometric and economic fields keep their
    GlobalConfig defaults.  Pass keyword arguments to surcharge any field
    after the preset has been applied.

    Returns
    -------
    GlobalConfig
        Fresh instance with refined sub-modes.

    Examples
    --------
    >>> cfg = preset_refined()
    >>> cfg = preset_refined(R0=9.0, a=2.5, Bmax_TF=12.0, P_NBI=50.0)
    >>> cfg = preset_refined(Bootstrap_choice='Segal')   # surcharge a sub-mode
    """
    # Merge: overrides take precedence over the preset defaults so the user
    # can change any single sub-mode without bypassing the preset entirely.
    return GlobalConfig(**{**_PRESET_REFINED_SUBMODES, **overrides})


# ─────────────────────────────────────────────────────────────────────────────
#  Coil material volumetric mass densities [kg/m³]
# ─────────────────────────────────────────────────────────────────────────────
#
# Structural steels
# -----------------
#   316LN  (ITER TF/CS casing, vacuum vessel) — austenitic stainless, cryogenic
#           ρ = 7930 kg/m³.
#           Ref: ITER DDD 1.6 (2013); Garland et al., Fusion Eng. Des. 2008.
#
#   N50H   (high-strength austenitic, ITER Nb3Sn conduit) — Incoloy-like
#           ρ = 8050 kg/m³.
#           Ref: Mitchell, Fusion Eng. Des. 75-79 (2005).
#
# Superconducting materials  (volume fraction in D0FUS = non-Cu SC material)
# ---------------------------------------------------------------------------
#   Nb3Sn  A15 compound (filaments without Cu matrix)
#           ρ = 8600 kg/m³.
#           Ref: Wilson, "Superconducting Magnets", Clarendon Press (1983);
#                Larbalestier, MRS Bull. 29 (2004).
#
#   NbTi   alloy Ti-46.5 wt% Nb (filaments without Cu matrix)
#           ρ = 6100 kg/m³.
#           Ref: Iwasa, "Case Studies in Superconducting Magnets", 2nd ed.
#                Springer (2009), Table A1.3.
#
#   REBCO  coated-conductor non-Cu stack (REBCO layer + buffer + Hastelloy
#           substrate — weighted average for Fujikura / SuperPower 12 mm tape)
#           ρ = 7800 kg/m³.
#           Ref: Senatore et al., Supercond. Sci. Technol. 37 (2024);
#                Fujikura HTS tape datasheet (2022).
#
# Copper stabiliser
# -----------------
#   OFHC copper (oxygen-free high-conductivity)
#           ρ = 8960 kg/m³.
#           Ref: ASM Handbook Vol. 2 (1990).
#
# Insulation
# ----------
#   Cryogenic glass-epoxy (GFRP, S-glass / CTD-101K binder)
#           ρ = 1900 kg/m³.
#           Ref: Weisend II (ed.), "Handbook of Cryogenic Engineering",
#                Taylor & Francis (1998), p. 386;
#                Bauer et al., Cryogenics 42 (2002).
#
# ─────────────────────────────────────────────────────────────────────────────

COIL_MATERIAL_DENSITIES = {
    # Structural steel — keyed by Chosen_Steel value
    'steel': {
        '316L':   7930.0,   # [kg/m³]  316LN austenitic stainless
        'N50H':   8050.0,   # [kg/m³]  N50H high-strength austenitic
        'Manual': 7930.0,   # [kg/m³]  fallback to 316LN
    },
    # Superconductor material (non-Cu fraction) — keyed by Supra_choice
    'SC': {
        'Nb3Sn':  8600.0,   # [kg/m³]  Nb3Sn A15 filament
        'NbTi':   6100.0,   # [kg/m³]  NbTi alloy
        'REBCO':  7800.0,   # [kg/m³]  REBCO tape non-Cu stack
        'Manual': 8600.0,   # [kg/m³]  fallback to Nb3Sn
    },
    # Copper stabiliser
    'Cu':         8960.0,   # [kg/m³]  OFHC copper
    # Insulation (cryogenic glass-epoxy)
    'insulation': 1900.0,   # [kg/m³]  GFRP CTD-101K
}

# Volumetric mass densities [kg/m³] of the constituent materials appearing in
# the per-layer 'composition' (volume-fraction) dicts of
# BLANKET_CONCEPTS[...]['radial_layers'], digitised from figures 10-15
# (Appendix A) of the reference study. f_radial_build_layers() combines these
# with each layer's 'composition' to obtain an effective smeared density
# rho = sum(frac_i * BLANKET_MATERIAL_DENSITIES[i]) and per-material
# component masses. Values are room-temperature/handbook densities unless
# noted; this is a 0D mass estimate, not a substitute for detailed material
# property sets.
#
# Citations:
#  - void, airSTP:  vacuum (0) and standard air at 15C/101.325 kPa (ISA),
#       rho_air = 1.225 kg/m3 (CRC Handbook of Chemistry and Physics).
#  - Water: liquid water at 4C reference, rho = 1000 kg/m3 (CRC Handbook).
#  - EUROFER97, MF82H, BMF82H: RAFM steels of the same Fe-9Cr-W-V-Ta family;
#       rho(EUROFER97) = 7750 kg/m3, e.g. Lindau et al., J. Nucl. Mater.
#       336 (2005) 81; same value adopted for F82H-class steels (MF82H,
#       boron-doped BMF82H).
#  - SS316L: 316L austenitic stainless steel, rho = 7990 kg/m3 (CRC Handbook /
#       standard mill data sheets).
#  - Inconel718: rho = 8190 kg/m3 (Special Metals / ESPI Metals datasheet,
#       https://www.espimetals.com/index.php/technical-data/91-inconel-718).
#  - W: tungsten, rho = 19250 kg/m3 (CRC Handbook).
#  - WC: tungsten carbide, rho = 15630 kg/m3 (CRC Handbook).
#  - SiC: silicon carbide, theoretical/fully-dense rho = 3210 kg/m3
#       (e.g. Schunk Technical Ceramics datasheet; ScienceDirect SiC overview).
#  - Li4SiO4: lithium orthosilicate breeder ceramic, theoretical rho =
#       2350 kg/m3 (Hernandez et al./KIT HCPB pebble fabrication studies,
#       ScienceDirect S1738573323002139).
#  - Li2TiO3: lithium titanate breeder ceramic, theoretical rho = 3430 kg/m3
#       (INL TPBAR/ITER data compilation, inldigitallibrary.inl.gov
#       Sort_146241.pdf).
#  - Be12Ti: beryllide neutron multiplier, rho = 2288 kg/m3
#       (Kawamura et al., J. Nucl. Mater.; ScienceDirect S0966979518301122,
#       S0920379611002791).
#  - Be: beryllium metal, rho = 1850 kg/m3 (CRC Handbook).
#  - CaO: calcium oxide (Li ceramic-breeder additive), rho = 3340 kg/m3
#       (CRC Handbook / standard chemistry references).
#  - PbLi: Pb-15.7Li eutectic breeder/coolant, rho ~ 9800 kg/m3 from the
#       correlation rho(kg/m3) = 10520.35 - 1.19051*T[K] at T ~ 600 K (327C)
#       (Mas de les Valls et al., J. Nucl. Mater. 376 (2008) 353, "Lead-lithium
#       eutectic material database for nuclear fusion technology").
#  - Li: pure liquid lithium breeder (SCLV), rho = 485 kg/m3 at 500C
#       (NASA thermophysical compilation of liquid lithium,
#       ntrs.nasa.gov/api/citations/19680018893).
#  - FLiBe: 2LiF-BeF2 molten-salt breeder, rho ~ 2020 kg/m3 from the
#       correlation rho(kg/m3) = 2413 - 0.488*T[K] at T ~ 800 K (527C)
#       (Romatoski & Forsberg review; Vidrio et al., J. Chem. Eng. Data 67
#       (2022), doi:10.1021/acs.jced.2c00212).
#  - V4Cr4Ti: V-4Cr-4Ti vanadium structural alloy, rho = 6060 kg/m3, computed
#       via rule-of-mixtures from elemental densities (V 6110, Cr 7190,
#       Ti 4506 kg/m3) at the nominal 92/4/4 wt% composition (Smith et al.,
#       J. Nucl. Mater. 233-237 (1996) 356, "Reference vanadium alloy
#       V-4Cr-4Ti for fusion application").
#  - HeT410P80: helium coolant at T = 410 C, P = 8.0 MPa, rho = 5.64 kg/m3
#       from the ideal-gas law rho = P*M/(R*T) (M_He = 4.003 g/mol).
BLANKET_MATERIAL_DENSITIES = {
    'void':       0.0,       # vacuum / gap
    'airSTP':     1.225,     # air, 15 C / 101.325 kPa
    'Water':      1000.0,    # liquid water, 4 C reference
    'EUROFER97':  7750.0,    # RAFM steel
    'MF82H':      7750.0,    # RAFM steel (F82H-class)
    'BMF82H':     7750.0,    # RAFM steel (boron-doped F82H-class)
    'SS316L':     7990.0,    # 316L austenitic stainless steel
    'Inconel718': 8190.0,    # Ni-based superalloy
    'W':          19250.0,   # tungsten armour
    'WC':         15630.0,   # tungsten carbide (shield)
    'SiC':        3210.0,    # silicon carbide
    'Li4SiO4':    2350.0,    # lithium orthosilicate breeder ceramic
    'Li2TiO3':    3430.0,    # lithium titanate breeder ceramic
    'Be12Ti':     2288.0,    # beryllide neutron multiplier
    'Be':         1850.0,    # beryllium multiplier
    'CaO':        3340.0,    # calcium oxide additive
    'PbLi':       9800.0,    # Pb-15.7Li eutectic, ~327 C
    'Li':         485.0,     # pure liquid lithium, ~500 C
    'FLiBe':      2020.0,    # 2LiF-BeF2 molten salt, ~527 C
    'V4Cr4Ti':    6060.0,    # vanadium structural alloy
    'HeT410P80':  5.64,      # He coolant, 410 C / 8.0 MPa (ideal gas)
}

# ─────────────────────────────────────────────────────────────────────────────
# Breeding-blanket concepts
# ─────────────────────────────────────────────────────────────────────────────
# Six concepts compared in Clark et al., "Breeder blanket and tritium fuel
# cycle feasibility of the Infinity Two fusion pilot plant", J. Plasma Phys.
# 91, E86 (2025), doi:10.1017/S002237782500039X. Values of the basic designs:
#   TBR_max      Table 3, upper-limit TBR of the 1D parametric study
#   delta_BB_sat Table 3, minimum breeder thickness (magnet fluence limit),
#                used as the thickness reaching 95 % of TBR_max
#   M_blanket    Table 4, blanket energy multiplication
#   eta_T        Table 5, Rankine efficiency. It is a gross efficiency: the
#                coolant pumping is a separate load, f_pump = Table 5 pumping
#                power / Table 4 thermal power. eta_T P_th - f_pump P_th then
#                gives the Table 5 net power within 2 % of P_th.
#
# Each entry defines a concept-specific radial-build layer stack 'radial_layers'
# (ordered plasma -> TF, widths in [m]), reflecting the inboard radial builds of
# figures 10-15 of the reference study.  Exactly one entry per concept has
# 'width': None and 'role': 'breeder' — its thickness is the residual of the
# top-level design variable b once every other (fixed-width) layer in the stack
# has been subtracted off (see radial_layers_effective()).  High/low-temperature
# shield layers ('shield_HT' / 'shield_LT') use the DEFAULT_SHIELD_HT_WIDTH /
# DEFAULT_SHIELD_LT_WIDTH defaults below where the source figures do not give a
# value.  Every layer carries a 'composition' dict (volume fractions, keys
# into BLANKET_MATERIAL_DENSITIES, summing to 1.0) digitised from figures
# 10-15 (Appendix A); f_radial_build_layers() derives each layer's effective
# density, per-material component masses and total mass from this
# composition.  Where a single radial_layers entry (e.g. the FW) aggregates
# several figure sub-layers, 'composition' is the volume-weighted average
# over those sub-layers.
#
# TBR_max and delta_BB_sat feed the saturation-curve model f_TBR():
#   TBR(delta_BZ) = TBR_max * (1 - exp(-delta_BZ / delta_e)),
#   delta_e = delta_BB_sat / ln(20)
# where delta_BZ is the local breeder thickness, and the TBR is averaged
# over the breeder surface. The energy multiplication follows the same curve,
# 1 + (M_blanket - 1)(1 - exp(-delta_BZ / delta_e)), so that it falls to 1
# where the breeder vanishes.
#
# All numeric values are illustrative, smeared 0D estimates consistent with
# the ranges reported in the reference study; they are not a substitute for
# detailed neutronics.
DEFAULT_SHIELD_HT_WIDTH = 0.20   # [m]  high-temperature shield default thickness
DEFAULT_SHIELD_LT_WIDTH = 0.10   # [m]  low-temperature shield default thickness

BLANKET_CONCEPTS = {
    'HCPB': {
        'label':       'Helium-Cooled Pebble Bed',
        'breeder':     'Li4SiO4 (pebble bed)',
        'multiplier':  'Be12Ti (pebble bed)',
        'coolant':     'He',
        'structure':   'EUROFER97',
        'TBR_max':       1.46,   # [-]   Table 3, upper-limit TBR
        'delta_BB_sat':  0.50,   # [m]   Table 3, minimum breeder thickness
        'M_blanket':     1.30,   # [-]   Table 4
        'eta_T':         0.342,  # [-]   Table 5, Rankine efficiency
        'f_pump':        0.0362, # [-]   Table 5 pumping / Table 4 thermal power (18.3 / 506 MW)
        'Li6_enrichment': 'Not required (natural Li)',
        'shield_quality': 'Excellent (dense solid breeder)',
        'VV_feasible':    True,
        'sublayers': [
            {'name': 'Breeder/Multiplier Zone (Li4SiO4 + Be12Ti)', 'f_width': 0.65, 'rho': 2700.0},
            {'name': 'Manifold / Back Structure',                   'f_width': 0.35, 'rho': 7000.0},
        ],
        'radial_layers': [
            {'name': 'SOL',         'role': 'SOL',       'width': 0.05,
             'composition': {'void': 1.0}},
            {'name': 'First wall',  'role': 'FW',        'width': 0.04,
             # 0.2cm W armour + 3.8cm MF82H/HeT410P80 structural (fig. 10), volume-weighted
             'composition': {'W': 0.05, 'MF82H': 0.323, 'HeT410P80': 0.627}},
            {'name': 'Breeder/Multiplier Zone (Li4SiO4 + Be12Ti)', 'role': 'breeder', 'width': None,
             'composition': {'Li4SiO4': 0.063, 'Li2TiO3': 0.022, 'EUROFER97': 0.110,
                              'Be12Ti': 0.539, 'HeT410P80': 0.266}},
            {'name': 'Back Wall',   'role': 'structure', 'width': 0.10,
             'composition': {'Li4SiO4': 0.063, 'Li2TiO3': 0.022, 'EUROFER97': 0.459, 'HeT410P80': 0.455}},
            {'name': 'Manifold',    'role': 'structure', 'width': 0.15,
             'composition': {'EUROFER97': 0.890, 'HeT410P80': 0.110}},
            {'name': 'High-Temp Shield', 'role': 'shield_HT', 'width': DEFAULT_SHIELD_HT_WIDTH,
             'composition': {'MF82H': 0.28, 'WC': 0.52, 'HeT410P80': 0.20}},
            {'name': 'Gap',         'role': 'gap',       'width': 0.02,
             'composition': {'void': 1.0}},
            {'name': 'Vacuum Vessel', 'role': 'VV',      'width': 0.10,
             'composition': {'SS316L': 0.76, 'HeT410P80': 0.24}},
            {'name': 'Gap',         'role': 'gap',       'width': 0.02,
             'composition': {'airSTP': 1.0}},
            {'name': 'Low-Temp Shield', 'role': 'shield_LT', 'width': DEFAULT_SHIELD_LT_WIDTH,
             'composition': {'SS316L': 0.39, 'BMF82H': 0.29, 'Water': 0.32}},
            {'name': 'Gap',         'role': 'gap',       'width': 0.10,
             'composition': {'airSTP': 1.0}},
        ],
    },
    'HCLL': {
        'label':       'Helium-Cooled Lithium-Lead',
        'breeder':     'PbLi (eutectic, inherent multiplier)',
        'multiplier':  'None (PbLi self-multiplies)',
        'coolant':     'He',
        'structure':   'EUROFER97',
        'TBR_max':       1.39,   # [-]   Table 3, upper-limit TBR
        'delta_BB_sat':  0.70,   # [m]   Table 3, minimum breeder thickness
        'M_blanket':     1.15,   # [-]   Table 4
        'eta_T':         0.335,  # [-]   Table 5, Rankine efficiency
        'f_pump':        0.0576, # [-]   Table 5 pumping / Table 4 thermal power (26.4 / 458 MW)
        'Li6_enrichment': '90% required',
        'shield_quality': 'Intermediate',
        'VV_feasible':    True,
        'sublayers': [
            {'name': 'Breeder Zone (PbLi + stiffening plates)', 'f_width': 0.75, 'rho': 9000.0},
            {'name': 'Manifold / Back Structure',               'f_width': 0.25, 'rho': 6500.0},
        ],
        'radial_layers': [
            {'name': 'SOL',         'role': 'SOL',       'width': 0.05,
             'composition': {'void': 1.0}},
            {'name': 'First wall',  'role': 'FW',        'width': 0.04,
             # 0.2cm W armour + 3.8cm MF82H/HeT410P80 structural (fig. 11), volume-weighted
             'composition': {'W': 0.05, 'MF82H': 0.323, 'HeT410P80': 0.627}},
            {'name': 'Breeder Zone (PbLi + stiffening plates)', 'role': 'breeder', 'width': None,
             'composition': {'PbLi': 0.79, 'EUROFER97': 0.158, 'HeT410P80': 0.052}},
            {'name': 'Back Wall',   'role': 'structure', 'width': 0.02,
             'composition': {'EUROFER97': 0.698, 'HeT410P80': 0.302}},
            {'name': 'Manifold',    'role': 'structure', 'width': 0.16,
             'composition': {'EUROFER97': 0.85, 'HeT410P80': 0.10, 'PbLi': 0.05}},
            {'name': 'High-Temp Shield', 'role': 'shield_HT', 'width': DEFAULT_SHIELD_HT_WIDTH,
             'composition': {'MF82H': 0.28, 'WC': 0.52, 'HeT410P80': 0.20}},
            {'name': 'Gap',         'role': 'gap',       'width': 0.02,
             'composition': {'void': 1.0}},
            {'name': 'Vacuum Vessel', 'role': 'VV',      'width': 0.10,
             'composition': {'SS316L': 0.76, 'HeT410P80': 0.24}},
            {'name': 'Gap',         'role': 'gap',       'width': 0.02,
             'composition': {'airSTP': 1.0}},
            {'name': 'Low-Temp Shield', 'role': 'shield_LT', 'width': DEFAULT_SHIELD_LT_WIDTH,
             'composition': {'SS316L': 0.39, 'BMF82H': 0.29, 'Water': 0.32}},
            {'name': 'Gap',         'role': 'gap',       'width': 0.10,
             'composition': {'airSTP': 1.0}},
        ],
    },
    'DCLL': {
        'label':       'Dual-Coolant Lithium-Lead',
        'breeder':     'PbLi (eutectic, inherent multiplier)',
        'multiplier':  'None (PbLi self-multiplies); SiC flow-channel inserts',
        'coolant':     'He (primary) + PbLi (secondary, self-cooled)',
        'structure':   'EUROFER97 / F82H',
        'TBR_max':       1.47,   # [-]   Table 3, upper-limit TBR
        'delta_BB_sat':  0.90,   # [m]   Table 3, minimum breeder thickness
        'M_blanket':     1.15,   # [-]   Table 4
        'eta_T':         0.364,  # [-]   Table 5, Rankine efficiency
        'f_pump':        0.0356, # [-]   Table 5 pumping / Table 4 thermal power (16.3 / 458 MW)
        'Li6_enrichment': '90% required',
        'shield_quality': 'Lower than HCPB (thicker shielding needed)',
        'VV_feasible':    True,
        'sublayers': [
            {'name': 'Breeder Zone (PbLi + SiC FCIs)', 'f_width': 0.92, 'rho': 8200.0},
            {'name': 'Manifold / Back Structure',      'f_width': 0.08, 'rho': 6000.0},
        ],
        'radial_layers': [
            {'name': 'SOL',         'role': 'SOL',       'width': 0.05,
             'composition': {'void': 1.0}},
            {'name': 'First wall',  'role': 'FW',        'width': 0.04,
             # 0.2cm W armour + 3.8cm MF82H/HeT410P80 structural (fig. 12), volume-weighted
             'composition': {'W': 0.05, 'MF82H': 0.323, 'HeT410P80': 0.627}},
            {'name': 'Breeder Zone (PbLi + SiC FCIs)', 'role': 'breeder',   'width': None,
             'composition': {'PbLi': 0.77, 'SiC': 0.035, 'MF82H': 0.06, 'HeT410P80': 0.135}},
            {'name': 'Back Wall',   'role': 'structure', 'width': 0.02,
             'composition': {'MF82H': 0.80, 'HeT410P80': 0.20}},
            {'name': 'Manifold',    'role': 'structure', 'width': 0.06,
             'composition': {'MF82H': 0.30, 'HeT410P80': 0.70}},
            {'name': 'High-Temp Shield', 'role': 'shield_HT', 'width': DEFAULT_SHIELD_HT_WIDTH,
             'composition': {'MF82H': 0.28, 'WC': 0.52, 'HeT410P80': 0.20}},
            {'name': 'Gap',         'role': 'gap',       'width': 0.02,
             'composition': {'void': 1.0}},
            {'name': 'Vacuum Vessel', 'role': 'VV',      'width': 0.10,
             'composition': {'SS316L': 0.76, 'HeT410P80': 0.24}},
            {'name': 'Gap',         'role': 'gap',       'width': 0.02,
             'composition': {'airSTP': 1.0}},
            {'name': 'Low-Temp Shield', 'role': 'shield_LT', 'width': DEFAULT_SHIELD_LT_WIDTH,
             'composition': {'SS316L': 0.39, 'BMF82H': 0.29, 'Water': 0.32}},
            {'name': 'Gap',         'role': 'gap',       'width': 0.10,
             'composition': {'airSTP': 1.0}},
        ],
    },
    'SCLL': {
        'label':       'Self-Cooled Lithium-Lead',
        'breeder':     'PbLi (eutectic, inherent multiplier)',
        'multiplier':  'Optional Be booster/reflector',
        'coolant':     'Self-cooled (PbLi flow)',
        'structure':   'SiC composite',
        'TBR_max':       1.47,   # [-]   Table 3, upper-limit TBR
        'delta_BB_sat':  0.90,   # [m]   Table 3, minimum breeder thickness
        'M_blanket':     1.10,   # [-]   Table 4
        'eta_T':         0.456,  # [-]   Table 5, Rankine efficiency
        'f_pump':        0.0233, # [-]   Table 5 pumping / Table 4 thermal power (10.3 / 442 MW)
        'Li6_enrichment': '90% required',
        'shield_quality': 'Adequate (limited by liquid-metal moderation)',
        'VV_feasible':    True,
        'sublayers': [
            {'name': 'Breeder Zone (PbLi + SiC)',  'f_width': 0.88, 'rho': 8500.0},
            {'name': 'Manifold / Back Structure',  'f_width': 0.12, 'rho': 5500.0},
        ],
        'radial_layers': [
            {'name': 'SOL',         'role': 'SOL',       'width': 0.05,
             'composition': {'void': 1.0}},
            {'name': 'Breeder Zone (PbLi + SiC)', 'role': 'breeder',   'width': None,
             'composition': {'PbLi': 0.696, 'SiC': 0.222, 'void': 0.082}},
            {'name': 'High-Temp Shield', 'role': 'shield_HT', 'width': DEFAULT_SHIELD_HT_WIDTH,
             'composition': {'MF82H': 0.28, 'WC': 0.52, 'HeT410P80': 0.20}},
            {'name': 'Gap',         'role': 'gap',       'width': 0.02,
             'composition': {'void': 1.0}},
            {'name': 'Vacuum Vessel', 'role': 'VV',      'width': 0.10,
             'composition': {'SS316L': 0.76, 'HeT410P80': 0.24}},
            {'name': 'Gap',         'role': 'gap',       'width': 0.02,
             'composition': {'airSTP': 1.0}},
            {'name': 'Low-Temp Shield', 'role': 'shield_LT', 'width': DEFAULT_SHIELD_LT_WIDTH,
             'composition': {'SS316L': 0.39, 'BMF82H': 0.29, 'Water': 0.32}},
            {'name': 'Gap',         'role': 'gap',       'width': 0.10,
             'composition': {'airSTP': 1.0}},
        ],
    },
    'SCLV': {
        'label':       'Self-Cooled Lithium-Vanadium',
        'breeder':     'Li (pure liquid lithium, inherent multiplier)',
        'multiplier':  'Optional external multiplier/reflector',
        'coolant':     'Self-cooled (Li flow)',
        'structure':   'V-4Cr-4Ti (vanadium alloy)',
        'TBR_max':       1.47,   # [-]   Table 3, upper-limit TBR
        'delta_BB_sat':  1.00,   # [m]   Table 3, minimum breeder thickness
        'M_blanket':     1.10,   # [-]   Table 4
        'eta_T':         0.406,  # [-]   Table 5, Rankine efficiency
        'f_pump':        0.0380, # [-]   Table 5 pumping / Table 4 thermal power (16.8 / 442 MW)
        'Li6_enrichment': 'Not required (natural Li)',
        'shield_quality': 'Lower than solid breeders (thicker build needed)',
        'VV_feasible':    False,   # oxidation/embrittlement concerns
        'sublayers': [
            {'name': 'Breeder Zone (Li + V-alloy structure)', 'f_width': 0.80, 'rho': 2200.0},
            {'name': 'Manifold / Back Structure',             'f_width': 0.20, 'rho': 5000.0},
        ],
        'radial_layers': [
            {'name': 'SOL',         'role': 'SOL',        'width': 0.05,
             'composition': {'void': 1.0}},
            {'name': 'First wall',  'role': 'FW',         'width': 0.032,
             # 0.2cm W armour + 1cm V4Cr4Ti structural + 2cm Li coolant channel (fig. 14), volume-weighted
             'composition': {'W': 0.0625, 'V4Cr4Ti': 0.3625, 'CaO': 0.0125, 'Li': 0.5625}},
            {'name': 'Gap',         'role': 'gap',        'width': 0.01,
             'composition': {'void': 1.0}},
            {'name': 'Breeder Zone (Li + V-alloy structure)', 'role': 'breeder',    'width': None,
             'composition': {'V4Cr4Ti': 0.08, 'CaO': 0.02, 'Li': 0.90}},
            {'name': 'Multiplier (Be)', 'role': 'multiplier', 'width': 0.01,
             'composition': {'Be': 1.0}},
            {'name': 'High-Temp Shield', 'role': 'shield_HT',  'width': DEFAULT_SHIELD_HT_WIDTH,
             'composition': {'MF82H': 0.28, 'WC': 0.52, 'HeT410P80': 0.20}},
            {'name': 'Vacuum Vessel', 'role': 'VV',         'width': 0.10,
             'composition': {'SS316L': 0.76, 'HeT410P80': 0.24}},
            {'name': 'Low-Temp Shield', 'role': 'shield_LT',  'width': DEFAULT_SHIELD_LT_WIDTH,
             'composition': {'SS316L': 0.39, 'BMF82H': 0.29, 'Water': 0.32}},
            {'name': 'Gap',         'role': 'gap',        'width': 0.10,
             'composition': {'airSTP': 1.0}},
        ],
    },
    'F-LIB': {
        'label':       'FLiBe Liquid-Immersion Blanket',
        'breeder':     'FLiBe (2:1 LiF-BeF2 molten salt)',
        'multiplier':  'Be (inherent + optional additions)',
        'coolant':     'Self-cooled (quasi-stagnant salt pool)',
        'structure':   'Inconel-718 (not low-activation)',
        'TBR_max':       1.06,   # [-]   Table 3, upper-limit TBR (the text quotes 1.09)
        'delta_BB_sat':  0.60,   # [m]   Table 3, minimum breeder thickness
        'M_blanket':     1.20,   # [-]   Table 4
        'eta_T':         0.421,  # [-]   Table 5, Rankine efficiency
        'f_pump':        0.0445, # [-]   Table 5 pumping / Table 4 thermal power (21.1 / 474 MW)
        'Li6_enrichment': 'Optional (not yet optimised)',
        'shield_quality': 'Superior moderation/absorption, but self-shielding limits breeding',
        'VV_feasible':    False,   # VV not adequately shielded for 5-yr lifetime
        'sublayers': [
            {'name': 'Breeder Zone (FLiBe + Be)',  'f_width': 0.90, 'rho': 2200.0},
            {'name': 'Manifold / Back Structure',  'f_width': 0.10, 'rho': 7500.0},
        ],
        'radial_layers': [
            {'name': 'SOL',         'role': 'SOL',        'width': 0.05,
             'composition': {'void': 1.0}},
            {'name': 'First wall',  'role': 'FW',         'width': 0.032,
             # 0.2cm W armour + 1cm Inconel718 structural + 2cm FLiBe coolant channel (fig. 15), volume-weighted
             'composition': {'W': 0.0625, 'Inconel718': 0.3125, 'FLiBe': 0.625}},
            {'name': 'Multiplier (Be)', 'role': 'multiplier', 'width': 0.01,
             'composition': {'Be': 1.0}},
            {'name': 'Vacuum Vessel', 'role': 'VV',         'width': 0.03,
             'composition': {'Inconel718': 1.0}},
            {'name': 'Breeder Zone (FLiBe + Be)', 'role': 'breeder',    'width': None,
             'composition': {'FLiBe': 1.0}},
            {'name': 'Back Wall',   'role': 'structure',  'width': 0.06,
             'composition': {'Inconel718': 0.99, 'FLiBe': 0.01}},
            {'name': 'High-Temp Shield', 'role': 'shield_HT',  'width': DEFAULT_SHIELD_HT_WIDTH,
             'composition': {'MF82H': 0.28, 'WC': 0.52, 'HeT410P80': 0.20}},
            {'name': 'Gap',         'role': 'gap',        'width': 0.01,
             'composition': {'airSTP': 1.0}},
            {'name': 'Low-Temp Shield', 'role': 'shield_LT',  'width': DEFAULT_SHIELD_LT_WIDTH,
             'composition': {'SS316L': 0.39, 'BMF82H': 0.29, 'Water': 0.32}},
            {'name': 'Gap',         'role': 'gap',        'width': 0.02,
             'composition': {'airSTP': 1.0}},
        ],
    },
}


def material_rho(Chosen_Steel: str, Supra_choice: str) -> dict:
    """
    Return volumetric mass densities [kg/m³] for all coil materials.

    Parameters
    ----------
    Chosen_Steel : str  Steel grade key from GlobalConfig ('316L', 'N50H', 'Manual').
    Supra_choice : str  SC type from GlobalConfig ('Nb3Sn', 'NbTi', 'REBCO', 'Manual').

    Returns
    -------
    dict with keys: 'steel', 'SC', 'Cu', 'insulation'  — all in [kg/m³].
    """
    steel_key = Chosen_Steel if Chosen_Steel in COIL_MATERIAL_DENSITIES['steel'] else 'Manual'
    sc_key    = Supra_choice  if Supra_choice  in COIL_MATERIAL_DENSITIES['SC']    else 'Manual'
    return {
        'steel':       COIL_MATERIAL_DENSITIES['steel'][steel_key],
        'SC':          COIL_MATERIAL_DENSITIES['SC'][sc_key],
        'Cu':          COIL_MATERIAL_DENSITIES['Cu'],
        'insulation':  COIL_MATERIAL_DENSITIES['insulation'],
    }


def material_blanket(Blanket_choice: str) -> dict:
    """
    Return the BLANKET_CONCEPTS entry for the given concept choice.

    Parameters
    ----------
    Blanket_choice : str  Concept key ('HCPB', 'HCLL', 'DCLL', 'SCLL', 'SCLV', 'F-LIB').
                          Falls back to 'HCPB' if not recognised.

    Returns
    -------
    dict  Concept entry (label, breeder, coolant, structure, multiplier,
          TBR_max, delta_BB_sat, M_blanket, eta_T, f_pump, Li6_enrichment,
          shield_quality, VV_feasible, sublayers).
    """
    return BLANKET_CONCEPTS.get(Blanket_choice, BLANKET_CONCEPTS['HCPB'])


def plant_conversion(config) -> tuple:
    """
    Blanket energy multiplication, thermal-to-electric efficiency and
    coolant pumping fraction of a configuration.

    A value given in the deck (M_blanket, eta_T, f_BoP) is used as is.
    A value left at None is taken from the blanket concept (Clark et al.
    2025, see BLANKET_CONCEPTS).

    Returns
    -------
    M_blanket : float  Energy multiplication of the neutron power [-].
    eta_T     : float  Gross thermal-to-electric efficiency [-].
    f_pump    : float  Coolant pumping load, fraction of P_th [-].
    """
    concept = material_blanket(config.Blanket_choice)
    M = concept['M_blanket'] if config.M_blanket is None else config.M_blanket
    eta = concept['eta_T'] if config.eta_T is None else config.eta_T
    f_pump = concept['f_pump'] if config.f_BoP is None else config.f_BoP
    return M, eta, f_pump


def radial_build_feasibility(Blanket_choice, b, Delta_TF=0.0):
    """Midplane budgets against the mandatory components of the concept.

    A side whose budget is below the mandatory sum is built compressed
    (radial_layers_effective). The build is infeasible only without any
    radial space.
    """
    import math
    if not all(math.isfinite(v) for v in (b, Delta_TF)):
        raise ValueError('Radial dimensions must be finite.')
    layers = material_blanket(Blanket_choice)['radial_layers']
    mandatory = sum(L['width'] for L in layers[:-1]
                    if L['role'] not in {'breeder','structure','multiplier','shield_HT','shield_LT'})
    available_ib, available_ob = b, b + Delta_TF
    return {'feasible': available_ib > 0 and available_ob > 0,
            'available_ib': available_ib, 'available_ob': available_ob,
            'mandatory_ib': mandatory, 'mandatory_ob': mandatory}


def radial_layers_effective(Blanket_choice: str, b: float, Delta_TF: float = 0.0,
                            delta_BB_IB: float = 0.50, delta_BB_OB: float = 0.50,
                            delta_shield_IB: float = 0.30,
                            delta_shield_OB: float = 0.30) -> list:
    """Allocate IB/OB layers with mandatory > shields > breeding priority.

    When a budget is below the mandatory layers, these are scaled to fit,
    without shield, breeder or structure, as in D0FUS 3.2 ('stack_scale'
    below 1). Structural and multiplier layers are contingent on a positive
    breeder.
    The final gap takes the remaining space. Mandatory widths never shrink.
    Each side is clipped independently, with its own breeder and shield
    targets. HT and LT each receive half the achieved shielding thickness.
    """
    import math
    values = (b, Delta_TF, delta_BB_IB, delta_BB_OB, delta_shield_IB, delta_shield_OB)
    if any(not math.isfinite(v) for v in values) or any(v < 0 for v in values):
        raise ValueError('Radial dimensions must be finite and nonnegative.')
    original = material_blanket(Blanket_choice)['radial_layers']
    layers = [dict(layer) for layer in original]
    if not layers or layers[-1]['role'] != 'gap':
        raise ValueError('The last radial-build layer must be the residual TF gap.')
    dependent = {'breeder', 'structure', 'multiplier'}
    scales = []
    for side, budget, target, shield_target in (
            ('ib', b, delta_BB_IB, delta_shield_IB),
            ('ob', b + Delta_TF, delta_BB_OB, delta_shield_OB)):
        key = 'delta_' + side
        mandatory = sum(L['width'] for L in layers[:-1]
                        if L['role'] not in dependent | {'shield_HT', 'shield_LT'})
        if budget + 1e-10 < mandatory:
            # Compressed stack: mandatory layers scaled to the budget
            if budget <= 0:
                return []
            scale = budget / mandatory
            for L in layers[:-1]:
                kept = L['role'] not in dependent | {'shield_HT', 'shield_LT'}
                L[key] = L['width'] * scale if kept else 0.0
            layers[-1][key] = 0.0
            scales.append(scale)
            continue
        free = max(0.0, budget - mandatory)
        shield = min(shield_target, free)
        remaining = max(0.0, free - shield)
        dependent_fixed = sum(L['width'] for L in layers
                              if L['role'] in {'structure', 'multiplier'})
        # No partial structural assemblies: fit the mandatory associated
        # components and a strictly positive breeder, or remove them all.
        breeder = min(target, max(0.0, remaining - dependent_fixed)) if target > 0 else 0.0
        present = breeder > 1e-10
        if not present:
            breeder = 0.0
        for L in layers[:-1]:
            role = L['role']
            if role == 'breeder':
                value = breeder
            elif role in ('structure', 'multiplier'):
                value = L['width'] if present else 0.0
            elif role in ('shield_HT', 'shield_LT'):
                value = shield / 2.0
            else:
                value = L['width']
            L[key] = value
        used = sum(L[key] for L in layers[:-1])
        layers[-1][key] = max(0.0, budget - used)
        if abs(sum(L[key] for L in layers) - budget) > 1e-8:
            raise ArithmeticError('Radial layer allocation does not close.')
    for L in layers:
        L['stack_scale'] = min(scales, default=1.0)
    return layers
