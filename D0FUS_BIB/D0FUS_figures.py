"""
D0FUS_figures.py
================
Centralised visualisation module for the D0FUS project.

All functions in this file are *pure render wrappers*: they contain no physics
calculations and depend exclusively on functions from D0FUS_physical_functions
and D0FUS_radial_build_functions.  The physics lives in those modules; this
module only decides how to display it.

Design conventions
------------------
* Every public function accepts an optional ``save_dir`` keyword argument.
  - ``save_dir=None``  (default) → ``plt.show()`` is called, figure is
    displayed interactively.
  - ``save_dir="path/to/dir"`` → the figure is saved as a PNG (150 dpi) and
    the axes object is closed immediately (non-interactive batch mode).
* Functions are named ``plot_<topic>`` and grouped by theme:
    1. Plasma shaping (κ, δ profiles, flux surfaces)
    2. Kinetic profiles (n, T, p)
    3. Nuclear / radiation physics (L_z, radiation channels)
    4. Superconductor / cable engineering (J_c scalings, CICC)
    5. Structural mechanics (CIRCE stress, TF/CS thickness)
    6. Resistivity models
* Default parameter values reproduce the ITER Q=10 reference geometry
  (Shimada et al., Nucl. Fusion 47, 2007, S1) wherever possible.

Author  : Auclair Timothe
Created : 2025
"""

# =============================================================================
# Imports
# =============================================================================


import os   # needed before D0FUS_import for sys.path resolution in standalone mode

# Package-relative imports (production mode)
if __name__ != "__main__":
    from .D0FUS_import import *
    from .D0FUS_physical_functions import (
        f_Kappa, f_Kappa_95, f_Delta_95,
        kappa_profile, delta_profile, miller_RZ,
        f_first_wall_surface,
        f_nprof, f_Tprof, rho_of_rho_V,
        f_nbar_line,
        get_Lz,
        f_He_fraction,
        f_q_profile,
        f_sigmav,
        _two_point_core, M_F_DT,
    )
    from .D0FUS_radial_build_functions import (
        J_non_Cu_NbTi, J_non_Cu_Nb3Sn, J_non_Cu_REBCO,
        calculate_cable_current_density,
        eta_old, eta_spitzer, eta_sauter, eta_redl,
        f_TF_academic, f_TF_refined,
        Winding_Pack_refined, gamma_func, _last_graded_profile,
        f_CS_ACAD, f_CS_refined, f_CS_CIRCE,
        F_CIRCE0D, compute_von_mises_stress,
        calculate_E_mag_TF,
        Number_TF_coils,
        f_TF_cross_section,
        f_radial_build_layers,
        _offset_contour,
        f_TBR,
    )
    from .D0FUS_parameterization import (DEFAULT_CONFIG, E_ELEM, BLANKET_CONCEPTS,
                                         radial_layers_effective, radial_build_feasibility)

# Standalone-execution imports (development / testing)
else:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    from D0FUS_BIB.D0FUS_import import *
    from D0FUS_BIB.D0FUS_physical_functions import (
        f_Kappa, f_Kappa_95, f_Delta_95,
        kappa_profile, delta_profile, miller_RZ,
        f_first_wall_surface,
        f_nprof, f_Tprof, rho_of_rho_V,
        f_nbar_line,
        get_Lz,
        f_He_fraction,
        f_q_profile,
        f_sigmav,
        _two_point_core, M_F_DT,
    )
    from D0FUS_BIB.D0FUS_radial_build_functions import (
        J_non_Cu_NbTi, J_non_Cu_Nb3Sn, J_non_Cu_REBCO,
        calculate_cable_current_density,
        eta_old, eta_spitzer, eta_sauter, eta_redl,
        f_TF_academic, f_TF_refined,
        Winding_Pack_refined, gamma_func, _last_graded_profile,
        f_CS_ACAD, f_CS_refined, f_CS_CIRCE,
        F_CIRCE0D, compute_von_mises_stress,
        calculate_E_mag_TF,
        Number_TF_coils,
        f_TF_cross_section,
        f_radial_build_layers,
        _offset_contour,
        f_TBR,
    )
    from D0FUS_BIB.D0FUS_parameterization import (DEFAULT_CONFIG, E_ELEM, BLANKET_CONCEPTS,
                                                  radial_layers_effective, radial_build_feasibility)


# =============================================================================
# Internal utilities
# =============================================================================

def _save_or_show(fig: plt.Figure, save_dir: str | None, fname: str) -> None:
    """
    Either save ``fig`` to ``save_dir/fname.png`` or call ``plt.show()``.

    Parameters
    ----------
    fig      : matplotlib Figure
    save_dir : str or None
        Target directory.  Created automatically if it does not exist.
        Pass ``None`` to display interactively.
    fname    : str
        File name *without* extension (PNG is always used).
    """
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, f"{fname}.png"),
                    dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


# =============================================================================
# 1. Plasma shaping
# =============================================================================

def plot_kappa_scaling(
    A_min: float = 1.5,
    A_max: float = 5.0,
    kappa_manual: float = 1.7,
    ms: float = 0.3,
    save_dir: str | None = None,
) -> None:
    """
    Plot maximum achievable elongation κ_edge and κ_95 as a function of
    aspect ratio A = R₀/a for three empirical scaling laws.

    Produces two side-by-side figures:
      - Left  : κ_edge vs A  (Stambaugh, Freidberg, Wenninger)
      - Right : κ_95   vs A  (derived via f_Kappa_95)

    Parameters
    ----------
    A_min, A_max   : float  Aspect-ratio scan bounds [-].
    kappa_manual   : float  Value used when Option_Kappa='Manual' [-].
    ms             : float  Miller-stability margin parameter [-].
    save_dir       : str or None

    References
    ----------
    Stambaugh et al. (1992); Freidberg (2007); Wenninger et al. (2014).
    """
    A_arr = np.linspace(A_min, A_max, 300)
    styles = [
        ("Stambaugh", "tab:blue"),
        ("Freidberg", "tab:orange"),
        ("Wenninger", "tab:green"),
    ]

    # --- Figure 1a : κ_edge vs A ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    ax = axes[0]
    for label, color in styles:
        ax.plot(A_arr,
                f_Kappa(A_arr, label, κ_manual=kappa_manual, ms=ms),
                color=color, lw=2, label=label)
    ax.set_xlabel(r"$A = R_0/a$", fontsize=12)
    ax.set_ylabel(r"$\kappa_{\rm edge}$", fontsize=12)
    ax.set_title("Maximum achievable κ_edge vs aspect ratio", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- Figure 1b : κ_95 vs A ---
    ax = axes[1]
    for label, color in styles:
        ax.plot(A_arr,
                f_Kappa_95(f_Kappa(A_arr, label, κ_manual=kappa_manual, ms=ms)),
                color=color, lw=2, label=label)
    ax.set_xlabel(r"$A = R_0/a$", fontsize=12)
    ax.set_ylabel(r"$\kappa_{95}$", fontsize=12)
    ax.set_title("Maximum achievable κ_95 vs aspect ratio", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.suptitle("Elongation scaling laws", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save_or_show(fig, save_dir, "kappa_scaling")


def plot_kappa_blend(
    A_min: float = 1.15,
    A_max: float = 5.2,
    kappa_manual: float = 1.7,
    ms: float = 0.3,
    show_machines: bool = True,
    save_dir: str | None = None,
) -> None:
    """
    Plot the blended elongation model against a reference set of tokamaks.

    The blended model (Option_Kappa='Blend') uses Freidberg toward the
    spherical limit and Wenninger toward conventional / high aspect ratio,
    joined by a smooth logistic crossover. The aspect-ratio axis is split into
    three zones (spherical / conventional / high A) and the reference machines
    are marked as built or not yet built. Machine kappa values are nominal /
    best-achieved edge elongations from the literature and are indicative only.

    Complements plot_kappa_scaling (which compares the bare scaling laws).

    Parameters
    ----------
    A_min, A_max   : float  Aspect-ratio scan bounds [-].
    kappa_manual   : float  Passed through to f_Kappa (unused by 'Blend').
    ms             : float  Vertical-stability margin (Wenninger / Blend) [-].
    show_machines  : bool   Overlay the reference machine points.
    save_dir       : str or None

    References
    ----------
    Freidberg et al., J. Plasma Phys. 81, 515810607 (2015);
    Wenninger et al., Nucl. Fusion 55, 063003 (2015).
    Machine parameters from the respective device overview papers.
    """
    # reference machines: (name, A = R0/a, kappa_edge, built, dx, dy)
    machines = [
        ("MAST-U",  1.40, 2.50, True,  -0.03, -0.13),
        ("NSTX-U",  1.50, 2.70, True,   0.06,  0.05),
        ("JET",     2.40, 1.75, True,  -0.03, -0.14),
        ("DIII-D",  2.50, 2.00, True,   0.00,  0.09),
        ("ITER",    3.10, 1.85, False,  0.05, -0.16),
        ("SPARC",   3.25, 1.97, False,  0.07,  0.06),
        ("ASDEX-U", 3.30, 1.80, True,   0.08, -0.14),
        ("KSTAR",   3.60, 2.00, True,   0.07,  0.06),
        ("WEST",    5.00, 1.30, True,  -0.06,  0.09),
    ]

    A_arr = np.linspace(A_min, A_max, 400)
    fig, ax = plt.subplots(figsize=(10, 6.2))

    # --- three aspect-ratio zones ---
    zones = [(1.0, 2.0, "#f1ecfb", "spherical"),
             (2.0, 4.0, "#fbfbfb", "conventional"),
             (4.0, 5.6, "#ebf5f1", "high A")]
    for x0, x1, col, lab in zones:
        ax.axvspan(x0, x1, color=col, zorder=0)
        xc = 0.5 * (max(x0, A_min) + min(x1, A_max))
        ax.text(xc, 0.97, lab, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9.5, color="0.45")

    # --- parent fits (faint context) ---
    kF = f_Kappa(A_arr, "Freidberg", κ_manual=kappa_manual, ms=ms)
    kW = f_Kappa(A_arr, "Wenninger", κ_manual=kappa_manual, ms=ms)
    ax.plot(A_arr, kF, color="#e0913f", lw=1.3, ls="--", alpha=0.55, zorder=2)
    ax.plot(A_arr, kW, color="#5a9e6f", lw=1.3, ls="--", alpha=0.55, zorder=2)
    ax.text(A_min + 0.02, float(kF[0]) + 0.03, "Freidberg",
            color="#c97a2c", fontsize=8, zorder=2)
    ax.text(A_min + 0.02, float(kW[0]) - 0.10, "Wenninger",
            color="#3f7d54", fontsize=8, zorder=2)

    # --- blended model (soft white halo + dark line) ---
    kB = f_Kappa(A_arr, "Blend", κ_manual=kappa_manual, ms=ms)
    ax.plot(A_arr, kB, color="white", lw=5.5, zorder=3, solid_capstyle="round")
    ax.plot(A_arr, kB, color="#1b2a4a", lw=2.8, zorder=4,
            solid_capstyle="round", label="Blended model")

    # --- reference machines: built vs not yet built ---
    if show_machines:
        for name, A_m, k_m, built, dx, dy in machines:
            if built:
                ax.scatter(A_m, k_m, s=78, marker="o", color="#2a9d8f",
                           edgecolor="white", linewidth=0.8, zorder=6,
                           label="Built")
            else:
                ax.scatter(A_m, k_m, s=92, marker="o", facecolor="white",
                           edgecolor="#e76f51", linewidth=2.0, zorder=6,
                           label="Not yet built")
            ax.annotate(name, (A_m + dx, k_m + dy), fontsize=8, color="0.2",
                        fontweight="bold", zorder=7)

    # --- cosmetics ---
    ax.set_xlabel(r"Aspect ratio  $A = R_0/a$", fontsize=12)
    ax.set_ylabel(r"Maximum edge elongation  $\kappa_{\rm edge}$", fontsize=12)
    ax.set_title("Blended elongation model vs tokamaks",
                 fontsize=12.5, fontweight="bold")
    ax.set_xlim(A_min, A_max)
    ax.set_ylim(1.2, 3.0)
    ax.grid(True, alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # de-duplicated, minimal legend
    h, l = ax.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    ax.legend(uniq.values(), uniq.keys(), loc="lower left", fontsize=9,
              frameon=True, framealpha=0.9)

    plt.tight_layout()
    _save_or_show(fig, save_dir, "kappa_blend")


# Boundary triangularity of the reference machines, checked in the primary
# source. Every entry is a SEPARATRIX value: the 95 % triangularity is
# smaller by roughly a factor 1.5 and mixing the two is what broke an earlier
# version of this figure. (name, A = R0/a, delta, dx, dy, ha) with dx, dy, ha
# the label placement.
#
#   ITER      6.2/2.0   0.48   Progress in the ITER Physics Basis, Ch. 1,
#                              Table 2 p. S3: "Plasma triangularity (95% flux
#                              surface/separatrix) 0.33/0.48".
#   SPARC     1.85/0.57 0.54   Creely et al., JPP 86 (2020) 865860502,
#                              Table 1 "delta_sep 0.54" (delta_95 ~ 0.45).
#   DIII-D    1.66/0.66 0.80   DIII-D Capabilities and Tools v5, Sec. 2.1
#                              p. 4: "triangularity up to 0.8".
#   JET       2.96/1.25 0.50   EFDA EFDC020526, high-triangularity divertor:
#                              "an average triangularity of 0.5".
#   ASDEX-U   1.65/0.50 0.33   Eich et al., NF 61 (2021) 086017, Table 4,
#                              delta_geo 0.16 to 0.33 (upper end taken).
#   KSTAR     1.8/0.5   0.80   Lee et al., IAEA-CN-77/OV7/1, Table I:
#                              "Triangularity, delta_x 0.8".
#   MAST-U    0.7/0.5   0.60   MAST-U overview, IAEA FEC 2025 table:
#                              "Triangularity (delta) 0.6 | -0.3 -> 0.6".
#   STEP      1.8       0.50   Meyer et al., Phil. Trans. R. Soc. A 382
#                              (2024) 20230406, Fig. 1 table "delta/kappa
#                              0.5/3".
#
# Deliberately absent, and why:
#   ARC       Sorbom et al., FED 100 (2015) 378 publishes NO triangularity;
#             the word does not appear and Table 1 has no such row. A 0.33
#             once plotted here was a misreading of the inverse aspect ratio,
#             the paper writing "a similar shaping (epsilon approx 0.33)".
#   NSTX-U    No numeric triangularity in the design papers, only "The plasma
#             triangularity is maintained at a high level" (Gerhardt et al.,
#             NF 52 (2012) 083020). Its aspect ratio is 1.65 to 1.8, not the
#             1.5 of NSTX.
#   EU-DEMO   Only the 95 % value is published, 0.33 (Federici et al., Table 3
#             "Elongation/triangularity (95%) 1.65/0.33"). No boundary value,
#             so nothing to plot on a boundary axis.
_DELTA_MACHINES = [
    ("MAST-U",  1.40, 0.60,  0.00,  0.030, "center"),
    ("STEP",    1.80, 0.50,  0.00, -0.055, "center"),
    ("JET",     2.37, 0.50,  0.00, -0.055, "center"),
    ("DIII-D",  2.52, 0.80,  0.00,  0.030, "center"),
    ("ITER",    3.10, 0.48, -0.07, -0.012, "right"),
    ("SPARC",   3.25, 0.54,  0.07,  0.012, "left"),
    ("ASDEX-U", 3.30, 0.33,  0.07, -0.012, "left"),
    ("KSTAR",   3.60, 0.80,  0.00,  0.030, "center"),
]


def plot_delta_trend(
    A_min: float = 1.15,
    A_max: float = 5.2,
    kappa_manual: float = 1.7,
    ms: float = 0.3,
    show_machines: bool = True,
    save_dir: str | None = None,
) -> None:
    """
    Plot the triangularity estimate delta = 0.6 (kappa(A) - 1) against the
    boundary triangularity of the reference machines.

    The relation is the TREND closure used by D0FUS to derive delta from the
    elongation. It is composed here with the four kappa(A) options, so the
    colour code matches plot_kappa_blend, and it is a BOUNDARY relation: the
    machine anchors of the elongation figure are edge elongations, so the
    machine anchors here must be separatrix triangularities. Every point is,
    and machines that publish only a 95 % value are left out rather than
    converted, since a conversion would import the 1.5 factor of the ITER
    guideline into what is meant to be a comparison against published data.

    Parameters
    ----------
    A_min, A_max  : float  Aspect-ratio scan bounds [-].
    kappa_manual  : float  Passed through to f_Kappa (unused by the fits).
    ms            : float  Vertical-stability margin (Wenninger / Blend) [-].
    show_machines : bool   Overlay the reference machine points.
    save_dir      : str or None

    References
    ----------
    Hartmann, TREND systems-code framework - the delta = 0.6 (kappa - 1)
        closure.
    Stambaugh et al., Nucl. Fusion 32, 1642 (1992);
    Freidberg et al., J. Plasma Phys. 81, 515810607 (2015);
    Wenninger et al., Nucl. Fusion 55, 063003 (2015).
    Machine values: see the provenance table above this function.
    """
    colours = {"Stambaugh": "#e08a3c", "Freidberg": "#4a8ec2",
               "Wenninger": "#4fa06a", "Blend": "#16233f"}

    A_arr = np.linspace(A_min, A_max, 600)
    fig, ax = plt.subplots(figsize=(7.8, 7.8))

    for name in ("Stambaugh", "Freidberg", "Wenninger", "Blend"):
        kappa = f_Kappa(A_arr, name, κ_manual=kappa_manual, ms=ms)
        ax.plot(A_arr, 0.6 * (kappa - 1.0), color=colours[name], lw=2.0,
                zorder=4 if name == "Blend" else 3, label=name)

    if show_machines:
        for name, A_m, d_m, dx, dy, ha in _DELTA_MACHINES:
            ax.plot(A_m, d_m, "o", ms=8, color="0.25", zorder=7)
            va = "bottom" if dy > 0 else ("top" if abs(dy) > 0.03 else "center")
            ax.annotate(name, (A_m + dx, d_m + dy), fontsize=11, color="0.2",
                        fontweight="bold", ha=ha, va=va, zorder=8)

    ax.legend(loc="upper right", fontsize=11.5,
              title=r"$\delta = 0.6\,(\kappa(A) - 1)$",
              title_fontsize=12, framealpha=0.95)
    ax.set_xlabel(r"Aspect ratio  $A = R_0/a$", fontsize=13)
    ax.set_ylabel(r"Boundary triangularity  $\delta$", fontsize=13)
    ax.set_xlim(A_min, A_max)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.30, lw=0.6)
    ax.tick_params(labelsize=11)

    plt.tight_layout()
    _save_or_show(fig, save_dir, "delta_trend")


def plot_shaping_profiles(
    kappa_edge: float = 1.85,
    delta_edge: float = 0.50,
    rho_95: float = 0.95,
    save_dir: str | None = None,
) -> None:
    """
    Plot radial elongation κ(ρ) and triangularity δ(ρ) profiles.

    Both the 'Academic' (constant-κ, δ=0) and the 'Refined PCHIP'
    profiles are shown.  For δ, both positive and negative triangularity
    cases are superimposed.

    Parameters
    ----------
    kappa_edge : float  Edge elongation [-].
    delta_edge : float  Edge triangularity (positive D-shape value) [-].
    rho_95     : float  Normalised flux surface at 95 % of poloidal flux [-].
    save_dir   : str or None

    References
    ----------
    Fritsch & Carlson, SIAM J. Numer. Anal. 17, 238 (1980) — PCHIP scheme.
    Ball & Parra, PPCF 57, 045006 (2015) — κ core penetration.
    """
    rho = np.linspace(1e-4, 1.0, 500)
    kappa_95 = f_Kappa_95(kappa_edge)
    delta_95  = f_Delta_95(delta_edge)
    delta_edge_neg = -delta_edge
    delta_95_neg   = f_Delta_95(delta_edge_neg)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # --- κ(ρ) panel ---
    ax = axes[0]
    ax.axhline(kappa_edge, color="tab:blue", lw=2, ls="-",
               label=f"Academic: κ = κ_edge = {kappa_edge}  (const)")
    ax.plot(rho, kappa_profile(rho, kappa_edge, kappa_95),
            color="tab:red", lw=2,
            label="Refined: flat core at κ₉₅, edge rise (PCHIP)")
    ax.axvline(rho_95,   color="gray", lw=1, ls="--", alpha=0.7)
    ax.axhline(kappa_95, color="gray", lw=1, ls="--", alpha=0.7)
    ax.plot(rho_95, kappa_95, "o", color="tab:red", ms=7, zorder=5,
            label=f"κ₉₅ = {kappa_95:.3f}  (ρ₉₅ = {rho_95})")
    ax.set_xlabel(r"$\rho = r/a$", fontsize=12)
    ax.set_ylabel(r"$\kappa(\rho)$", fontsize=12)
    ax.set_title("Elongation profile\n"
                 "κ penetrates efficiently to the core (Ball & Parra 2015)",
                 fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(1.1, kappa_edge * 1.06)

    # --- δ(ρ) panel ---
    ax = axes[1]
    ax.axhline(0, color="tab:blue", lw=2, ls="-", label="Academic: δ = 0")
    ax.plot(rho, delta_profile(rho, delta_edge, delta_95),
            color="tab:red", lw=2,
            label=f"Refined PCHIP: δ_edge = +{delta_edge} (D-shape)")
    ax.plot(rho, delta_profile(rho, delta_edge_neg, delta_95_neg),
            color="tab:purple", lw=2,
            label=f"Refined PCHIP: δ_edge = {delta_edge_neg} (neg. triang.)")
    ax.axvline(rho_95,   color="gray",       lw=1, ls="--", alpha=0.7)
    ax.axhline(delta_95, color="tab:red",    lw=1, ls="--", alpha=0.6)
    ax.plot(rho_95, delta_95, "o", color="tab:red", ms=7, zorder=5,
            label=f"δ₉₅ = +{delta_95:.3f}  (ρ₉₅ = {rho_95})")
    ax.axhline(delta_95_neg, color="tab:purple", lw=1, ls="--", alpha=0.6)
    ax.plot(rho_95, delta_95_neg, "o", color="tab:purple", ms=7, zorder=5,
            label=f"δ₉₅ = {delta_95_neg:.3f}  (ρ₉₅ = {rho_95})")
    ax.axhline(0, color="k", lw=0.7, alpha=0.4)
    ax.set_xlabel(r"$\rho = r/a$", fontsize=12)
    ax.set_ylabel(r"$\delta(\rho)$", fontsize=12)
    ax.set_title("Triangularity profile\n"
                 "δ confined to edge layer — positive & negative triangularity",
                 fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(delta_edge_neg * 1.08, delta_edge * 1.08)

    plt.suptitle(
        f"Radial shaping profiles — κ_edge = {kappa_edge}, δ_edge = ±{delta_edge}",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    _save_or_show(fig, save_dir, "shaping_profiles")


def plot_miller_surfaces(
    R0: float = 6.2,
    a: float = 2.0,
    kappa_edge: float = 1.85,
    delta_edge: float = 0.50,
    n_levels: int = 10,
    save_dir: str | None = None,
) -> None:
    """
    Plot Miller flux surfaces for three geometry configurations side by side:
      1. Refined PCHIP — positive triangularity
      2. Academic     — circular (κ const, δ = 0)
      3. Refined PCHIP — negative triangularity

    Parameters
    ----------
    R0, a        : float  Major and minor radii [m].
    kappa_edge   : float  Edge elongation [-].
    delta_edge   : float  Edge triangularity (positive value) [-].
    n_levels     : int    Number of flux surface contours (default 10).
    save_dir     : str or None

    References
    ----------
    Miller et al., Phys. Plasmas 5, 973 (1998).
    """
    kappa_95       = f_Kappa_95(kappa_edge)
    delta_95       = f_Delta_95(delta_edge)
    delta_edge_neg = -delta_edge
    delta_95_neg   = f_Delta_95(delta_edge_neg)

    theta_plot = np.linspace(0, 2 * np.pi, 500)
    rho_levels = np.linspace(0.1, 1.0, n_levels)
    colors_fs  = cm.Blues(np.linspace(0.20, 0.95, n_levels))

    configs = [
        ("refined",
         f"Refined PCHIP — positive δ\n"
         f"(κ₉₅ = {kappa_95:.3f}, δ_edge = +{delta_edge}, δ₉₅ = +{delta_95:.3f})",
         kappa_edge, delta_edge, kappa_95, delta_95),
        ("Academic",
         f"Academic  (κ = {kappa_edge} const, δ = 0)",
         kappa_edge, 0.0, kappa_95, 0.0),
        ("refined",
         f"Refined PCHIP — negative δ\n"
         f"(κ₉₅ = {kappa_95:.3f}, δ_edge = {delta_edge_neg}, δ₉₅ = {delta_95_neg:.3f})",
         kappa_edge, delta_edge_neg, kappa_95, delta_95_neg),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 6), sharey=True)

    for ax, (mode, title, ke, de, k95, d95) in zip(axes, configs):
        for rho_val, col in zip(rho_levels, colors_fs):
            if mode == "Academic":
                R_surf = R0 + rho_val * a * np.cos(theta_plot)
                Z_surf = ke * rho_val * a * np.sin(theta_plot)
            else:
                R_surf, Z_surf = miller_RZ(rho_val, theta_plot,
                                           R0, a, ke, de, k95, d95)
            lw    = 2.2 if np.isclose(rho_val, 1.0) else 0.8
            ls    = "-"  if np.isclose(rho_val, 1.0) else "--"
            label = (f"ρ = {rho_val:.1f}"
                     + (" (LCFS)" if np.isclose(rho_val, 1.0) else ""))
            ax.plot(R_surf, Z_surf, color=col, lw=lw, ls=ls, label=label)

        ax.plot(R0, 0, "k+", markersize=12, markeredgewidth=2,
                label="Magnetic axis")
        ax.set_aspect("equal")
        ax.set_xlabel("R [m]", fontsize=12)
        ax.set_ylabel("Z [m]", fontsize=12)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, loc="upper right", ncol=2)
        ax.grid(True, alpha=0.3)

    plt.suptitle(
        f"Miller flux surfaces — Academic | Refined (+δ) | Refined (−δ)\n"
        f"(R₀ = {R0} m, a = {a} m, κ = {kappa_edge}, |δ| = {delta_edge})",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    _save_or_show(fig, save_dir, "miller_surfaces")


def plot_volume_comparison(
    R0: float = 6.2,
    a: float = 2.0,
    delta_fix: float = 0.50,
    kappa_fix: float = 1.85,
    n_theta: int = 5000,
    save_dir: str | None = None,
) -> None:
    """
    Compare analytical and numerical plasma volume formulas.

    Left panel  : V vs κ  (δ fixed).
    Right panel : V vs δ  (κ fixed, including negative triangularity).

    Models compared:
      * Simple   : V = 2π²R₀a²κ  [Wesson]
      * PROCESS  : [Martin]
      * O(δ)     : First-order Miller expansion [Auclair]
      * O(δ²)    : Second-order Miller expansion [Auclair]
      * Numerical: Full LCFS Miller integration

    Parameters
    ----------
    R0         : float  Major radius [m].
    a          : float  Minor radius [m].
    delta_fix  : float  Fixed δ for the κ scan [-].
    kappa_fix  : float  Fixed κ for the δ scan [-].
    n_theta    : int    Poloidal resolution for numerical integration.
    save_dir   : str or None
    """
    theta_v  = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    dtheta_v = theta_v[1] - theta_v[0]

    def _V_simple(k, _d=None):
        return 2 * np.pi**2 * R0 * a**2 * k

    def _V_process(k, d):
        return 2 * np.pi**2 * R0 * a**2 * k * (
            1 - (1 - 8 / (3 * np.pi)) * d * a / R0)

    def _V_ord1(k, d):
        return 2 * np.pi**2 * R0 * a**2 * k * (1 - (a * d) / (4 * R0))

    def _V_ord2(k, d):
        return 2 * np.pi**2 * R0 * a**2 * k * (
            1 - (a * d) / (4 * R0) - d**2 / 8)

    def _V_num(k, d):
        R_t = R0 + a * np.cos(theta_v + d * np.sin(theta_v))
        Z_t = k * a * np.sin(theta_v)
        return np.pi * np.trapezoid(R_t**2 * np.gradient(Z_t, dtheta_v), theta_v)

    kappa_scan = np.linspace(1.1, 2.2, 40)
    delta_scan = np.linspace(-0.7, 0.7, 60)

    V_s_k = [_V_simple(k)              for k in kappa_scan]
    V_p_k = [_V_process(k, delta_fix)  for k in kappa_scan]
    V_1_k = [_V_ord1(k,   delta_fix)   for k in kappa_scan]
    V_2_k = [_V_ord2(k,   delta_fix)   for k in kappa_scan]
    V_n_k = [_V_num(k,    delta_fix)   for k in kappa_scan]

    V_s_d = [_V_simple(kappa_fix)      for _ in delta_scan]
    V_p_d = [_V_process(kappa_fix, d)  for d in delta_scan]
    V_1_d = [_V_ord1(kappa_fix,   d)   for d in delta_scan]
    V_2_d = [_V_ord2(kappa_fix,   d)   for d in delta_scan]
    V_n_d = [_V_num(kappa_fix,    d)   for d in delta_scan]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, xarr, ysets, xlabel, title in [
        (axes[0], kappa_scan,
         (V_s_k, V_p_k, V_1_k, V_2_k, V_n_k),
         r"$\kappa_{\rm edge}$ [-]",
         f"Plasma volume vs κ  (δ = {delta_fix})"),
        (axes[1], delta_scan,
         (V_s_d, V_p_d, V_1_d, V_2_d, V_n_d),
         r"$\delta_{\rm edge}$ [-]",
         f"Plasma volume vs δ  (κ = {kappa_fix})"),
    ]:
        ax.plot(xarr, ysets[0], "k--", lw=2,   label="Simple [Wesson]")
        ax.plot(xarr, ysets[1], "g-.", lw=2,   label="Process [Martin]")
        ax.plot(xarr, ysets[2], "b-.", lw=2,   label="O(δ)  [Auclair]")
        ax.plot(xarr, ysets[3], "m-",  lw=2,   label="O(δ²) [Auclair]")
        ax.plot(xarr, ysets[4], "ro-", ms=4,   label="Numerical [Miller]")
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel("V  [m³]", fontsize=12)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f"Plasma volume formulas — R₀ = {R0} m, a = {a} m",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save_or_show(fig, save_dir, "volume_comparison")


def plot_first_wall_surface(
    R0: float = 6.2,
    a: float = 2.0,
    delta_fix: float = 0.50,
    kappa_fix: float = 1.85,
    save_dir: str | None = None,
) -> None:
    """
    Compare first-wall surface area from the Academic (Ramanujan ellipse)
    and refined (Miller LCFS numerical) models.

    Left panel  : S vs κ  (δ fixed).
    Right panel : S vs δ  (κ fixed, including negative triangularity).

    Parameters
    ----------
    R0, a      : float  Geometry [m].
    delta_fix  : float  Fixed δ for the κ scan [-].
    kappa_fix  : float  Fixed κ for the δ scan [-].
    save_dir   : str or None

    References
    ----------
    Ramanujan (1914) — ellipse perimeter approximation.
    Miller et al., Phys. Plasmas 5, 973 (1998).
    """
    kappa_scan = np.linspace(1.1, 2.2, 40)
    delta_scan = np.linspace(-0.7, 0.7, 60)

    S_ac_k = [f_first_wall_surface(R0, a, k, delta_fix, "Academic")
              for k in kappa_scan]
    S_d0_k = [f_first_wall_surface(R0, a, k, delta_fix, "refined")
              for k in kappa_scan]
    S_ac_d = [f_first_wall_surface(R0, a, kappa_fix, d, "Academic")
              for d in delta_scan]
    S_d0_d = [f_first_wall_surface(R0, a, kappa_fix, d, "refined")
              for d in delta_scan]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, xarr, S_ac, S_d0, xlabel, title in [
        (axes[0], kappa_scan, S_ac_k, S_d0_k,
         r"$\kappa_{\rm edge}$ [-]",
         f"First wall surface vs κ  (δ = {delta_fix})"),
        (axes[1], delta_scan, S_ac_d, S_d0_d,
         r"$\delta_{\rm edge}$ [-]",
         f"First wall surface vs δ  (κ = {kappa_fix})"),
    ]:
        ax.plot(xarr, S_ac, "b-",  lw=2, label="Academic (Ramanujan ellipse)")
        ax.plot(xarr, S_d0, "r--", lw=2, label="Refined (Miller LCFS)")
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel("S  [m²]", fontsize=12)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=14)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f"First wall surface area — R₀ = {R0} m, a = {a} m",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save_or_show(fig, save_dir, "first_wall_surface")


# =============================================================================
# 2. Kinetic profiles  (n, T, p)
# =============================================================================

def plot_nT_profiles(
    rho_n: int = 500,
    save_dir: str | None = None,
) -> None:
    """
    Plot normalised radial density n̂(ρ), temperature T̂(ρ), and pressure
    p̂(ρ) = n̂·T̂ profiles for three plasma confinement modes:
      * L-mode     : parabolic profiles
      * H-mode     : with H-mode pedestal
      * Advanced   : highly peaked profiles with deep pedestal

    Parameters
    ----------
    rho_n    : int  Number of radial grid points.
    save_dir : str or None

    References
    ----------
    ITER Physics Basis, Nucl. Fusion 39, 2175 (1999).
    """
    # Confinement mode definitions — (nu_n, nu_T, rho_ped, n_ped_frac, T_ped_frac)
    MODES = {
        "L-mode": {
            "nu_n": 0.5, "nu_T": 1.75, "rho_ped": 1.00,
            "n_ped_frac": 0.00, "T_ped_frac": 0.00,
            "color": "#2166ac", "ls": "-",
        },
        "H-mode": {
            "nu_n": 1.0, "nu_T": 1.45, "rho_ped": 0.94,
            "n_ped_frac": 0.80, "T_ped_frac": 0.40,
            "color": "#d6604d", "ls": "-",
        },
        "Advanced": {
            "nu_n": 1.5, "nu_T": 2.00, "rho_ped": 0.96,
            "n_ped_frac": 0.95, "T_ped_frac": 0.55,
            "color": "#4dac26", "ls": "-",
        },
    }
    rho = np.linspace(0.0, 1.0, rho_n)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for label, p in MODES.items():
        n_hat = f_nprof(1.0, p["nu_n"], rho, p["rho_ped"], p["n_ped_frac"])
        T_hat = f_Tprof(1.0, p["nu_T"], rho, p["rho_ped"], p["T_ped_frac"])
        p_hat = n_hat * T_hat           # Normalised pressure shape
        axes[0].plot(rho, n_hat, color=p["color"], ls=p["ls"], lw=2, label=label)
        axes[1].plot(rho, T_hat, color=p["color"], ls=p["ls"], lw=2, label=label)
        axes[2].plot(rho, p_hat, color=p["color"], ls=p["ls"], lw=2, label=label)

    for ax, sym, xbar in zip(
        axes,
        [r"$\hat{n} = n(\rho)\,/\,\bar{n}$",
         r"$\hat{T} = T(\rho)\,/\,\bar{T}$",
         r"$\hat{p} = \hat{n}\,\hat{T}$"],
        [r"$\bar{n}$", r"$\bar{T}$", r"$\bar{p}$"],
    ):
        ax.axhline(1.0, color="gray", lw=0.9, ls=":", alpha=0.6,
                   label=f"Volume average = {xbar}")
        ax.set_xlabel(r"$\rho_V = \sqrt{V/V_{tot}}$", fontsize=16)
        ax.set_ylabel(sym, fontsize=16)
        ax.tick_params(labelsize=13)
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=14)
        ax.grid(True, alpha=0.3)

    axes[0].set_title("Density profile  n̂(ρ)", fontsize=15)
    axes[1].set_title("Temperature profile  T̂(ρ)", fontsize=15)
    axes[2].set_title("Pressure profile  p̂(ρ)", fontsize=15)

    # Suptitle removed for the thesis rendering, the caption carries it
    plt.tight_layout()
    _save_or_show(fig, save_dir, "nTp_profiles")


def plot_density_line_vol(
    nbar_vol: float = 1.01,
    nu_max: float = 1.0,
    save_dir: str | None = None,
) -> None:
    """
    Plot the relative difference between line-averaged and volume-averaged
    electron density as a function of the density peaking exponent ν_n.

    The correction (n̄_line / n̄_vol − 1) is always positive for peaked
    profiles because the chord integral does not down-weight the dense core.

    Parameters
    ----------
    nbar_vol : float  Reference volume-averaged density [10²⁰ m⁻³].
    nu_max   : float  Maximum peaking exponent for the scan [-].
    save_dir : str or None

    References
    ----------
    ITER Physics Design Guidelines (1989) — line-average definition.
    Greenwald, PPCF 44, R27 (2002).
    """
    nu_arr  = np.linspace(0.0, nu_max, 200)
    err_arr = np.array([
        f_nbar_line(nbar_vol, nu) / nbar_vol - 1.0
        for nu in nu_arr
    ]) * 100.0  # [%]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(nu_arr, err_arr, "k-", lw=2)
    ax.fill_between(nu_arr, 0.0, err_arr, alpha=0.15, color="tab:red")
    ax.set_xlabel(r"$\nu_n$", fontsize=12)
    ax.set_ylabel(r"$(n_{\rm line} / n_{\rm vol} - 1)$   [%]", fontsize=12)
    ax.set_title("Line vs volume density: relative difference", fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save_or_show(fig, save_dir, "density_line_vol")


# =============================================================================
# 3. Nuclear / radiation physics
# =============================================================================

def plot_DT_reactivity(
    T_min_keV: float = 1.0,
    T_max_keV: float = 100.0,
    n_points: int = 600,
    T_op_min: float = 10.0,
    T_op_max: float = 25.0,
    save_dir: str | None = None,
) -> None:
    """
    Plot the D-T Maxwellian reactivity ⟨σv⟩(T) used by D0FUS, together with
    the pressure-limited fusion power density metric ⟨σv⟩/T².

    Left panel:
        ⟨σv⟩(T) computed from the Bosch & Hale (1992) parameterisation,
        with the power plant operating window [T_op_min, T_op_max] shaded
        and the reactivity maximum marked.

    Right panel:
        Pressure-limited figure of merit ⟨σv⟩/T² (arbitrary units).
        At fixed plasma pressure p = nT, the fuel ion density scales as
        n ∝ 1/T, so the volumetric fusion power density p_fus ∝ n² ⟨σv⟩
        is proportional to ⟨σv⟩/T². This identifies the optimal operating
        temperature for a β-limited tokamak near 14 keV.

    Parameters
    ----------
    T_min_keV, T_max_keV : float  Ion temperature scan range [keV].
    n_points             : int    Number of temperature grid points.
    T_op_min, T_op_max   : float  Power plant operating window bounds [keV].
    save_dir             : str or None

    References
    ----------
    Bosch & Hale, Nucl. Fusion 32, 611 (1992) — DT reactivity fit (Table IV).
    Freidberg, Plasma Physics and Fusion Energy (2007) — pressure-limited optimum.
    """
    # Grille de temperature logarithmique, pour que le panneau gauche puisse
    # etre trace en log-log sans sous-resoudre la premiere decade (YS023).
    T_arr  = np.geomspace(T_min_keV, T_max_keV, n_points)
    sv_arr = f_sigmav(T_arr)

    # Reactivity maximum.
    # Grid-independent: coarse argmax, then a dense local rescan between the
    # two neighbouring nodes. A plain argmax on the plotted grid returns
    # 65.9 to 66.8 keV depending on n_points, which would make the value
    # printed in the legend non-reproducible (review point YS023).
    def _refine_max(x, y, f):
        k = int(np.argmax(y))
        lo, hi = x[max(k - 1, 0)], x[min(k + 1, len(x) - 1)]
        xs = np.linspace(lo, hi, 20001)
        ys = f(xs)
        j = int(np.argmax(ys))
        return xs[j], ys[j]

    T_peak, sv_peak = _refine_max(T_arr, sv_arr, f_sigmav)

    # Pressure-limited metric ⟨σv⟩/T² (units arbitrary, normalised below)
    metric           = sv_arr / T_arr**2
    T_opt, m_opt = _refine_max(T_arr, metric, lambda t: f_sigmav(t) / t**2)

    # --- Figure ------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left panel: reactivity curve in log-log coordinates.
    # YS023: sur un axe de temperature lineaire la courbe se lit comme un
    # plateau au-dela de ~30 keV et le maximum est introuvable. Le log-log
    # comprime la montee rapide et rend le retournement explicite.
    ax = axes[0]
    ax.loglog(T_arr, sv_arr, color="tab:red", lw=2.0,
                label="Bosch & Hale (1992)")
    ax.axvspan(T_op_min, T_op_max, color="goldenrod", alpha=0.20,
               label=f"Operating window\n{T_op_min:.0f}–{T_op_max:.0f} keV")
    ax.axvline(T_peak, color="k", lw=1.0, ls="--",
               label=f"peak: T = {T_peak:.1f} keV")
    ax.plot([T_peak], [sv_peak], marker="o", ms=5, color="k", zorder=5)
    ax.set_xlabel(r"Ion temperature $T$  [keV]", fontsize=11)
    ax.set_ylabel(r"$\langle\sigma v\rangle_{DT}$  [m$^3$ s$^{-1}$]", fontsize=11)
    ax.set_title("D-T Maxwellian reactivity", fontsize=11)
    ax.set_xlim(T_min_keV, T_max_keV)
    # Bornes tirees des donnees plutot que codees en dur, pour que la courbe
    # reste entiere dans le cadre quelle que soit la plage de balayage.
    ax.set_ylim(0.5 * sv_arr.min(), 3.0 * sv_peak)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=9, loc="lower right")

    # Right panel: pressure-limited figure of merit
    ax = axes[1]
    ax.plot(T_arr, metric / m_opt, color="tab:blue", lw=2.0,
            label=r"$\langle\sigma v\rangle / T^2$  (normalised)")
    ax.axvspan(T_op_min, T_op_max, color="goldenrod", alpha=0.20,
               label=f"Operating window\n{T_op_min:.0f}–{T_op_max:.0f} keV")
    ax.axvline(T_opt, color="k", lw=1.0, ls="--",
               label=f"optimum: T = {T_opt:.1f} keV")
    ax.set_xlabel(r"Ion temperature $T$  [keV]", fontsize=11)
    ax.set_ylabel(r"$\langle\sigma v\rangle / T^2$  [normalised]", fontsize=11)
    ax.set_title(r"Pressure-limited fusion power figure of merit", fontsize=11)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 1.08)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, loc="lower right")

    plt.suptitle("Fusion reactivity and operating temperature window",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save_or_show(fig, save_dir, "DT_reactivity")


def plot_Lz_cooling(
    Te_min_keV: float = 0.05,
    Te_max_keV: float = 100.0,
    n_points: int = 500,
    save_dir: str | None = None,
) -> None:
    """
    Plot the coronal radiative cooling coefficient L_z(T_e) for the main
    impurity species of interest in tokamak plasmas, as returned by get_Lz
    (the values used by the physics chain).

    The three plasma zones (edge, pedestal, core) are highlighted with a
    colour band in the background.

    Parameters
    ----------
    Te_min_keV, Te_max_keV : float  Electron temperature scan range [keV].
    n_points               : int    Number of temperature grid points.
    save_dir               : str or None

    References
    ----------
    Mavrin (2018); ADAS database; coronal equilibrium assumption.
    """
    Te_arr  = np.logspace(np.log10(Te_min_keV), np.log10(Te_max_keV), n_points)
    species = [
        ("W",  "W  (Z=74)",  "tab:red"),
        ("Kr", "Kr (Z=36)",  "tab:brown"),
        ("Ar", "Ar (Z=18)",  "tab:purple"),
        ("Ne", "Ne (Z=10)",  "tab:cyan"),
        ("N",  "N  (Z=7)",   "tab:green"),
        ("C",  "C  (Z=6)",   "tab:olive"),
    ]

    # Square AXES BOX (thesis request): equal rendered width and height of
    # the axes themselves, not just the canvas; title removed, the caption
    # carries it
    fig, ax = plt.subplots(figsize=(7.6, 7.2))
    ax.set_box_aspect(1)

    for imp, label, color in species:
        Lz = np.array([get_Lz(imp, T) for T in Te_arr])
        ax.plot(Te_arr, Lz, color=color, lw=2.0, label=label)

    # Plasma zone shading
    ax.axvspan(0.1, 0.3,   alpha=0.07, color="steelblue")
    ax.axvspan(0.3, 1.0,   alpha=0.07, color="goldenrod")
    ax.axvspan(1.0, 100.0, alpha=0.07, color="tomato")
    
    ax.text(0.17, 2e-31, "Edge",     fontsize=13, color="steelblue", ha="center")
    ax.text(0.55, 2e-31, "Pedestal", fontsize=13, color="goldenrod", ha="center")
    ax.text(10,   2e-31, "Core",     fontsize=13, color="tomato", ha="center")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 50)
    ax.set_ylim(1e-34, 10e-31)
    ax.set_xlabel(r"$T_e$  [keV]", fontsize=15)
    ax.set_ylabel(r"$L_z(T_e)$  [W·m³]", fontsize=15)
    ax.tick_params(labelsize=13)
    ax.legend(fontsize=12, loc="lower right")
    ax.grid(True, which="both", alpha=0.2)

    plt.tight_layout()
    _save_or_show(fig, save_dir, "Lz_cooling")


# Helium ash fraction against C_alpha, tabulated from full D0FUS runs.
# Each entry is (C_alpha, f_He [%]) obtained by rerunning the corresponding
# benchmark deck with C_Alpha substituted and nothing else changed (script
# scan_calpha.py in the analysis notes; 8 s per point). Tabulated with the
# v2.8 ash balance, i.e. the alpha source of the reservoir equation is the
# density-weighted reactivity integral of f_nbar (P_fus / E_fus exactly).
# Before v2.8 the source dropped the n_hat^2 weight and the table read
# 4.29 % at C_alpha = 7.5; the same 4.29 % is now obtained at C_alpha = 5.7,
# which is the new ITER deck calibration (Shimada 2007 projection).
_HE_SCAN_ITER = [(3, 2.132), (4, 2.896), (5, 3.697), (5.7, 4.285),
                 (6, 4.546), (6.5, 4.992), (6.6, 5.084)]
# EU-DEMO 2017 deck, kept for the record but no longer plotted: the range to
# expect for a DEMO-class device is not known with anything like the
# confidence of the ITER projection, so showing it would invite more
# commentary than it is worth. With the v2.8 balance its deck value
# C_alpha = 6.8 returns 8.8 %, against a European baseline that assumes
# 10 % (the pre-v2.8 deck used C_alpha = 10 for the same 8.8 %).
_HE_SCAN_DEMO = [(3, 3.670), (4, 4.947), (5, 6.263), (6, 7.627), (7, 9.053),
                 (8, 10.564), (9, 12.200), (10, 14.038)]
_HE_ITER_LAST_FEASIBLE = 6.6    # beyond this the 500 MW ITER point does not close


def plot_He_fraction(
    iter_scan: list | None = None,
    C_Alpha_ITER: float = 5.7,
    save_dir: str | None = None,
) -> None:
    """
    Plot the equilibrium helium ash fraction of the ITER deck against the
    removal efficiency C_alpha = tau_alpha* / tau_E.

    Only ITER is shown, on purpose. It is the one machine of the set for
    which the expected range is known with reasonable confidence, the 4 to
    6 % projected for the Q = 10 inductive scenario; the corresponding
    systems-code estimate for a DEMO-class device is far more uncertain and
    would need more commentary than it is worth here.

    The curve is NOT an evaluation of the closed-form reservoir balance at a
    reference point: each marker is a complete D0FUS run of the deck, with
    C_alpha substituted and every other input untouched, so the figure is
    consistent with the design point of Chapter 2 by construction. This
    matters, because the standalone formula and the converged run do not
    agree: the former returns 4.6 % helium at C_alpha = 5 for ITER-like
    parameters, the latter 3.7 %, the difference coming from the impurity
    dilution, the pedestal profiles and the flux-surface volume weight.

    C_alpha is not a quantity one reads off a reference design. In PROCESS,
    for instance, the helium fraction is the input and tau_He*/tau_E an
    output, the only input on the ratio being a lower bound whose default is
    5.0 (constraint 62). It is therefore calibrated deck by deck so that the
    predicted ash fraction lands on the projected one: 5.7 for ITER here.

    Past C_alpha ~ 6.6 the deck no longer closes: the dilution is such that
    500 MW cannot be held under the density limit and the solver returns no
    design point. The curve stops there, which is a result in itself.

    Parameters
    ----------
    iter_scan    : list of (C_alpha, f_He [%]) or None
        Scan results. None uses the tabulated D0FUS runs above.
    C_Alpha_ITER : float  Value used by the ITER benchmark deck [-].
    save_dir     : str or None

    References
    ----------
    Shimada et al., Progress in the ITER Physics Basis, Ch. 1,
        Nucl. Fusion 47, S1 (2007) - 4 to 6 % projected for Q = 10.
    Kovari et al., Fus. Eng. Des. 89, 3054 (2014) - PROCESS, where the
        ratio is an output and 5.0 only a default lower bound.
    """
    ITER = _HE_SCAN_ITER if iter_scan is None else iter_scan

    # Square canvas; no annotation touches the curves, everything is carried
    # by an in-figure legend (thesis request): grey band = range projected
    # for ITER, dotted line = calibrated D0FUS default, cross = collapse of
    # the design point (no solution beyond it). The curve itself is plain,
    # markerless.
    fig, ax = plt.subplots(figsize=(7.2, 7.2))

    ax.axhspan(4, 6, color="0.5", alpha=0.14, zorder=0,
               label="range projected for ITER")
    ax.plot([q[0] for q in ITER], [q[1] for q in ITER], "-",
            color="tab:blue", lw=2.2, zorder=4)
    ax.axvline(C_Alpha_ITER, color="tab:blue", lw=1.5, ls=":", zorder=2,
               label="calibrated D0FUS default")
    if _HE_ITER_LAST_FEASIBLE in dict(ITER):
        ax.plot(_HE_ITER_LAST_FEASIBLE, dict(ITER)[_HE_ITER_LAST_FEASIBLE],
                "x", color="tab:blue", ms=14, mew=2.6, zorder=7,
                label="design point collapses")

    ax.set_xlabel(r"Removal efficiency  $C_\alpha = \tau_\alpha^{*} / \tau_E$",
                  fontsize=15)
    ax.set_ylabel(r"Helium ash fraction  $f_\alpha$  [%]", fontsize=15)
    ax.set_xlim(3, 7.2)
    ax.set_ylim(0, 6.6)
    ax.grid(True, alpha=0.28, lw=0.6)
    ax.tick_params(labelsize=13)
    ax.legend(fontsize=13, loc="upper left", framealpha=0.95)

    plt.tight_layout()
    _save_or_show(fig, save_dir, "d0fus_He_fraction")


# =============================================================================
# 4. Superconductor / cable engineering
# =============================================================================

# -----------------------------------------------------------------------------
# NHMFL engineering current density reference data (T = 4.2 K)
# -----------------------------------------------------------------------------
# Source: National High Magnetic Field Laboratory (NHMFL / MagLab) "Engineering
# Current Density Plot", file Je_vs_B-041118a (updated 2021-01-04).  Values are
# whole-strand / whole-tape engineering current density Je [A/mm²] vs applied
# field B [T].  Only the three series directly comparable to the D0FUS strand
# scalings (NbTi, Nb3Sn bronze, REBCO worst-orientation) are kept here.
#
# Per-series provenance:
#   * REBCO B perp tape plane : SuperPower SP26, 50 µm substrate, 7.5%Zr,
#     measured at NHMFL (Braccini, Jaroszynski, Xu) - DOI 10.1088/0953-2048/24/3/035001
#   * Nb3Sn High Sn Bronze    : Miyazaki et al., MT-18 (IEEE TASC 14:2, 2004)
#     DOI 10.1109/TASC.2004.830344
#   * NbTi LHC 4.2 K          : Boutboul et al., MT-19 (IEEE TASC 16:2, 2006)
#     DOI 10.1109/TASC.2006.870777
_NHMFL_JE_REFERENCE = {
    "NbTi": {
        "label": "NbTi LHC strand",
        "B": np.array([0.61, 0.95, 1.34, 1.68, 2.23, 3.18, 4.15, 5.12, 6.10]),
        "Je": np.array([5106.88, 4054.15, 3180.60, 2710.23, 2217.46,
                        1724.69, 1411.11, 1187.12, 918.34]),
    },
    "Nb3Sn": {
        "label": "Nb₃Sn high-Sn bronze",
        "B": np.array([18.00, 19.01, 20.01, 21.01, 22.02, 23.00, 24.00, 25.00]),
        "Je": np.array([166.64, 137.81, 111.10, 84.38, 60.82, 40.08, 19.34, 8.09]),
    },
    "REBCO": {
        "label": "REBCO tape, B⊥ (worst case)",
        "B": np.array([1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
                       10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 18.0,
                       20.0, 22.0, 24.0, 25.0, 26.0, 28.0, 30.0, 31.0]),
        "Je": np.array([3665.00, 2920.00, 2380.00, 1796.15, 1447.69, 1188.46,
                        1034.37,  956.92,  851.83,  780.84,  720.00,  679.44,
                         626.09,  593.24,  563.48,  535.38,  516.52,  469.56,
                         433.08,  406.96,  391.30,  367.69,  360.00,  344.35,
                         328.70,  322.31]),
    },
}


def _overlay_nhmfl_reference(ax, color_map: dict, alpha: float = 0.30) -> None:
    """
    Overlay the NHMFL engineering current density reference (4.2 K) on ``ax``
    as transparent markers connected by a thin line, color-matched per material.

    Parameters
    ----------
    ax        : matplotlib Axes  Target axes (assumed log-y in A/mm²).
    color_map : dict             Mapping {material_key: hex_color} for NbTi,
                                 Nb3Sn, REBCO; the same colours used for the
                                 D0FUS curves so the visual pairing is direct.
    alpha     : float            Transparency for both markers and connecting
                                 line (default 0.30, "background" appearance).
    """
    for key, ref in _NHMFL_JE_REFERENCE.items():
        col = color_map.get(key, "#808080")
        ax.plot(
            ref["B"], ref["Je"],
            linestyle="-", linewidth=1.0,
            marker="o", markersize=4.5,
            color=col, alpha=alpha,
            zorder=1,
        )
    # Single neutral legend handle for the whole NHMFL reference set.
    ax.plot([], [], linestyle="-", linewidth=1.0, marker="o", markersize=4.5,
            color="#555555", alpha=alpha,
            label="NHMFL strand/tape data @ 4.2 K (2011 vintage, ref.)")


def plot_Jc_scaling(
    B_min: float = 0.5,
    B_max: float = 45.0,
    T_op: float = 4.2,
    f_non_Cu_LTS: float = 0.50,
    f_non_Cu_HTS: float = 0.60,
    show_nhmfl_ref: bool = True,
    save_dir: str | None = None,
) -> None:
    """
    Plot strand/tape engineering current density J_eng vs magnetic field for
    the three main superconductor families used in fusion magnets:
      * NbTi   (LTS, ITER TF reference)
      * Nb₃Sn  (LTS, ITER/EU-DEMO TF/CS)
      * REBCO  (HTS, ARC / SPARC)

    When ``show_nhmfl_ref`` is True, the NHMFL/MagLab experimental engineering
    current density data at 4.2 K is overlaid as a transparent background
    reference (color-matched markers + thin line per material).

    Parameters
    ----------
    B_min, B_max   : float  Field scan range [T].
    T_op           : float  Operating temperature [K].
    f_non_Cu_LTS   : float  Non-copper fraction for LTS strands [-].
    f_non_Cu_HTS   : float  Non-copper fraction for HTS tapes [-].
    show_nhmfl_ref : bool   Overlay NHMFL 4.2 K reference data (default True).
    save_dir       : str or None

    References
    ----------
    ITER TF strand specifications; Nijhuis (2008); Fleiter & Ballarino (2014).
    NHMFL/MagLab Engineering Current Density Plot, updated 2021-01-04.
    """
    B_vals  = np.linspace(B_min, B_max, 300)
    J_NbTi  = J_non_Cu_NbTi(B_vals, T_op)  * f_non_Cu_LTS / 1e6   # [A/mm²]
    J_Nb3Sn = J_non_Cu_Nb3Sn(B_vals, T_op, Eps=-0.003) * f_non_Cu_LTS / 1e6
    J_REBCO = J_non_Cu_REBCO(B_vals, T_op, Tet=0) * f_non_Cu_HTS / 1e6

    # Colour palette shared between D0FUS curves and NHMFL reference overlay.
    col_NbTi, col_Nb3Sn, col_REBCO = "#A06AB4", "#E06C75", "#D4B000"

    fig, ax = plt.subplots(figsize=(7, 5))

    # NHMFL background reference (drawn first → lower z-order).
    if show_nhmfl_ref:
        _overlay_nhmfl_reference(
            ax,
            color_map={"NbTi": col_NbTi, "Nb3Sn": col_Nb3Sn, "REBCO": col_REBCO},
            alpha=0.30,
        )

    ax.plot(B_vals, J_NbTi,  lw=2, color=col_NbTi,  label="NbTi strand",  zorder=3)
    ax.plot(B_vals, J_Nb3Sn, lw=2, color=col_Nb3Sn, label="Nb₃Sn strand", zorder=3)
    ax.plot(B_vals, J_REBCO, lw=2, color=col_REBCO, label="REBCO tape",   zorder=3)
    ax.set_xlabel("Magnetic field B [T]", fontsize=12)
    ax.set_ylabel("Strand/Tape current density [A/mm²]", fontsize=12)
    ax.set_title(f"Superconductor Jc scalings @ {T_op} K", fontsize=12)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, B_max)
    ax.set_ylim(10, 1e4)
    ax.set_yscale("log")

    plt.tight_layout()
    _save_or_show(fig, save_dir, "Jc_scaling")


def plot_cable_current_density(
    B_min: float = 4.0,
    B_max: float = 25.0,
    T_op: float = 4.2,
    E_mag: float = 6e9,
    I_cond: float = 45e3,
    V_max: float = 10e3,
    N_sub: float = 6,
    tau_h: float = 0.5,
    f_He_pipe: float = None,
    f_void: float = None,
    f_In_cable: float = None,
    T_hotspot: float = None,
    RRR: float = None,
    cfg=None,
    save_dir: str | None = None,
) -> None:
    """
    Plot worst-case cable current density J_wost vs peak field for NbTi,
    Nb₃Sn, and REBCO conductors under quench protection constraints.

    The operating point is defined by a single-coil energy (E_mag), conductor
    current (I_cond), maximum voltage (V_max), number of subdivisions (N_sub),
    and detection hold time (tau_h).

    Temperature margins (Marge_T_*), strain (Eps), and tape angle (Tet) are
    read from ``cfg`` when provided; hard-coded defaults are used otherwise so
    the function remains callable without a config object.

    Parameters
    ----------
    B_min, B_max  : float  Field scan range [T].
    T_op          : float  Operating temperature [K].
    E_mag         : float  Coil magnetic energy [J].
    I_cond        : float  Conductor current [A].
    V_max         : float  Maximum dump voltage [V].
    N_sub         : float  Number of quench protection subdivisions [-].
    tau_h         : float  Detection + hold time [s].
    f_He_pipe     : float or None  He pipe fraction [-] (from cfg if None).
    f_void        : float or None  Interstitial void fraction [-] (from cfg if None).
    f_In_cable          : float or None  Insulation fraction [-] (from cfg if None).
    T_hotspot     : float or None  Max hotspot temperature [K] (from cfg if None).
    RRR           : float or None  Copper residual resistivity ratio (from cfg if None).
    cfg           : config object  D0FUS global configuration (DEFAULT_CONFIG if None).
    save_dir      : str or None
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG

    # Resolve parameters from cfg with explicit fallbacks
    f_He_pipe     = f_He_pipe     if f_He_pipe is not None else cfg.f_He_pipe
    f_void_user   = f_void        if f_void    is not None else cfg.f_void
    f_In_cable          = f_In_cable          if f_In_cable      is not None else cfg.f_In_cable
    T_hotspot     = T_hotspot     if T_hotspot is not None else cfg.T_hotspot
    RRR           = RRR           if RRR       is not None else cfg.RRR
    Marge_T_He    = cfg.Marge_T_He
    Marge_T_Nb3Sn = cfg.Marge_T_Nb3Sn
    Marge_T_NbTi  = cfg.Marge_T_NbTi
    Marge_T_REBCO = cfg.Marge_T_REBCO
    Eps           = cfg.Eps
    Tet           = cfg.Tet

    # Auto-select f_void per SC type when the user/cfg did not fix it.
    # LTS (NbTi, Nb3Sn): round strands in CICC → ~33% interstitial void.
    # HTS (REBCO):       stacked tapes → no interstitial void.
    _f_void_LTS = f_void_user if f_void_user is not None else 0.33
    _f_void_HTS = f_void_user if f_void_user is not None else 0.00

    B_range = np.linspace(B_min, B_max, 30)
    coil_params_base = dict(
        E_mag=E_mag, I_cond=I_cond, V_max=V_max,
        N_sub=N_sub, tau_h=tau_h,
        f_He_pipe=f_He_pipe, f_In_cable=f_In_cable,
        T_hotspot=T_hotspot, RRR=RRR,
        Marge_T_He=Marge_T_He, Marge_T_Nb3Sn=Marge_T_Nb3Sn,
        Marge_T_NbTi=Marge_T_NbTi, Marge_T_REBCO=Marge_T_REBCO,
        Eps=Eps, Tet=Tet,
    )

    J_NbTi   = []
    J_Nb3Sn  = []
    J_REBCO  = []

    for B in B_range:
        for sc, store, fv in [("NbTi",  J_NbTi,  _f_void_LTS),
                              ("Nb3Sn", J_Nb3Sn, _f_void_LTS),
                              ("REBCO", J_REBCO, _f_void_HTS)]:
            res = calculate_cable_current_density(
                sc_type=sc, B_peak=B, T_op=T_op,
                f_void=fv, **coil_params_base)
            val = res["J_wost"]
            store.append(val / 1e6 if val > 0 else np.nan)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(B_range, J_NbTi,  lw=2, color="#A06AB4", label="NbTi")
    ax.plot(B_range, J_Nb3Sn, lw=2, color="#E06C75", label="Nb₃Sn")
    ax.plot(B_range, J_REBCO, lw=2, color="#D4B000", label="REBCO")
    ax.set_xlabel(r"Peak field $B_{\rm peak}$ [T]", fontsize=12)
    ax.set_ylabel(r"Cable current density $J_{\rm wost}$ [MA/m²]", fontsize=12)
    ax.set_title("Cable current density vs field\n"
                 f"(E = {E_mag/1e9:.1f} GJ, I = {I_cond/1e3:.0f} kA, "
                 f"V = {V_max/1e3:.0f} kV, N = {int(N_sub)})", fontsize=11)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(B_min, B_max)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    _save_or_show(fig, save_dir, "cable_current_density")


# =============================================================================
# 5. Structural mechanics
# =============================================================================

def plot_TF_thickness_vs_field(
    a: float = 2.0,
    b: float = 2.7,
    R0: float = 9.0,
    sigma_TF: float = 867e6,
    J_max_TF: float = 60e6,
    B_max: float = 25.0,
    cfg=None,
    save_dir: str | None = None,
) -> None:
    """
    Plot TF coil total inboard thickness vs peak magnetic field for four
    mechanical models (Academic/refined × Wedging/Bucking).

    An optional MADE benchmark scatter dataset is superimposed on the Wedging
    panel for EU-DEMO verification.

    Parameters
    ----------
    a, b, R0   : float  Minor radius, blanket+shield thickness, major radius [m].
                         Defaults give R_ext = R0 - a - b = 4.3 m (Giannini 2023).
    sigma_TF   : float  Allowable TF coil stress [Pa].
                         Default 867 MPa (SDC-IC Pm+Pb, austenitic steel at 4 K).
    J_max_TF   : float  Current density on the non-steel area [A/m²].
                         Default 60 MA/m². The refined cable model (Maddock
                         adiabatic hotspot) predicts ~40 MA/m² for HTS at
                         20 T,
                         From Giannini 2023 Fig. 20 (FEM-verified
                         design at 20.3 T): 234 conductors × 107 kA over
                         a WP area of 0.67 m² gives J_WP = 38 MA/m²
                         (including steel). Correcting for a typical jacket
                         steel fraction of ~45% yields J_wost ≈ 55-65
                         MA/m², hence the 60 MA/m² default.
    B_max      : float  Upper bound of field scan [T].
    cfg        : config object (DEFAULT_CONFIG if None)
    save_dir   : str or None

    References
    ----------
    Giannini et al. (2023), FED 193, 113659.
        Fig. 19: TF inner-leg total radial build vs B_max (HTS, pancake
        wound, RIS cable, R_i = 4.3 m, σ = 867 MPa, 16 TF coils).
        DOI: 10.1016/j.fusengdes.2023.113659
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG

    B_vals = np.linspace(0, B_max, 50)
    acad_w, acad_b, d0_w, d0_b = [], [], [], []

    for B in B_vals:
        acad_w.append(f_TF_academic(a, b, R0, sigma_TF, J_max_TF, B,
                                    "Wedging", cfg.coef_inboard_tension,
                                    cfg.F_CClamp)[0])
        acad_b.append(f_TF_academic(a, b, R0, sigma_TF, J_max_TF, B,
                                    "Bucking", cfg.coef_inboard_tension,
                                    cfg.F_CClamp)[0])
        # c_BP = 0: MADE total radial build = WP + case vault (no backplate)
        d0_w.append(f_TF_refined(a, b, R0, sigma_TF, J_max_TF, B,
                                "Wedging", 0.5, 1,
                                0.0, cfg.coef_inboard_tension,
                                cfg.F_CClamp)[0])
        d0_b.append(f_TF_refined(a, b, R0, sigma_TF, J_max_TF, B,
                                "Bucking", 1.0, 1,
                                0.0, cfg.coef_inboard_tension,
                                cfg.F_CClamp)[0])

    # MADE benchmark data — Giannini et al. (2023), FED 193, 113659, Fig. 19.
    # Total TF inner-leg radial build vs B_max(TF).
    # HTS pancake wound, RIS cable, R_i = 4.3 m, σ = 867 MPa, 16 TF.
    x_made = np.array([11.25, 13.25, 14.75, 16, 17, 18, 19,
                        19.75, 20.5, 21.25, 22, 22.5])
    y_made = np.array([0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8,
                        2.0, 2.2, 2.4, 2.65, 2.85])

    colors = ["#1f77b4", "#2ca02c"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Wedging panel
    ax = axes[0]
    ax.plot(B_vals, acad_w, color=colors[0], lw=2, label="Academic — Wedging")
    ax.plot(B_vals, d0_w,   color=colors[1], lw=2, label="Refined — Wedging")
    ax.scatter(x_made, y_made, color="k", marker="x", s=80, label="MADE")
    ax.set_xlabel("Peak field B_max [T]", fontsize=12)
    ax.set_ylabel("TF total inboard thickness [m]", fontsize=12)
    ax.set_title("Wedging configuration", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, ls="--", alpha=0.6)

    # Bucking panel
    ax = axes[1]
    ax.plot(B_vals, acad_b, color=colors[0], lw=2, label="Academic — Bucking")
    ax.plot(B_vals, d0_b,   color=colors[1], lw=2, label="Refined — Bucking")
    ax.set_xlabel("Peak field B_max [T]", fontsize=12)
    ax.set_ylabel("TF total inboard thickness [m]", fontsize=12)
    ax.set_title("Bucking configuration", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, ls="--", alpha=0.6)

    plt.suptitle(
        f"TF coil thickness vs peak field\n"
        f"(R_ext = {R0 - a - b:.1f} m, σ = {sigma_TF/1e6:.0f} MPa, "
        f"J = {J_max_TF/1e6:.0f} MA/m²)",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    _save_or_show(fig, save_dir, "TF_thickness_vs_field")


# ── TF winding pack grading figures ──────────────────────────────────

def plot_TF_grading_thickness_vs_field(
    a: float = 3.0,
    b: float = 1.7,
    R0: float = 9.0,
    sigma_TF: float = 660e6,
    J_max_TF: float = 50e6,
    n: float = 6,
    cfg=None,
    save_dir: str | None = None,
) -> None:
    """
    WP thickness vs B_max comparing graded and ungraded designs.

    Parameters
    ----------
    a, b, R0    : float  Geometry [m].
    sigma_TF    : float  Allowable Tresca stress [Pa].
    J_max_TF    : float  Engineering current density (non-steel) [A/m²].
    n           : float  Conductor geometry factor for γ(α, n).
    cfg         : config object (DEFAULT_CONFIG if None).
    save_dir    : str or None.
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG

    B_scan = np.arange(8, 21.5, 0.5)
    c_u = np.full_like(B_scan, np.nan)
    c_g = np.full_like(B_scan, np.nan)

    for i, Bm in enumerate(B_scan):
        ru = Winding_Pack_refined(R0, a, b, sigma_TF, J_max_TF, Bm,
                                0.5, n, grading=False)
        rg = Winding_Pack_refined(R0, a, b, sigma_TF, J_max_TF, Bm,
                                0.5, n, grading=True)
        if np.isfinite(ru[0]):
            c_u[i] = ru[0] * 100
        if np.isfinite(rg[0]):
            c_g[i] = rg[0] * 100

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(B_scan, c_u, 'r-o', ms=3, lw=1.8, label='Ungraded')
    ax.plot(B_scan, c_g, 'b-s', ms=3, lw=1.8, label='Graded')
    ax.set_xlabel('$B_{max}$ (T)')
    ax.set_ylabel('$c_{WP}$ (cm)')
    ax.set_title('Winding pack thickness vs peak field')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim([B_scan[0], B_scan[-1]])
    ax.set_ylim(bottom=0)
    fig.suptitle(
        f'$R_0$={R0}, $a$={a}, $b$={b} m, '
        f'$\\sigma_{{lim}}$={sigma_TF/1e6:.0f} MPa, '
        f'$J_{{max}}$={J_max_TF/1e6:.0f} A/mm², $n$={n}',
        fontsize=9, y=0.01)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    _save_or_show(fig, save_dir, "TF_grading_thickness_vs_field")


def plot_TF_grading_reduction(
    a: float = 3.0,
    b: float = 1.7,
    R0: float = 9.0,
    sigma_TF: float = 660e6,
    J_max_TF: float = 50e6,
    n: float = 6,
    cfg=None,
    save_dir: str | None = None,
) -> None:
    """
    WP thickness reduction (%) from grading vs B_max.
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG

    B_scan = np.arange(8, 21.5, 0.5)
    c_u = np.full_like(B_scan, np.nan)
    c_g = np.full_like(B_scan, np.nan)

    for i, Bm in enumerate(B_scan):
        ru = Winding_Pack_refined(R0, a, b, sigma_TF, J_max_TF, Bm,
                                0.5, n, grading=False)
        rg = Winding_Pack_refined(R0, a, b, sigma_TF, J_max_TF, Bm,
                                0.5, n, grading=True)
        if np.isfinite(ru[0]):
            c_u[i] = ru[0] * 100
        if np.isfinite(rg[0]):
            c_g[i] = rg[0] * 100

    reduction = (1 - c_g / c_u) * 100

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(B_scan, reduction, '-^', ms=4, lw=1.8, color='#2ca02c')
    ax.set_xlabel('$B_{max}$ (T)')
    ax.set_ylabel('Reduction (%)')
    ax.set_title('WP thickness reduction from grading')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([B_scan[0], B_scan[-1]])
    ax.set_ylim(bottom=0)
    fig.suptitle(
        f'$R_0$={R0}, $a$={a}, $b$={b} m, '
        f'$\\sigma_{{lim}}$={sigma_TF/1e6:.0f} MPa, '
        f'$J_{{max}}$={J_max_TF/1e6:.0f} A/mm², $n$={n}',
        fontsize=9, y=0.01)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    _save_or_show(fig, save_dir, "TF_grading_reduction")


def plot_TF_grading_alpha_profile(
    a: float = 3.0,
    b: float = 1.7,
    R0: float = 9.0,
    sigma_TF: float = 660e6,
    J_max_TF: float = 50e6,
    B_max: float = 13.0,
    n: float = 6,
    cfg=None,
    save_dir: str | None = None,
) -> None:
    """
    Conductor fraction α(R) profile for graded vs ungraded at a given B_max.

    Reads the profile stored in _last_graded_profile by _solve_graded_wp.
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG

    # Run graded (populates _last_graded_profile) then ungraded
    rg = Winding_Pack_refined(R0, a, b, sigma_TF, J_max_TF, B_max,
                            0.5, n, grading=True)
    ru = Winding_Pack_refined(R0, a, b, sigma_TF, J_max_TF, B_max,
                            0.5, n, grading=False)

    if not np.isfinite(rg[0]) or not np.isfinite(ru[0]):
        print("[plot_TF_grading_alpha_profile] Infeasible design point.")
        return

    prof = _last_graded_profile
    if not prof:
        print("[plot_TF_grading_alpha_profile] No graded profile available.")
        return

    alpha_unif = 1 - ru[4]
    n_plot = min(len(prof['R']), len(prof['alpha']))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(prof['R'][:n_plot], prof['alpha'][:n_plot], 'b-', lw=2,
            label='Graded $\\alpha(R)$')
    ax.axhline(alpha_unif, color='r', ls='--', lw=1.5,
               label=f'Ungraded $\\alpha$ = {alpha_unif:.3f}')
    ax.set_xlabel('$R$ (m)')
    ax.set_ylabel('$\\alpha$ (conductor fraction)')
    ax.set_title(f'Conductor fraction profile — $B_{{max}}$ = {B_max:.0f} T')
    ax.legend()
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)
    fig.suptitle(
        f'$R_0$={R0}, $a$={a}, $b$={b} m, '
        f'$\\sigma_{{lim}}$={sigma_TF/1e6:.0f} MPa, '
        f'$J_{{max}}$={J_max_TF/1e6:.0f} A/mm², $n$={n}',
        fontsize=9, y=0.01)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    _save_or_show(fig, save_dir, "TF_grading_alpha_profile")


def plot_CS_thickness_vs_flux(
    a_cs: float = 3.0,
    b_cs: float = 1.2,
    c_cs: float = 2.0,
    R0_cs: float = 9.0,
    B_TF: float = 13.0,
    B_max_CS: float = 50.0,
    sigma_CS: float = 600e6,
    sigma_fatigue: float = 300e6,
    J_wost_CS: float = 85e6,
    T_He: float = 4.75,
    kappa_cs: float = 1.7,
    N_sub: int = 6,
    tau_h: float = 5.0,
    psi_max: float = 500.0,
    n_psi: int = 80,
    cfg=None,
    save_dir: str | None = None,
) -> None:
    """
    Plot CS coil winding-pack thickness and peak field vs volt-second budget
    for three mechanical models (Academic, refined, CIRCE) and three
    configuration types (Wedging, Bucking, Plug).

    For the Wedging configuration, a MADE benchmark scatter dataset
    (Sarasola et al. 2020, Fig. 2, HTS UCD at σ_h = 300 MPa) is overlaid
    on the thickness panel.

    Default parameters reproduce the Sarasola 2020 benchmark geometry
    (EU-DEMO baseline 2018, R_o = 2.7 m, H = 17.92 m):

      Geometry: a_cs=3 m, b_cs=1.2 m, c_cs=2 m, R0=9 m, Gap=0.1 m
        → R_CS_ext = 9 - 3 - 1.2 - 2 - 0.1 = 2.7 m

      Stress:  σ_CS = 600 MPa static allowable. In wedging, where the CS cycles
        in tension, the fatigue-limited stress σ_h = 300 MPa of the source
        (316LN, 40 000 cycles) replaces it on the Tresca stress, as the
        knockdown of release 3.3.4 did. It is not passed as the hoop cap
        sigma_fat of the crack-growth model: the D0FUS bore hoop stress lies
        well below the MADE conduit hoop stress at the same geometry, and that
        cap would give CS about half as thick as MADE.

      J_wost = 85 MA/m², derived from Sarasola 2020 Sec. II-B:
        j_Cu   = 120 A/mm² = 120 MA/m²
        f_void = 0.10                     (Just He pipe)
        f_In_cable = 0.10                       (Insulation)
        f_Cu/NonCu = 0.85 ?               (Pit Viper like)
        → J_wost = j_Cu × f_void × f_In_cable × f_Cu = 85 MA/m²

      H_CS = 17.92 m imposed (baseline 2018 allocation, Sec. II-A), together
        with f_swing_usable = 1.0, on a local copy of cfg.

    Parameters
    ----------
    a_cs, b_cs, c_cs : float  Plasma minor radius, inboard build, TF thickness [m].
    R0_cs            : float  Major radius [m].
    B_TF, B_max_CS   : float  TF peak field and CS maximum allowable field [T].
    sigma_CS         : float  CS static allowable [Pa].
    sigma_fatigue    : float  Fatigue-limited stress of the source designs [Pa],
                              applied to the Tresca stress in wedging.
    J_wost_CS        : float  CS cable-space current density [A/m²].
    T_He             : float  Helium operating temperature [K].
    kappa_cs         : float  Plasma elongation [-].
    N_sub, tau_h     : int, float  Quench protection subdivisions and hold time.
    psi_max, n_psi   : float, int  Volt-second scan ceiling [Wb] and resolution.
    cfg              : config object (DEFAULT_CONFIG if None).
    save_dir         : str or None

    References
    ----------
    Sarasola et al., IEEE Trans. Appl. Supercond. 30(4), 4200705 (2020)
      — Fig. 2: HTS UCD flux vs R_i at R_o = 2.7 m; MADE reference data.
    Sarasola et al., IEEE Trans. Appl. Supercond. 33(5), 4201205 (2023)
      — EU-DEMO CS parametric studies (extended analysis).
    """
    # Benchmark settings, applied to a local copy (dataclasses.replace) so
    # that the caller's configuration, DEFAULT_CONFIG by default, is left
    # untouched:
    #   H_CS = 17.92 m       EU-DEMO baseline 2018 CS allocation
    #                        (Sarasola 2020, Sec. II-A).
    #   f_swing_usable = 1.0 no control reserve. The MADE reference data of
    #                        Sarasola et al. are the CS hardware output at full
    #                        bipolar swing: the curve is parameterised on the
    #                        total volt-second capacity of the coil, not on the
    #                        plasma inductive demand.
    cfg = replace(DEFAULT_CONFIG if cfg is None else cfg,
                  H_CS=17.92, f_swing_usable=1.0)

    # MADE reference data — Sarasola et al. (2020), IEEE TAS 30(4), Fig. 2
    # HTS uniform-current-density CS, R_o = 2.7 m, σ_h ≈ 300 MPa curve.
    # Sarasola publishes the premagnetization flux ψ_premag (one direction,
    # 0 → +I_max). D0FUS uses the full bipolar swing convention
    # (Eq. Flux_CS_eq, factor 2π/3), so the abscissa values are scaled
    # by ×2 to obtain the equivalent full-bipolar hardware capacity.
    made_thickness = np.array([1.3, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
    made_flux      = np.array([209, 209, 208, 205, 200, 192, 185, 177, 161]) * 2

    psi_values  = np.linspace(0, psi_max, n_psi)
    mech_confs  = ["Wedging", "Bucking", "Plug"]
    model_funcs = {"Academic": f_CS_ACAD, "refined": f_CS_refined, "CIRCE": f_CS_CIRCE}
    colors      = {"Academic": "blue", "refined": "green", "CIRCE": "red"}

    # Storage: results[model][config] = {"thickness": [], "B": []}
    results = {m: {c: {"thickness": [], "B": []} for c in mech_confs}
               for m in model_funcs}

    for psi in psi_values:
        for conf in mech_confs:
            # Bucking and plug keep the static allowable: their CS stays in
            # hoop compression on this scan
            sigma_conf = min(sigma_CS, sigma_fatigue) if conf == "Wedging" else sigma_CS
            for model, func in model_funcs.items():
                res = func(0, 0, psi, 0,
                           a_cs, b_cs, c_cs, R0_cs,
                           B_TF, B_max_CS, sigma_conf,
                           "Manual", J_wost_CS, T_He,
                           conf, kappa_cs, N_sub, tau_h, cfg)
                th = float(np.real(res[0])) if np.isfinite(np.real(res[0])) else np.nan
                Bc = float(np.real(res[5])) if np.isfinite(np.real(res[5])) else np.nan
                results[model][conf]["thickness"].append(th)
                results[model][conf]["B"].append(Bc)

    # One figure per configuration, two panels each (thickness + field)
    for conf in mech_confs:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        for quantity, ax, ylabel in [
            ("thickness", axes[0], "CS winding-pack thickness [m]"),
            ("B",         axes[1], "Peak field B_CS [T]"),
        ]:
            for model in model_funcs:
                ax.plot(psi_values, results[model][conf][quantity],
                        color=colors[model], lw=2, label=model)

            # MADE cross-check: Wedging thickness panel only
            if conf == "Wedging" and quantity == "thickness":
                ax.scatter(made_flux, made_thickness,
                           color="black", marker="x", s=60, zorder=5,
                           label="MADE (Sarasola 2020)")

            ax.set_xlabel(r"$\Psi_{\rm plateau}$ [Wb]", fontsize=12)
            ax.set_ylabel(ylabel, fontsize=12)
            ax.set_title(f"{conf} — {ylabel.split('[')[0].strip()}", fontsize=11)
            ax.grid(True, ls="--", alpha=0.6)
            ax.legend(fontsize=14)

        plt.suptitle(
            f"CS coil sizing — {conf} configuration\n"
            f"(R₀ = {R0_cs} m, H = 17.92 m, "
            f"σ_eff = {min(sigma_CS, sigma_fatigue)/1e6 if conf == 'Wedging' else sigma_CS/1e6:.0f} MPa, "
            f"J_wost = {J_wost_CS/1e6:.0f} MA/m²)",
            fontsize=12, fontweight="bold"
        )
        plt.tight_layout()
        _save_or_show(fig, save_dir, f"CS_thickness_{conf.lower()}")


# =============================================================================
# 6. Resistivity models
# =============================================================================

def plot_resistivity_models(
    ne: float = 1.0e20,
    Z_eff: float = 1.7,
    R0: float = 6.2,
    a: float = 2.0,
    q: float = 2.0,
    T_min: float = 1.0,
    T_max: float = 25.0,
    save_dir: str | None = None,
) -> None:
    """
    Plot plasma resistivity η vs electron temperature for four models:
      0. Old Wesson approximation
      1. Spitzer (classical)
      2. Sauter (neoclassical, 1999)
      3. Redl  (neoclassical, 2021)

    Parameters
    ----------
    ne     : float  Electron density [m⁻³].
    Z_eff  : float  Effective ion charge [-].
    R0, a  : float  Major and minor radii [m].
    q      : float  Safety factor (used for neoclassical corrections) [-].
    T_min, T_max : float  Temperature scan range [keV].
    save_dir     : str or None

    References
    ----------
    Spitzer & Härm, Phys. Rev. 89, 977 (1953).
    Sauter et al., Phys. Plasmas 6, 2834 (1999).
    Redl et al., Phys. Plasmas 28, 022502 (2021).
    """
    epsilon = a / R0
    T_arr   = np.linspace(T_min, T_max, 100)

    eta0 = np.array([eta_old(T, ne, Z_eff)                        for T in T_arr])
    eta1 = np.array([eta_spitzer(T, ne, Z_eff)                    for T in T_arr])
    eta2 = np.array([eta_sauter(T, ne, Z_eff, epsilon, q, R0)     for T in T_arr])
    eta3 = np.array([eta_redl(T,   ne, Z_eff, epsilon, q, R0)     for T in T_arr])

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.semilogy(T_arr, eta0, "g--", lw=2, label="0. Old (Wesson)")
    ax.semilogy(T_arr, eta1, "k",   lw=2, label="1. Spitzer")
    ax.semilogy(T_arr, eta2, "b",   lw=2, label="2. Sauter (1999)")
    ax.semilogy(T_arr, eta3, "r",   lw=2, label="3. Redl (2021)")
    ax.set_xlabel("Temperature [keV]", fontsize=12)
    ax.set_ylabel(r"Resistivity $\eta$ [$\Omega \cdot$m]", fontsize=12)
    ax.set_title("Neoclassical resistivity vs temperature\n"
                 f"(nₑ = {ne:.1e} m⁻³, Z_eff = {Z_eff}, ε = {epsilon:.2f})",
                 fontsize=11)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3, which="both")
    ax.set_xlim(T_min, T_max)

    plt.tight_layout()
    _save_or_show(fig, save_dir, "resistivity_models")


# =============================================================================
# 7. Run-output profiles  (Bloc A — requires a D0FUS run dict)
# =============================================================================
#
# Run-dict expected keys
# -----------------------
# Geometry
#   R0, a            : float   Major / minor radii [m]
#   kappa_edge       : float   Edge elongation κ_LCFS [-]
#   delta_edge       : float   Edge triangularity δ_LCFS [-]
#   kappa_95         : float   κ at the 95 % flux surface (derived if absent)
#   delta_95         : float   δ at the 95 % flux surface (derived if absent)
#   Vprime_data      : tuple or None   Precomputed (ρ, V', V) from precompute_Vprime
# Plasma state
#   B0, Ip           : float   On-axis field [T], plasma current [MA]
#   nbar, Tbar       : float   Volume-averaged density [10²⁰ m⁻³] and temperature [keV]
#   nu_n, nu_T       : float   Density / temperature peaking exponents [-]
#   rho_ped          : float   Normalised pedestal radius (1.0 = no pedestal)
#   n_ped_frac       : float   n_ped / nbar [-]
#   T_ped_frac       : float   T_ped / Tbar [-]
#   tau_i_e          : float   T_i / T_e ratio [-] (pressure closure, default 1)
#   n_ion_frac       : float   n_i / n_e from quasi-neutrality [-] (default 1)
#   q95              : float   Safety factor at ρ₉₅ [-]
#   Z_eff            : float   Effective ion charge [-]
# Impurities (optional, absent or empty: no line radiation plotted)
#   impurities       : dict    {species: n_imp / n_e [-]}, every seeded species
# =============================================================================


# --- Internal helpers for run-profile functions ----------------------------

def _resolve_geometry(run: dict) -> tuple:
    """
    Extract and complete geometry parameters from run dict.

    Derives kappa_95 and delta_95 via ITER 1989 scaling if not provided.

    Returns
    -------
    R0, a, kappa_edge, delta_edge, kappa_95, delta_95 : float
    Vprime_data : tuple or None
    """
    R0          = float(run["R0"])
    a           = float(run["a"])
    kappa_edge  = float(run["kappa_edge"])
    delta_edge  = float(run["delta_edge"])
    kappa_95    = float(run.get("kappa_95", f_Kappa_95(kappa_edge)))
    delta_95    = float(run.get("delta_95", f_Delta_95(delta_edge)))
    Vprime_data = run.get("Vprime_data", None)
    return R0, a, kappa_edge, delta_edge, kappa_95, delta_95, Vprime_data


def _resolve_kinetics(run: dict) -> tuple:
    """
    Extract kinetic parameters from run dict with safe defaults.

    Returns
    -------
    nbar, Tbar, nu_n, nu_T, rho_ped, n_ped_frac, T_ped_frac : float
    """
    return (
        float(run["nbar"]),
        float(run["Tbar"]),
        float(run.get("nu_n",       1.0)),
        float(run.get("nu_T",       1.0)),
        float(run.get("rho_ped",    1.0)),
        float(run.get("n_ped_frac", 0.0)),
        float(run.get("T_ped_frac", 0.0)),
    )


def _radiation_emissivity(
    rho: np.ndarray,
    nbar: float,
    Tbar: float,
    nu_n: float,
    nu_T: float,
    rho_ped: float,
    n_ped_frac: float,
    T_ped_frac: float,
    impurities: dict,
    Vprime_data: tuple | None = None,
) -> dict:
    """
    Compute local volumetric radiation emissivity profiles.

    Channels returned:
      ``P_brem``  : Bremsstrahlung shape ∝ n² √T  (peak-normalised)
      ``P_sync``  : Synchrotron shape ∝ n T^(3/2)  (peak-normalised)
      per impurity key : Line radiation emissivity [W/m³] (absolute)

    Parameters
    ----------
    rho              : ndarray  Miller label grid (midplane r/a).
    nbar, Tbar       : float    Volume-averaged density [10²⁰ m⁻³] and temperature [keV].
    nu_n, nu_T       : float    Peaking exponents.
    rho_ped          : float    Pedestal radius.
    n_ped_frac       : float    n_ped / nbar.
    T_ped_frac       : float    T_ped / Tbar.
    impurities       : dict     {species: f_imp}, e.g. {'W': 5e-5, 'Ne': 3e-3}.
    Vprime_data      : tuple or None
        Flux-surface volume data of the run (precompute_Vprime), for the map
        of rho to the volume label rho_V of the profiles. None: Academic
        geometry, rho_V = rho.

    Returns
    -------
    dict with keys 'rho', 'P_brem', 'P_sync', and one key per impurity species.
    """
    # Same volume-average normalisation as the physics chain (run())
    n_hat = f_nprof(1.0,  nu_n, rho, rho_ped, n_ped_frac, Vprime_data)  # normalised density shape
    T_arr = f_Tprof(Tbar, nu_T, rho, rho_ped, T_ped_frac, Vprime_data)  # [keV]

    n_e        = nbar * 1e20 * n_hat               # [m⁻³]
    T_eV       = np.clip(T_arr * 1e3, 10.0, None)  # [eV], floored for Lz interpolation

    # Bremsstrahlung emissivity shape [a.u.]
    brem_raw  = n_e**2 * np.sqrt(T_eV)
    brem_peak = brem_raw.max()
    P_brem    = brem_raw / brem_peak if brem_peak > 0 else brem_raw

    # Synchrotron emissivity shape [a.u.] — Albajar (2002) power law
    sync_raw  = n_e * T_eV**1.5
    sync_peak = sync_raw.max()
    P_sync    = sync_raw / sync_peak if sync_peak > 0 else sync_raw

    # Line radiation [W/m³] — coronal equilibrium (Mavrin 2018 / ADAS)
    line_out = {}
    for species, f_imp in impurities.items():
        if f_imp is None or f_imp <= 0.0:
            continue
        T_keV_clamped = np.clip(T_arr, 0.01, None)
        Lz_arr = np.array([get_Lz(species, T_keV_clamped[k])
                           for k in range(len(rho))])        # [W·m³]
        line_out[species] = f_imp * n_e**2 * Lz_arr         # [W/m³]

    return {"rho": rho, "P_brem": P_brem, "P_sync": P_sync, **line_out}


# ---------------------------------------------------------------------------
# A1 — Kinetic profiles: n(ρ), T(ρ), p(ρ)
# ---------------------------------------------------------------------------

def plot_run_nTp(
    run: dict,
    n_rho: int = 400,
    save_dir: str | None = None,
) -> None:
    """
    Plot absolute radial profiles n_e(ρ), T_e(ρ), p(ρ) from a D0FUS run.

    Horizontal three-panel figure:
      Left   : Electron density n_e(ρ)      [10²⁰ m⁻³]
      Centre : Electron temperature T_e(ρ)  [keV]
      Right  : Total pressure p(ρ)          [kPa]

    Volume-averaged values and on-axis peaks are annotated on each panel.

    Parameters
    ----------
    run      : dict   D0FUS run output (see section header for key list).
    n_rho    : int    Number of radial grid points.
    save_dir : str or None

    Notes
    -----
    The profiles are plotted against their radial coordinate, the volume
    label ρ_V, with the Vprime_data of the run, so that n_e(0), T_e(0) and
    p(ρ) are those used by the physics chain. The pressure follows
    f_pbar: p = (1 + f_i τ_ie) n_e T_e, with f_i = n_i/n_e from
    quasi-neutrality (run key 'n_ion_frac') and T_i = τ_ie T_e.
    """
    nbar, Tbar, nu_n, nu_T, rho_ped, n_ped_frac, T_ped_frac = _resolve_kinetics(run)
    tau_i_e = float(run.get("tau_i_e", 1.0))
    n_ion_frac = float(run.get("n_ion_frac", 1.0))   # n_i / n_e
    Vprime_data = run.get("Vprime_data", None)
    rho   = np.linspace(0.0, 1.0, n_rho)            # volume label rho_V
    rho_M = rho_of_rho_V(rho, Vprime_data)          # Miller label of each surface

    n_prof = f_nprof(nbar, nu_n, rho_M, rho_ped, n_ped_frac, Vprime_data)   # [10²⁰ m⁻³]
    T_prof = f_Tprof(Tbar, nu_T, rho_M, rho_ped, T_ped_frac, Vprime_data)   # [keV]
    # Total pressure [kPa], same closure as f_pbar: p = (1 + f_i tau_i_e) n_e T_e
    p_prof = ((n_prof * 1e20) * (1.0 + n_ion_frac * tau_i_e)
              * (T_prof * 1e3) * E_ELEM / 1e3)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    def _ped_vline(ax):
        """Draw pedestal location marker when a pedestal is present."""
        if rho_ped < 0.99:
            ax.axvline(rho_ped, color="gray", lw=0.9, ls=":", alpha=0.6,
                       label=f"ρ_ped = {rho_ped}")

    # --- n_e(ρ) ---
    ax = axes[0]
    ax.plot(rho, n_prof, "tab:blue", lw=2)
    ax.axhline(nbar, color="tab:blue", lw=1, ls="--", alpha=0.7,
               label=rf"$\bar{{n}}$ = {nbar:.2f}×10²⁰ m⁻³")
    _ped_vline(ax)
    ax.set_ylabel(r"$n_e(\rho)$  [10²⁰ m⁻³]", fontsize=12)
    ax.set_title("Electron density  n_e(ρ)", fontsize=11)
    ax.annotate(rf"$n_e(0) = {n_prof[0]:.2f}$", xy=(0.02, n_prof[0]),
                fontsize=10, color="tab:blue")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)

    # --- T_e(ρ) ---
    ax = axes[1]
    ax.plot(rho, T_prof, "tab:red", lw=2)
    ax.axhline(Tbar, color="tab:red", lw=1, ls="--", alpha=0.7,
               label=rf"$\bar{{T}}$ = {Tbar:.1f} keV")
    _ped_vline(ax)
    ax.set_ylabel(r"$T_e(\rho)$  [keV]", fontsize=12)
    ax.set_title("Electron temperature  T_e(ρ)", fontsize=11)
    ax.annotate(rf"$T_e(0) = {T_prof[0]:.1f}$ keV", xy=(0.02, T_prof[0]),
                fontsize=10, color="tab:red")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)

    # --- p(ρ) ---
    ax = axes[2]
    ax.plot(rho, p_prof, "tab:green", lw=2)
    _ped_vline(ax)
    ax.set_ylabel(r"$p(\rho)$  [kPa]", fontsize=12)
    ax.set_title("Total pressure  p(ρ)", fontsize=11)
    ax.annotate(rf"$p(0) = {p_prof[0]:.1f}$ kPa",
                xy=(0.02, p_prof[0] * 0.96), fontsize=10, color="tab:green")
    if rho_ped < 0.99:
        ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)

    for ax in axes:
        ax.set_xlabel(r"$\rho_V = \sqrt{V/V_{tot}}$", fontsize=12)
        ax.set_xlim(0, 1)

    plt.suptitle(
        rf"Kinetic profiles — R₀={run.get('R0','?')} m, a={run.get('a','?')} m"
        f"  ·  ν_n={nu_n}, ν_T={nu_T}, ρ_ped={rho_ped}",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    _save_or_show(fig, save_dir, "run_profiles_nTp")


# ---------------------------------------------------------------------------
# A2 — Shaping profiles κ(ρ), δ(ρ)
# ---------------------------------------------------------------------------

def plot_shaping_run(
    run: dict,
    n_rho: int = 400,
    save_dir: str | None = None,
) -> None:
    """
    Plot radial elongation κ(ρ) and triangularity δ(ρ) profiles for the
    geometry used in a D0FUS run.

    In 'refined' geometry mode, three-point PCHIP profiles are used for
    κ(ρ) and δ(ρ) (C¹ continuous globally, monotonicity-preserving,
    with radially varying core penetration).  In 'Academic' mode,
    κ(ρ) = κ_edge = const and δ(ρ) = 0 everywhere, consistent with the
    cylindrical-torus approximation.

    Parameters
    ----------
    run      : dict   D0FUS run output.
    n_rho    : int    Number of radial grid points.
    save_dir : str or None

    References
    ----------
    Fritsch & Carlson, SIAM J. Numer. Anal. 17, 238 (1980) — PCHIP scheme.
    Ball & Parra, PPCF 57, 045006 (2015) — κ core penetration.
    """
    R0, a, kappa_edge, delta_edge, kappa_95, delta_95, _ = _resolve_geometry(run)
    geom_mode = run.get("Plasma_geometry", "refined")
    rho = np.linspace(1e-4, 1.0, n_rho)

    if geom_mode == "Academic":
        # Academic: constant κ = κ_edge, δ = 0 everywhere
        kap_arr = np.full_like(rho, kappa_edge)
        del_arr = np.zeros_like(rho)
    else:
        # Refined Miller PCHIP profiles with radial variation
        kap_arr = kappa_profile(rho, kappa_edge, kappa_95)
        del_arr = delta_profile(rho, delta_edge, delta_95)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # ── κ(ρ) panel ────────────────────────────────────────────────────
    ax = axes[0]
    if geom_mode == "Academic":
        ax.axhline(kappa_edge, color="tab:blue", lw=2.2,
                   label=f"Academic: κ = κ_edge = {kappa_edge:.3f} (const)")
    else:
        ax.plot(rho, kap_arr, "tab:blue", lw=2.2, label="Refined PCHIP")
        ax.axhline(kappa_edge, color="tab:orange", lw=1.4, ls="--",
                   label=f"κ_edge = {kappa_edge:.3f}")
        ax.axhline(kappa_95,   color="tab:gray",   lw=1.0, ls=":",
                   label=f"κ₉₅   = {kappa_95:.3f}")
        ax.axvline(0.95, color="gray", lw=0.8, ls=":", alpha=0.5)
    ax.set_xlabel(r"$\rho = r/a$", fontsize=12)
    ax.set_ylabel(r"$\kappa(\rho)$", fontsize=12)
    ax.set_title("Elongation profile κ(ρ)", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)

    # ── δ(ρ) panel ────────────────────────────────────────────────────
    ax = axes[1]
    if geom_mode == "Academic":
        ax.axhline(0, color="tab:blue", lw=2.2,
                   label="Academic: δ = 0 (const)")
    else:
        ax.plot(rho, del_arr, "tab:red", lw=2.2, label="Refined PCHIP")
        ax.axhline(delta_edge, color="tab:orange", lw=1.4, ls="--",
                   label=f"δ_edge = {delta_edge:.3f}")
        ax.axhline(delta_95,   color="tab:gray",   lw=1.0, ls=":",
                   label=f"δ₉₅   = {delta_95:.3f}")
        ax.axvline(0.95, color="gray", lw=0.8, ls=":", alpha=0.5)
    ax.axhline(0, color="k", lw=0.6, alpha=0.35)
    ax.set_xlabel(r"$\rho = r/a$", fontsize=12)
    ax.set_ylabel(r"$\delta(\rho)$", fontsize=12)
    ax.set_title("Triangularity profile δ(ρ)", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)

    _mode_str = "Academic" if geom_mode == "Academic" else "Refined PCHIP"
    plt.suptitle(
        f"Run shaping profiles ({_mode_str}) — R₀={R0} m, a={a} m\n"
        f"κ_edge={kappa_edge:.3f}, δ_edge={delta_edge:.3f}",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    _save_or_show(fig, save_dir, "run_shaping_profiles")


# ---------------------------------------------------------------------------
# A3 — Miller flux surfaces from run geometry
# ---------------------------------------------------------------------------

def plot_flux_surfaces_run(
    run: dict,
    n_levels: int = 12,
    n_theta: int = 500,
    save_dir: str | None = None,
) -> None:
    """
    Plot nested flux surfaces for the actual geometry of a D0FUS run.

    When Plasma_geometry == 'refined', surfaces follow the Miller
    parameterisation with radially varying κ(ρ) and δ(ρ) built from
    three-point PCHIP profiles (C¹ continuous, monotonicity-preserving).
    When Plasma_geometry == 'Academic' (or unset), surfaces are concentric
    ellipses with constant κ = κ_edge and δ = 0, consistent with the
    cylindrical-torus approximation used in the Academic solver branch.

    Single-panel poloidal cross-section view.  Surfaces are coloured from
    dark blue (core, ρ ≈ 0.1) to light blue (LCFS, ρ = 1.0).

    Parameters
    ----------
    run      : dict   D0FUS run output.
    n_levels : int    Number of flux surface contours.
    n_theta  : int    Poloidal resolution per surface.
    save_dir : str or None

    References
    ----------
    Miller et al., Phys. Plasmas 5, 973 (1998).
    """
    R0, a, kappa_edge, delta_edge, kappa_95, delta_95, _ = _resolve_geometry(run)
    geom_mode = run.get("Plasma_geometry", "refined")

    theta      = np.linspace(0, 2 * np.pi, n_theta)
    rho_levels = np.linspace(0.1, 1.0, n_levels)
    colors_fs  = cm.Blues(np.linspace(0.25, 0.92, n_levels))

    fig, ax = plt.subplots(figsize=(5.5, 8))

    for rho_val, col in zip(rho_levels, colors_fs):
        if geom_mode == "Academic":
            # Concentric ellipses: κ = κ_edge (const), δ = 0
            R_surf = R0 + rho_val * a * np.cos(theta)
            Z_surf = kappa_edge * rho_val * a * np.sin(theta)
        else:
            # Refined Miller PCHIP surfaces with radially varying κ(ρ), δ(ρ)
            R_surf, Z_surf = miller_RZ(rho_val, theta,
                                       R0, a, kappa_edge, delta_edge,
                                       kappa_95, delta_95)

        is_lcfs = np.isclose(rho_val, rho_levels[-1])
        ax.plot(R_surf, Z_surf,
                color=col,
                lw=2.2 if is_lcfs else 0.8,
                ls="-"  if is_lcfs else "--",
                label=f"LCFS  ρ={rho_val:.2f}" if is_lcfs else None)

    ax.plot(R0, 0, "k+", markersize=14, markeredgewidth=2,
            label=f"Magnetic axis  R₀={R0} m")
    ax.set_aspect("equal")
    ax.set_xlabel("R [m]", fontsize=12)
    ax.set_ylabel("Z [m]", fontsize=12)

    if geom_mode == "Academic":
        _geom_label = "Academic (elliptic, δ = 0)"
    else:
        _geom_label = f"Refined PCHIP (δ_edge = {delta_edge:.3f})"

    ax.set_title(
        f"Flux surfaces — {_geom_label}\n"
        f"R₀ = {R0} m, a = {a} m, κ_edge = {kappa_edge:.3f}",
        fontsize=11,
    )
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    _save_or_show(fig, save_dir, "run_flux_surfaces")


# ---------------------------------------------------------------------------
# A4 — Safety factor profile q(ρ)
# ---------------------------------------------------------------------------

def plot_q_profile(
    run: dict,
    n_rho: int = 400,
    save_dir: str | None = None,
) -> None:
    """
    Plot the safety factor profile q(rho).

    Picks data from run['_q_sc'], which is populated by the q,j dispatcher
    (f_q_profile_academic or f_q_profile_refined according to
    config.q_profile_mode).  When the dict is unavailable, falls back to
    the analytical parametric q(rho) from f_q_profile() with alpha_J = 1.5.

    The current density decomposition j_Ohm + j_CD + j_bs is meaningful
    only in 'refined' mode (in 'academic' mode those components are zero
    by construction).  The figure stays focused on q(rho) and reports the
    integral diagnostic l_i(3) along with q_0 and either q(0.95) or the
    imposed q95.

    Parameters
    ----------
    run      : dict   D0FUS run output (requires key 'q95').
    n_rho    : int    Number of radial grid points (used only for fallback).
    save_dir : str or None

    References
    ----------
    Wesson, Tokamaks, 4th ed., sec. 3.5 - cylindrical j-q Ampere relation.
    Uckan et al., ITER IPDG89 (1990) - j ~ (1-rho^2)^alpha_J reference.
    Kovari et al., Fus. Eng. Des. 89 (2014) 3054 - PROCESS sec. 4.1.
    """
    q95    = float(run["q95"])
    _q_sc  = run.get("_q_sc", None)
    q_mode = str(run.get("q_profile_mode", "refined"))   # default for legacy runs

    # ── Data source: dispatcher solution or analytical fallback ──────────
    if _q_sc is not None and 'q_arr' in _q_sc:
        rho   = _q_sc['rho']
        q_arr = _q_sc['q_arr']
        li    = _q_sc['li']
        q_at_95 = float(_q_sc.get('q_at_95', np.interp(0.95, rho, q_arr)))
        suptitle_str = (rf"Safety factor profile $q(\rho)$  "
                        rf"({q_mode} mode)")
    else:
        # Analytical fallback (no run output available — used by tests).
        rho     = np.linspace(0.0, 0.99, n_rho)
        alpha_J = float(run.get("alpha_J", 1.5))
        q_arr   = f_q_profile(rho, q95=q95, rho95=0.95, alpha_J=alpha_J)

        # Cylindrical li estimate from the analytical form
        q_edge   = q_arr[-1]
        I_norm   = q_edge * rho**2 / np.maximum(q_arr, 1e-3)
        I_norm   = I_norm / np.maximum(I_norm[-1], 1e-10)
        rho_s    = np.where(rho > 1e-8, rho, 1.0)
        li_integ = np.where(rho > 1e-8, I_norm**2 / rho_s, 0.0)
        li       = 2.0 * np.trapezoid(li_integ, rho)

        q_at_95 = float(np.interp(0.95, rho, q_arr))
        suptitle_str = (rf"Safety factor profile $q(\rho)$  "
                        rf"(analytical fallback, $\alpha_J = {alpha_J:.2f}$)")

    # ── Figure ────────────────────────────────────────────────────────
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    ax.plot(rho, q_arr, "tab:blue", lw=2.2)
    ax.axhline(1.0, color="gray", ls=":",  lw=0.8, alpha=0.5)
    ax.axhline(q95, color="gray", ls="--", lw=0.8, alpha=0.5)
    ax.axvline(0.95, color="gray", ls=":", lw=0.8, alpha=0.4)
    ax.plot(rho[0],  q_arr[0], "o", color="tab:blue", ms=7, zorder=5)
    # In academic mode, q(rho_95) = q95 by construction; in refined mode,
    # q(rho_95) generally differs and is a meaningful diagnostic.
    if q_mode == "refined":
        ax.plot(0.95, q_at_95, "o", color="tab:blue", ms=7, zorder=5)
        ax.plot(0.95, q95,     "s", color="tab:red",  ms=7, zorder=5,
                label=rf"$q_{{95}}^{{\rm scaling}} = {q95:.2f}$")
        info_text = (rf"$q_0 = {q_arr[0]:.2f}$" + "\n"
                     rf"$q(\rho_{{95}}) = {q_at_95:.2f}$" + "\n"
                     rf"$l_i(3) = {li:.2f}$" + "\n"
                     rf"$q(1) = {q_arr[-1]:.2f}$")
    else:  # academic mode: q95 is imposed
        ax.plot(0.95, q95, "s", color="tab:red", ms=7, zorder=5,
                label=rf"$q_{{95}} = {q95:.2f}$ (imposed)")
        info_text = (rf"$q_0 = {q_arr[0]:.2f}$" + "\n"
                     rf"$l_i(3) = {li:.2f}$" + "\n"
                     rf"$q(1) = {q_arr[-1]:.2f}$")
    ax.text(0.04, 0.95, info_text,
            transform=ax.transAxes, fontsize=10, va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", alpha=0.85))
    ax.set_xlabel(r"$\rho$", fontsize=12)
    ax.set_ylabel(r"$q(\rho)$", fontsize=12)
    ax.legend(fontsize=10, loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)

    fig.suptitle(suptitle_str, fontsize=11, y=0.99)
    plt.tight_layout()
    _save_or_show(fig, save_dir, "run_q_profile")


# ---------------------------------------------------------------------------
# A6 — Radiation power density profiles
# ---------------------------------------------------------------------------

def plot_radiation_profile(
    run: dict,
    n_rho: int = 400,
    save_dir: str | None = None,
) -> None:
    """
    Plot volumetric radiation power density profiles as a function of ρ.

    Three radiation channels:
      * Bremsstrahlung  ε ∝ n² √T  (normalised shape, right y-axis)
      * Synchrotron     ε ∝ n T^(3/2)  (normalised shape, right y-axis)
      * Line radiation  ε = f_k n² L_{z,k}(T)  [MW/m³] (left y-axis)

    Absolute Bremsstrahlung and synchrotron magnitudes are not computed here
    (they require prefactors and Z_eff² terms); only their radial shapes are
    shown to indicate the dominant emission zone.

    Parameters
    ----------
    run      : dict   D0FUS run output. Impurity concentrations are read
                      from 'impurities' {species: n_imp / n_e} (optional).
    n_rho    : int    Number of radial grid points.
    save_dir : str or None

    References
    ----------
    Wesson, Tokamaks, 4th ed., §5.3 — Bremsstrahlung / synchrotron.
    Mavrin (2018) / ADAS — coronal cooling coefficients L_z(T).
    """
    nbar, Tbar, nu_n, nu_T, rho_ped, n_ped_frac, T_ped_frac = _resolve_kinetics(run)
    R0 = run.get("R0", "?")

    # Impurity concentrations {species: n_imp / n_e}, every seeded species
    impurities = {sp: c for sp, c in (run.get("impurities") or {}).items()
                  if c is not None and c > 0.0}

    rho = np.linspace(0.0, 1.0, n_rho)            # volume label rho_V
    Vprime_data = run.get("Vprime_data", None)
    rad = _radiation_emissivity(
        rho_of_rho_V(rho, Vprime_data), nbar, Tbar, nu_n, nu_T,
        rho_ped, n_ped_frac, T_ped_frac,
        impurities,
        Vprime_data=Vprime_data,
    )

    line_colors = {"W": "tab:red", "Ne": "tab:cyan", "Ar": "tab:purple",
                   "Kr": "tab:brown", "Xe": "tab:olive", "N": "tab:orange",
                   "C": "tab:gray"}
    line_styles = {"W": "-", "Ne": "-.", "Ar": "--", "Kr": ":", "Xe": "-"}

    fig, ax1 = plt.subplots(figsize=(7, 5))

    # Left axis: line radiation [MW/m³]
    for species in impurities:
        if species in rad:
            ax1.plot(rho, rad[species] / 1e6,
                     color=line_colors.get(species, "k"),
                     ls=line_styles.get(species, "-"),
                     lw=2.0, label=f"Line  {species}  (f={impurities[species]:.1e})")

    ax1.set_xlabel(r"$\rho_V = \sqrt{V/V_{tot}}$", fontsize=12)
    ax1.set_ylabel(r"Line radiation $\varepsilon_{\rm line}$ [MW/m³]", fontsize=12)

    # Right axis: normalised shape profiles
    ax2 = ax1.twinx()
    ax2.plot(rho, rad["P_brem"], "tab:blue",  lw=1.8, ls="--",
             label="Bremsstrahlung (normalised)")
    ax2.plot(rho, rad["P_sync"],  "tab:green", lw=1.8, ls=":",
             label="Synchrotron (normalised)")
    ax2.set_ylabel("Normalised emissivity shape [−]", fontsize=10, color="gray")
    ax2.tick_params(axis="y", labelcolor="gray")
    ax2.set_ylim(0, 1.30)

    # Pedestal marker
    if rho_ped < 0.99:
        ax1.axvline(rho_ped, color="gray", lw=0.9, ls=":", alpha=0.6,
                    label=f"ρ_ped = {rho_ped}")

    # Merged legend
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper center")

    ax1.set_xlim(0, 1)
    ax1.set_title(
        f"Radiation profiles — R₀={R0} m\n"
        f"n̄={nbar:.2f}×10²⁰ m⁻³,  T̄={Tbar:.1f} keV",
        fontsize=11,
    )
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, save_dir, "run_radiation_profile")


def plot_divertor_two_point(
    run: dict,
    n_pts: int = 300,
    save_dir: str | None = None,
) -> None:
    """
    Simple two-point-model view: target temperature versus SOL dissipation.

    A single panel shows the target electron temperature T_et as a function of
    the SOL power-loss fraction f_cooling, at the converged upstream conditions
    (q_par_u, p_u read from the run). The dashed line is the detachment
    threshold T_et = 10 eV (Stangeby 2018). The flat plateau at high T_et is the
    attached sheath-limited branch where the two-point model no longer applies.
    The minimum dissipation required for target survival (Eq. 14) is given in
    the title and marked by the dotted vertical line.

    Parameters
    ----------
    run      : dict   D0FUS run output; reads the 'divertor' sub-dict produced
                      by f_heat_two_point.
    n_pts    : int    Number of f_cooling samples.
    save_dir : str or None

    References
    ----------
    P.C. Stangeby, Plasma Phys. Control. Fusion 60 (2018) 044022.
    """
    div = run.get("divertor", {}) or {}
    if not {"q_par_u", "T_eu", "n_sep"}.issubset(div):
        print("  [skip] no two-point-model divertor solution in run dict")
        return

    q_par_u   = div["q_par_u"]                 # [MW/m^2]
    T_eu      = div["T_eu"]                     # [eV]
    n_sep     = div["n_sep"]                    # [m^-3]
    f_c_op    = div.get("f_cooling", 0.0)
    f_m_op    = div.get("f_mom", 0.0)
    T_et_op   = div.get("T_et", np.nan)
    f_pwr_req = div.get("f_pwr_loss_req", np.nan)
    R0        = run.get("R0", "?")

    q_par_u_SI = q_par_u * 1e6
    p_u        = 2.0 * n_sep * E_ELEM * T_eu

    f_c  = np.linspace(0.0, 0.995, n_pts)
    m_f  = div.get("m_f", M_F_DT)    # fuel-ion mass of the run [kg]
    # gamma_sheath = 7, the f_heat_two_point default used by run()
    T_et = np.array([min(_two_point_core(q_par_u_SI, p_u, fc, f_m_op, 7.0, m_f)[0],
                         T_eu) for fc in f_c])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(f_c, T_et, color="#4477AA", lw=2.4)
    ax.axhline(10.0, color="#EE6677", lw=1.3, ls="--")
    ax.text(0.015, 11.0, "detachment (10 eV)", color="#EE6677",
            fontsize=9, va="bottom")
    if np.isfinite(f_pwr_req):
        ax.axvline(f_pwr_req, color="0.55", lw=1.0, ls=":")
    if np.isfinite(T_et_op):
        ax.plot([f_c_op], [T_et_op], "o", ms=9, color="k", zorder=5)
        near_left = f_c_op < 0.5
        near_top  = T_et_op > 0.3 * T_eu
        ax.annotate(f"operating point\n$T_{{e,t}}$ = {T_et_op:.1f} eV",
                    (f_c_op, T_et_op), textcoords="offset points",
                    xytext=(14 if near_left else -12, -16 if near_top else 14),
                    ha="left" if near_left else "right",
                    va="top" if near_top else "bottom", fontsize=9)

    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_xlabel(r"SOL power-loss fraction $f_{\rm cooling}$", fontsize=12)
    ax.set_ylabel(r"Target electron temperature $T_{e,t}$ [eV]", fontsize=12)
    ttl = (rf"Divertor two-point model:  $R_0$={R0} m,  "
           rf"$q_{{\parallel u}}$={q_par_u/1e3:.2f} GW/m$^2$")
    if np.isfinite(f_pwr_req):
        ttl += f",  required dissipation = {f_pwr_req:.2f}"
    ax.set_title(ttl, fontsize=11)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, save_dir, "run_divertor_two_point")


# ---------------------------------------------------------------------------
# A — Convenience wrapper
# ---------------------------------------------------------------------------

# plot_run_profiles and plot_run_geometry have been merged into plot_all().


# =============================================================================
# 8. Geometry views — cross-sections, coil layouts, machine comparison
# =============================================================================
#
# Additional run-dict keys consumed by geometry functions
# -------------------------------------------------------
# Radial build (all optional — ITER-like defaults applied if absent)
#   b        : float  Total inboard radial build, plasma edge → TF inner face [m]
#   c_TF     : float  TF coil inboard leg radial thickness (WP + nose) [m]
#   c_CS     : float  CS radial thickness [m]
#   N_TF     : int    Number of TF coils
#   Gap      : float  Gap between TF inboard face and CS outer face [m]
# =============================================================================

# Reference machine database — used by plot_cross_section_comparison()
_MACHINE_DB = {
    "JET":     {"R0": 2.96, "a": 1.25, "kappa": 1.70, "delta": 0.40, "color": "#4477AA"},
    # ITER: separatrix values (kappa_x = 1.85, delta_x = 0.48). delta_95 = 0.33.
    "ITER":    {"R0": 6.20, "a": 2.00, "kappa": 1.85, "delta": 0.48, "color": "#EE6677"},
    "EU-DEMO": {"R0": 9.00, "a": 2.90, "kappa": 1.65, "delta": 0.33, "color": "#228833"},
    "STEP":    {"R0": 4.30, "a": 2.40, "kappa": 3.00, "delta": 0.55, "color": "#CCBB44"},
    "ARC":     {"R0": 3.30, "a": 1.10, "kappa": 1.84, "delta": 0.33, "color": "#AA3377"},
    "SPARC":   {"R0": 1.85, "a": 0.57, "kappa": 1.97, "delta": 0.54, "color": "#66CCEE"},
}

# Shading palette for radial build layers
_LAYER_COLORS = {
    "fw":      "#AABBCC",   # First wall        — light steel-blue
    "blanket": "#88BB88",   # Breeding blanket  — soft green
    "shield":  "#BBAA77",   # Shield + VV       — tan
    "tf":      "#6688AA",   # TF coil           — slate blue
    "cs":      "#AA7755",   # CS solenoid       — warm brown
    "plasma":  "#FFEECC",   # Plasma core fill  — pale amber
}


def _lcfs_RZ(R0: float, a: float, kappa: float, delta: float,
             n_theta: int = 500) -> tuple:
    """
    Compute LCFS contour using the Miller parametrisation.

    R(θ) = R₀ + a cos(θ + arcsin(δ) sin θ)
    Z(θ) = a κ sin θ

    Same form as miller_RZ in D0FUS_physical_functions, so that the drawn
    triangularity is exactly δ (Miller et al. 1998).

    Parameters
    ----------
    R0, a   : float  Major / minor radii [m].
    kappa   : float  Elongation κ (typically evaluated at LCFS).
    delta   : float  Triangularity δ (LCFS value, arcsin form).
    n_theta : int    Number of poloidal angle points.

    Returns
    -------
    R, Z : ndarray  Poloidal contour arrays.
    """
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta)
    R = R0 + a * np.cos(theta + np.arcsin(delta) * np.sin(theta))
    Z = a * kappa * np.sin(theta)
    return R, Z


def _resolve_build(run: dict) -> dict:
    """
    Extract radial build parameters from run dict, applying ITER-like defaults.

    Returns a flat dict with keys: b, c_TF, c_CS, N_TF, Gap, H_TF,
    R_TF_in, R_TF_out, R_CS_ext, R_CS_int,
    Blanket_choice, f_kappa_SOL, f_div_area_fraction.
    """
    R0         = float(run["R0"])
    a          = float(run["a"])
    kappa_edge = float(run.get("kappa_edge", 1.85))
    B0         = float(run.get("B0",   5.3))
    B_max      = float(run.get("B_max", 11.8))

    # Inboard total build — derive from B0/B_max if not provided
    b_default  = R0 * (1.0 - B0 / B_max) - a
    b          = float(run.get("b",    max(b_default, 0.5)))
    c_TF       = float(run.get("c_TF", 0.56))
    c_CS       = float(run.get("c_CS", 0.70))
    N_TF       = int(  run.get("N_TF", 18))
    Gap              = float(run.get("Gap",  0.02))
    # Delta_TF: extra outboard radial clearance imposed by the port-access
    # constraint in Number_TF_coils() [m].  Default 0 for backward compatibility
    # with run dicts produced before this field was added.
    Delta_TF         = float(run.get("Delta_TF", 0.0))
    Choice_Buck_Wedg = run.get("Choice_Buck_Wedg", "Wedging")

    # Derived radii
    R_TF_in  = R0 - a - b                               # Plasma-side face of TF inboard leg [m]
    R_TF_out = R0 + a + b + Delta_TF + c_TF             # Outer face of TF outboard leg [m]
    # Delta_TF shifts the outboard leg outward to match the ripple model:
    # r2 = R0 + a + b + Delta_TF  (inner face of outboard leg, i.e. the plasma-facing face).
    # Effective TF-CS gap: non-zero only in Wedging; zero in Bucking/Plug.
    _gap_eff = Gap if Choice_Buck_Wedg == 'Wedging' else 0.0
    R_CS_ext = R_TF_in - c_TF - _gap_eff           # CS outer face radius [m]
    R_CS_int = max(R_CS_ext - c_CS, 0.05)          # CS inner bore radius [m]

    # TF coil full height — envelope of the D-shape (factor 1.15 above κ*(a+b))
    H_TF       = 2.0 * kappa_edge * (a + b) * 1.15  # Total height [m]

    # Concept-specific radial-build parameters (see f_radial_build_layers)
    Blanket_choice      = run.get("Blanket_choice", "HCPB")
    f_kappa_SOL         = float(run.get("f_kappa_SOL", 0.25))
    f_div_area_fraction = float(run.get("f_div_area_fraction", 0.08))

    return dict(
        b=b, c_TF=c_TF, c_CS=c_CS, N_TF=N_TF, Gap=Gap, Delta_TF=Delta_TF,
        H_TF=H_TF,
        R_TF_in=R_TF_in, R_TF_out=R_TF_out,
        R_CS_ext=R_CS_ext, R_CS_int=R_CS_int,
        Blanket_choice=Blanket_choice, f_kappa_SOL=f_kappa_SOL,
        f_div_area_fraction=f_div_area_fraction,
    )


# ---------------------------------------------------------------------------
# B1 — Reference machine comparison (poloidal cross-sections)
# ---------------------------------------------------------------------------

def plot_cross_section_comparison(
    run: dict | None = None,
    machines: list | None = None,
    save_dir: str | None = None,
) -> None:
    """
    Overlay the LCFS contours of reference fusion devices on a single poloidal
    cross-section plot, with an optional D0FUS run design highlighted.

    Uses the Shafranov–Miller single-surface parametrisation.  No radial build
    is shown; only the last closed flux surface of each device is drawn.

    When ``run`` is provided, its geometry (R₀, a, κ, δ) is drawn as a thick
    red LCFS labelled "D0FUS".  When ``run`` is None a default test machine
    is used (R₀ = 6.0 m, a = 1.5 m, κ = 1.85, δ = 0.33).

    Built-in machine database (from published design values):

    +----------+------+------+-------+------+----------------------------------+
    | Machine  |  R₀  |  a   |   κ   |  δ   | Reference                        |
    +----------+------+------+-------+------+----------------------------------+
    | JET      | 2.96 | 1.25 | 1.70  | 0.40 | Wesson (2011), Table B.1         |
    | ITER     | 6.20 | 2.00 | 1.85  | 0.33 | Shimada et al., NF 47 S1 (2007)  |
    | EU-DEMO  | 9.00 | 2.90 | 1.65  | 0.33 | Federici et al., NF 58 (2018)    |
    | STEP     | 4.30 | 2.40 | 3.00  | 0.55 | Wilson et al., NF 60 (2020)      |
    | ARC      | 3.30 | 1.10 | 1.84  | 0.33 | Sorbom et al., FED 100 (2015)    |
    | SPARC    | 1.85 | 0.57 | 1.97  | 0.54 | Creely et al., JPP 86 (2020)     |
    +----------+------+------+-------+------+----------------------------------+

    Parameters
    ----------
    run       : dict or None
        D0FUS run dict.  Keys used: R0, a, kappa_edge, delta_edge.
        If None, a default test geometry is drawn.
    machines  : list of str or None
        Subset of machine keys to plot. None → all machines in _MACHINE_DB.
    save_dir  : str or None
    """
    subset = machines if machines is not None else list(_MACHINE_DB.keys())

    fig, ax = plt.subplots(figsize=(11, 9))

    # --- Reference machines (thin lines) ---
    for name in subset:
        if name not in _MACHINE_DB:
            continue
        p = _MACHINE_DB[name]
        R, Z = _lcfs_RZ(p["R0"], p["a"], p["kappa"], p["delta"])
        ax.plot(R,  Z, color=p["color"], lw=1.6, alpha=0.75, label=name)
        ax.plot(-R, Z, color=p["color"], lw=0.9, ls="--", alpha=0.40)
        ax.plot( p["R0"], 0, ".", color=p["color"], ms=5)
        ax.plot(-p["R0"], 0, ".", color=p["color"], ms=5)

    # --- D0FUS design (thick, highlighted) ---
    if run is not None:
        d_R0    = float(run["R0"])
        d_a     = float(run["a"])
        d_kappa = float(run.get("kappa_edge", 1.85))
        d_delta = float(run.get("delta_edge", 0.33))
    else:
        # Default test machine for standalone smoke test
        d_R0, d_a, d_kappa, d_delta = 6.0, 1.5, 1.85, 0.33

    R_d, Z_d = _lcfs_RZ(d_R0, d_a, d_kappa, d_delta)
    ax.plot(R_d,  Z_d, color="red", lw=3.0, zorder=5, label="D0FUS")
    ax.plot(-R_d, Z_d, color="red", lw=1.8, ls="--", alpha=0.55, zorder=5)
    ax.plot( d_R0, 0, "r.", ms=8, zorder=6)
    ax.plot(-d_R0, 0, "r.", ms=8, zorder=6)

    ax.axhline(0, color="k", lw=0.6, alpha=0.3, ls="--")
    ax.axvline(0, color="k", lw=0.6, alpha=0.3, ls="--")
    ax.set_aspect("equal")
    ax.set_xlabel("R  [m]", fontsize=12)
    ax.set_ylabel("Z  [m]", fontsize=12)
    ax.set_title("Tokamak LCFS comparison", fontsize=11)
    ax.legend(loc="upper right", fontsize=10, framealpha=0.85)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    _save_or_show(fig, save_dir, "cross_section_comparison")


# ---------------------------------------------------------------------------
# B2 — TF coil Princeton-D view (poloidal plane)
# ---------------------------------------------------------------------------

# _princeton_D_contour and _offset_contour have been moved to
# D0FUS_radial_build_functions.py (functions of the same name).
# plot_TF_side_view calls f_TF_cross_section which encapsulates both.


def plot_TF_side_view(
    run: dict,
    save_dir: str | None = None,
) -> None:
    """
    Draw one TF coil in the poloidal (R-Z) plane as a Princeton-D shape.

    The coil contour follows the analytical constant-tension curve of
    Gralnick & Tenney (1976), computed by numerical integration of the
    arc-length ODE.  The inner (bore) boundary is obtained as a
    constant-distance inward offset (parallel curve) of the outer
    contour, ensuring uniform winding-pack thickness c_TF everywhere.
    The figure uses a technical-drawing black-and-white style.

    Only three dimension annotations are drawn:
      * c_TF  — coil radial thickness (constant around the D)
      * W_TF  — total coil radial width  (R_out − R_bore)
      * H_TF  — total coil vertical height (from the ODE solution)

    Parameters
    ----------
    run      : dict   D0FUS run output including radial build keys.
    save_dir : str or None

    References
    ----------
    File, Mills & Sheffield, IEEE TNS 18 (1971) — Princeton-D concept.
    Gralnick & Tenney, J. Appl. Phys. 47 (1976) — Analytical solution.
    """
    # ── Extract geometry from run dict ──────────────────────────────
    R0         = float(run["R0"])
    a          = float(run["a"])
    kappa_edge = float(run.get("kappa_edge", 1.85))
    delta_edge = float(run.get("delta_edge", 0.33))
    bd         = _resolve_build(run)

    c_TF     = bd["c_TF"]
    Delta_TF = bd["Delta_TF"]

    # ── Princeton-D cross-section (from radial build) ───────────────
    (R_bore, R_TF_out, H_TF, _A_cross, _L_turn,
     R_out, Z_out, R_in, Z_in) = f_TF_cross_section(a, bd["b"], R0, c_TF, Delta_TF)

    R_TF_in = R_bore + c_TF       # Plasma-facing inner face (= R0 − a − b)
    W_TF    = R_TF_out - R_bore   # Total radial width [m]
    h       = H_TF / 2.0          # Half-height [m]

    # ── Black-and-white colour scheme ───────────────────────────────
    col_fill = "black"              # Light grey fill for coil body
    col_line = "black"                # All contour lines
    col_dim  = "#333333"              # Dimension annotations

    # ── Create figure ───────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5, 7))

    # 1. TF coil body — grey fill between outer and inner contour
    ax.fill(R_out, Z_out, fc=col_fill, ec="none", zorder=2)
    ax.fill(R_in,  Z_in,  fc="white", ec="none", zorder=3)

    # 2. Contour outlines
    ax.plot(R_out, Z_out, color=col_line, lw=1.8, zorder=4)
    ax.plot(R_in,  Z_in,  color=col_line, lw=1.0, zorder=4)

    # 3. Centre line — midplane axis
    ax.axhline(0, color=col_line, lw=0.4, ls="-.", alpha=0.4, zorder=1)

    # ── Three dimension annotations (engineering-drawing style) ─────
    arr_kw = dict(arrowstyle="<->", color=col_dim, lw=0.9,
                  mutation_scale=10)
    ext_kw = dict(color=col_dim, lw=0.4, ls="-", alpha=0.5)
    lbl_kw = dict(fontsize=9, color=col_dim, ha="center",
                  bbox=dict(fc="white", ec="none", alpha=1.0, pad=1.5))

    z_bottom = -h

    # --- 1. c_TF — coil thickness (inboard leg, below coil) ---
    z_dim = z_bottom - 0.4
    ax.plot([R_bore,  R_bore],  [z_bottom, z_dim - 0.05], **ext_kw, zorder=9)
    ax.plot([R_TF_in, R_TF_in], [z_bottom, z_dim - 0.05], **ext_kw, zorder=9)
    ax.annotate("", xy=(R_TF_in, z_dim), xytext=(R_bore, z_dim),
                arrowprops=arr_kw, zorder=9)
    ax.text((R_bore + R_TF_in) / 2, z_dim - 0.25,
            f"$c_{{TF}}$ = {c_TF:.2f} m", va="top", **lbl_kw)

    # --- 2. W_TF — total width (further below) ---
    z_dim2 = z_dim - 0.9
    ax.plot([R_bore,   R_bore],   [z_dim - 0.05, z_dim2 - 0.05], **ext_kw, zorder=9)
    ax.plot([R_TF_out, R_TF_out], [z_bottom,     z_dim2 - 0.05], **ext_kw, zorder=9)
    ax.annotate("", xy=(R_TF_out, z_dim2), xytext=(R_bore, z_dim2),
                arrowprops=arr_kw, zorder=9)
    ax.text((R_bore + R_TF_out) / 2, z_dim2 - 0.25,
            f"$W_{{TF}}$ = {W_TF:.2f} m", va="top", **lbl_kw)

    # --- 3. H_TF — total height (left side) ---
    R_vann = R_bore - 0.35
    ax.plot([R_bore, R_vann - 0.03], [ h,  h], **ext_kw, zorder=9)
    ax.plot([R_bore, R_vann - 0.03], [-h, -h], **ext_kw, zorder=9)
    ax.annotate("", xy=(R_vann, h), xytext=(R_vann, -h),
                arrowprops=arr_kw, zorder=9)
    ax.text(R_vann - 0.20, 0,
            f"$H_{{TF}}$ = {H_TF:.2f} m", rotation=90,
            fontsize=9, color=col_dim, ha="center", va="center",
            bbox=dict(fc="white", ec="none", alpha=1.0, pad=1.5))

    # ── Axes styling ────────────────────────────────────────────────
    ax.set_aspect("equal")
    ax.set_xlabel("$R$  [m]", fontsize=11)
    ax.set_ylabel("$Z$  [m]", fontsize=11)
    ax.set_title(
        "TF coil — Princeton-D  (poloidal cross-section)",
        fontsize=12, fontweight="bold", pad=10,
    )
    ax.grid(False)
    ax.tick_params(labelsize=10, direction="in")
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    # Axis limits — generous padding to avoid label clipping
    ax.set_xlim(R_bore - 1.5, R_TF_out + 0.8)
    ax.set_ylim(-h - 2.2, h + 0.8)

    plt.tight_layout()
    _save_or_show(fig, save_dir, "run_TF_side_view")


# ---------------------------------------------------------------------------
# B2b — Radial build assembly (CS + TF + blanket, one side, R–Z plane)
# ---------------------------------------------------------------------------


def _smooth_closed(R, Z, frac=0.045):
    """Periodically smooth a closed contour (display only).

    Rounds the slope-discontinuity corner where the Princeton-D straight
    inboard leg meets the curved arc, so the offset build layers that follow
    the TF inner face carry no kink. A Hann window spanning ``frac`` of the
    contour is convolved with R and Z separately, with periodic padding. This
    is cosmetic: the volumes from f_radial_build_layers are untouched, and the
    midplane radii (the points used for the thickness annotations) are extrema,
    so they are preserved to second order.
    """
    R = np.asarray(R, float)
    Z = np.asarray(Z, float)
    n = len(R)
    w = max(3, int(round(frac * n)))
    if w % 2 == 0:
        w += 1
    ker = np.hanning(w)
    ker /= ker.sum()

    def _sm(x):
        xp = np.concatenate([x[-w:], x, x[:w]])
        return np.convolve(xp, ker, mode="same")[w:-w]

    return _sm(R), _sm(Z)


# Palette of the radial-build figures (plot_assembly_side_view, plot_radial_build)
_RB_ALPHA = 0.72
_RB_COL = {
    "plasma":  "#7E3FA8",   # violet
    "FW":      "#9AA0A6",   # grey
    "breeder": "#E8853A",   # orange
    "TF":      "#D1495B",   # red
    "CS":      "#3E6DB5",   # blue
}
# Structure, shield and vacuum-vessel layers: green shades, darkest at the plasma side
_RB_GREEN_ROLES = ("structure", "multiplier", "shield_HT", "shield_LT", "VV")
_RB_GREEN_SHADES = ("#1B5E20", "#2E7D32", "#43A047", "#66BB6A", "#86C98E", "#A5D6A7")


def _rb_green_colors(layers):
    """Green shade of each structure / shield / VV layer, by index in ``layers``."""
    order = [i for i, L in enumerate(layers) if L["role"] in _RB_GREEN_ROLES]
    return {gi: _RB_GREEN_SHADES[min(k, len(_RB_GREEN_SHADES) - 1)]
            for k, gi in enumerate(order)}


def _rb_label(L, short=False):
    """Display name of a radial-build layer (legend names of plot_assembly_side_view)."""
    role = L["role"]
    name = L["name"].split("(")[0].strip()
    full = {"SOL": "Scrape-off layer", "FW": "First wall",
            "breeder": "Breeding blanket", "gap": "Gap"}
    abbr = {"SOL": "SOL", "FW": "FW", "breeder": "BB", "gap": "Gap",
            "shield_HT": "HT shield", "shield_LT": "LT shield", "VV": "VV"}
    return (abbr if short else full).get(role, name)


def plot_assembly_side_view(run, save_dir=None, n_cs_modules=None):
    """Poloidal (R-Z) cross-section of the full radial build.

    Layer boundaries use the concept-specific conformal geometry from
    f_radial_build_layers: the plasma-side layers (SOL, first wall) follow
    Miller ellipses expanded by the SOL elongation factor f_kappa_SOL, leaving
    realistic vertical room above and below the plasma for the lower (and, by
    the assumed up/down symmetry of the display, upper) X-point regions; the
    outboard structure / shield / VV / gap layers follow constant-thickness
    offsets of the Princeton-D TF inner face. Layer volumes are the exact
    moment-area volumes that feed the cost model, so the cross-sections drawn
    are consistent with the build that is costed.

    Rendering choices:
      - Fills are drawn as annuli (each layer is the ring between its inner and
        outer contour) with light transparency, so stacked layers never muddy
        each other's colour.
      - Black outlines are drawn only at GROUP boundaries, never around every
        thin layer: plasma, plasma+SOL, first wall, breeding blanket, the whole
        structure/shield/VV block, the TF coil and the CS. Internal shield gaps
        stay white and unoutlined.
      - The SOL is filled white: outside the X-point region it is physically a
        thin vacuum-like layer, so colouring it would be misleading; only its
        outer boundary is drawn, leaving the open region above/below the plasma.
      - CS segmentation via N_sub_CS axial modules (override n_cs_modules).
      - Staircase dimension chain with generous margins so labels never overlap.

    NOTE: second-order in-vessel components are deliberately NOT drawn here.
    The divertor cassette, ports, NBI / RF antennas and diagnostics carry
    little radial-build volume at the 0D level and would clutter the schematic.
    The divertor volume is still accounted for separately (f_radial_build_layers
    returns V_divertor, used by the cost model); only its drawing is omitted.

    Parameters
    ----------
    run         : dict   D0FUS run output including radial-build keys.
    save_dir    : str or None
    n_cs_modules: int or None   Override for the CS module count.
    """
    from matplotlib.patches import Patch

    # -- Geometry -----------------------------------------------------------
    R0 = float(run["R0"]); a = float(run["a"])
    kappa = float(run.get("kappa_edge", 1.85))
    delta = float(run.get("delta_edge", 0.33))

    bd = _resolve_build(run)
    b, c_TF, Delta_TF = bd["b"], bd["c_TF"], bd["Delta_TF"]
    c_CS, R_CS_int, R_CS_ext = bd["c_CS"], bd["R_CS_int"], bd["R_CS_ext"]
    f_kappa_SOL = bd["f_kappa_SOL"]
    f_div = bd["f_div_area_fraction"]
    Blanket_choice = bd["Blanket_choice"]

    if n_cs_modules is None:
        n_cs_modules = int(run.get("N_sub_CS", 1))
    n_cs_modules = max(1, int(n_cs_modules))

    (R_bore, R_TF_out, H_TF, _A, _L,
     R_tf_out, Z_tf_out, R_tf_in, Z_tf_in) = f_TF_cross_section(a, b, R0, c_TF, Delta_TF)
    h_tf = H_TF / 2.0

    # Smooth the Princeton-D inner and outer faces for display, and base the
    # build-layer offsets on the *smoothed* inner face. Offsetting the raw inner
    # face inward produces a self-intersecting spike at the concave straight-leg
    # / arc junction; rounding the junction first removes it cleanly, at no cost
    # to the cost model (these display contours are independent of the run's
    # volumes).
    R_tf_out, Z_tf_out = _smooth_closed(R_tf_out, Z_tf_out)
    R_tf_in,  Z_tf_in  = _smooth_closed(R_tf_in,  Z_tf_in)

    theta = np.linspace(0.0, 2.0 * np.pi, 500, endpoint=False)
    R_lcfs = R0 + a * np.cos(theta + np.arcsin(delta) * np.sin(theta))
    Z_lcfs = (kappa * a) * np.sin(theta)

    from .D0FUS_parameterization import radial_build_feasibility
    _availability = radial_build_feasibility(Blanket_choice, b, Delta_TF)
    # Keep one rendering pipeline for feasible and infeasible builds.  The
    # latter has no radial layers, but retains the *identical* coil geometry,
    # palette, legend placement, dimension arrows, axes and title.
    _layers_feasible = bool(_availability["feasible"])
    if _layers_feasible:
        _rb = f_radial_build_layers(
            a=a, b=b, κ=kappa, δ=delta, R0=R0, Delta_TF=Delta_TF,
            f_kappa_SOL=f_kappa_SOL, f_div_area_fraction=f_div,
            R_tf_in=R_tf_in, Z_tf_in=Z_tf_in, Blanket_choice=Blanket_choice,
            delta_BB_IB=float(run.get("delta_BB_IB", 0.50)),
            delta_BB_OB=float(run.get("delta_BB_OB", 0.50)),
            delta_shield_IB=float(run.get("delta_shield_IB", 0.30)),
            delta_shield_OB=float(run.get("delta_shield_OB", 0.30)))
        layers = _rb["layers"]
    else:
        layers = []
    N = len(layers)
    i_breeder = next((i for i, L in enumerate(layers)
                      if L["role"] == "breeder"), None)

    # Layer contours are already nested on common polar rays; independently
    # smoothing them would alter layer widths and can create overlaps.

    # -- Colour scheme ------------------------------------------------------
    ALPHA = _RB_ALPHA
    col_plasma = _RB_COL["plasma"]
    col_sol    = "white"        # SOL drawn as open space (see docstring)
    col_fw     = _RB_COL["FW"]
    col_bb     = _RB_COL["breeder"]
    col_tf     = _RB_COL["TF"]
    col_cs     = _RB_COL["CS"]
    col_gap    = "white"
    # green shades (inner -> outer) for the structure/shield/VV block
    GREEN_ROLES = _RB_GREEN_ROLES
    green_shades = list(_RB_GREEN_SHADES)
    green_order = [i for i, L in enumerate(layers) if L["role"] in GREEN_ROLES]
    green_color = _rb_green_colors(layers)

    def _role_color(i, L):
        r = L["role"]
        if r == "SOL":
            return col_sol, 1.0
        if r == "gap":
            return col_gap, 1.0
        if r == "FW":
            return col_fw, ALPHA
        if r == "breeder":
            return col_bb, ALPHA
        if r in GREEN_ROLES:
            return green_color.get(i, green_shades[-1]), ALPHA
        return "white", 1.0

    def _cl(R, Z):
        """Append the first point so a contour sampled endpoint-free closes."""
        return np.append(R, R[0]), np.append(Z, Z[0])

    def _annulus(R_in, Z_in, R_out, Z_out):
        # Close both loops first: the contours are sampled endpoint-free, so
        # without this a thin unfilled wedge appears at theta = 0 (the outboard,
        # low-field-side midplane) and reads as a white seam in the fill.
        R_out, Z_out = _cl(R_out, Z_out)
        R_in,  Z_in  = _cl(R_in,  Z_in)
        Rp = np.concatenate([R_out, R_in[::-1]])
        Zp = np.concatenate([Z_out, Z_in[::-1]])
        return Rp, Zp

    col_line = "black"
    col_dim = "#333333"
    # CS half-height from the run dict (resolved once by f_H_CS).
    _H_CS_fig = run.get("H_CS")
    if _H_CS_fig is None or not np.isfinite(_H_CS_fig) or _H_CS_fig <= 0:
        _H_CS_fig = np.nan
    h_cs = 0.5 * _H_CS_fig

    # -- Figure -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12.5, 8.2))
    ax.set_facecolor("white")

    # TF coil body: annulus between the inner and outer Princeton-D faces.
    Rp, Zp = _annulus(R_tf_in, Z_tf_in, R_tf_out, Z_tf_out)
    ax.fill(Rp, Zp, fc=col_tf, alpha=ALPHA, ec="none", zorder=4)

    # Radial-build layers as transparent annuli (no per-layer edge).
    zbase = 6
    for i, L in enumerate(layers):
        fc, al = _role_color(i, L)
        Rp, Zp = _annulus(L["R_inner"], L["Z_inner"], L["R_outer"], L["Z_outer"])
        ax.fill(Rp, Zp, fc=fc, alpha=al, ec="none", zorder=zbase + (N - i))

    # Plasma core (closed so the low-field-side seam does not show).
    Rp, Zp = _cl(R_lcfs, Z_lcfs)
    ax.fill(Rp, Zp, fc=col_plasma, alpha=ALPHA, ec="none", zorder=zbase + N + 1)

    # CS: blue winding pack, segmented into N_sub_CS modules.
    # The 2 % inter-module gap is COSMETIC; the physics stack fills H_CS.
    if n_cs_modules == 1:
        ax.add_patch(plt.Rectangle((R_CS_int, -h_cs), c_CS, 2 * h_cs,
                                   fc=col_cs, alpha=ALPHA, ec="none", zorder=4))
    else:
        g_mod = 0.02 * (2 * h_cs)
        mod_h = (2 * h_cs - (n_cs_modules - 1) * g_mod) / n_cs_modules
        for k in range(n_cs_modules):
            z0 = -h_cs + k * (mod_h + g_mod)
            ax.add_patch(plt.Rectangle((R_CS_int, z0), c_CS, mod_h,
                                       fc=col_cs, alpha=ALPHA, ec="none", zorder=4))

    # NOTE: divertor / ports / antennas intentionally not drawn (see docstring).

    # -- Black outlines at GROUP boundaries only ----------------------------
    OUT = dict(color=col_line, lw=0.9, zorder=zbase + N + 4)
    SOL_L = next((L for L in layers if L["role"] == "SOL"), None)
    FW_L = next((L for L in layers if L["role"] == "FW"), None)
    BB_L = layers[i_breeder] if i_breeder is not None else None
    green_outer_L = layers[green_order[-1]] if green_order else BB_L

    def _outline(R, Z):
        Rc, Zc = _cl(R, Z)
        ax.plot(Rc, Zc, **OUT)

    _outline(R_lcfs, Z_lcfs)                                       # plasma
    if SOL_L is not None:
        _outline(SOL_L["R_outer"], SOL_L["Z_outer"])               # plasma+SOL group
    if FW_L is not None:
        _outline(FW_L["R_outer"], FW_L["Z_outer"])                 # first wall
    if BB_L is not None:
        _outline(BB_L["R_outer"], BB_L["Z_outer"])                 # breeding blanket
    if green_outer_L is not None:
        _outline(green_outer_L["R_outer"], green_outer_L["Z_outer"])  # structure/shield/VV
    _outline(R_tf_in, Z_tf_in)                                     # TF inner face
    _outline(R_tf_out, Z_tf_out)                                   # TF outer face

    # CS outline (single frame per module, thin).
    if n_cs_modules == 1:
        ax.add_patch(plt.Rectangle((R_CS_int, -h_cs), c_CS, 2 * h_cs,
                                   fc="none", ec=col_line, lw=0.9, zorder=zbase + N + 4))
    else:
        for k in range(n_cs_modules):
            z0 = -h_cs + k * (mod_h + g_mod)
            ax.add_patch(plt.Rectangle((R_CS_int, z0), c_CS, mod_h,
                                       fc="none", ec=col_line, lw=0.7, zorder=zbase + N + 4))

    ax.axvline(0, color=col_line, lw=0.5, ls="-.", alpha=0.5, zorder=1)
    ax.axhline(0, color=col_line, lw=0.4, ls="-.", alpha=0.4, zorder=1)

    # -- Plasma text tag only (CS / TF now live in the legend) --------------
    ax.text(R0 + 0.05 * a, 0, "Plasma", color="#4A1E63", fontsize=10,
            ha="center", va="center", fontweight="bold", zorder=zbase + N + 6)

    # -- Legend -------------------------------------------------------------
    def _clean(nm):
        return nm.split("(")[0].strip() if "(" in nm else nm

    leg = [Patch(fc=col_plasma, alpha=ALPHA, ec="grey", lw=0.4, label="Plasma")]
    if _layers_feasible:
        leg.append(Patch(fc=col_sol, ec="grey", lw=0.4, label="Scrape-off layer"))
    seen = set()
    for i, L in enumerate(layers):
        r = L["role"]
        if r in ("SOL",):
            continue
        if r == "breeder":
            label, fc, al = "Breeding blanket", col_bb, ALPHA
        elif r == "FW":
            label, fc, al = "First wall", col_fw, ALPHA
        elif r == "gap":
            label, fc, al = "Gap", col_gap, 1.0
        elif r in GREEN_ROLES:
            label, fc, al = _clean(L["name"]), green_color.get(i, green_shades[-1]), ALPHA
        else:
            label, fc, al = _clean(L["name"]), "white", 1.0
        if label in seen:
            continue
        seen.add(label)
        leg.append(Patch(fc=fc, alpha=al, ec="grey", lw=0.4, label=label))
    leg.append(Patch(fc=col_cs, alpha=ALPHA, ec="grey", lw=0.4, label="CS coil"))
    leg.append(Patch(fc=col_tf, alpha=ALPHA, ec="grey", lw=0.4, label="TF coil"))
    ax.legend(handles=leg, loc="center left", bbox_to_anchor=(1.02, 0.5),
              fontsize=9, framealpha=0.95, edgecolor="grey", handlelength=1.4,
              borderpad=0.8, labelspacing=0.5)

    # -- Dimension chain (staircase, generous margins) ----------------------
    arr = dict(arrowstyle="<->", color=col_dim, lw=1.0, mutation_scale=10)
    ext = dict(color=col_dim, lw=0.5, ls="-", alpha=0.5)
    txt = dict(fontsize=8.5, color=col_dim, ha="center", va="top",
               bbox=dict(fc="white", ec="none", alpha=1.0, pad=2.4))
    z_bot = -max(h_tf, h_cs)

    R_TF_in_face = R0 - a - b
    R_pl_ib = R0 - a
    R_pl_ob = R0 + a
    R_blkt_ob = R0 + a + b + Delta_TF

    dims = [
        (r"$\Delta_{\mathrm{CS}}$"     + f" = {c_CS:.2f} m",         R_CS_int,     R_CS_ext,    -h_cs, -h_cs),
        (r"$\Delta_{\mathrm{TF}}$"     + f" = {c_TF:.2f} m",         R_bore,       R_TF_in_face, -h_tf, -h_tf),
        (r"$b$"                         + f" = {b:.2f} m",            R_TF_in_face, R_pl_ib,     -h_tf, -h_tf),
        (r"$b + \Delta_{\mathrm{TF}}$"  + f" = {b + Delta_TF:.2f} m", R_pl_ob,      R_blkt_ob,   -h_tf, -h_tf),
    ]
    dz = 0.95
    z_first = z_bot - 0.85
    for lvl, (label, Rl, Rr, tl, tr) in enumerate(dims):
        z_arr = z_first - lvl * dz
        ax.plot([Rl, Rl], [tl, z_arr + 0.05], **ext, zorder=9)
        ax.plot([Rr, Rr], [tr, z_arr + 0.05], **ext, zorder=9)
        ax.annotate("", xy=(Rr, z_arr), xytext=(Rl, z_arr), arrowprops=arr, zorder=9)
        ax.text((Rl + Rr) / 2, z_arr - 0.16, label, **txt)
    z_dim_bottom = z_first - (len(dims) - 1) * dz

    R_v = R_TF_out + 0.40
    ax.plot([R_TF_out, R_v - 0.03], [h_tf, h_tf], **ext, zorder=9)
    ax.plot([R_TF_out, R_v - 0.03], [-h_tf, -h_tf], **ext, zorder=9)
    ax.annotate("", xy=(R_v, h_tf), xytext=(R_v, -h_tf), arrowprops=arr, zorder=9)
    ax.text(R_v + 0.22, 0, f"$H_{{TF}}$ = {H_TF:.2f} m", rotation=90, fontsize=9,
            color=col_dim, ha="center", va="center",
            bbox=dict(fc="white", ec="none", alpha=1.0, pad=1.6))

    # -- Styling ------------------------------------------------------------
    ax.set_aspect("equal")
    ax.set_xlabel("$R$  [m]", fontsize=11)
    ax.set_ylabel("$Z$  [m]", fontsize=11)
    ax.set_title("Radial build — poloidal cross-section  (CS  /  TF  /  blanket  /  plasma)",
                 fontsize=12, fontweight="bold", pad=12)
    ax.grid(False)
    ax.tick_params(labelsize=10, direction="in")
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
    ax.set_xlim(-0.6, R_TF_out + 1.6)
    ax.set_ylim(z_dim_bottom - 0.8, h_tf + 1.1)
    plt.tight_layout()

    if save_dir is not None:
        fig.savefig(os.path.join(save_dir, "run_assembly_side_view.png"),
                    dpi=130, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig


# ---------------------------------------------------------------------------
# B2b — Midplane radial build (bar from the machine axis to the TF outer face)
# ---------------------------------------------------------------------------

def _midplane_build(run: dict) -> list:
    """
    Midplane radial build of a run, as contiguous segments from R = 0 to the
    outer face of the TF outboard leg.

    Order: CS bore, CS, TF-CS gap (wedging only), TF inboard leg, inboard
    layers (TF -> LCFS), plasma (2a), outboard layers (LCFS -> TF), TF
    outboard leg. The layers and their midplane widths (delta_ib, delta_ob)
    come from radial_layers_effective, as in plot_assembly_side_view; layers
    of zero width are dropped. The outboard stack fills b + Delta_TF, its last
    gap taking the remaining space. The outboard leg has the inboard thickness
    c_TF, as in f_TF_cross_section. When the mandatory layers do not fit
    (radial_build_feasibility), each side is a single 'build' segment.

    Parameters
    ----------
    run : dict   D0FUS run output.

    Returns
    -------
    list of dict, inboard to outboard, each with: name, short (abbreviated
    name), role, R_in, R_out [m], color, alpha.
    """
    R0, a = float(run["R0"]), float(run["a"])
    bd = _resolve_build(run)
    b, c_TF, Delta_TF = bd["b"], bd["c_TF"], bd["Delta_TF"]
    if radial_build_feasibility(bd["Blanket_choice"], b, Delta_TF)["feasible"]:
        layers = radial_layers_effective(
            bd["Blanket_choice"], b, Delta_TF,
            float(run.get("delta_BB_IB", 0.50)), float(run.get("delta_BB_OB", 0.50)),
            float(run.get("delta_shield_IB", 0.30)), float(run.get("delta_shield_OB", 0.30)))
    else:
        layers = []
    green = _rb_green_colors(layers)

    def _seg(name, short, role, R_in, R_out, color, alpha=_RB_ALPHA):
        return dict(name=name, short=short, role=role, R_in=float(R_in),
                    R_out=float(R_out), color=color, alpha=alpha)

    def _stack(R_start, side, budget, order):
        if not layers:
            return ([_seg("Blanket and shield", "Build", "build", R_start,
                          R_start + budget, "#D9D9D9", 1.0)] if budget > 1e-9 else [])
        segs, R = [], R_start
        for i in order:
            L = layers[i]
            width = float(L["delta_" + side])
            if width <= 1e-9:
                continue
            if L["role"] in ("SOL", "gap"):
                color, alpha = "white", 1.0
            elif L["role"] in ("FW", "breeder"):
                color, alpha = _RB_COL[L["role"]], _RB_ALPHA
            else:
                color, alpha = green.get(i, _RB_GREEN_SHADES[-1]), _RB_ALPHA
            segs.append(_seg(_rb_label(L), _rb_label(L, short=True), L["role"], R,
                             R + width, color, alpha))
            R += width
        return segs

    gap_eff = bd["Gap"] if run.get("Choice_Buck_Wedg", "Wedging") == "Wedging" else 0.0
    R_TF_in = bd["R_TF_in"]                     # plasma-side face of the TF inboard leg
    R_ob = R0 + a + b + Delta_TF                # plasma-side face of the TF outboard leg
    segs = [_seg("CS bore", "Bore", "bore", 0.0, bd["R_CS_int"], "#EFEFEF", 1.0),
            _seg("CS", "CS", "CS", bd["R_CS_int"], bd["R_CS_ext"], _RB_COL["CS"])]
    if gap_eff > 0:
        segs.append(_seg("TF-CS gap", "Gap", "gap", bd["R_CS_ext"],
                         bd["R_CS_ext"] + gap_eff, "white", 1.0))
    segs.append(_seg("TF inboard leg", "TF", "TF", R_TF_in - c_TF, R_TF_in, _RB_COL["TF"]))
    segs += _stack(R_TF_in, "ib", b, range(len(layers) - 1, -1, -1))
    segs.append(_seg("Plasma", "Plasma", "plasma", R0 - a, R0 + a, _RB_COL["plasma"]))
    segs += _stack(R0 + a, "ob", b + Delta_TF, range(len(layers)))
    segs.append(_seg("TF outboard leg", "TF", "TF", R_ob, bd["R_TF_out"], _RB_COL["TF"]))
    return segs


def plot_radial_build(run: dict, save_dir: str | None = None) -> None:
    """
    Midplane radial build: bar from the machine axis to the TF outer face.

    Top: the whole build at scale (CS bore, CS, TF legs, inboard and outboard
    layers, plasma), with the inboard build b, the outboard build b + Delta_TF
    and the major radius R0. Bottom: zooms on the inboard (TF -> LCFS) and
    outboard (LCFS -> TF) layers, each layer labelled with its width (above the
    bar, with a leader line, when the layer is too thin).
    Same layers and colours as plot_assembly_side_view (see _midplane_build).
    White segments are empty: scrape-off layer and gaps.

    Parameters
    ----------
    run      : dict          D0FUS run output.
    save_dir : str or None   Saves run_radial_build.png there; otherwise shown.
    """
    segs = _midplane_build(run)
    R0, a = float(run["R0"]), float(run["a"])
    bd = _resolve_build(run)
    b, Delta_TF = bd["b"], bd["Delta_TF"]
    R_TF_in, R_end = bd["R_TF_in"], segs[-1]["R_out"]
    R_ob = R0 + a + b + Delta_TF
    i_pl = next(i for i, s in enumerate(segs) if s["role"] == "plasma")
    ib = [s for s in segs[:i_pl] if s["R_in"] >= R_TF_in - 1e-9]
    ob = [s for s in segs[i_pl + 1:] if s["R_out"] <= R_ob + 1e-9]

    # Fixed layout in inches, so that the label fit tests of _bar are exact
    fig_w, fig_h = 9.0, 4.95
    x0, w_main, w_zoom, gap = 0.4, 8.35, 3.95, 0.45
    h_main, h_zoom = 1.45, 1.7
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([x0 / fig_w, 3.05 / fig_h, w_main / fig_w, h_main / fig_h])
    ax_ib = fig.add_axes([x0 / fig_w, 0.5 / fig_h, w_zoom / fig_w, h_zoom / fig_h])
    ax_ob = fig.add_axes([(x0 + w_zoom + gap) / fig_w, 0.5 / fig_h, w_zoom / fig_w,
                          h_zoom / fig_h])

    def _text_w(text, size):
        """Approximate length of the longest line of a label [in] (0.6 em per glyph)."""
        return 0.6 * size / 72.0 * max(len(t) for t in text.split("\n"))

    def _spread(want, widths, lo, hi):
        """Centres of labels of given widths, wanted at increasing positions, without
        overlap and inside [lo, hi]. Overlapping labels merge into a cluster centred
        on the mean of their wanted positions."""
        def _place(cl):
            total = sum(widths[i] for i in cl)
            x = max(lo, min(float(np.mean([want[i] for i in cl])) - 0.5 * total,
                            hi - total))
            centres = []
            for i in cl:
                centres.append(x + 0.5 * widths[i])
                x += widths[i]
            return centres
        clusters, k = [[i] for i in range(len(want))], 0
        while k < len(clusters) - 1:
            left, right = clusters[k], clusters[k + 1]
            if (_place(left)[-1] + 0.5 * widths[left[-1]]
                    > _place(right)[0] - 0.5 * widths[right[0]] + 1e-12):
                clusters[k] = left + clusters.pop(k + 1)
                k = max(k - 1, 0)       # the merged cluster may now reach its left neighbour
            else:
                k += 1
        return [c for cl in clusters for c in _place(cl)]

    def _bar(axis, items, y_top, axis_w, axis_h, x_lo, x_hi, size, digits, above):
        """Bar of segments on y in [0, 1], ylim (-0.02, y_top). Labels inside: two
        lines, horizontal then vertical, full name then abbreviation, then one vertical
        line. Else above the bar (zooms only), spread apart, with leader lines."""
        axis.set_xlim(x_lo, x_hi)
        axis.set_ylim(-0.02, y_top)
        per_m = axis_w / (x_hi - x_lo)                      # inches per metre
        bar_h = axis_h / (y_top + 0.02)                     # bar height [in]
        line = 1.3 * size / 72.0                            # width of one vertical line [in]
        tops = []                                           # labels placed above the bar
        for s in items:
            w = s["R_out"] - s["R_in"]
            axis.add_patch(plt.Rectangle((s["R_in"], 0.0), w, 1.0, fc=s["color"],
                                         alpha=s["alpha"], ec="none", zorder=2))
            axis.plot([s["R_in"], s["R_in"]], [0.0, 1.0], color="grey", lw=0.4, zorder=3)
            width = (f"2a = {w:.{digits}f} m" if s["role"] == "plasma"
                     else f"{w:.{digits}f} m")
            seg_in, xc = w * per_m, 0.5 * (s["R_in"] + s["R_out"])
            tries = [(f"{name}\n{width}", rot) for name in (s["name"], s["short"])
                     for rot in (0, 90)]
            tries += [(f"{name} {width}", 90) for name in (s["name"], s["short"])]
            for text, rot in tries:
                n_lines = text.count("\n") + 1
                fits = (_text_w(text, size) <= 0.9 * seg_in if rot == 0 else
                        _text_w(text, size) <= 0.9 * bar_h and n_lines * line <= seg_in)
                if fits:
                    axis.text(xc, 0.5, text, ha="center", va="center", fontsize=size,
                              rotation=rot, linespacing=1.25, zorder=5)
                    break
            else:
                if above:
                    # One line if it fits in the space above the bar, else two
                    text = f"{s['short']} {width}"
                    if _text_w(text, size - 1) > (y_top - 1.16) * bar_h:
                        text = f"{s['short']}\n{width}"
                    tops.append((xc, text))
        if tops:
            # Width of each vertical label [m]: its lines at size - 1, plus a small gap
            widths = [((t.count("\n") + 1) * 1.35 * (size - 1) / 72.0 + 0.015) / per_m
                      for _, t in tops]
            for (xc, text), x in zip(tops, _spread([xc for xc, _ in tops], widths,
                                                   x_lo, x_hi)):
                axis.plot([xc, xc, x, x], [1.0, 1.03, 1.12, 1.15], color="grey", lw=0.5,
                          zorder=3)
                axis.text(x, 1.16, text, ha="center", va="bottom", fontsize=size - 1,
                          rotation=90, linespacing=1.1, zorder=5)
        axis.plot([items[-1]["R_out"]] * 2, [0.0, 1.0], color="grey", lw=0.4, zorder=3)
        axis.add_patch(plt.Rectangle((items[0]["R_in"], 0.0),
                                     items[-1]["R_out"] - items[0]["R_in"], 1.0,
                                     fc="none", ec="black", lw=0.8, zorder=4))
        axis.set_yticks([])
        for side in ("left", "right", "top"):
            axis.spines[side].set_visible(False)
        axis.tick_params(labelsize=9, direction="out")
        axis.set_xlabel("$R$  [m]", fontsize=10)

    # -- Whole build ----------------------------------------------------------
    pad = 0.01 * R_end
    _bar(ax, segs, 1.62, w_main, h_main, -pad, R_end + pad, 9, 2, above=False)

    def _span(R1, R2, label):
        ax.annotate("", xy=(R2, 1.2), xytext=(R1, 1.2), zorder=6,
                    arrowprops=dict(arrowstyle="<->", color="#333333", lw=0.9,
                                    mutation_scale=9, shrinkA=0, shrinkB=0))
        ax.text(0.5 * (R1 + R2), 1.26, label, ha="center", va="bottom", fontsize=9,
                color="#333333", zorder=6)

    _span(R_TF_in, R0 - a, f"$b$ = {b:.2f} m")
    _span(R0 + a, R_ob, f"$b + \\Delta_{{TF}}$ = {b + Delta_TF:.2f} m")
    for y1, y2 in ((0.0, 0.27), (0.73, 1.0)):              # R0 line, broken at the label
        ax.plot([R0, R0], [y1, y2], color="black", lw=0.8, ls="--", zorder=6)
    ax.text(R0, 1.06, f"$R_0$ = {R0:.2f} m", ha="center", va="bottom", fontsize=9,
            zorder=6)

    # -- Zooms on the inboard and outboard layers ----------------------------
    zooms = ((ax_ib, ib, "Inboard, TF to LCFS", f"$b$ = {b:.3f} m"),
             (ax_ob, ob, "Outboard, LCFS to TF",
              f"$b + \\Delta_{{TF}}$ = {b + Delta_TF:.3f} m"))
    for axis, items, title, total in zooms:
        if not items:                                       # no radial space on that side
            axis.set_axis_off()
            continue
        lo, hi = items[0]["R_in"], items[-1]["R_out"]
        pz = 0.02 * (hi - lo)
        _bar(axis, items, 2.25, w_zoom, h_zoom, lo - pz, hi + pz, 8, 3, above=True)
        for x, text, ha in ((0.0, title, "left"), (1.0, total, "right")):
            axis.text(x, 1.03, text, transform=axis.transAxes, ha=ha, va="bottom",
                      fontsize=9.5, fontweight="bold")
        axis.xaxis.set_major_locator(plt.MaxNLocator(6))

    Bmax = run.get("B_max")
    head = f"Midplane radial build:  $R_0$ = {R0:.2f} m,  $a$ = {a:.2f} m"
    if Bmax is not None and np.isfinite(Bmax):
        head += f",  $B_{{max,TF}}$ = {float(Bmax):.1f} T"
    head += f",  {run.get('Choice_Buck_Wedg', 'Wedging')}"
    fig.text(x0 / fig_w, (fig_h - 0.12) / fig_h, head, ha="left", va="top", fontsize=11,
             fontweight="bold")
    _save_or_show(fig, save_dir, "run_radial_build")


def plot_blanket_concepts_comparison(save_dir: str | None = None) -> None:
    """
    Compare the breeding-blanket concepts defined in BLANKET_CONCEPTS.

    Left panel : TBR(delta_BZ) saturation curves
                     TBR = TBR_max * (1 - exp(-delta_BZ / delta_e)),
                     delta_e = delta_BB_sat / ln(20)
                 for the breeder/multiplier-zone thickness delta_BZ, one
                 curve per concept (dotted vertical line at delta_BB_sat).
    Right panel: grouped bars comparing TBR_max and the blanket energy
                 multiplication factor M_blanket across concepts.

    This figure is independent of any specific run — it summarises the
    concept database only.

    Parameters
    ----------
    save_dir : str or None
    """
    concepts = list(BLANKET_CONCEPTS.keys())
    colors   = plt.cm.tab10(np.linspace(0.0, 1.0, len(concepts)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # ── Left: TBR(delta_BZ) saturation curves ───────────────────────────
    delta_BZ = np.linspace(0.0, 1.2, 200)
    for c, col in zip(concepts, colors):
        concept   = BLANKET_CONCEPTS[c]
        delta_e   = concept["delta_BB_sat"] / np.log(20.0)
        TBR_curve = concept["TBR_max"] * (1.0 - np.exp(-delta_BZ / delta_e))
        ax1.plot(delta_BZ, TBR_curve, color=col, lw=2, label=c)
        # YS053: a lw=0.8 / alpha=0.6 ces marqueurs de saturation se confondaient
        # avec le quadrillage. Trait plus epais, opacite pleine et tirets longs.
        ax1.axvline(concept["delta_BB_sat"], color=col, lw=1.6,
                    ls=(0, (6, 3)), alpha=0.95, zorder=3)

    ax1.axhline(1.0, color="grey", lw=1.0, ls="--", alpha=0.7)
    ax1.set_xlabel(r"Breeder/multiplier-zone thickness  $\delta_{BZ}$  [m]", fontsize=11)
    ax1.set_ylabel("Tritium breeding ratio (TBR)", fontsize=11)
    ax1.set_title("TBR saturation curves", fontsize=12, fontweight="bold")
    ax1.set_xlim(0, 1.2)
    ax1.set_ylim(0, 1.6)
    ax1.legend(fontsize=9, loc="lower right")
    # YS053: grille attenuee pour que les marqueurs de saturation passent devant.
    ax1.grid(alpha=0.18, lw=0.6, zorder=0)

    # ── Right: TBR_max and M_blanket comparison bars ────────────────────
    x     = np.arange(len(concepts))
    width = 0.38
    TBR_max_vals = [BLANKET_CONCEPTS[c]["TBR_max"]   for c in concepts]
    M_bl_vals    = [BLANKET_CONCEPTS[c]["M_blanket"] for c in concepts]

    bars1 = ax2.bar(x - width / 2, TBR_max_vals, width, color="#4477AA", label="TBR_max")
    ax2.axhline(1.0, color="grey", lw=1.0, ls="--", alpha=0.7)
    ax2.set_ylabel("TBR$_{max}$  [-]", fontsize=11, color="#4477AA")
    ax2.set_ylim(0, 1.6)
    ax2.tick_params(axis="y", labelcolor="#4477AA")

    ax2b  = ax2.twinx()
    bars2 = ax2b.bar(x + width / 2, M_bl_vals, width, color="#CC6677", label="M_blanket")
    ax2b.set_ylabel("$M_{blanket}$  [-]", fontsize=11, color="#CC6677")
    ax2b.set_ylim(0, 1.6)
    ax2b.tick_params(axis="y", labelcolor="#CC6677")

    ax2.set_xticks(x)
    ax2.set_xticklabels(concepts, fontsize=10)
    ax2.set_title(r"TBR$_{max}$ and energy multiplication $M_{blanket}$", fontsize=12, fontweight="bold")
    ax2.legend([bars1, bars2], ["TBR_max", "M_blanket"], fontsize=9, loc="upper right")

    fig.suptitle("Breeding-blanket concept comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save_or_show(fig, save_dir, "blanket_concepts_comparison")


# ---------------------------------------------------------------------------
# B3 — CS solenoid cross-section (R–Z plane)
# ---------------------------------------------------------------------------

def plot_CS_cross_section(
    run: dict,
    save_dir: str | None = None,
) -> None:
    """
    Draw a full poloidal cross-section of the central solenoid (R-Z plane).

    The view cuts through the machine axis, showing both the left (-R) and
    right (+R) halves of the CS as two black rectangular winding packs
    symmetric about the tokamak axis (R = 0).  A light grey background
    rectangle behind each half conveys the CS envelope.  The central bore
    is left white.

    The figure uses a technical-drawing black-and-white style consistent
    with ``plot_TF_side_view``.

    Parameters
    ----------
    run      : dict   D0FUS run output including radial build keys.
    save_dir : str or None

    References
    ----------
    ITER Technical Basis, IAEA NF 40 (2001), §2.2.
    Sarasola et al., IEEE Trans. Appl. Supercond. 33, 1-5 (2023).
    """

    a          = float(run["a"])
    kappa_edge = float(run.get("kappa_edge", 1.85))
    bd = _resolve_build(run)

    R_CS_int = bd["R_CS_int"]          # Inner radius of winding pack [m]
    R_CS_ext = bd["R_CS_ext"]          # Outer radius of winding pack [m]
    c_CS     = bd["c_CS"]              # Winding-pack radial thickness [m]
    # CS height from the run dict (resolved once by f_H_CS).
    H_CS     = run.get("H_CS")
    if H_CS is None or not np.isfinite(H_CS) or H_CS <= 0:
        H_CS = np.nan
    h_cs     = H_CS / 2.0

    # ── Black-and-white colour scheme (matches TF side view) ────────
    col_wp   = "black"                 # Winding-pack fill
    col_bg   = "#D8D8D8"              # Light grey CS envelope background
    col_line = "black"                 # Contour lines
    col_dim  = "#333333"               # Dimension annotations

    # ── Create figure ───────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5.5, 6))

    # --- Continuous grey CS body visible behind the cut plane ---
    # One rectangle spanning from -R_CS_ext to +R_CS_ext mimics the
    # full solenoid cylinder seen in the background of the cross-section.
    ax.add_patch(Rectangle(
        (-R_CS_ext, -h_cs), 2 * R_CS_ext, H_CS,
        facecolor=col_bg, edgecolor="none", zorder=1,
    ))

    # --- Black winding-pack rectangles (left and right halves) ---
    for sign in (+1, -1):
        wp_x = R_CS_int if sign > 0 else -R_CS_ext
        ax.add_patch(Rectangle(
            (wp_x, -h_cs), c_CS, H_CS,
            facecolor=col_wp, edgecolor=col_line, lw=1.5, zorder=3,
        ))

    # --- Machine axis (vertical dash-dot line at R = 0) ---
    ax.axvline(0, color=col_line, lw=0.5, ls="-.", alpha=0.4, zorder=1)

    # --- Midplane axis (horizontal dash-dot line at Z = 0) ---
    ax.axhline(0, color=col_line, lw=0.4, ls="-.", alpha=0.4, zorder=1)

    # ── Dimension annotations (engineering-drawing style) ───────────
    arr_kw = dict(arrowstyle="<->", color=col_dim, lw=0.9,
                  mutation_scale=10)
    ext_kw = dict(color=col_dim, lw=0.4, ls="-", alpha=0.5)
    lbl_kw = dict(fontsize=9, color=col_dim, ha="center",
                  bbox=dict(fc="white", ec="none", alpha=1.0, pad=1.5))

    # --- 1. c_CS — winding-pack radial thickness (below right half) ---
    z_dim1 = -h_cs - 0.35
    ax.plot([R_CS_int, R_CS_int], [-h_cs, z_dim1 - 0.05], **ext_kw, zorder=9)
    ax.plot([R_CS_ext, R_CS_ext], [-h_cs, z_dim1 - 0.05], **ext_kw, zorder=9)
    ax.annotate("", xy=(R_CS_ext, z_dim1), xytext=(R_CS_int, z_dim1),
                arrowprops=arr_kw, zorder=9)
    ax.text((R_CS_int + R_CS_ext) / 2, z_dim1 - 0.22,
            f"$c_{{CS}}$ = {c_CS:.3f} m", va="top", **lbl_kw)

    # --- 2. 2·R_CS_ext — full outer diameter (further below) ---
    z_dim2 = z_dim1 - 0.8
    ax.plot([-R_CS_ext, -R_CS_ext], [z_dim1 - 0.05, z_dim2 - 0.05],
            **ext_kw, zorder=9)
    ax.plot([ R_CS_ext,  R_CS_ext], [z_dim1 - 0.05, z_dim2 - 0.05],
            **ext_kw, zorder=9)
    ax.annotate("", xy=(R_CS_ext, z_dim2), xytext=(-R_CS_ext, z_dim2),
                arrowprops=arr_kw, zorder=9)
    ax.text(0, z_dim2 - 0.22,
            f"$2\\,R_{{ext}}$ = {2 * R_CS_ext:.3f} m", va="top", **lbl_kw)

    # --- 3. H_CS — total height (left side) ---
    R_vann = -R_CS_ext - 0.35
    ax.plot([-R_CS_ext, R_vann - 0.03], [ h_cs,  h_cs], **ext_kw, zorder=9)
    ax.plot([-R_CS_ext, R_vann - 0.03], [-h_cs, -h_cs], **ext_kw, zorder=9)
    ax.annotate("", xy=(R_vann, h_cs), xytext=(R_vann, -h_cs),
                arrowprops=arr_kw, zorder=9)
    ax.text(R_vann - 0.18, 0,
            f"$H_{{CS}}$ = {H_CS:.2f} m", rotation=90,
            fontsize=9, color=col_dim, ha="center", va="center",
            bbox=dict(fc="white", ec="none", alpha=1.0, pad=1.5))

    # --- 4. R_CS_int — bore radius (top, right side only) ---
    z_top = h_cs + 0.30
    ax.plot([0, 0],          [h_cs, z_top + 0.05], **ext_kw, zorder=9)
    ax.plot([R_CS_int, R_CS_int], [h_cs, z_top + 0.05], **ext_kw, zorder=9)
    ax.annotate("", xy=(R_CS_int, z_top), xytext=(0, z_top),
                arrowprops=arr_kw, zorder=9)
    ax.text(R_CS_int / 2, z_top + 0.18,
            f"$R_{{int}}$ = {R_CS_int:.3f} m", va="bottom", **lbl_kw)

    # ── Axes styling (matches TF side view) ─────────────────────────
    ax.set_aspect("equal")
    ax.set_xlabel("$R$  [m]", fontsize=11)
    ax.set_ylabel("$Z$  [m]", fontsize=11)
    ax.set_title(
        "CS solenoid — poloidal cross-section",
        fontsize=12, fontweight="bold", pad=10,
    )
    ax.grid(False)
    ax.tick_params(labelsize=10, direction="in")
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    # Axis limits — generous padding to avoid label clipping
    x_min = R_vann - 1.60             # Left of H_CS label
    x_max = R_CS_ext + 1.70           # Right margin
    y_min = z_dim2 - 1.15             # Below 2·R_ext label
    y_max = z_top + 1.15              # Above R_int label
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    plt.tight_layout()
    _save_or_show(fig, save_dir, "run_CS_cross_section")


# =============================================================================
# B3 — 3D machine concept view (PyVista)
# =============================================================================
#
# Three-dimensional rendering of the converged D0FUS design, with a one-third
# toroidal wedge cut away so the poloidal cross-section exposes the internal
# elements.  Adapted from the WEST concept-figure generator (T. Auclair);
# geometry is driven entirely by the run dict:
#
#   - plasma        : Miller LCFS (kappa_edge, delta_edge from the run),
#                     nested flux surfaces on the cut faces drawn with the
#                     D0FUS PCHIP shaping profiles kappa(rho), delta(rho)
#   - TF coils      : Princeton-D contour from f_TF_cross_section (radial
#                     build c_TF, Delta_TF), N_TF coils from the ripple
#                     criterion; toroidal width from the wedged-vault
#                     contact condition w = 2 pi R_leg / N_TF
#   - CS            : solenoid R_CS_int -> R_CS_ext from the radial build
#                     (flux-swing sizing), height convention shared with
#                     plot_CS_cross_section, clamped inside the TF bore
#   - PF coils      : ILLUSTRATIVE ONLY.  D0FUS does not size the PF set;
#                     a generic ITER-like set of six ring coils is placed
#                     automatically along the TF outer contour, scaled to
#                     the machine size, for visual completeness.
#
# PyVista (VTK) is an OPTIONAL dependency: if it is not installed the figure
# is skipped with a message and the rest of the figure bank is unaffected.
# ---------------------------------------------------------------------------

# Palette (soft pastels) and technical-drawing edge style
_PV3D_PLASMA_COL = "#c9b6e8"
_PV3D_TF_COL     = "#f6bcb6"
_PV3D_CS_COL     = "#b6cfec"
_PV3D_PF_COL     = "#bcdfbe"
_PV3D_EDGE_COL   = "#1a1a1a"
_PV3D_EDGE_LW    = 2.2
_PV3D_FLUX_COL   = "#6a4a9e"          # darker violet: flux surfaces and axis
_PV3D_FLUX_FRACS = (0.3, 0.55, 0.8)   # nested flux-surface radii (frac of LCFS)
_PV3D_HUMAN_COL  = "#3f3f49"          # near-black grey: human scale figure
_PV3D_HUMAN_H    = 2.0                # reference human height [m]
_PV3D_PLINTH_COL = "#b9bec7"          # light grey: pedestal disk underfoot

# Wedge and camera conventions (one-third cut, centred on the viewer)
_PV3D_GAP_CENTER_DEG = -60.0
_PV3D_GAP_HALF_DEG   = 60.0
_PV3D_CAM_AZIM_DEG   = -60.0
_PV3D_CAM_ELEV_DEG   = 24.0


def _pv3d_keep_range():
    """Kept toroidal interval [phi0, phi1] (rad) once the wedge is removed."""
    gc = np.deg2rad(_PV3D_GAP_CENTER_DEG)
    gh = np.deg2rad(_PV3D_GAP_HALF_DEG)
    return gc + gh, gc - gh + 2.0 * np.pi


def _pv3d_grid(pv, X, Y, Z):
    """Wrap coordinate arrays of shape (m, n) as a PyVista StructuredGrid."""
    g = pv.StructuredGrid()
    g.points = np.stack([X.ravel(order="F"), Y.ravel(order="F"),
                         Z.ravel(order="F")], axis=1)
    g.dimensions = (X.shape[0], X.shape[1], 1)
    return g


def _pv3d_rect_tube(cx, cy, cz, half_n, half_b, refx, refy, refz, closed=True):
    """
    Surface of a rectangular-section conductor swept along a 3D centreline.

    (cx, cy, cz) is the centreline; half_n and half_b are the half-widths
    along the local in-plane normal and along the projected reference
    direction (refx, refy, refz).  Returns (X, Y, Z) of shape (5, n): the
    closed rectangular section at each centreline point.
    """
    P = np.stack([cx, cy, cz], axis=1)
    if closed and np.allclose(P[0], P[-1]):
        P = P[:-1]                    # drop the duplicated closing point
    n = len(P)
    if closed:
        T = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
    else:
        T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    ref = np.stack([np.broadcast_to(refx, (len(cx),))[:n],
                    np.broadcast_to(refy, (len(cx),))[:n],
                    np.broadcast_to(refz, (len(cx),))[:n]], axis=1).astype(float)
    B = ref - np.sum(ref * T, axis=1, keepdims=True) * T
    B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-12
    Nv = np.cross(T, B)
    corners = [(1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1)]
    X = np.empty((5, n)); Y = np.empty((5, n)); Z = np.empty((5, n))
    for i, (sN, sB) in enumerate(corners):
        C = P + half_n * sN * Nv + half_b * sB * B
        X[i], Y[i], Z[i] = C[:, 0], C[:, 1], C[:, 2]
    if closed:                        # re-close the swept surface cleanly
        X = np.concatenate([X, X[:, :1]], axis=1)
        Y = np.concatenate([Y, Y[:, :1]], axis=1)
        Z = np.concatenate([Z, Z[:, :1]], axis=1)
    return X, Y, Z


def _pv3d_add_edges(pv, pl, mesh, angle=45.0):
    """Black feature/boundary edges, for the technical-drawing look."""
    import warnings as _warnings
    with _warnings.catch_warnings():
        # PyVistaFutureWarning subclasses Warning directly (not
        # FutureWarning), so the whole Warning category is silenced in
        # this tight scope only.
        _warnings.simplefilter("ignore")
        surf = mesh.extract_surface().clean(tolerance=1e-6)
    edges = surf.extract_feature_edges(feature_angle=angle, boundary_edges=True,
                                       non_manifold_edges=False,
                                       manifold_edges=False)
    if edges.n_points:
        pl.add_mesh(edges, color=_PV3D_EDGE_COL, line_width=_PV3D_EDGE_LW,
                    render_lines_as_tubes=True)


def _pv3d_add_tube(pv, pl, cx, cy, cz, half_n, half_b, ref, color, closed=True):
    """Swept rectangular-section conductor with edge overlay and end caps."""
    X, Y, Z = _pv3d_rect_tube(cx, cy, cz, half_n, half_b,
                              ref[0], ref[1], ref[2], closed)
    g = _pv3d_grid(pv, X, Y, Z)
    pl.add_mesh(g, color=color, smooth_shading=False,
                specular=0.2, specular_power=10, diffuse=0.85, ambient=0.3)
    _pv3d_add_edges(pv, pl, g)
    if not closed:
        # Cap the two open ends with the rectangular section, so the
        # conductor reads as a solid bar rather than a hollow duct.
        for idx in (0, -1):
            pts = np.stack([X[:4, idx], Y[:4, idx], Z[:4, idx]], axis=1)
            cap = pv.PolyData(pts, faces=np.array([4, 0, 1, 2, 3]))
            pl.add_mesh(cap, color=color, specular=0.1, diffuse=0.85,
                        ambient=0.4)
            loop = np.vstack([pts, pts[:1]])
            pl.add_mesh(pv.lines_from_points(loop), color=_PV3D_EDGE_COL,
                        line_width=_PV3D_EDGE_LW, render_lines_as_tubes=True)


def _pv3d_add_cap(pv, pl, R, Z, phi_c, color, edge=True, opacity=1.0):
    """Filled, triangulated cross-section polygon in the plane phi = phi_c."""
    pts = np.stack([R * np.cos(phi_c), R * np.sin(phi_c), Z], axis=1)
    n = len(pts)
    poly = pv.PolyData(pts, faces=np.concatenate([[n], np.arange(n)]))
    poly = poly.triangulate()
    pl.add_mesh(poly, color=color, specular=0.1, diffuse=0.85, ambient=0.4,
                opacity=opacity)
    if edge:
        loop = np.vstack([pts, pts[:1]])
        pl.add_mesh(pv.lines_from_points(loop), color=_PV3D_EDGE_COL,
                    line_width=_PV3D_EDGE_LW, render_lines_as_tubes=True)


def _pv3d_cyl_sector(pv, pl, r_in, r_out, z_lo, z_hi, color):
    """Thick-walled cylinder sector (solenoid) over the kept toroidal range,
    with winding-pack cut faces on both cut planes."""
    phi0, phi1 = _pv3d_keep_range()
    tt = np.linspace(phi0, phi1, 80)
    zz = np.array([z_lo, z_hi])
    TT, ZZ = np.meshgrid(tt, zz)
    for r in (r_in, r_out):
        wall = _pv3d_grid(pv, r * np.cos(TT), r * np.sin(TT), ZZ)
        pl.add_mesh(wall, color=color, specular=0.25, diffuse=0.85,
                    ambient=0.35)
        _pv3d_add_edges(pv, pl, wall)
    rr = np.array([r_in, r_out])
    RR, TT2 = np.meshgrid(rr, tt)
    for zc in (z_lo, z_hi):
        ann = _pv3d_grid(pv, RR * np.cos(TT2), RR * np.sin(TT2),
                         np.full_like(RR, zc))
        pl.add_mesh(ann, color=color, specular=0.25, diffuse=0.85,
                    ambient=0.35)
    for pc in (phi0, phi1):           # winding-pack cut faces
        Rw = np.array([r_in, r_out, r_out, r_in])
        Zw = np.array([z_lo, z_lo, z_hi, z_hi])
        _pv3d_add_cap(pv, pl, Rw, Zw, pc, color)


def _pv3d_d_centreline(R_out, Z_out, R_in, Z_in, frac=0.030, n=400):
    """
    Winding-pack centreline of a D-shaped TF coil in the poloidal plane.

    Midway between the outer and inner Princeton-D contours (which share the
    same sampling by construction of the constant-thickness offset).  The
    contour is smoothed periodically to round the slope discontinuity where
    the straight inboard leg meets the arcs (otherwise the local sweep frame
    twists at the junction and produces jagged edge artefacts), then
    resampled uniformly in arc length.
    """
    R_c = 0.5 * (np.asarray(R_out) + np.asarray(R_in))
    Z_c = 0.5 * (np.asarray(Z_out) + np.asarray(Z_in))
    R_c, Z_c = _smooth_closed(R_c, Z_c, frac=frac)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(R_c),
                                                  np.diff(Z_c)))])
    su = np.linspace(0.0, s[-1], n)
    return np.interp(su, s, R_c), np.interp(su, s, Z_c)


def _pv3d_add_human(pv, pl, x, y, z_floor, height=_PV3D_HUMAN_H,
                    facing=(1.0, 0.0, 0.0), color=_PV3D_HUMAN_COL):
    """
    Stylised standing human silhouette, used as an absolute size reference.

    The figure is built from primitive solids (sphere head, cylinder torso,
    arms and legs) with classical body proportions, scaled so the TOTAL
    height (feet to top of head) is exactly ``height`` metres (2.0 m by
    default).  It stands on the plane z = z_floor at (x, y); ``facing`` is
    the horizontal direction the figure faces (the shoulder line is drawn
    perpendicular to it).

    Legibility on large machines: the silhouette is drawn in a near-black
    tone with the technical-drawing black outline on every part, standing
    on a light pedestal disk, so the 2 m reference remains findable even
    when the machine is one order of magnitude taller.  The HEIGHT is
    never rescaled.
    """
    h = float(height)
    f = np.array([facing[0], facing[1], 0.0])
    f /= np.linalg.norm(f) + 1e-12
    lat = np.array([-f[1], f[0], 0.0])          # shoulder-line direction
    base = np.array([float(x), float(y), float(z_floor)])

    def _outline(mesh):
        try:
            import warnings as _w
            with _w.catch_warnings():
                _w.simplefilter("ignore")
                pl.add_silhouette(mesh, color=_PV3D_EDGE_COL, line_width=1.6)
        except Exception:
            pass

    def _solid(mesh, col):
        pl.add_mesh(mesh, color=col, smooth_shading=True,
                    specular=0.15, diffuse=0.85, ambient=0.45)
        _outline(mesh)

    def _limb(p_lo, p_hi, radius):
        p_lo = base + p_lo; p_hi = base + p_hi
        centre = 0.5 * (p_lo + p_hi)
        d = p_hi - p_lo
        _solid(pv.Cylinder(center=centre, direction=d, radius=radius,
                           height=float(np.linalg.norm(d)), capping=True),
               color)

    up = np.array([0.0, 0.0, 1.0])
    # Pedestal disk: top face flush with z_floor (the feet stand on it).
    t_pl = 0.012 * h
    _solid(pv.Cylinder(center=base - 0.5 * t_pl * up,
                       direction=(0.0, 0.0, 1.0), radius=0.30 * h,
                       height=t_pl, capping=True), _PV3D_PLINTH_COL)
    # Head: sphere, top tangent to z = z_floor + h (total height exact).
    r_head = 0.065 * h
    _solid(pv.Sphere(radius=r_head, center=base + (h - r_head) * up), color)
    # Torso: shoulders at 0.84 h, hips at 0.50 h.
    _limb(0.50 * h * up, 0.84 * h * up, 0.085 * h)
    # Legs: hip to ground, slightly apart.
    for s in (-1.0, 1.0):
        _limb(s * 0.050 * h * lat, s * 0.050 * h * lat + 0.52 * h * up,
              0.042 * h)
    # Arms: shoulder to mid-thigh, along the body.
    for s in (-1.0, 1.0):
        _limb(s * 0.130 * h * lat + 0.80 * h * up,
              s * 0.140 * h * lat + 0.44 * h * up, 0.030 * h)


def _pv3d_camera(distance, azim_deg=_PV3D_CAM_AZIM_DEG,
                 elev_deg=_PV3D_CAM_ELEV_DEG, focus=(0.0, 0.0, 0.0)):
    """Camera position from spherical angles about the machine centre."""
    az, el = np.deg2rad(azim_deg), np.deg2rad(elev_deg)
    pos = (focus[0] + distance * np.cos(el) * np.cos(az),
           focus[1] + distance * np.cos(el) * np.sin(az),
           focus[2] + distance * np.sin(el))
    return [pos, focus, (0.0, 0.0, 1.0)]


def _pv3d_autotrim(png_path, pad=14):
    """Crop the white margins of a rendered PNG in place (PIL)."""
    from PIL import Image
    im = Image.open(png_path).convert("RGB")
    arr = np.asarray(im)
    ink = (arr < 250).any(axis=2)
    ys, xs = np.where(ink)
    if len(xs) == 0:
        return im.size
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0),
           min(xs.max() + pad + 1, im.width), min(ys.max() + pad + 1, im.height))
    im = im.crop(box)
    im.save(png_path, dpi=(200, 200))
    return im.size


def _pv3d_legend_strip(entries, ncol, path):
    """Render a standalone horizontal legend strip (matplotlib patches)."""
    from matplotlib.patches import Patch
    n_rows = int(np.ceil(len(entries) / max(int(ncol), 1)))
    fig = plt.figure(figsize=(8.4, max(1.2, 0.42 * n_rows + 0.35)))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    handles = [Patch(facecolor=c, edgecolor="black", linewidth=1.4,
                     label=lab) for lab, c in entries]
    ax.legend(handles=handles, loc="center", ncol=ncol, fontsize=13,
              frameon=False, handlelength=1.4, columnspacing=1.8)
    fig.savefig(path, dpi=210)
    plt.close(fig)
    _pv3d_autotrim(path, pad=6)


def _pv3d_stack_legend(legend_path, machine_path, out_png, gap=14):
    """Stack the legend strip above the machine render into one PNG."""
    from PIL import Image
    L = Image.open(legend_path); M = Image.open(machine_path)
    W = max(L.width, M.width)
    canvas = Image.new("RGB", (W, L.height + gap + M.height), "white")
    canvas.paste(L, ((W - L.width) // 2, 0))
    canvas.paste(M, ((W - M.width) // 2, L.height + gap))
    canvas.save(out_png, dpi=(200, 200))


def plot_tokamak_3D(run: dict, save_dir: str | None = None,
                    human: bool = True) -> None:
    """
    3D machine view: plasma, CS, TF cage and illustrative PF set (PyVista).

    The machine is rendered with a one-third toroidal wedge cut away, so the
    poloidal cross-section exposes the plasma flux surfaces and the coil
    build.  All plasma / TF / CS dimensions are taken from the converged
    D0FUS run; the PF ring coils are ILLUSTRATIVE (D0FUS does not size the
    poloidal-field set) and are auto-placed along the TF outer contour.

    A stylised 2 m human silhouette is drawn standing at floor level next to
    the machine (``human=True``, default) as an absolute scale reference.

    Requires PyVista (optional dependency).  If PyVista is not installed the
    figure is skipped with an informative message; the caller is unaffected.

    Parameters
    ----------
    run      : dict   D0FUS run output including radial build keys.
    save_dir : str or None
        If provided, the figure is saved as ``run_tokamak_3D.png``.
        Pass ``None`` to display the rendered image via matplotlib.

    References
    ----------
    Gralnick & Tenney, J. Appl. Phys. 47 (1976) — Princeton-D contour.
    Miller et al., Phys. Plasmas 5 (1998) — flux-surface parameterisation.
    """
    # ── Optional dependency guard ────────────────────────────────────
    try:
        import pyvista as pv
    except ImportError:
        print("  [skip] plot_tokamak_3D: PyVista not installed "
              "(pip install pyvista) — 3D view skipped.")
        return
    pv.OFF_SCREEN = True

    # ── Geometry from the run dict ───────────────────────────────────
    R0         = float(run["R0"])
    a          = float(run["a"])
    kappa_edge = float(run.get("kappa_edge", 1.85))
    delta_edge = float(run.get("delta_edge", 0.33))
    kappa_95   = float(run.get("kappa_95", kappa_edge / 1.12))
    delta_95   = float(run.get("delta_95", delta_edge / 1.5))
    bd         = _resolve_build(run)
    b, c_TF    = bd["b"], bd["c_TF"]
    N_TF       = max(int(bd["N_TF"]), 4)
    Delta_TF   = bd["Delta_TF"]
    R_CS_int, R_CS_ext = bd["R_CS_int"], bd["R_CS_ext"]

    # TF Princeton-D contours (outer face and constant-offset inner face)
    (R_bore, R_TF_out, H_TF, _A_cross, _L_turn,
     R_out, Z_out, R_in, Z_in) = f_TF_cross_section(a, b, R0, c_TF, Delta_TF)

    # Winding-pack centreline: midway between outer and inner contours,
    # smoothed and resampled uniformly in arc length (see helper).
    R_c, Z_c = _pv3d_d_centreline(R_out, Z_out, R_in, Z_in)

    # Toroidal width from the wedged-vault contact condition at the inboard
    # leg centreline (Choice_Buck_Wedg = Wedging convention): adjacent coils
    # touch at radius R_leg = R_bore + c_TF/2.  A 0.96 packing factor leaves
    # a thin visible gap between neighbouring coils.
    w_tor = 0.96 * 2.0 * np.pi * (R_bore + 0.5 * c_TF) / N_TF

    phi0, phi1 = _pv3d_keep_range()

    # ── Miller LCFS parameterisation (edge shaping) ──────────────────
    def _lcfs(theta, frac=1.0):
        """Miller boundary at normalised radius ``frac`` with the D0FUS
        PCHIP shaping profiles kappa(rho), delta(rho)."""
        kap = float(kappa_profile(frac, kappa_edge, kappa_95))
        dlt = float(delta_profile(frac, delta_edge, delta_95))
        r = a * frac
        R = R0 + r * np.cos(theta + np.arcsin(np.clip(dlt, -1, 1))
                            * np.sin(theta))
        Z = kap * r * np.sin(theta)
        return R, Z

    # ── Soft geometric consistency checks (printed, never raising) ───
    th_chk = np.linspace(0.0, 2.0 * np.pi, 720)
    R_lcfs, Z_lcfs = _lcfs(th_chk)
    d_pl_TF = np.min([np.min(np.hypot(R_in - Rp, Z_in - Zp))
                      for Rp, Zp in zip(R_lcfs[::24], Z_lcfs[::24])])
    if not (R_lcfs.max() < R_in.max() and abs(Z_lcfs).max() < Z_in.max()):
        print("  [warn] plot_tokamak_3D: LCFS exceeds the TF bore envelope "
              "— check the radial build inputs.")
    if R_CS_ext > R_bore + 1e-9:
        print("  [warn] plot_tokamak_3D: CS outer face overlaps the TF "
              "inboard leg (R_CS_ext > R_bore).")

    # ── Scene assembly ───────────────────────────────────────────────
    pl = pv.Plotter(off_screen=True, window_size=[1500, 1150])
    pl.set_background("white")

    # Plasma: opaque shaped torus over the kept range, plus cut-face caps
    # decorated with nested flux surfaces and the magnetic axis.
    phi = np.linspace(phi0, phi1, 240)
    th = np.linspace(0.0, 2.0 * np.pi, 160)
    P, T = np.meshgrid(phi, th)
    Rp, Zp = _lcfs(T)
    plasma = _pv3d_grid(pv, Rp * np.cos(P), Rp * np.sin(P), Zp)
    pl.add_mesh(plasma, color=_PV3D_PLASMA_COL, smooth_shading=True,
                specular=0.3, specular_power=16, diffuse=0.85, ambient=0.35)
    try:
        import warnings as _warnings
        with _warnings.catch_warnings():
            # Same rationale as _pv3d_add_edges: PyVistaFutureWarning is
            # not a FutureWarning subclass.
            _warnings.simplefilter("ignore")
            pl.add_silhouette(plasma.extract_surface(), color=_PV3D_EDGE_COL,
                              line_width=_PV3D_EDGE_LW)
    except Exception:
        pass
    thc = np.linspace(0.0, 2.0 * np.pi, 200)
    Rcap, Zcap = _lcfs(thc)
    for pc, side in ((phi0, -1), (phi1, +1)):
        _pv3d_add_cap(pv, pl, Rcap, Zcap, pc, _PV3D_PLASMA_COL)
        # Nested flux surfaces, drawn slightly toward the removed wedge so
        # the thin lines do not z-fight with the filled cross-section.
        eps = 0.008 * side
        for f in _PV3D_FLUX_FRACS:
            Rf, Zf = _lcfs(thc, frac=f)
            pts = np.stack([Rf * np.cos(pc + eps), Rf * np.sin(pc + eps), Zf],
                           axis=1)
            pl.add_mesh(pv.lines_from_points(np.vstack([pts, pts[:1]])),
                        color=_PV3D_FLUX_COL, line_width=1.8,
                        render_lines_as_tubes=True)
        pl.add_mesh(pv.Sphere(radius=0.015 * R0,
                              center=(R0 * np.cos(pc + eps),
                                      R0 * np.sin(pc + eps), 0.0)),
                    color=_PV3D_FLUX_COL)

    # TF coils: Princeton-D winding packs, one every 2 pi / N_TF, keeping
    # those inside the kept range (a coil sits on the first cut plane).
    step = 2.0 * np.pi / N_TF
    ang = phi0 + np.arange(N_TF + 1) * step
    ang = ang[ang <= phi1 + 1e-9]
    for ph in ang:
        cx = R_c * np.cos(ph)
        cy = R_c * np.sin(ph)
        _pv3d_add_tube(pv, pl, cx, cy, Z_c, 0.5 * c_TF, 0.5 * w_tor,
                       (-np.sin(ph), np.cos(ph), 0.0), _PV3D_TF_COL)

    # Central solenoid: annulus R_CS_int -> R_CS_ext from the flux-swing
    # sizing.  Height convention shared with plot_CS_cross_section,
    # clamped inside the TF bore interior.  The CS is drawn segmented into
    # N_sub_CS axial modules (an input: module count and number of independent
    # dump units in the quench model; 1 = monobloc). The 2 % inter-module gap
    # is COSMETIC, as in plot_assembly_side_view.
    # CS height from the run dict (resolved once by f_H_CS). No clamp against
    # the TF envelope: f_H_CS already references it to the TF bore.
    H_CS  = run.get("H_CS")
    if H_CS is None or not np.isfinite(H_CS) or H_CS <= 0:
        H_CS = H_TF - 2.0 * c_TF
    n_mod = max(1, int(run.get("N_sub_CS", 1)))
    g_mod = 0.02 * H_CS if n_mod > 1 else 0.0
    mod_h = (H_CS - (n_mod - 1) * g_mod) / n_mod
    for k in range(n_mod):
        z_lo = -0.5 * H_CS + k * (mod_h + g_mod)
        _pv3d_cyl_sector(pv, pl, R_CS_int, R_CS_ext, z_lo, z_lo + mod_h,
                         _PV3D_CS_COL)

    # PF coils: ILLUSTRATIVE ITER-like set of six ring coils, auto-placed
    # along the TF outer contour at fixed poloidal angles about the TF
    # radial midpoint, offset outward for clearance.  Sections scale with
    # the minor radius.  D0FUS does not size the PF system.
    R_mid = 0.5 * (R_bore + R_TF_out)
    pf_angles_deg = (78.0, 48.0, 15.0, -15.0, -48.0, -78.0)
    pf_sides      = (0.38, 0.44, 0.48, 0.48, 0.44, 0.38)
    ang_contour = np.arctan2(Z_out, R_out - R_mid)
    pf_extent = 0.0
    pf_R_max  = 0.0
    pf_z_min  = 0.0
    for psi_deg, s_fac in zip(pf_angles_deg, pf_sides):
        s = s_fac * a                             # square section side [m]
        psi = np.deg2rad(psi_deg)
        i_near = int(np.argmin(np.abs(np.angle(
            np.exp(1j * (ang_contour - psi))))))
        u = np.array([np.cos(psi), np.sin(psi)])  # outward unit vector
        off = 0.18 * a + 0.5 * s * np.sqrt(2.0)
        Rc_pf = R_out[i_near] + off * u[0]
        Zc_pf = Z_out[i_near] + off * u[1]
        t = np.linspace(phi0, phi1, 160)
        _pv3d_add_tube(pv, pl, Rc_pf * np.cos(t), Rc_pf * np.sin(t),
                       np.full_like(t, Zc_pf), 0.5 * s, 0.5 * s,
                       (0.0, 0.0, 1.0), _PV3D_PF_COL, closed=False)
        pf_extent = max(pf_extent, np.hypot(Rc_pf, abs(Zc_pf)) + s)
        pf_R_max  = max(pf_R_max, Rc_pf + 0.5 * s)
        pf_z_min  = min(pf_z_min, Zc_pf - 0.5 * s)

    # ── Human scale figure (2 m) ─────────────────────────────────────
    # Standing at floor level (lowest drawn element) just outside the
    # machine, at the azimuth of the removed wedge so it faces the viewer.
    if human:
        z_floor = min(-0.5 * H_TF, pf_z_min)
        # Beside the machine (just past the first cut plane, on the side
        # facing the camera) and outside every drawn element, so the figure
        # is neither occluded by the PF arcs nor clipped by the camera.
        R_human = max(R_TF_out, pf_R_max) + 0.7 + 0.04 * R_TF_out
        ph = np.deg2rad(_PV3D_GAP_CENTER_DEG + _PV3D_GAP_HALF_DEG + 6.0)
        az_c = np.deg2rad(_PV3D_CAM_AZIM_DEG)    # face the camera (frontal)
        _pv3d_add_human(pv, pl, R_human * np.cos(ph), R_human * np.sin(ph),
                        z_floor, facing=(np.cos(az_c), np.sin(az_c), 0.0))

    # ── Camera and render ────────────────────────────────────────────
    reach = 1.05 * max(R_TF_out, 0.5 * H_TF, pf_extent)
    pl.camera_position = _pv3d_camera(3.35 * reach)
    if human:
        # Refit the camera along the fixed viewing direction so every actor
        # (machine and human figure) is inside the frustum, then tighten.
        pl.reset_camera(render=False)
        pl.camera.zoom(1.28)

    cs_label = ("Central solenoid" if n_mod == 1
                else f"Central solenoid ({n_mod} modules)")
    legend = [("Plasma", _PV3D_PLASMA_COL),
              (cs_label, _PV3D_CS_COL),
              (f"TF coils ({N_TF})", _PV3D_TF_COL),
              ("PF coils (illustrative)", _PV3D_PF_COL)]
    if human:
        legend.append((f"Human figure ({_PV3D_HUMAN_H:.0f} m)",
                       _PV3D_HUMAN_COL))

    import tempfile
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        out_png = os.path.join(save_dir, "run_tokamak_3D.png")
    else:
        out_png = os.path.join(tempfile.gettempdir(), "run_tokamak_3D.png")

    machine_tmp = out_png[:-4] + "_machine.png"
    legend_tmp  = out_png[:-4] + "_legend.png"
    pl.screenshot(machine_tmp)
    pl.close()
    _pv3d_autotrim(machine_tmp)
    _pv3d_legend_strip(legend, ncol=2, path=legend_tmp)
    _pv3d_stack_legend(legend_tmp, machine_tmp, out_png)
    os.remove(machine_tmp); os.remove(legend_tmp)

    if save_dir is None:
        # Interactive fallback: display the rendered PNG via matplotlib.
        from PIL import Image
        img = np.asarray(Image.open(out_png))
        fig, ax = plt.subplots(figsize=(9, 7.5))
        ax.imshow(img); ax.axis("off")
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# B — Convenience wrapper
# ---------------------------------------------------------------------------


# =============================================================================
# Unified figure catalogue — plot_all
# =============================================================================

def plot_all(
    run: dict,
    save_dir: str | None = None,
    cfg=None,
) -> None:
    """
    Render the complete D0FUS figure catalogue in a single numbered sequence.

    Figures are grouped by theme:

      ── Plasma shaping           [ 1– 7]
      ── Kinetic profiles         [ 8–11]
      ── Transport & current      [12–13]
      ── Radiation & impurities   [14–16]
      ── Superconductor eng.      [17–19]
      ── Coil sizing & mechanics  [20–29]
          · TF grading            [21–23]
          · CS / CIRCE / geometry [24–27]
          · Benchmarks            [28–29]
      ── Machine comparison       [30]

    Parameters
    ----------
    run      : dict   D0FUS run output dict (ITER Q=10 reference by default).
    save_dir : str or None
        If provided, all figures are saved to that directory as PNG files.
        Pass ``None`` to display each figure interactively.
    cfg      : config object (DEFAULT_CONFIG if None).
    """
    N = 31

    def _p(i, label):
        # index kept as a free-form string: the shaping block uses 1b, 1c
        # for the two figures added after the catalogue was numbered
        print(f"  [{str(i):>3}/{N}] {label}")

    print("D0FUS_figures — generating full catalogue...")

    # ── Plasma shaping ────────────────────────────────────────────────
    _p(1, "κ scaling curves")
    plot_kappa_scaling(save_dir=save_dir)

    _p("1b", "κ(A) blended model vs machines")
    plot_kappa_blend(save_dir=save_dir)

    _p("1c", "δ = 0.6 (κ − 1) vs machines")
    plot_delta_trend(save_dir=save_dir)

    _p(2, "Shaping profiles κ(ρ), δ(ρ) — verification")
    plot_shaping_profiles(save_dir=save_dir)

    _p(3, "Run shaping profiles κ(ρ), δ(ρ)")
    plot_shaping_run(run, save_dir=save_dir)

    _p(4, "Miller flux surfaces — verification")
    plot_miller_surfaces(save_dir=save_dir)

    _p(5, "Run Miller flux surfaces")
    plot_flux_surfaces_run(run, save_dir=save_dir)

    _p(6, "Plasma volume comparison")
    plot_volume_comparison(save_dir=save_dir)

    _p(7, "First wall surface")
    plot_first_wall_surface(save_dir=save_dir)

    # ── Kinetic profiles ──────────────────────────────────────────────
    _p(8, "Normalised n̂, T̂, p̂ profiles")
    plot_nT_profiles(save_dir=save_dir)

    _p(9, "Run n(ρ), T(ρ), p(ρ)")
    plot_run_nTp(run, save_dir=save_dir)

    _p(10, "Line vs volume density")
    plot_density_line_vol(save_dir=save_dir)

    _p(11, "Safety factor q(ρ)")
    plot_q_profile(run, save_dir=save_dir)

    _p(12, "Resistivity models")
    plot_resistivity_models(save_dir=save_dir)

    _p(13, "Radiation profiles")
    plot_radiation_profile(run, save_dir=save_dir)

    # ── Radiation & impurities ────────────────────────────────────────
    _p(14, "Coronal cooling coefficient L_z(T)")
    plot_Lz_cooling(save_dir=save_dir)

    _p(15, "D-T reactivity ⟨σv⟩(T)")
    plot_DT_reactivity(save_dir=save_dir)

    _p(16, "Helium ash fraction")
    plot_He_fraction(save_dir=save_dir)

    # ── Superconductor engineering ────────────────────────────────────
    _p(17, "Jc scalings (NbTi / Nb₃Sn / REBCO)")
    plot_Jc_scaling(save_dir=save_dir)

    _p(18, "Cable current density J_wost(B)")
    plot_cable_current_density(cfg=cfg, save_dir=save_dir)

    _p(19, "CICC equivalent conductor model (TF + CS)")
    fig_cicc, axes_cicc = plt.subplots(1, 2, figsize=(12, 7))
    fig_cicc.suptitle("CICC equivalent conductor model",
                      fontsize=13, fontweight="bold")
    conductor_TF = build_conductor_from_run(run, coil="TF")
    conductor_CS = build_conductor_from_run(run, coil="CS")
    plot_CICC_cross_section(conductor_TF, ax=axes_cicc[0])
    plot_CICC_cross_section(conductor_CS, ax=axes_cicc[1])
    plt.tight_layout()
    _save_or_show(fig_cicc, save_dir, "conductor_TF_CS")

    # ── Coil sizing & mechanics ───────────────────────────────────────
    _p(20, "TF thickness vs peak field")
    plot_TF_thickness_vs_field(cfg=cfg, save_dir=save_dir)

    # ── TF winding pack grading ───────────────────────────────────────
    _p(21, "TF grading — WP thickness vs B_max (graded vs ungraded)")
    plot_TF_grading_thickness_vs_field(cfg=cfg, save_dir=save_dir)

    _p(22, "TF grading — WP thickness reduction from grading (%)")
    plot_TF_grading_reduction(cfg=cfg, save_dir=save_dir)

    _p(23, "TF grading — conductor fraction α(R) profile")
    plot_TF_grading_alpha_profile(cfg=cfg, save_dir=save_dir)

    _p(24, "CS thickness vs flux swing")
    plot_CS_thickness_vs_flux(cfg=cfg, save_dir=save_dir)

    _p(25, "CIRCE stress-model verification")
    plot_CIRCE_stress_verification(save_dir=save_dir)

    _p(26, "Radial build assembly (CS / TF / blanket)")
    plot_assembly_side_view(run, save_dir=save_dir)

    _p("26b", "Midplane radial build")
    plot_radial_build(run, save_dir=save_dir)

    _p(27, "TF coil side view")
    plot_TF_side_view(run, save_dir=save_dir)

    _p(28, "CS cross-section")
    plot_CS_cross_section(run, save_dir=save_dir)

    # ── Benchmarks & machine comparison ───────────────────────────────
    _p(29, "TF benchmark table")
    plot_TF_benchmark_table(cfg=cfg, save_dir=save_dir)

    _p(30, "CS benchmark table")
    plot_CS_benchmark_table(cfg=cfg, save_dir=save_dir)

    _p(31, "Tokamak LCFS comparison")
    plot_cross_section_comparison(run=run, save_dir=save_dir)

    print("Done.")


def plot_plant_power_balance(run: dict, phase: str = "pulse", save_dir=None) -> None:
    """Power-flow Sankey: connected pulse/dwell paths and recirculation loops.

    Delegates to the dependency-light renderer (no additional package).
    All values are computed by D0FUS; its electrical model is unchanged.
    """
    from .D0FUS_power_flow import plot_plant_power_balance as _render_flow
    _render_flow(run, phase=phase, save_dir=save_dir)


def plot_run(
    run: dict,
    save_dir: str | None = None,
    view_3d: bool = True,
) -> None:
    """
    Render the run-specific figure set (19 figures, 18 without the 3D view).

    This is the subset called after each D0FUS run.  It contains only the
    figures that depend on the current run configuration and results —
    no verification curves, no benchmarks, no scaling-law surveys.

    Figures produced:
      [ 1/19]  Tokamak LCFS comparison (with D0FUS overlay)
      [ 2/19]  Miller flux surfaces (run geometry)
      [ 3/19]  Shaping profiles κ(ρ), δ(ρ)
      [ 4/19]  Kinetic profiles n(ρ), T(ρ), p(ρ)
      [ 5/19]  Safety factor q(ρ) and current decomposition
      [ 6/19]  Radiation profiles
      [ 7/19]  Divertor two-point model (detachment vs SOL dissipation)
      [ 8/19]  Radial build assembly (CS / TF / blanket)
      [ 9/19]  Midplane radial build
      [10/19]  TF coil side view
      [11/19]  CICC TF conductor
      [12/19]  CS cross-section
      [13/19]  CICC CS conductor
      [14/19]  Cost breakdown (Sheffield 2016 or Whyte 2024, CapEx / OpEx / COE)
      [15/19]  Plasma temperature map T(rho)
      [16/19]  Plasma density map n(rho)
      [17/19]  Plant power balance — pulse
      [18/19]  Plant power balance — dwell
      [19/19]  3D machine view (PyVista; skipped if PyVista is missing,
               or with view_3d=False)

    The breeding-blanket concept comparison does not depend on the run: it
    is drawn by plot_blanket_concepts_comparison, outside this set.

    Parameters
    ----------
    run      : dict   D0FUS run output dict.
    save_dir : str or None
        If provided, figures are saved as PNG files.
        Pass ``None`` to display interactively.
    view_3d  : bool
        False skips the 3D machine view (command-line option --no-3d).
    """
    N = 19 if view_3d else 18

    # When saving, prefix each PNG with its order index so that the files sort
    # in the logical reading order: geometry (Miller), profiles, physics detail,
    # then the radial-build / coil set. Figure functions are called unchanged;
    # any new PNG they drop into save_dir is renamed "<NN>_<original>.png".
    import os as _os, re as _re
    _already = _re.compile(r"^\d{2}_")

    def _emit(i, label, thunk):
        print(f"  [{i:2d}/{N}] {label}")
        before = set(_os.listdir(save_dir)) if save_dir is not None else set()
        try:
            thunk()
        except Exception as exc:
            # A figure that cannot be drawn (failed design, missing data) is
            # skipped, so that the following figures are still produced.
            print(f"         [skip] {type(exc).__name__}: {exc}")
            plt.close("all")
        if save_dir is None:
            return
        for f in sorted(set(_os.listdir(save_dir)) - before):
            if f.lower().endswith(".png") and not _already.match(f):
                # os.replace overwrites an existing file, also on Windows
                _os.replace(_os.path.join(save_dir, f),
                            _os.path.join(save_dir, f"{i:02d}_{f}"))

    print("D0FUS_figures — generating run figures...")

    # ── Geometry ──────────────────────────────────────────────────────
    _emit(1, "Tokamak LCFS comparison",
          lambda: plot_cross_section_comparison(run=run, save_dir=save_dir))
    _emit(2, "Miller flux surfaces",
          lambda: plot_flux_surfaces_run(run, save_dir=save_dir))
    _emit(3, "Shaping profiles κ(ρ), δ(ρ)",
          lambda: plot_shaping_run(run, save_dir=save_dir))

    # ── Kinetic profiles ──────────────────────────────────────────────
    _emit(4, "Kinetic profiles n(ρ), T(ρ), p(ρ)",
          lambda: plot_run_nTp(run, save_dir=save_dir))
    _emit(5, "Safety factor q(ρ)",
          lambda: plot_q_profile(run, save_dir=save_dir))

    # ── Transport & radiation ─────────────────────────────────────────
    _emit(6, "Radiation profiles",
          lambda: plot_radiation_profile(run, save_dir=save_dir))
    _emit(7, "Divertor two-point model",
          lambda: plot_divertor_two_point(run, save_dir=save_dir))

    # ── Radial build & coils ──────────────────────────────────────────
    _emit(8, "Radial build assembly (CS / TF / blanket)",
          lambda: plot_assembly_side_view(run, save_dir=save_dir))
    _emit(9, "Midplane radial build",
          lambda: plot_radial_build(run, save_dir=save_dir))
    _emit(10, "TF coil side view",
          lambda: plot_TF_side_view(run, save_dir=save_dir))
    _emit(11, "CICC TF conductor",
          lambda: plot_CICC_cross_section(build_conductor_from_run(run, coil="TF"), save_dir=save_dir))
    _emit(12, "CS cross-section",
          lambda: plot_CS_cross_section(run, save_dir=save_dir))
    _emit(13, "CICC CS conductor",
          lambda: plot_CICC_cross_section(build_conductor_from_run(run, coil="CS"), save_dir=save_dir))

    # ── Techno-economic synthesis ─────────────────────────────────────
    _emit(14, f"Cost breakdown ({(run.get('cost_breakdown') or {}).get('model', 'cost model off')})",
          lambda: plot_cost_breakdown(run, save_dir=save_dir))

    # ── Plasma field maps ────────────────────────────────────
    _emit(15, "Plasma temperature map", lambda: plot_temperature_map(run, save_dir=save_dir))
    _emit(16, "Plasma density map", lambda: plot_density_map(run, save_dir=save_dir))

    # ── Phase-specific energy and power balance ───────────────────────
    _emit(17, "Plant power balance (pulse)",
          lambda: plot_plant_power_balance(run, phase="pulse", save_dir=save_dir))
    _emit(18, "Plant power balance (dwell)",
          lambda: plot_plant_power_balance(run, phase="dwell", save_dir=save_dir))

    # ── 3D machine view (optional PyVista dependency) ─────────────────
    # plot_tokamak_3D guards its own import and any render failure, so a
    # missing or broken PyVista installation never aborts the figure bank.
    def _fig_3d():
        try:
            plot_tokamak_3D(run, save_dir=save_dir)
        except Exception as _e:
            print(f"  [warn] 3D machine view failed ({type(_e).__name__}: "
                  f"{_e}) — skipped.")
    if view_3d:
        _emit(19, "3D machine view (PyVista)", _fig_3d)

    print("Done.")

# =============================================================================
# 7. CIRCE stress-model verification
# =============================================================================

def plot_CIRCE_stress_verification(
    nu: float = 0.3,
    save_dir=None,
) -> None:
    """
    Verify the F_CIRCE0D finite-element stress solver against three
    analytical reference cases:

      Test 1 : Pressurised thin cylinder — Lamé exact solution.
      Test 2 : Central solenoid with three active current-carrying layers.
      Test 3 : Composite conductor + steel jacket under J×B body load.

    Parameters
    ----------
    nu       : float  Poisson's ratio (applied to all tests) [-].
    save_dir : str or None

    References
    ----------
    Lamé G. (1852) — thick-cylinder pressure vessel solution.
    Sarasola et al., IEEE Trans. Appl. Supercond. 33, 1-5 (2023).
    """
    # --- Test 1: Lamé cylinder ---
    R_lame = [1.0, 2.0]
    Pi_lame = 100e6  # Internal pressure [Pa]
    sigma_r, sigma_t, _, r, _ = F_CIRCE0D(
        100, R_lame, [0.0], [0.0], Pi_lame, 0.0, [200e9], nu, [1])
    a_l, b_l = R_lame
    sigma_r_lame = Pi_lame * a_l**2 / (b_l**2 - a_l**2) * (1 - b_l**2 / r**2)
    sigma_t_lame = Pi_lame * a_l**2 / (b_l**2 - a_l**2) * (1 + b_l**2 / r**2)

    # --- Test 2: CS with 3 active layers ---
    R_cs = [1.3, 1.5, 1.7, 2.0]
    sigma_r_cs, sigma_t_cs, _, r_cs, _ = F_CIRCE0D(
        50, R_cs, [40e6, 45e6, 50e6], [13.0, 11.0, 8.0],
        0.0, 0.0, [50e9, 50e9, 50e9], nu, [1, 1, 1])
    sigma_vm_cs = compute_von_mises_stress(sigma_r_cs, sigma_t_cs)

    # --- Test 3: Composite conductor + steel ---
    R_comp = [1.0, 1.4, 1.5]
    sigma_r_comp, sigma_t_comp, _, r_comp, _ = F_CIRCE0D(
        100, R_comp, [50e6, 0.0], [13.0, 0.0],
        0.0, 0.0, [50e9, 200e9], nu, [1, 1])
    sigma_vm_comp = compute_von_mises_stress(sigma_r_comp, sigma_t_comp)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Test 1 — Lamé comparison
    ax = axes[0]
    ax.plot(r, sigma_r       / 1e6, "b-",  lw=2.0, label=r"$\sigma_r$ (CIRCE0D)")
    ax.plot(r, sigma_t       / 1e6, "r-",  lw=2.0, label=r"$\sigma_\theta$ (CIRCE0D)")
    ax.plot(r, sigma_r_lame  / 1e6, "b--", lw=1.5, label=r"$\sigma_r$ (Lamé)")
    ax.plot(r, sigma_t_lame  / 1e6, "r--", lw=1.5, label=r"$\sigma_\theta$ (Lamé)")
    ax.set_xlabel("r [m]", fontsize=11)
    ax.set_ylabel("Stress [MPa]", fontsize=11)
    ax.set_title("Test 1: Pressurised cylinder\n(Lamé analytical verification)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Test 2 — CS three-layer
    ax = axes[1]
    ax.plot(r_cs, sigma_r_cs  / 1e6, "b-",  lw=2, label=r"$\sigma_r$")
    ax.plot(r_cs, sigma_t_cs  / 1e6, "r-",  lw=2, label=r"$\sigma_\theta$")
    ax.plot(r_cs, sigma_vm_cs / 1e6, "g--", lw=2, label=r"$\sigma_{\rm VM}$")
    for ri in R_cs[1:-1]:
        ax.axvline(ri, color="gray", ls=":", alpha=0.5)
    ax.set_xlabel("r [m]", fontsize=11)
    ax.set_ylabel("Stress [MPa]", fontsize=11)
    ax.set_title("Test 2: CS with 3 active layers", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Test 3 — Composite structure
    ax = axes[2]
    ax.plot(r_comp, sigma_r_comp  / 1e6, "b-",  lw=2, label=r"$\sigma_r$")
    ax.plot(r_comp, sigma_t_comp  / 1e6, "r-",  lw=2, label=r"$\sigma_\theta$")
    ax.plot(r_comp, sigma_vm_comp / 1e6, "g--", lw=2, label=r"$\sigma_{\rm VM}$")
    ax.axvline(R_comp[1], color="orange", lw=2, ls="-")
    ax.axvspan(R_comp[0], R_comp[1], alpha=0.15, color="blue",  label="Conductor")
    ax.axvspan(R_comp[1], R_comp[2], alpha=0.15, color="gray",  label="Steel jacket")
    ax.set_xlabel("r [m]", fontsize=11)
    ax.set_ylabel("Stress [MPa]", fontsize=11)
    ax.set_title("Test 3: Conductor + steel jacket", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.suptitle("CIRCE0D stress-model verification suite",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save_or_show(fig, save_dir, "CIRCE_stress_verification")


# =============================================================================
# 8. TF coil benchmark table
# =============================================================================

mu_0 = 4e-7 * np.pi


def plot_TF_benchmark_table(cfg=None, save_dir=None) -> None:
    """
    Display a TF coil benchmark table comparing D0FUS thickness predictions
    against published reference values for ITER, EU-DEMO 2017, JT-60SA,
    EAST, ARC, and SPARC.

    The table is rendered as a matplotlib figure (colour-coded header) so it
    can be saved to a file alongside the other run figures.

    Parameters
    ----------
    cfg      : config object (DEFAULT_CONFIG if None).
    save_dir : str or None

    References
    ----------
    ITER:
        Mitchell et al., IEEE TAS 18(2), 435 (2008).
        Sborchia et al., IEEE TAS 18(2), 463 (2008).
        ITER DDD 1.1 (Magnet).
    EU-DEMO 2017:
        PROCESS DEMO1_Reference_Design_2017, Kovari et al., FED 104, 9 (2016).
        Federici et al., NF 64, 036025 (2024).
    JT-60SA:
        Shirai et al., NF 57, 102002 (2017).
        Tsuchiya et al., IEEE TAS 18(2), 208 (2008).
        Muzzi et al., IEEE TAS 21(3), 1063 (2011).
    EAST:
        Chen et al., FED 83, 45 (2008).
        Wan et al., IAEA FEC 2006, FT/P7-11.
        Wu et al., 20th IEEE/NPSS SOFE (2003).
    ARC:
        Sorbom et al., FED 100, 378 (2015).
    SPARC:
        Creely et al., J. Plasma Phys. 86(5), 865860502 (2020).
        Hartwig et al., IEEE TAS (arXiv:2308.12301, 2023).
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG

    # -----------------------------------------------------------------
    # Machine parameters — sourced March 2026
    #
    # ITER:
    #   Mitchell et al. (2008), IEEE TAS 18(2), 435 — Table I, VI.
    #   Sborchia et al. (2008), IEEE TAS 18(2), 463 — Table I, Fig. 2.
    #   Libeyre et al. (2009), FED 84, 1188 — CS outer radius.
    #   ITER DDD 1.1 (Magnet) for σ, c_BP, Gap.
    #   b = 1.104 m derived self-consistently from R_CS_out = 2.096 m
    #       (Libeyre 2009), Gap_CS-TF = 0.10 m (DDD), c_TF = 0.90 m (DDD):
    #       b = R0 - a - (R_CS_out + Gap + c) = 6.20 - 2.00 - 3.096 = 1.104.
    #
    # EU-DEMO 2017:
    #   PROCESS DEMO1_Reference_Design_2017_March_EU_2NDSKT_v1_0.
    #   bore = 2.365 m, ohcth = 0.802 m, R_CS_out = 3.167 m.
    #   B_max_CS = 11.35 T (bmaxoh0, BOP).
    #   σ_CS = 600 MPa in PROCESS (alstroh). NOTE: this PROCESS run
    #   did not account for fatigue; in a real design the allowable
    #   stress would be lower (~330 MPa with Paris law, as for ITER).
    #   We keep 600 MPa here to be consistent with the PROCESS run
    #   being benchmarked. J_wost = coheof/(1-oh_steel) ≈ 60 MA/m².
    #   Gap_eff = precomp + gapoh = 0.056 + 0.050 = 0.106 m.
    #   b = 1.820 m (self-consistent with PROCESS radial build).
    #   Ψ_CS = 360 Wb (BOBOZ, Auclair 2025), full swing at R0 = 8.938 m.
    #   Cross-checked against PROCESS: BOBOZ Ψ_bore = 376 Wb matches
    #   PROCESS CS BOP = 182 Wb × 2 = 364 Wb (3% agreement).
    # -----------------------------------------------------------------
    # JT-60SA:
    #   Yoshida et al. (2010), JPFR Series 9, 214 — Table 4 (final design):
    #       Rc = 0.824 m, dR = 0.340 m, dZ = 1.585 m, 549 turns/module,
    #       I = 20 kA, B_max = 8.9 T. R_CS_in = 0.654 m, R_CS_out = 0.994 m.
    #   Yoshida et al. (2008), IEEE TAS 18(2), 441 — Table III (pre re-baseline).
    #   Tsuchiya et al. (2008), IEEE TAS 18(2), 208 — σ_y(316LN, 4K) = 820 MPa,
    #       Sm = 2/3 × 820 = 547 MPa (ASME); gap CS-TF = 15 mm.
    #   Ψ_CS = 27.5 Wb, computed with BOBOZ (Auclair 2025) using the
    #       Yoshida 2010 CS geometry (4 modules, ~20 mm inter-module gap,
    #       all at +20 kA). Ψ is the full swing (2 × Ψ_one_dir) evaluated
    #       at R0 = 2.96 m, same method and convention as the ITER CS
    #       benchmark (BOBOZ ITER test case, Auclair 2025: 252 Wb total,
    #       111 Wb PF, 141 Wb CS).
    #       Published total swing (CS+EF) = 40 Wb (Yoshida 2008, 2010);
    #       EF contribution = 40 − 27.5 = 12.5 Wb (31%), consistent with
    #       ITER (~44%) and EU-DEMO (~30%).
    #   D0FUS result: d = 0.174 m, B = 5.3 T (−49% vs d_ref = 0.340 m).
    #   The underprediction is larger than for ITER/EU-DEMO because the
    #   JT-60SA CS is winding-limited (549 turns of 27.9 mm conductor
    #   set the radial thickness), not stress-limited. D0FUS optimises
    #   for stress and therefore undersizes. Same effect as EAST.
    #   The CS sizing remains extremely sensitive to flux: +5 Wb would
    #   bring Δ to ~−20%.
    #   b = 0.361 m, Gap = 0.015 m (Tsuchiya 2008, self-consistent).
    #
    # EAST:
    #   Wu Weiyue et al. (2003), IEEE 0-7803-7908-X — PF system design:
    #       6 CS coils (3 symmetric pairs), NbTi CICC 20.4×20.4 mm,
    #       7 radial × 20 axial = 140 turns/module, I = 14.5 kA.
    #       ID = 1.1 m → R_CS_in = 0.55 m, dR = 0.16 m → R_CS_out = 0.71 m.
    #       H_module = 0.45 m. B_max = 4.5 T. Peak stress ~300 MPa.
    #   Weng et al. (2001), FED 58-59, 827 — overview, B0 = 3.5 T.
    #   Wan et al. (2002), IAEA FT/P2-03 — R0 = 1.75 m, total ~10 V·s.
    #   Ψ_CS = 8.5 Wb, computed with BOBOZ (Auclair 2025) using the
    #       Wu 2003 CS geometry (6 modules, ~10 mm gaps, all at +14.5 kA).
    #       Ψ is the full swing evaluated at R0 = 1.85 m.
    #       Published total (CS+PF) ≈ 10 Wb; PF = 1.5 Wb (15%).
    #   Gap = 0.29 m: the CS outer radius (0.71 m) is much smaller than
    #       the TF bore (~1.0 m), leaving ~0.29 m of void. This is set
    #       as Gap in D0FUS to place the CS at the correct radius.
    #   D0FUS result: d = 0.089 m (−44% vs d_ref = 0.16 m). The CS is
    #       winding-limited (7 radial conductor turns set the thickness),
    #       not stress-limited. D0FUS optimises for stress and therefore
    #       undersizes. This is a known limitation for small, low-field CS.
    #
    # SPARC:
    #   Creely et al. (2020), J. Plasma Phys. 86(5), 865860502.
    #   Hartwig et al. (2023), IEEE TAS (arXiv:2308.12301) — TFMC
    #       20.1 T, 40.5 kA, T_op = 20 K.
    #
    # ARC:
    #   Sorbom et al. (2015), FED 100, 378 — Table 1, Table 3.
    # -----------------------------------------------------------------

    # -----------------------------------------------------------------
    # Inputs re-derived from the references, August 2026 audit.
    #
    # J_wost is obtained at winding-pack level, the only level at which the
    # published data close: J_wost = I_total / [A_WP (1 - f_steel)], with A_WP
    # and I_total published and f_steel from the published jacket geometry.
    #   ITER    35.2  Sborchia Fig. 2, WP 633 x 835 mm, 134 turns x 68 kA
    #   JT60-SA 50.8  Yoshida Tab. 4, WP 144 x 341 mm, 72 turns x 25.7 kA;
    #                 Tab. 6, cable 18 x 22 mm inside a 22 x 26 mm conductor.
    #                 The previous 20 MA/m2 matched no published quantity.
    #   EAST    35.5  Chen Tab. 2, A_He / V_f = 286 mm2 in a 20.4 mm CICC
    #   ARC,
    #   SPARC   216   PIT VIPER (Sanabria 2024). The tabulated 113 A/mm2 is a
    #                 total-section density, as its own Table 1 proves by
    #                 internal consistency (module 1 WP 0.250 x 0.984 m ->
    #                 27.8 MA-turns -> 556 turns at 50 kA -> 442 mm2 per turn
    #                 -> 21.0 mm pitch). J_wost excludes the jacket only, hence
    #                 113 / 0.523 = 216, the non-steel fraction coming from the
    #                 published model-coil conductor (18 mm former, 23 mm square
    #                 jacket, 0.5 mm insulation). Corroborated to within 9 % by
    #                 50 kA over the former alone, 196 A/mm2.
    #
    # Structural allowables follow the 2/3 x Sy(4 K) convention throughout,
    # verified against the source for JT60-SA: Table I of Tsuchiya gives the
    # allowable Pm = 547 MPa for Sy(SS316LN, N 0.15 wt%) = 820 MPa.
    #   EAST 660 -> 547 MPa, grade corrected to 316LN (Chen p. 45, Wei p. 557).
    #   ARC, SPARC 1000 MPa = 2/3 x 1500, Wang et al. 2024 measuring
    #   YS > 1500 MPa at 4.2 K on the compacted N50H jacket.
    #
    # Inboard builds: ARC 0.89 -> 0.86 m so that the CS outer radius lands on
    # Sorbom's 0.70 m; SPARC 0.18 -> 0.26 m so that it lands on the 0.695 m
    # published by Sanabria (module 1: 0.445 / 0.695 m).
    # -----------------------------------------------------------------
    machines_TF = {
        "ITER":    {"a": 2.00, "b": 1.104,"R0": 6.20, "σ": 660e6,  "T_op": 4.2,
                    "B_max": 11.8, "n_TF": 1,   "sc": "Nb3Sn", "config": "Wedging",
                    "κ": 1.7,  "I_cond": 68e3, "V_max": 10e3, "N_sub": 9,
                    "tau_h": 2.0,  "J_wost": 35.2e6, "grading": False},
        "EU-DEMO": {"a": 2.883,"b": 1.821,"R0": 8.938,"σ": 600e6,  "T_op": 4.75,
                    "B_max": 10.61,"n_TF": 0.5, "sc": "Nb3Sn", "config": "Wedging",
                    "κ": 1.65, "I_cond": 90e3, "V_max": 8.6e3,"N_sub": 8,
                    "tau_h": 2.0,  "J_wost": 30e6, "grading": False},
        # JT60-SA radial build, fully re-sourced. Nannini et al., IEEE Trans.
        # Appl. Supercond. 20(3) 521 (2010), Fig. 1, dimensions the as-built
        # inboard leg between R = 1.065 m and R = 1.320 m. Hence
        # b = R0 - a - 1.320 = 0.46 m and a published leg thickness of 0.255 m
        # (0.246 m from the dimension chain 64 + 5 + 144 + 3 + 10 + 20 of the
        # same figure). The 0.36 m and 0.41 m used previously had no source and
        # belonged to the pre-rebaselining 90-turn, 6.4 T design of Tsuchiya.
        "JT60-SA": {"a": 1.18, "b": 0.46, "R0": 2.96, "σ": 547e6,  "T_op": 4.5,
                    "B_max":  5.65, "n_TF": 1,   "sc": "NbTi",  "config": "Wedging",
                    "κ": 1.95, "I_cond": 25.7e3,"V_max": 2.8e3,"N_sub": 3,
                    "tau_h": 1.0,  "J_wost": 50.8e6, "grading": False},
        "EAST":    {"a": 0.45, "b": 0.15, "R0": 1.85, "σ": 547e6,  "T_op": 4.5,
                    "B_max":  5.8,  "n_TF": 1,   "sc": "NbTi",  "config": "Wedging",
                    "κ": 1.9,  "I_cond": 14.3e3,"V_max": 5e3,  "N_sub": 4,
                    "tau_h": 1.0,  "J_wost": 35.5e6, "grading": False},
        "ARC":     {"a": 1.10, "b": 0.86, "R0": 3.30, "σ": 1000e6, "T_op": 20.0,
                    "B_max": 23.0,  "n_TF": 1,   "sc": "REBCO", "config": "Plug",
                    "κ": 1.84, "I_cond": 50e3, "V_max": 10e3, "N_sub": 6,
                    "tau_h": 20,   "J_wost": 216e6, "grading": False,
                    "n_shape": 0.0, "f_clamp": 0.20},
        "SPARC":   {"a": 0.57, "b": 0.26, "R0": 1.85, "σ": 1000e6, "T_op": 20.0,
                    "B_max": 20.0,  "n_TF": 1,   "sc": "REBCO", "config": "Bucking",
                    "κ": 1.97, "I_cond": 40.5e3,"V_max": 10e3, "N_sub": 6,
                    "tau_h": 20,   "J_wost": 216e6, "grading": False},
    }

    def _clean(val):
        """Return finite rounded float, else NaN."""
        if val is None:
            return np.nan
        if isinstance(val, tuple):
            val = val[0]
        val = np.real(val)
        return round(float(val), 2) if np.isfinite(val) else np.nan

    def _call_TF(model_label, p, cfg):
        """Dispatch TF thickness calculation to the appropriate model."""
        a, b, R0    = p["a"], p["b"], p["R0"]
        sigma       = p["σ"]
        J_wost      = p["J_wost"]
        B_max       = p["B_max"]
        conf        = p["config"]
        n_frac      = p.get("n_TF", 1)
        omega       = 0.5 if conf == "Wedging" else 1.0

        if model_label == "Academic":
            # f_TF_academic returns (c, c_WP, c_Nose, σ_z, σ_θ, σ_r, f_steel)
            return f_TF_academic(a, b, R0, sigma, J_wost, B_max,
                                 conf, cfg.coef_inboard_tension, cfg.F_CClamp)
        else:
            # Grading is left off for every machine of this table.
            #
            # Only Sorbom states that his coils are graded, and the graded
            # solver does not converge in the plug branch anyway, so the ARC
            # entry was an ungraded result carrying a graded label: switching
            # the flag off changes nothing numerically and removes a spurious
            # warning. Nothing in the SPARC references supports grading, and
            # assuming it there degraded the agreement from +6/+19 % to
            # -27/-21 % of the measured leg. Since grading can only thin the
            # pack, both entries are upper bounds.
            #
            # Both plug and bucking branches react the whole vertical
            # separating force on the winding pack; ARC does not, its top joint
            # carrying a steel tension ring, so a pre-compression of 20 % of
            # that force is passed through F_CClamp. Without it the plug branch
            # admits no solution at any current density.
            F_z_tot = (np.pi * B_max**2 * (R0 - a - b)**2
                       * np.log((R0 + a + b) / (R0 - a - b)) / mu_0)
            # f_TF_refined returns the same tuple layout
            return f_TF_refined(a, b, R0, sigma, J_wost, B_max,
                              conf, omega, p.get("n_shape", n_frac),
                              cfg.c_BP, cfg.coef_inboard_tension,
                              p.get("f_clamp", 0.0) * F_z_tot,
                              TF_grading=p.get("grading", False))
            # kappa is deliberately not passed, which keeps the optional casing
            # floor of f_TF_refined inert. That floor had been introduced to
            # close a 42 % deficit on JT-60SA which turned out to be an
            # artefact of an unsourced published thickness; see the JT-60SA
            # entry of machines_TF above.

    # Model definitions: (label, header colour)
    # Note: there is no separate f_TF_CIRCE yet; Academic / D0FUS are the two
    # available TF mechanical models.  A third "CIRCE" row is reserved for
    # future implementation and left blank (NaN) to keep the table layout
    # consistent with the CS benchmark.
    model_specs = [
        ("Academic", "#9C27B0"),
        ("refined",    "#4CAF50"),
    ]

    cols = ["Machine", "SC", "Config", "B_max [T]", "J [MA/m²]", "σ [MPa]", "c [m]"]

    for model_label, header_color in model_specs:
        rows = []
        for name, p in machines_TF.items():
            res = _call_TF(model_label, p, cfg)
            rows.append({
                "Machine":   name,
                "SC":        p["sc"],
                "Config":    p["config"],
                "B_max [T]": p["B_max"],
                "J [MA/m²]": round(p["J_wost"] / 1e6, 1),
                "σ [MPa]":   int(p["σ"] / 1e6),
                "c [m]":     _clean(res),
            })

        fig, ax = plt.subplots(figsize=(11, 2.8))
        ax.axis("off")
        tbl = ax.table(cellText=[[row[c] for c in cols] for row in rows],
                       colLabels=cols, cellLoc="center", loc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1.2, 1.6)
        for j in range(len(cols)):
            tbl[(0, j)].set_facecolor(header_color)
            tbl[(0, j)].set_text_props(weight="bold", color="white")
        for i in range(1, len(rows) + 1):
            for j in range(len(cols)):
                if i % 2 == 0:
                    tbl[(i, j)].set_facecolor("#f0f0f0")
        plt.title(f"TF Coil Benchmark — {model_label} model",
                  fontsize=13, pad=18, weight="bold")
        plt.tight_layout()
        _save_or_show(fig, save_dir, f"TF_benchmark_{model_label.lower()}")


# =============================================================================
# 9. CS coil benchmark table
# =============================================================================

def plot_CS_benchmark_table(cfg=None, save_dir=None) -> None:
    """
    Display a CS coil benchmark table (Academic, D0FUS, CIRCE models) for
    ITER, EU-DEMO, JT-60SA, EAST, ARC, and SPARC.

    Parameters
    ----------
    cfg      : config object (DEFAULT_CONFIG if None).
    save_dir : str or None

    References per machine (consolidated)
    -------------------------------------
    ITER:
        Schultz et al., 21st IEEE/NPSS SOFE (2005) — total CS+PF swing
            of 277 Wb at full bipolar; peak field 13 T; stored energy 6.4 GJ.
        Polevoi et al., Nucl. Fusion 55, 063019 (2015) — total inductive
            consumption ≈ 240 Wb (PI + ramp-up + plateau).
        Duchateau et al., Fusion Eng. Des. 89, 2606 (2014) — PF coil
            equilibrium contribution ≈ 73 Wb.
        Libeyre et al., Fusion Eng. Des. 84, 1188 (2009) — Table 1
            geometry: R_in = 1.342 m, R_out = 2.096 m, height 12.96 m.
        Coatanéa-Gouachet et al., Fusion Eng. Des. 86, 1418 (2011) —
            quench protection, dump time 7.5 s.
    EU-DEMO 2017 baseline:
        PROCESS DEMO1_Reference_Design_2017_March (internal CEA / EUROfusion
            input) — bore = 2.365 m, ohcth = 0.802 m, peak field 11.35 T.
        Sarasola et al., IEEE TAS 30(4), 4200705 (2020) — methodology +
            premag target 250 Wb (= 500 Wb full bipolar) for the 2018
            baseline; Φ_CS ≈ 320 Wb earlier in the same year.
    JT-60SA:
        Yoshida et al., J. Plasma Fusion Res. SERIES 9, 214 (2010) —
            mechanical CS design, R_c = 0.824 m, dR = 0.34 m, H = 6.34 m.
        Tsuchiya et al., IEEE TAS 18(2), 208 (2008) — Nb3Sn conduit
            qualification, σ_y(316LN, 4 K) ≈ 820 MPa.
    EAST:
        Wu et al., 20th IEEE/NPSS SOFE (2003) — PF/CS system design.
        Chen et al., Fusion Eng. Des. 83, 45 (2008) — TF magnet system.
        Li & Wan, Engineering 7, 1523 (2021) — operational status,
            CS modules at 4.5 T peak field.
    ARC:
        Sorbom et al., Fusion Eng. Des. 100, 378 (2015) — Table 1, Table 3,
            Fig. 2 (radial build), total VS budget 32 Wb (CS+PF). The
            CS-only share is taken at 60% (PF fraction ≈ 40% reflecting
            the small R_0 and high bootstrap fraction characteristic of
            the steady-state non-inductive scenario), giving Ψ_CS ≈
            19.2 Wb.
    SPARC:
        Creely et al., J. Plasma Phys. 86(5), 865860502 (2020) —
            Table 1, total VS budget 42 Wb (CS+PF). The CS-only share
            is taken at 60% (PF fraction ≈ 40%, same as ARC, reflecting
            the small R_0 characteristic of compact-HTS architectures),
            giving Ψ_CS ≈ 25.2 Wb. No public B_CS reference is
            available; D0FUS prediction is reported on its own.
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG

    # -----------------------------------------------------------------
    # CS machine parameters — sourced March 2026
    #
    # ── Flux convention ──
    # Ψplateau is fed to the solvers as the CS hardware capacity demand
    # at full bipolar swing (-I_max → +I_max), consistent with the
    # geometric formula
    #   ΨCS = (2π/3) B_CS (R_e² + R_e R_i + R_i²)
    # used internally by the solvers. The published flux values for the
    # six reference machines below correspond to the hardware full-swing
    # capacity (volt-second budget of the coil itself), as reported in
    # the design papers cited per machine.
    #
    # The benchmark uses f_swing_usable = 1.0 (set below on a local copy of
    # cfg) because the published values already correspond to the hardware
    # capacity, with no additional 1/f_swing_usable rescaling. The caller's
    # value (design default 0.75 = 25% control reserve for vertical
    # stability, error-field correction and shape feedback) is not modified.
    #
    # ── Stress convention ──
    # σ_CS = 2/3 × Sy (monotonic yield at 4K). The wedged machines cycle
    # their CS in tension at each pulse: their Tresca allowable is halved,
    # σ_eff = σ_CS / 2, close to their fatigue-limited stress (EU-DEMO:
    # 300 MPa, Sarasola 2020; ITER, JK2LB, 2 x 30 000 cycles with the
    # factor 2 on cycles: about 330 MPa read from Sarasola 2020 Fig. 3).
    # Same allowable as the knockdown of release 3.3.4, so the table is
    # unchanged. It is not passed as the hoop cap sigma_fat of the
    # crack-growth model: the D0FUS bore hoop stress is not the hoop stress
    # of these detailed designs, and that cap would give much thinner CS.
    # SPARC (bucking) and ARC (plug) keep σ_CS: their CS stays in hoop
    # compression.
    #
    # ── H_CS override ──
    # The formula H = 2(κa + b + 1) is inaccurate for machines
    # where the CS extends beyond the plasma (ITER: -15%) or is
    # shorter than expected (EAST: +46%). H_CS override provides
    # the real CS height, which is critical for the magnetic energy
    # estimate consumed by the quench protection model.
    #
    # ── Per-machine details ──
    # ITER:
    #   Geometry: Libeyre et al. (2009), FED 84, 1188 — Table 1.
    #     R_CS_in = 1.342 m, R_CS_out = 2.096 m, H = 12.96 m.
    #     b = 1.104 m (from R_CS_out=2.096, Gap=0.10, c=0.90).
    #   Operation: B_max = 13 T (peak field at premagnetization).
    #   Quench: Coatanéa-Gouachet et al. (2011), FED 86, 1418 —
    #     stored energy 6.4 GJ, dump time 7.5 s.
    #   Stress: σ = 667 MPa = 2/3 × Sy(JK2LB, 4K) = 2/3 × 1000 MPa.
    #     Sy source: JAEA qualification (2015), IOP MSE 102, 012002.
    #   Conductor: J_wost = 45 MA/m² (JAEA conduit 51.3 mm, I = 45 kA,
    #     A_cable = 979 mm²).
    #   Flux: Ψ_CS = 233 Wb (CS hardware capacity, full bipolar).
    #     Cross-checks: Schultz et al. (2005), 21st IEEE/NPSS SOFE
    #     cites a CS+PF total swing of 277 Wb; the CS share alone is
    #     consistent with 233 Wb after subtracting the PF equilibrium
    #     contribution (≈ 73 Wb, Duchateau et al., FED 89, 2606, 2014).
    #     Sborchia et al. (2008), IEEE TAS 18(2), 463, also report
    #     compatible numbers from the magnet system design study.
    #
    # EU-DEMO 2017 baseline:
    #   Geometry: PROCESS DEMO1_Reference_Design_2017_March (CEA /
    #     EUROfusion internal). bore = 2.365 m, ohcth = 0.802 m,
    #     R_CS_out = 3.167 m, H_CS = 15.15 m (formula exact).
    #     Gap_eff = precomp + gapoh = 0.056 + 0.050 = 0.106 m.
    #   Operation: B_max = 11.35 T (bmaxoh0, BOP).
    #   Stress: σ = 600 MPa (PROCESS alstroh ≈ 2/3 × Sy(316L, 4K)
    #     ≈ 2/3 × 900).
    #   Conductor: J_wost = 60 MA/m² (coheof/(1-oh_steel)).
    #   Flux: Ψ_CS = 500 Wb (CS hardware capacity, full bipolar).
    #     Source: Sarasola et al. (2020), IEEE TAS 30(4), 4200705, citing a
    #     premagnetization target of 250 Wb (= 500 Wb full bipolar) for
    #     the EU-DEMO baseline. The earlier 2017 PROCESS run cited
    #     above gives a CS swing of 382 Wb (BOP +182 Wb to EOF -200 Wb,
    #     as read from the run's by-circuit volt-second table); this
    #     PROCESS swing assumes asymmetric currents between the five
    #     CS modules and is therefore lower than the full-bipolar
    #     hardware capacity of a uniform-J_smear single solenoid (the
    #     model used by D0FUS), for which 500 Wb is the appropriate
    #     equivalent input.
    #
    # JT-60SA:
    #   Geometry: Yoshida et al. (2010), JPFR SERIES 9, 214 — Rc = 0.824 m,
    #     dR = 0.340 m, H = 6.34 m, four CS modules.
    #     Confirmed in Murakami et al. (2021), IEEE TAS 31(5), 4200305.
    #   Operation: B_max = 8.9 T at 20 kA per module.
    #   Stress: Tsuchiya et al. (2008), IEEE TAS 18(2), 208 — σ_y(316L,
    #     4K) = 820 MPa, σ = 2/3 × 820 ≈ 547 MPa.
    #   Quench: Kizu et al. (2012), IEEE TAS 22(3), 4204004 — quench
    #     detection design for the CS conductor.
    #   Flux: Ψ_CS = 40 Wb (CS hardware capacity, full bipolar).
    #     Source: JT-60SA magnet design documentation; see Yoshida
    #     et al. (2010) above.
    #
    # EAST:
    #   Geometry: Wu et al. (2003), IEEE 0-7803-7908-X — six CS coils,
    #     ID = 1.1 m → R_CS_in = 0.55 m, dR = 0.16 m → R_CS_out = 0.71 m,
    #     H_CS = 2.75 m. Gap = 0.29 m (CS far from TF inboard leg).
    #     Confirmed in Chen et al. (2016), Sci. Rep. 6, 32440
    #     (3D field analysis) and Chen et al. (2008), Fusion Eng. Des.
    #     83, 45 (TF fabrication).
    #   Operation: B_max = 4.5 T peak field on the CS modules.
    #   Stress: σ = 547 MPa (316L, same convention as JT-60SA).
    #   Flux: Ψ_CS = 10 Wb (CS hardware capacity, full bipolar).
    #
    # SPARC:
    #   Geometry: Creely et al. (2020), J. Plasma Phys. 86(5), 865860502,
    #     Table 1.
    #   Stress: σ = 1000 MPa = 2/3 × Sy(N50H, 4K) = 2/3 × 1500 MPa
    #     (Wang et al. (2024), Cryogenics 139, 103836).
    #   Conductor: J_wost = 120 MA/m² (PIT VIPER REBCO; Sanabria et al.
    #     (2024), SUST 37, 075003, Table 1: J_eng ≈ 113 MA/m² at peak
    #     field, 120 used here to account for the non-steel fraction).
    #   Flux: Ψ_CS = 25.2 Wb. Creely 2020 Table 1 cites 42 Wb as the
    #     total CS+PF volt-second budget. The PF coil contribution is
    #     estimated at 40% of the total, larger than the ITER-
    #     calibrated baseline (25%) because of the small R_0 = 1.85 m
    #     characteristic of compact-HTS architectures, which increases
    #     the relative PF/CS share. The same 40% fraction is applied
    #     to ARC for consistency. Applying 40% gives Ψ_CS = 0.60 × 42
    #     = 25.2 Wb.
    #   Operation: B_CS public reference value not disclosed at the
    #     time of writing. The CSMC test programme (Sanabria et al.
    #     2024) reported the cable-level performance of PIT VIPER but
    #     not the integrated machine peak field. The benchmark
    #     therefore reports the D0FUS prediction without a public
    #     comparison value.
    #     d_ref ≈ 0.25 m (Creely Fig. 2 radial build).
    #   Config: Bucking. T_op = 20 K.
    #
    # ARC:
    #   Geometry: Sorbom et al. (2015), FED 100, 378 — Table 1
    #     (R0 = 3.3 m, a = 1.1 m), Fig. 2 (radial build, d_ref = 0.30 m).
    #   Operation: B_CS = 13 T (REBCO peak field at the conductor).
    #   Stress: σ = 1000 MPa (N50H, same convention as SPARC).
    #   Conductor: J_wost = 120 MA/m² (VIPER REBCO, same as SPARC).
    #   Flux: Ψ_CS = 19.2 Wb. Sorbom 2015 Table 3 cites 32 Wb as the
    #     total CS+PF volt-second budget. The PF coil contribution is
    #     estimated at 40% of the total for ARC, larger than the ITER-
    #     calibrated baseline (25%) because of the smaller R_0 and
    #     the steady-state non-inductive scenario (f_BS = 0.63), both
    #     of which increase the relative PF/CS share. A BOBOZ
    #     Shafranov-equilibrium calculation supports a PF fraction in
    #     the 40-60% range for this compact-HTS architecture.
    #     Applying 40% gives Ψ_CS = 0.60 × 32 = 19.2 Wb.
    #   Config: Plug (demountable joint).
    # -----------------------------------------------------------------

    # Benchmark convention (full hardware capacity at full bipolar swing, no
    # control reserve subtracted from the published values), applied to a
    # local copy so that the caller's configuration is left untouched.
    cfg = replace(cfg, f_swing_usable=1.0)

    machines = {
        # August 2026 audit. Delta_TF aligned on the TF thicknesses verified in
        # plot_TF_benchmark_table, with Gap absorbing the change so that the CS
        # outer radius stays on its published value (ITER 2.096 m per Libeyre,
        # EAST 0.71 m per Wu): both CS lines are therefore unchanged.
        # ARC: the published 32 Wb is used, "across its full operating range"
        # (Sorbom et al. 2015), like every other column, rather than the 27.2 Wb
        # that Eq. Psi_CS_acad returns for Sorbom's own build (0.45 to 0.70 m)
        # at his published 12.9 T. The two published numbers are mutually
        # inconsistent under uniform current density, the envelope alone
        # ceiling at 29.2 Wb; on the published flux the peak field comes out at
        # 12.8 T against 12.9 published, whereas the reconstruction returned
        # 10.5 T. Steel 316LN at 700 MPa = 2/3 x 1050, which also matches the
        # 660 MPa service stress Sorbom quotes; optimal conductor
        # cross-section, without which no solution exists at that flux.
        # SPARC: build set so that the CS outer radius lands on the 0.695 m
        # published by Sanabria (module 1: 0.445 / 0.695 m, i.e. 0.250 m thick).
        "ITER":    {"Ψplateau": 233,  "a_cs": 2.00, "b_cs": 1.104,"c_cs": 0.909,
                    "R0_cs": 6.20, "B_TF": 11.8, "B_cs": 13,   "σ_CS": 667e6,
                    "config": "Wedging", "SupraChoice": "Nb3Sn", "T_CS": 4.2,
                    "kappa": 1.7, "J_wost": 45e6, "H_CS": 12.96, "Gap": 0.091},
        "EU-DEMO": {"Ψplateau": 500,  "a_cs": 2.883,"b_cs": 1.820,"c_cs": 0.962,
                    "R0_cs": 8.938,"B_TF": 10.61,"B_cs": 11.35,"σ_CS": 600e6,
                    "config": "Wedging", "SupraChoice": "Nb3Sn", "T_CS": 4.75,
                    "kappa": 1.65, "J_wost": 60e6, "Gap": 0.106, "H_CS": 15.15},
        # JT60-SA, re-sourced with the TF radial build of Nannini et al. (2010).
        # b_cs, c_cs and Gap are all changed, but only their sum enters the
        # solver through the CS outer radius, which stays at
        # 2.96 - 1.18 - 0.46 - 0.255 - 0.071 = 0.994 m. That radius is now
        # independently confirmed by Yoshida et al. (2010), Table 3, which
        # gives the CS mean radius Rc = 0.824 m and a winding dR = 0.340 m,
        # hence an outer radius of 0.994 m. The 0.071 m clearance is what the
        # geometry then leaves between the CS winding and the TF nose at
        # R = 1.065 m: CS pre-load tie-plates and thermal shield. The previous
        # triplet (0.361, 0.410, 0.015) landed on the same 0.994 m through two
        # compensating errors, so the CS row is numerically unchanged.
        "JT60-SA": {"Ψplateau":  40,  "a_cs": 1.18, "b_cs": 0.46, "c_cs": 0.255,
                    "R0_cs": 2.96, "B_TF":  5.65, "B_cs":  8.9, "σ_CS": 547e6,
                    "config": "Wedging", "SupraChoice": "Nb3Sn", "T_CS": 4.5,
                    "kappa": 1.95, "J_wost": 45e6, "Gap": 0.071, "H_CS": 6.34},
        "EAST":    {"Ψplateau":  10,  "a_cs": 0.45, "b_cs": 0.15, "c_cs": 0.347,
                    "R0_cs": 1.85, "B_TF":  5.8,  "B_cs":  4.5, "σ_CS": 547e6,
                    "config": "Wedging", "SupraChoice": "NbTi",  "T_CS": 4.5,
                    # EAST: J rebuilt from the published cable and winding, a
                    # 20.35 mm CICC with a 1.5 mm jacket carrying 14.5 kA at a
                    # 23 mm pitch (Wu 2008, Guo 2016), i.e. 36 and not 45 MA/m2.
                    # The same reconstruction on its TF conductor returns the
                    # value the TF benchmark already uses, which verifies it.
                    "kappa": 1.9,  "J_wost": 36e6, "Gap": 0.193, "H_CS": 2.75},
        "ARC":     {"Ψplateau": 32.0, "a_cs": 1.10, "b_cs": 0.86, "c_cs": 0.64,
                    "R0_cs": 3.30, "B_TF": 23,   "B_cs": 12.9, "σ_CS": 700e6,
                    "config": "Plug",    "SupraChoice": "REBCO",  "T_CS": 20,
                    "kappa": 1.84,  "J_wost": 216e6, "n_shape_CS": 0.0},
        "SPARC":   {"Ψplateau": 42.0, "a_cs": 0.57, "b_cs": 0.26, "c_cs": 0.325,
                    "R0_cs": 1.85, "B_TF": 20,   "B_cs": 25,   "σ_CS": 1000e6,
                    "config": "Bucking", "SupraChoice": "REBCO",  "T_CS": 20,
                    # J_wost convention. D0FUS consumes the current density over the
                    # non-steel cross-section: it excludes the steel jacket but KEEPS
                    # the turn insulation (calculate_cable_current_density l.2325-2327
                    # and l.2350). PIT-VIPER geometry, Sanabria et al., SuST 37 (2024)
                    # 115010, Table 5: 18 mm former in a 23 mm square jacket with 0.5 mm
                    # turn insulation, hence a 24 mm winding pitch. Non-steel area =
                    # former 254.5 + insulation 47.0 = 301.5 mm2 out of 576, i.e. 0.5234.
                    # Table 1 publishes 113 A/mm2 at peak field for the SPARC CS, so
                    #   J_wost = 113 / 0.5234 = 216e6 A/m2
                    # which is the SAME value the TF benchmark uses for ARC and SPARC:
                    # one PIT-VIPER current density throughout (harmonised 03/08/2026).
                    # Two readings tested and rejected: 50 kA over the former alone gives
                    # 196.5e6 but excludes the insulation, so it is a cable-space density
                    # and not J_wost; 50 kA over former + insulation gives 165.9e6 but
                    # that current belongs to the model coil, whose peak field is 5.7 T.
                    # At the previous 120e6 the model had NO SOLUTION at 42 Wb.
                    "kappa": 1.97, "J_wost": 216e6},
    }

    def _clean(val):
        """Return finite rounded float, else NaN."""
        if val is None:
            return np.nan
        val = np.real(val)
        return round(float(val), 2) if np.isfinite(val) else np.nan

    # Model definitions: (label, function, header colour)
    model_specs = [
        ("Academic", f_CS_ACAD,  "#9C27B0"),
        ("refined", f_CS_refined, "#2196F3"),
        ("CIRCE",    f_CS_CIRCE, "#F44336"),
    ]

    cols = ["Machine", "SC", "Config", "Ψ [Wb]", "σ [MPa]",
            "Width [m]", "B_CS [T]", "J [MA/m²]"]

    for model_label, model_func, header_color in model_specs:
        rows = []
        for name, p in machines.items():
            a, b, c, R0 = p["a_cs"], p["b_cs"], p["c_cs"], p["R0_cs"]
            psi   = p["Ψplateau"]
            sigma = p["σ_CS"]
            J_cs  = p["J_wost"]
            conf  = p["config"]
            kap   = p["kappa"]
            T_He  = p["T_CS"]
            B_TF  = p["B_TF"]
            # "Supra_Choice" key absent in dict → always "Manual" (consistent with original)
            Supra = p.get("Supra_Choice", "Manual")

            # Gap, H_CS and the conductor shape factor of this machine
            cfg_machine = replace(cfg, Gap=p.get("Gap", 0.10),
                                  H_CS=p.get("H_CS", None),
                                  n_shape_CS=p.get("n_shape_CS", 1.0))

            sigma_eff = sigma / 2 if conf == "Wedging" else sigma
            res = model_func(0, 0, psi, 0, a, b, c, R0, B_TF, 25, sigma_eff,
                             Supra, J_cs, T_He, conf, kap, 6, 5, cfg_machine)

            rows.append({
                "Machine":   name,
                "SC":        p["SupraChoice"],
                "Config":    conf,
                "Ψ [Wb]":    float(psi),
                "σ [MPa]":   int(sigma / 1e6),
                "Width [m]": _clean(res[0]),
                "B_CS [T]":  _clean(res[5]),
                "J [MA/m²]": round(J_cs / 1e6, 1),
            })

        fig, ax = plt.subplots(figsize=(11, 2.8))
        ax.axis("off")
        tbl = ax.table(cellText=[[row[c] for c in cols] for row in rows],
                       colLabels=cols, cellLoc="center", loc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1.2, 1.6)
        for j in range(len(cols)):
            tbl[(0, j)].set_facecolor(header_color)
            tbl[(0, j)].set_text_props(weight="bold", color="white")
        for i in range(1, len(rows) + 1):
            for j in range(len(cols)):
                if i % 2 == 0:
                    tbl[(i, j)].set_facecolor("#f0f0f0")
        plt.title(f"CS Coil Benchmark — {model_label} model",
                  fontsize=13, pad=18, weight="bold")
        plt.tight_layout()
        _save_or_show(fig, save_dir, f"CS_benchmark_{model_label.lower()}")


# =============================================================================
# 9. Conductor cross-sections  (Bloc C — CICC geometry)
# =============================================================================
#
# Geometry (outside → inside):
#   1. Rectangular stainless-steel jacket  (aspect_ratio = h / w)
#   2. Circular insulation annulus (inscribed in steel, thin ring)
#   3. Circular cable space (He void background + strands)
#   4. Central circular He cooling pipe
#
# The absolute size is set by ``side`` (short side of the outer rectangle).
# All internal dimensions follow from area fractions at two levels:
#
#   Level 1 — total conductor rectangle (A_total = side^2 * AR):
#       f_steel + f_insulation + f_cable = 1    (f_cable derived)
#       Steel = rectangle minus circular hole of radius R_hole.
#       Insulation = annulus [R_cable, R_hole].
#       Cable = disc of radius R_cable.
#
#   Level 2 — cable-space circle:
#       f_He_pipe + f_SC + f_Cu + f_void = 1
#
# The conductor is described by a dict with the following keys:
#
#   name           : str    Display name (e.g. "ITER TF")
#   sc_type        : str    Superconductor material: 'NbTi', 'Nb3Sn', 'REBCO'
#   aspect_ratio   : float  h / w of the outer rectangle (>= 1 → portrait)
#   side           : float  Short side of the outer rectangle [mm]
#   f_steel        : float  Steel area / total rectangle area [-]
#   f_insulation   : float  Insulation annulus area / total rectangle area [-]
#   f_He_pipe      : float  He pipe area / cable-space area [-]
#   f_SC           : float  SC strand area / cable-space area [-]
#   f_Cu           : float  Cu strand area / cable-space area [-]
#   f_void         : float  Interstitial He void / cable-space area [-]
#   d_strand       : float  Individual strand diameter [mm]
#   Cu_nonCu       : float  Cu-to-nonCu ratio in SC strands [-]
#   I_op           : float  Operating current [A]  (optional, display only)
#   B_peak         : float  Peak field [T]         (optional, display only)
#   reference      : str    Literature citation (optional)
# =============================================================================

# ---------------------------------------------------------------------------
# Strand placement utility for circular cable space (annular region)
# ---------------------------------------------------------------------------

def _place_strands_circular(
    R_cable: float,
    d_strand: float, n_sc: int, n_cu: int,
    rng: np.random.Generator,
    exclude_radius: float = 0.0,
) -> tuple:
    """
    Place strands in a hexagonal packing within a circular cable space.

    Strands whose centres fall inside an exclusion circle of radius
    ``exclude_radius`` (central He cooling pipe) are rejected, as are
    strands extending beyond the cable-space boundary.

    Parameters
    ----------
    R_cable        : float  Radius of the circular cable space [mm].
    d_strand       : float  Strand diameter [mm].
    n_sc, n_cu     : int    Number of SC and Cu strands to place.
    rng            : Generator  Numpy random generator.
    exclude_radius : float  Radius of central exclusion zone [mm].

    Returns
    -------
    xs, ys   : ndarray  Strand centre coordinates [mm].
    is_sc    : ndarray  Boolean mask — True = SC strand.
    """
    r_s = d_strand / 2.0
    dx  = d_strand * 1.05                       # Horizontal lattice spacing
    dy  = d_strand * np.sqrt(3) / 2.0 * 1.05   # Vertical lattice spacing

    # Build hexagonal grid covering the bounding box, then clip to annulus
    candidates_x, candidates_y = [], []
    n_rows = int(2 * R_cable / dy) + 2
    n_cols = int(2 * R_cable / dx) + 2
    for row in range(-n_rows, n_rows + 1):
        for col in range(-n_cols, n_cols + 1):
            x = col * dx + (row % 2) * dx / 2.0
            y = row * dy
            r = np.sqrt(x**2 + y**2)
            if (r + r_s < R_cable
                    and r > exclude_radius + r_s):
                candidates_x.append(x)
                candidates_y.append(y)

    xs = np.array(candidates_x)
    ys = np.array(candidates_y)
    n_total = n_sc + n_cu

    if len(xs) == 0:
        return xs, ys, np.array([], dtype=bool)

    if len(xs) > n_total:
        idx = rng.choice(len(xs), size=n_total, replace=False)
        xs, ys = xs[idx], ys[idx]

    is_sc = np.zeros(len(xs), dtype=bool)
    sc_idx = rng.choice(len(xs), size=min(n_sc, len(xs)), replace=False)
    is_sc[sc_idx] = True
    return xs, ys, is_sc


# ---------------------------------------------------------------------------
# C1 — Single CICC conductor cross-section
# ---------------------------------------------------------------------------

# Color palette for conductor components
_CICC_COLORS = {
    "jacket_steel": "#7C8EA0",   # Stainless steel jacket
    "insulation":   "#E8D8B8",   # Insulation layer (glass-epoxy)
    "void_he":      "#C8E8F8",   # He void / coolant background
    "he_channel":   "#FFFFFF",   # Central He cooling channel (white)
    "strand_NbTi":  "#3A7FBD",   # NbTi SC strand
    "strand_Nb3Sn": "#2E8B57",   # Nb3Sn SC strand
    "strand_REBCO": "#CC3333",   # REBCO tape
    "strand_cu":    "#D4A017",   # Pure copper stabiliser strand
}

_SC_COLOR = {
    "NbTi":  _CICC_COLORS["strand_NbTi"],
    "Nb3Sn": _CICC_COLORS["strand_Nb3Sn"],
    "REBCO": _CICC_COLORS["strand_REBCO"],
}

# Default conductors — generic TF and CS, Nb3Sn CICC equivalent model
# Calibration visual: 100 mm side, 1/3-split cable fractions.
#
# Level 1:  f_steel + f_insulation + f_cable = 1   (f_cable derived)
# Level 2:  f_He_pipe + f_SC + f_Cu + f_void  = 1   (cable-space)


def _conductor_aspect_ratio(n: float, f_steel: float) -> float:
    """
    Compute the outer jacket aspect ratio h/w from the steel asymmetry
    parameter n = δ_S1/δ_S2 and the total steel fraction.

    Conductor geometry (see Surface_dilution_conductor figure):
        - Circular cable space of radius r_c inscribed in a rectangular
          steel jacket.
        - δ_S1 = radial steel thickness,  δ_S2 = toroidal steel thickness.
        - n = δ_S1 / δ_S2  (1 = square,  0 = no radial steel).
        - w = 2(r_c + δ_S2),  h = 2(r_c + n·δ_S2).

    From f_cable = π r_c² / (w·h) = 1 − f_steel, defining x = δ_S2/r_c:

        n x² + (1+n) x + (1 − C) = 0     with C = π / [4 (1−f_steel)]

    The positive root gives x, then AR = (1 + n x) / (1 + x).

    Parameters
    ----------
    n       : float  Steel asymmetry parameter [-] (0 ≤ n ≤ 1).
    f_steel : float  Total steel fraction [-] (0 < f_steel < 1).

    Returns
    -------
    float  Jacket aspect ratio h/w  (1.0 for n = 1, < 1 for n < 1).
    """
    if f_steel <= 0.0 or f_steel >= 1.0:
        return 1.0
    C = np.pi / (4.0 * (1.0 - f_steel))
    if C <= 1.0:
        # Cable circle cannot fit — degenerate case
        return 1.0

    if n < 1e-6:
        # n → 0 limit: linear equation  (1 + x) = C  →  x = C − 1
        x = C - 1.0
        return 1.0 / (1.0 + x)      # AR = 1 / (1 + x) since n·x ≈ 0

    # Quadratic: n x² + (1+n) x + (1−C) = 0
    a_coeff = n
    b_coeff = 1.0 + n
    c_coeff = 1.0 - C
    disc = b_coeff**2 - 4.0 * a_coeff * c_coeff
    if disc < 0:
        return 1.0
    x = (-b_coeff + np.sqrt(disc)) / (2.0 * a_coeff)
    if x < 0:
        return 1.0
    return (1.0 + n * x) / (1.0 + x)


def _plasma_field_grid(run, n_rho=90, n_theta=241):
    """Build (R0, rho, theta, R, Z) meshes spanning the plasma cross-section.

    Flux surfaces follow the same geometry as plot_flux_surfaces_run: refined
    Miller surfaces with radially varying kappa(rho), delta(rho) when
    Plasma_geometry == 'refined', concentric ellipses (delta = 0) otherwise.
    The returned R, Z arrays have shape (n_rho, n_theta) and can carry any
    flux-function field (constant on each surface) for contouring.
    """
    R0, a, kappa_edge, delta_edge, kappa_95, delta_95, _ = _resolve_geometry(run)
    geom = run.get("Plasma_geometry", "refined")
    rho = np.linspace(0.0, 1.0, n_rho)
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta)
    RR = np.empty((n_rho, n_theta))
    ZZ = np.empty((n_rho, n_theta))
    for j, rv in enumerate(rho):
        if geom == "Academic":
            RR[j] = R0 + rv * a * np.cos(theta)
            ZZ[j] = kappa_edge * rv * a * np.sin(theta)
        else:
            RR[j], ZZ[j] = miller_RZ(rv, theta, R0, a,
                                     kappa_edge, delta_edge, kappa_95, delta_95)
    return R0, rho, theta, RR, ZZ


def _plot_plasma_field_map(run, field, save_dir=None):
    """Filled colormap of a kinetic profile over the poloidal cross-section.

    field : 'T' (temperature, keV) or 'n' (density, m^-3). The 1D profile is
    rebuilt from the run dict (peaking nu, pedestal) with f_Tprof / f_nprof,
    then painted on the Miller flux surfaces. The field is a flux function, so
    it is constant on each surface and varies only with rho.
    """
    R0, rho, theta, RR, ZZ = _plasma_field_grid(run)
    Vp = run.get("Vprime_data")

    if field == "T":
        Tbar = float(run.get("Tbar", 1.0))
        prof = f_Tprof(Tbar, float(run.get("nu_T", 1.0)), rho,
                       float(run.get("rho_ped", 1.0)),
                       float(run.get("T_ped_frac", 0.0)), Vp)
        cmap, fname = "inferno", "temperature_map"
        cb_label = "Temperature  [keV]"
        title = (f"Plasma temperature map\n"
                 f"$\\langle T \\rangle$ = {Tbar:.1f} keV,  "
                 f"$T(0)$ = {prof[0]:.1f} keV")
    else:
        nbar = float(run.get("nbar", 1.0))
        prof = f_nprof(nbar, float(run.get("nu_n", 1.0)), rho,
                       float(run.get("rho_ped", 1.0)),
                       float(run.get("n_ped_frac", 0.0)), Vp)
        cmap, fname = "viridis", "density_map"
        cb_label = "Density  [10$^{20}$ m$^{-3}$]"
        title = (f"Plasma density map\n"
                 f"$\\langle n \\rangle$ = {nbar:.2f},  "
                 f"$n(0)$ = {prof[0]:.2f}   ($\\times 10^{{20}}$ m$^{{-3}}$)")

    VAL = np.tile(prof[:, None], (1, theta.size))

    fig, ax = plt.subplots(figsize=(6.4, 8))
    ax.set_facecolor("white")
    pcm = ax.pcolormesh(RR, ZZ, VAL, shading="gouraud", cmap=cmap, zorder=2)
    ax.plot(RR[-1], ZZ[-1], color="black", lw=1.3, zorder=5)      # LCFS
    ax.plot([R0], [0.0], "+", color="white", ms=11, mew=1.8, zorder=6)  # magnetic axis

    cb = fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(cb_label, fontsize=10)
    cb.ax.tick_params(labelsize=9)

    ax.set_aspect("equal")
    ax.set_xlabel("$R$  [m]", fontsize=11)
    ax.set_ylabel("$Z$  [m]", fontsize=11)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.tick_params(labelsize=10, direction="in")
    plt.tight_layout()
    return _save_or_show(fig, save_dir, fname)


def plot_temperature_map(run, save_dir=None):
    """Plasma temperature map T(rho) over the poloidal cross-section."""
    return _plot_plasma_field_map(run, "T", save_dir=save_dir)


def plot_density_map(run, save_dir=None):
    """Plasma density map n(rho) over the poloidal cross-section."""
    return _plot_plasma_field_map(run, "n", save_dir=save_dir)


def plot_cost_breakdown(run: dict, save_dir: str | None = None) -> None:
    """
    Techno-economic cost breakdown (Sheffield & Milora 2016 or Whyte 2024).

    Left panel : CapEx by component (TF + CS coils, breeding blanket,
                 shield + gaps, divertor targets, heat transfer system, balance of
                 plant, auxiliary heating, buildings & other, indirect) as
                 horizontal bars sorted by magnitude. The bars sum to the
                 constructed capital cost reported in the title.
    Right panel: annual OpEx (O&M, fuel / consumables, waste).

    The capacity-weighted cost of electricity (COE) is shown in the suptitle.
    All capital and operating costs are in 2025 M EUR; COE in 2025 EUR/MWh.

    The breakdown is read from ``run["cost_breakdown"]``, which D0FUS_run fills
    only when ``cost_model != 'None'``. If it is absent the figure is skipped,
    so the run figure set stays consistent across cost-enabled and disabled
    configurations.

    Parameters
    ----------
    run      : dict   D0FUS run output dict (must carry "cost_breakdown").
    save_dir : str or None
    """
    cb    = run.get("cost_breakdown") or {}
    capex = cb.get("capex", {})
    opex  = cb.get("opex", {})
    if not capex:
        print("    (cost breakdown unavailable: cost_model off or design not closed. Figure skipped)")
        return

    cur   = cb.get("currency", "M EUR")
    coe   = cb.get("COE", float("nan"))
    coe_u = cb.get("coe_unit", "EUR/MWh")
    C_tot = cb.get("C_invest", sum(capex.values()))

    # Paul Tol qualitative palette, cycled across the component list
    palette = ["#4477AA", "#66CCEE", "#228833", "#CCBB44", "#EE6677",
               "#AA3377", "#BBBBBB", "#332288", "#999933"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.8),
                                   gridspec_kw={"width_ratios": [1.7, 1.0]})

    # ── Left: CapEx components, sorted largest-first (top of axis) ───────
    items  = sorted(capex.items(), key=lambda kv: kv[1], reverse=True)
    labels = [k for k, _ in items]
    vals   = [v for _, v in items]
    colors = [palette[i % len(palette)] for i in range(len(vals))]
    y      = np.arange(len(labels))[::-1]

    ax1.barh(y, vals, color=colors, edgecolor="white", height=0.72)
    for yi, v in zip(y, vals):
        pct = 100.0 * v / C_tot if C_tot else 0.0
        ax1.text(v, yi, f"  {v:,.0f}  ({pct:.0f}%)", va="center", ha="left", fontsize=9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=10)
    ax1.set_xlabel(f"Capital cost  [{cur}]", fontsize=11)
    ax1.set_title(f"CapEx breakdown — total {C_tot * 1e-3:.2f} B EUR",
                  fontsize=12, fontweight="bold")
    ax1.set_xlim(0, max(vals) * 1.30)
    ax1.grid(axis="x", alpha=0.3)

    # ── Right: annual OpEx ──────────────────────────────────────────────
    if opex:
        oitems  = sorted(opex.items(), key=lambda kv: kv[1], reverse=True)
        olabels = [k for k, _ in oitems]
        ovals   = [v for _, v in oitems]
        yo      = np.arange(len(olabels))[::-1]
        ax2.barh(yo, ovals, color="#CC6677", edgecolor="white", height=0.6)
        for yi, v in zip(yo, ovals):
            ax2.text(v, yi, f"  {v:,.1f}", va="center", ha="left", fontsize=9)
        ax2.set_yticks(yo)
        ax2.set_yticklabels(olabels, fontsize=10)
        ax2.set_xlabel(f"Annual OpEx  [{cur}/yr]", fontsize=11)
        ax2.set_xlim(0, max(ovals) * 1.32)
        ax2.set_title(f"Annual OpEx — total {sum(ovals):,.0f} {cur}/yr",
                      fontsize=12, fontweight="bold")
        ax2.grid(axis="x", alpha=0.3)
    else:
        ax2.axis("off")

    coe_txt = (f"COE = {coe:.0f} {coe_u}" if np.isfinite(coe)
               else "COE undefined (no net electricity over the year)")
    fig.suptitle(f"Cost breakdown ({cb.get('model', 'Sheffield 2016')})   |   {coe_txt}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save_or_show(fig, save_dir, "cost_breakdown")


def build_conductor_from_run(run: dict, coil: str = "TF") -> dict:
    """
    Build a CICC conductor dict from a D0FUS run output dict.

    Converts wost-level fractions (from calculate_cable_current_density) into
    the two-level format expected by plot_CICC_cross_section:
        Level 1 (total conductor): f_steel, f_insulation, f_cable
        Level 2 (cable-space):     f_He_pipe, f_SC, f_Cu, f_void

    Conductor geometry adapts to the run:
        aspect_ratio : derived from n (steel asymmetry δ_S1/δ_S2) and
                       f_steel via the inscribed-circle jacket model.
                       n = 1 → square;  n < 1 → wider than tall.
        side         : fixed at 50 mm for display (toroidal width)

    The visual SC/Cu strand ratio is determined by f_SC and f_Cu
    cable-space fractions (Cu_nonCu = 0, i.e. each strand is rendered
    as either pure SC or pure Cu).

    Parameters
    ----------
    run  : dict  D0FUS run output dict (from _build_run_dict).
    coil : str   'TF' or 'CS'.

    Returns
    -------
    dict  Conductor description for plot_CICC_cross_section.
          Returns the static fallback (_CONDUCTOR_TF) if fractions are unavailable.
    """
    f_steel = run.get(f"Steel_fraction_{coil}", np.nan)
    f_sc    = run.get(f"f_sc_{coil}", np.nan)
    f_cu    = run.get(f"f_cu_{coil}", np.nan)
    f_pipe  = run.get(f"f_He_pipe_{coil}", np.nan)
    f_void  = run.get(f"f_void_{coil}", np.nan)
    f_In_cable    = run.get(f"f_In_{coil}", np.nan)
    sc_type = run.get("Supra_choice", "Nb3Sn")
    if coil == "CS":
        sc_type = run.get("Supra_choice_CS", sc_type)   # CS conductor may differ

    # Steel asymmetry parameter: n = δ_S1/δ_S2 (1 = square, 0 = optimal).
    # The run dict stores this as ``n_shape_TF`` / ``n_shape_CS`` (see
    # _build_run_dict). The previous key ``n_{coil}`` never matched, so the
    # aspect ratio silently stayed at 1.0 (square) for every run.
    n_cond = float(run.get(f"n_shape_{coil}", 1.0))

    # Guard: fall back to static dict if any fraction is NaN or unphysical
    fallback = _CONDUCTOR_TF if coil == "TF" else _CONDUCTOR_CS
    fracs = [f_steel, f_sc, f_cu, f_pipe, f_void, f_In_cable]
    if not all(np.isfinite(fracs)):
        return fallback
    if not all(0.0 <= f <= 1.0 for f in fracs):
        return fallback

    # The wost (non-steel) region is split into SIX area fractions that sum to
    # one:  f_sc + f_cu + f_He_pipe + f_void + f_In_cable + f_In_WP = 1.  The run dict
    # only stores the first five; the sixth, f_In_WP (manufacturing / wrap gaps,
    # passed to calculate_cable_current_density but not forwarded), is recovered
    # here as the residual.  Earlier code summed only the five stored fractions
    # and required the total to equal 1, so any deck with f_In_WP > 0 (the default
    # 0.15) failed the check and silently reverted to the static Nb3Sn fallback.
    f_In_WP = 1.0 - (f_sc + f_cu + f_pipe + f_void + f_In_cable)
    if not (-0.05 <= f_In_WP <= 1.0):
        return fallback

    # ── Jacket aspect ratio from δ_S1/δ_S2 geometry ──
    aspect_ratio = _conductor_aspect_ratio(n_cond, f_steel)

    # ── Level 1: convert wost fractions to total-conductor fractions ──
    # wost fraction of total = (1 - f_steel)
    wost_frac = 1.0 - f_steel
    f_insulation_total = f_In_cable * wost_frac   # insulation as fraction of total
    # f_cable_total = wost_frac - f_insulation_total  (derived)

    # ── Level 2: renormalise wost fractions to cable-space ──
    # cable-space = wost minus insulation → fraction of wost = (1 - f_In_cable).
    # f_In_WP is empty (non-conducting) area, so it is merged into the He void,
    # which is rendered as the light-blue cable-space background.  This keeps
    # the four Level-2 fractions summing to exactly one:
    #   f_SC + f_Cu + f_He_pipe + f_void = 1
    f_cable_wost = 1.0 - f_In_cable
    if f_cable_wost < 1e-6:
        return fallback

    f_void_eff      = f_void + max(f_In_WP, 0.0)
    f_SC_cable      = f_sc      / f_cable_wost
    f_Cu_cable      = f_cu      / f_cable_wost
    f_He_pipe_cable = f_pipe    / f_cable_wost
    f_void_cable    = f_void_eff / f_cable_wost

    # Cu_nonCu = 0: each strand is rendered as either pure SC or pure Cu.
    # The correct visual ratio is already ensured by f_SC_cable / f_Cu_cable
    # which determine the number of green vs gold strands placed.

    return {
        "name":          f"{coil} coil",
        "sc_type":       sc_type,
        "aspect_ratio":  aspect_ratio,
        "side":          50.0,           # Toroidal width for display [mm]
        "f_steel":       f_steel,
        "f_insulation":  f_insulation_total,
        "f_He_pipe":     f_He_pipe_cable,
        "f_SC":          f_SC_cable,
        "f_Cu":          f_Cu_cable,
        "f_void":        f_void_cable,
        "d_strand":      1.2,            # Cosmetic strand diameter [mm]
        "Cu_nonCu":      0.0,
    }


_CONDUCTOR_TF = {
    "name":          "TF coil",
    "sc_type":       "Nb3Sn",
    "aspect_ratio":  1.0,            # Square outer jacket (n_TF = 1)
    "side":          50.0,           # 50 mm display size
    "f_steel":       0.50,           # 50 % steel
    "f_insulation":  0.03,           # 3 % insulation (thin ring)
    # --- cable-space sub-fractions (sum = 1) ---
    "f_He_pipe":     0.05,           # 5 % He pipe (central spiral)
    "f_SC":          0.317,          # ~1/3 of remaining 95 %
    "f_Cu":          0.317,          # ~1/3
    "f_void":        0.317,          # ~1/3 interstitial He void (LTS)
    "d_strand":      1.2,            # Strand diameter [mm] (cosmetic)
    "Cu_nonCu":      0.0,            # Pure strand rendering (SC vs Cu by count)
}

_CONDUCTOR_CS = {
    "name":          "CS coil",
    "sc_type":       "Nb3Sn",
    "aspect_ratio":  1.0,            # Square jacket (n_CS = 1)
    "side":          50.0,           # 50 mm display size
    "f_steel":       0.50,           # 50 % steel
    "f_insulation":  0.03,           # 3 % insulation (thin ring)
    # --- cable-space sub-fractions (sum = 1) ---
    "f_He_pipe":     0.05,           # 5 % He pipe (central spiral)
    "f_SC":          0.317,          # ~1/3 of remaining 95 %
    "f_Cu":          0.317,          # ~1/3
    "f_void":        0.317,          # ~1/3 interstitial He void (LTS)
    "d_strand":      1.2,            # Strand diameter [mm] (cosmetic)
    "Cu_nonCu":      0.0,            # Pure strand rendering (SC vs Cu by count)
}


def plot_CICC_cross_section(
    conductor: dict,
    ax=None,
    seed: int = 42,
    save_dir: str | None = None,
) -> None:
    """
    Draw a schematic cross-section of a CICC conductor.

    From outside to inside:
      1. Rectangular stainless-steel jacket  (aspect_ratio = h / w)
      2. Circular insulation annulus inscribed in the steel rectangle
      3. Circular cable space (He void + strands in hexagonal packing)
      4. Central circular He cooling pipe

    All geometry is derived from ``side`` (short side of the outer
    rectangle) and two sets of area fractions:

    Level 1 — total conductor rectangle:
        f_steel + f_insulation + f_cable = 1   (f_cable derived)
        R_hole  = sqrt((1 - f_steel) * A_total / pi)
        R_cable = sqrt((1 - f_steel - f_insulation) * A_total / pi)
        t_ins   = R_hole - R_cable

    Level 2 — cable-space circle:
        f_He_pipe + f_SC + f_Cu + f_void = 1
        R_He = sqrt(f_He_pipe * A_cable / pi)

    Parameters
    ----------
    conductor : dict   Conductor description (see module-level docstring).
    ax        : matplotlib Axes or None
    seed      : int    Random seed for strand placement reproducibility.
    save_dir  : str or None  (only used when ``ax`` is None).
    """

    rng        = np.random.default_rng(seed)
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(6, 7))
    else:
        fig = ax.get_figure()

    # SC strand color: adapts to superconductor type if specified
    sc_type = conductor.get("sc_type", None)
    col_sc  = _SC_COLOR.get(sc_type, "#2E8B57") if sc_type else "#2E8B57"

    # ---- Geometry derivation ------------------------------------------------
    AR      = conductor["aspect_ratio"]
    side    = conductor["side"]                            # Short side [mm]
    f_steel = conductor["f_steel"]
    f_ins   = conductor.get("f_insulation", 0.03)
    f_cable = 1.0 - f_steel - f_ins                        # Derived

    # Outer rectangle
    w_j = side                                             # Width [mm]
    h_j = side * AR                                        # Height [mm]
    A_total = w_j * h_j                                    # Total area [mm2]

    # Circular hole in steel: area = (1 - f_steel) * A_total
    R_hole  = np.sqrt((1.0 - f_steel) * A_total / np.pi)  # Outer insulation radius
    R_cable = np.sqrt(f_cable * A_total / np.pi)           # Inner insulation / cable radius
    t_ins   = R_hole - R_cable                             # Insulation thickness [mm]

    # Clamp to inscribed circle if needed
    R_max = min(w_j, h_j) / 2.0
    if R_hole > R_max:
        # Scale both radii proportionally
        scale = R_max / R_hole
        R_hole  *= scale
        R_cable *= scale
        t_ins = R_hole - R_cable

    A_cable = np.pi * R_cable**2                           # Effective cable area [mm2]

    # He pipe
    f_He_pipe = conductor.get("f_He_pipe", 0.0)
    R_He = np.sqrt(f_He_pipe * A_cable / np.pi) if f_He_pipe > 0 else 0.0

    # ---- Layer 1: Steel rectangle (outermost) ------------------------------
    ax.add_patch(Rectangle((-w_j / 2, -h_j / 2), w_j, h_j,
                            fc=_CICC_COLORS["jacket_steel"], ec="k", lw=1.5,
                            zorder=1))

    # ---- Layer 2: Insulation circle (between steel and cable) --------------
    ax.add_patch(Circle((0, 0), R_hole,
                         fc=_CICC_COLORS["insulation"], ec="k", lw=0.8,
                         zorder=2))

    # ---- Layer 3: Cable space (circular, He void background) ---------------
    ax.add_patch(Circle((0, 0), R_cable,
                         fc=_CICC_COLORS["void_he"], ec="k", lw=0.6,
                         zorder=3))

    # ---- Layer 4: Central He cooling pipe ----------------------------------
    if R_He > 0:
        ax.add_patch(Circle((0, 0), R_He,
                             fc=_CICC_COLORS["he_channel"], ec="k", lw=0.8,
                             zorder=5))

    # ---- Strand placement (circular packing) --------------------------------
    d_s      = conductor["d_strand"]
    f_SC     = conductor["f_SC"]
    f_Cu     = conductor["f_Cu"]
    Cu_nonCu = conductor.get("Cu_nonCu", 1.0)

    A_strand = np.pi * (d_s / 2.0) ** 2
    A_sc_eff = f_SC * A_cable
    A_cu_eff = f_Cu * A_cable
    n_sc = max(1, int(round(A_sc_eff * (1.0 + Cu_nonCu) / A_strand)))
    n_cu = max(0, int(round((A_cu_eff - A_sc_eff * Cu_nonCu) / A_strand)))
    n_cu = max(n_cu, 0)

    xs, ys, is_sc = _place_strands_circular(
        R_cable, d_s, n_sc, n_cu, rng, exclude_radius=R_He)

    # One collection for all strands: add_patch per strand updates the axes
    # limits each time, about 1 ms per strand.
    r_s = d_s / 2.0
    ax.add_collection(PatchCollection(
        [Circle((x, y), r_s) for x, y in zip(xs, ys)],
        facecolors=[col_sc if sc else _CICC_COLORS["strand_cu"] for sc in is_sc],
        edgecolors="none", alpha=0.9, zorder=4))

    # ---- Dimension lines ----------------------------------------------------
    y_dim = -h_j / 2 - 3.0
    ax.annotate("", xy=(w_j / 2, y_dim), xytext=(-w_j / 2, y_dim),
                arrowprops=dict(arrowstyle="<->", color="dimgray", lw=1.0))
    ax.text(0, y_dim - 1.5, f"{w_j:.1f} mm",
            ha="center", va="top", fontsize=8, color="dimgray")
    x_dim = -w_j / 2 - 3.0
    ax.annotate("", xy=(x_dim, h_j / 2), xytext=(x_dim, -h_j / 2),
                arrowprops=dict(arrowstyle="<->", color="dimgray", lw=1.0))
    ax.text(x_dim - 2.5, 0, f"{h_j:.1f} mm",
            ha="right", va="center", fontsize=8, color="dimgray", rotation=90)

    # ---- Legend (color key only) ---------------------------------------------
    sc_label = f"SC ({sc_type})" if sc_type else "SC"
    legend_lines = [
        (_CICC_COLORS["jacket_steel"],   "Steel"),
        (_CICC_COLORS["insulation"],     "Insulation"),
        (col_sc,                         sc_label),
        (_CICC_COLORS["strand_cu"],      "Cu"),
        (_CICC_COLORS["he_channel"],     "He pipe"),
        (_CICC_COLORS["void_he"],        "He void"),
    ]
    handles = [Patch(fc=c, ec="k", lw=0.5, label=l) for c, l in legend_lines]
    ax.legend(handles=handles, loc="upper right", fontsize=7,
              framealpha=0.92, edgecolor="gray")

    lim = max(w_j, h_j) / 2 * 1.35
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim * 1.10, lim)
    ax.set_xlabel("x  [mm]", fontsize=10)
    ax.set_ylabel("y  [mm]", fontsize=10)

    # Retrieve void fraction for display
    f_void_val = conductor.get("f_void", 1.0 - f_He_pipe - f_SC - f_Cu)

    ax.set_title(
        f"{conductor['name']}  —  CICC equivalent model"
        + (f"  ({sc_type})" if sc_type else "") +
        f"\nSteel {f_steel*100:.0f}% of the conductor.   Cable space: SC {f_SC*100:.1f}%, "
        f"Cu {f_Cu*100:.1f}%, He pipe {f_He_pipe*100:.1f}%, He void {f_void_val*100:.1f}%",
        fontsize=9, fontweight="bold",
    )
    ax.grid(False)

    if standalone:
        fname = "cicc_" + conductor["name"].lower().replace(" ", "_").replace("(", "").replace(")", "")
        _save_or_show(fig, save_dir, fname)

# =============================================================================
# Stand-alone execution — smoke test
# =============================================================================


# =============================================================================
# 7. TF coil number - ripple and port-access constraints
# =============================================================================

# D0FUS-consistent palette (matches the hex codes used elsewhere in this file)
_RIP_C_PLASMA = "#f4a582"   # plasma fill
_RIP_C_COIL   = "#2166ac"   # TF coil footprint
_RIP_C_ACCESS = "#4dac26"   # maintenance / heating access sector


def plot_tf_ripple(
    R0: float = 6.2,
    a: float = 2.0,
    b: float = 1.2,
    ripple_adm: float = 0.01,
    L_min: float = 3.6,
    grid: int = 460,
    save_dir: str | None = None,
) -> None:
    """
    Top-view map of the toroidal field magnitude produced by the discrete TF
    coils, illustrating the field ripple.

    The coil number, ripple and outboard standoff (N_coil, ripple, Delta_ext)
    are taken from the package routine ``Number_TF_coils`` so the figure stays
    consistent with the D0FUS sizing.  Each coil is modelled as a pair of
    infinite straight filaments (inner leg at R0 - a - b carrying +I, outer leg
    at R0 + a + b + Delta_ext carrying -I, at the same toroidal angle); the field
    magnitude |B| is evaluated on a Cartesian grid in the toroidal mid-plane.
    The prefactor mu0*I/(2*pi) is dropped, so |B| is in arbitrary units.  The
    iso-|B| contours scallop near the coils: that scalloping is the ripple.

    Parameters
    ----------
    R0, a    : float   Major and minor radius [m].
    b        : float   Aggregated inboard build (FW + blanket + shield + gaps) [m].
    ripple_adm : float Admissible ripple fraction (default 1 %).
    L_min    : float   Minimum toroidal access per coil [m] (default 3.6 m, the
                       ITER-reproducing value; the manuscript also uses 3.0 m).
    grid     : int     Number of grid points per axis for the field map.
    save_dir : str or None

    References
    ----------
    Wesson, Tokamaks, 4th ed., p.169 - ripple model.
    Goldston & Rutherford, Introduction to Plasma Physics, IOP (1995), ch.14.
    """
    n_coil, ripple_sel, Delta_ext = Number_TF_coils(R0, a, b, ripple_adm, L_min)
    R_in   = R0 - a - b
    R_out  = R0 + a + b + Delta_ext
    theta  = 2.0 * np.pi * np.arange(n_coil) / n_coil

    # filament positions (inner + outer legs) and signed currents
    fx = np.concatenate([R_in * np.cos(theta),  R_out * np.cos(theta)])
    fy = np.concatenate([R_in * np.sin(theta),  R_out * np.sin(theta)])
    cur = np.concatenate([np.ones(n_coil),      -np.ones(n_coil)])

    # |B| on a Cartesian grid (loop over filaments to limit memory)
    L = R_out + 0.7
    gx = np.linspace(-L, L, grid)
    X, Y = np.meshgrid(gx, gx)
    Bx = np.zeros_like(X)
    By = np.zeros_like(X)
    dmin = np.full(X.shape, np.inf)
    for xi, yi, ci in zip(fx, fy, cur):
        dx = X - xi
        dy = Y - yi
        d2 = dx * dx + dy * dy
        Bx += ci * (-dy) / d2
        By += ci * (dx) / d2
        dmin = np.minimum(dmin, np.sqrt(d2))
    rr = np.sqrt(X ** 2 + Y ** 2)
    Bmag = np.sqrt(Bx ** 2 + By ** 2)
    # cap the colour scale to the plasma-region field, then hide near-wire
    # spikes and the central column for legibility
    vmax = np.percentile(Bmag[(rr > R0 - a) & (rr < R0 + a) & (dmin > 0.22)], 99)
    Bmag = np.ma.array(Bmag, mask=(dmin < 0.22) | (rr < R0 - a))

    th = np.linspace(0, 2 * np.pi, 400)
    fig, ax = plt.subplots(figsize=(6.4, 5.9))
    ax.set_aspect("equal")
    pcm = ax.pcolormesh(X, Y, Bmag, shading="auto", cmap="magma", vmin=0, vmax=vmax)
    ax.contour(X, Y, Bmag, levels=np.linspace(0.35 * vmax, vmax, 7),
               colors="white", linewidths=0.45, alpha=0.55)
    ax.add_patch(mpatches.Circle((0, 0), R0 - a, facecolor="0.75",
                                 edgecolor="0.5", lw=0.8, zorder=4))
    ax.text(0, 0, "central\ncolumn", ha="center", va="center", fontsize=8,
            color="0.25", zorder=5)
    ax.plot((R0 + a) * np.cos(th), (R0 + a) * np.sin(th), color="cyan",
            lw=1.3, ls="--", alpha=0.9, zorder=4)
    ax.plot(R_out * np.cos(th), R_out * np.sin(th), color="white", lw=0.7,
            ls=":", alpha=0.5, zorder=4)
    ax.plot(R_out * np.cos(theta), R_out * np.sin(theta), "o", color="white",
            ms=5, mec="k", mew=0.5, zorder=5)
    ax.text(0, (R0 + a) + 0.15, "plasma edge", color="cyan", fontsize=8,
            ha="center", va="bottom", zorder=6)
    ax.text(-L + 0.3, L - 0.5,
            rf"$\delta_\mathrm{{ripple}} = {ripple_sel * 100:.2f}\,\%$",
            color="white", fontsize=11, va="top")
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    ax.set_xlabel("x [m]", fontsize=12)
    ax.set_ylabel("y [m]", fontsize=12)
    ax.set_title(rf"Toroidal field magnitude, top view ($N_\mathrm{{coil}} = {n_coil}$)",
                 fontsize=11)
    fig.colorbar(pcm, ax=ax, shrink=0.85, label=r"$|B|$ (arb. units)")
    plt.tight_layout()
    _save_or_show(fig, save_dir, "tf_ripple")


def plot_port_access(
    R0: float = 6.2,
    a: float = 2.0,
    b: float = 1.2,
    ripple_adm: float = 0.01,
    L_min: float = 3.6,
    save_dir: str | None = None,
) -> None:
    """
    Clean top view of the tokamak showing the TF coils and the angular sectors
    left free between them for maintenance and heating access.

    The coil number and outboard standoff come from ``Number_TF_coils`` (same
    call as plot_tf_ripple), so the layout matches the D0FUS sizing.

    Parameters
    ----------
    R0, a, b   : float   Plasma geometry and aggregated inboard build [m].
    ripple_adm : float   Admissible ripple fraction (for the N_coil selection).
    L_min      : float   Minimum toroidal pitch per coil for maintenance [m].
    save_dir   : str or None
    """
    n_coil, ripple_sel, Delta_ext = Number_TF_coils(R0, a, b, ripple_adm, L_min)
    R_out = R0 + a + b + Delta_ext
    theta_deg = np.degrees(2.0 * np.pi * np.arange(n_coil) / n_coil)
    pitch = 360.0 / n_coil
    coil_hw = 0.30 * pitch                         # illustrative coil half-width
    band = (R_out + 0.6) - (R0 + a)

    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    ax.set_aspect("equal")

    # plasma annulus + central column
    ax.add_patch(mpatches.Wedge((0, 0), R0 + a, 0, 360, width=2 * a,
                                facecolor=_RIP_C_PLASMA, alpha=0.45, lw=0, zorder=1))
    ax.add_patch(mpatches.Circle((0, 0), R0 - a, facecolor="0.85",
                                 edgecolor="0.6", lw=0.8, zorder=2))
    ax.text(0, 0, "central\ncolumn", ha="center", va="center", fontsize=8.5,
            color="0.3", zorder=3)
    ax.text(0, -R0, "plasma", ha="center", va="center", fontsize=9,
            color="#9c4a2f", zorder=3,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))

    # access corridors (gaps) and coil footprints
    for t in theta_deg:
        ax.add_patch(mpatches.Wedge((0, 0), R_out + 0.6, t + coil_hw,
                                    t + pitch - coil_hw, width=band,
                                    facecolor=_RIP_C_ACCESS, alpha=0.16, lw=0,
                                    zorder=2))
        ax.add_patch(mpatches.Wedge((0, 0), R_out + 0.6, t - coil_hw,
                                    t + coil_hw, width=1.7,
                                    facecolor=_RIP_C_COIL, edgecolor="none",
                                    alpha=0.95, zorder=3))

    # single neutral label on one access sector
    tlab = theta_deg[0] + pitch / 2
    r_lab = R0 + a + 0.9
    ax.annotate("maintenance /\nheating access",
                xy=(r_lab * np.cos(np.radians(tlab)), r_lab * np.sin(np.radians(tlab))),
                xytext=(1.12 * R_out, 1.02 * R_out), fontsize=9, color="#2f6b16",
                ha="left", arrowprops=dict(arrowstyle="->", color="#2f6b16", lw=1.0))

    ax.plot([], [], color=_RIP_C_COIL, lw=6, label=rf"TF coils ($N = {n_coil}$)")
    ax.plot([], [], color=_RIP_C_ACCESS, lw=6, alpha=0.4, label="access sectors")
    lim = R_out + 1.6
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("x [m]", fontsize=12)
    ax.set_ylabel("y [m]", fontsize=12)
    ax.set_title(rf"TF coils and maintenance access, top view ($N_\mathrm{{coil}} = {n_coil}$)",
                 fontsize=11)
    ax.legend(fontsize=9, loc="upper left")
    plt.tight_layout()
    _save_or_show(fig, save_dir, "port_access")


def demo_run_dict():
    """ITER Q=10 reference run-dict used by the stand-alone figure demo."""

    # ITER Q=10 reference case — Shimada et al., Nucl. Fusion 47 (2007) S1
    ITER_RUN = {
        # Plasma geometry
        "R0":               6.2,
        "a":                2.0,
        "Plasma_geometry": "refined",
        "kappa_edge":       1.85,
        "delta_edge":       0.33,
        "Vprime_data":      None,
        # On-axis field and current
        "B0":          5.3,
        "B_max":       11.8,
        "Ip":          15.0,
        # Kinetics
        "nbar":        1.01,
        "Tbar":        8.9,
        "nu_n":        0.5,
        "nu_T":        1.0,
        "rho_ped":     0.94,
        "n_ped_frac":  0.80,
        "T_ped_frac":  0.35,
        # MHD
        "q95":         3.0,
        "Z_eff":       1.7,
        # Power balance
        "P_fus":       500.0,
        "P_aux":       50.0,
        "Q":           10.0,
        # Impurities
        "impurities":  {"W": 5e-5, "Ne": 3e-3},
        # Radial build
        #   c_TF includes full inboard leg (WP + structural case)
        #   MHI/QST: ITER TF coil ≈ 16.5 m high (with casing), 9 m wide, 300 t
        "b":           1.42,
        "c_TF":        0.87,
        "c_WP":        0.36,
        "c_nose":      0.20,
        "c_CS":        0.70,
        "N_TF":        18,
        "Gap":         0.02,
        # Refined two-point divertor solution (representative ITER values), so
        # plot_divertor_two_point renders in the stand-alone smoke test.
        "divertor": {
            "lambda_q": 9.12e-4, "q_pol_omp": 1503.05, "pitch_B_over_Bpol": 4.835,
            "f_outer_target": 0.65, "q_par_u": 7266.72, "T_eu": 343.66, "T_et": 343.66,
            "n_et": np.nan, "Gamma_et": np.nan, "q_dep_t": np.nan,
            "f_pwr_loss_req": 0.9842, "regime": "sheath-limited", "detached": False,
            "sputtering_safe": False, "n_sep": 2.052e19, "f_cooling": 0.0, "f_mom": 0.0,
            "theta_deg": 2.5, "q_dep_limit": 5.0, "q_par0_attached": 7266.72,
        },
        # Techno-economic breakdown (representative ITER Sheffield values, M EUR
        # 2025), so plot_cost_breakdown renders in the stand-alone smoke test.
        "cost_breakdown": {
            "COE": 2395.68, "C_invest": 22301.80,
            "currency": "M EUR (2025)", "coe_unit": "EUR/MWh",
            "capex": {"TF + CS coils": 4002.90, "Breeding blanket": 1951.65,
                      "Shield + gaps": 1476.53, "Divertor targets": 12.27,
                      "Heat transfer system": 101.20, "Balance of plant": 450.60,
                      "Aux. heating": 378.05, "Buildings & other": 2253.02,
                      "Indirect, interest, contingency": 11675.58},
            "opex": {"O&M": 43.05, "Fuel / consumables": 180.19,
                     "Waste disposal": 3.2},
            "coe_waste": 6.52,
        },
    }

    return ITER_RUN


# =============================================================================
# FIGURE REGISTRY & STAND-ALONE CATALOGUE
# =============================================================================

def build_figure_registry():
    """
    Auto-populated catalogue of every figure function in this module.

    A figure function is any module-level callable named plot_* or fig_*.
    The one-line description is the first line of its docstring. The
    category is inferred from the first positional argument, following the
    module conventions:
      run dict        -> 'run'          (rendered by plot_all on a run dict)
      results         -> 'uncertainty'  (Monte-Carlo robustness figures)
      scan_results    -> 'scan'
      anything else   -> 'standalone'   (parametric / verification figures
                                         taking explicit physics arguments)

    Returns
    -------
    dict : name -> dict(func, description, category, signature)
    """
    import inspect as _inspect
    registry = {}
    for name, obj in sorted(globals().items()):
        if not callable(obj) or not (name.startswith('plot_')
                                     or name.startswith('fig_')):
            continue
        try:
            sig = _inspect.signature(obj)
            params = list(sig.parameters)
        except (TypeError, ValueError):
            sig, params = None, []
        doc = (_inspect.getdoc(obj) or '').strip().split('\n')
        desc = doc[0] if doc and doc[0] else '(no description)'
        first = params[0] if params else ''
        if name == 'plot_all':
            cat = 'meta'
        elif first == 'run':
            cat = 'run'
        elif first in ('results', 'names'):
            cat = 'uncertainty'
        elif first == 'scan_results' or 'scan' in name:
            cat = 'scan'
        else:
            cat = 'standalone'
        registry[name] = dict(func=obj, description=desc, category=cat,
                              signature=str(sig) if sig else '(?)')
    return registry


_CATEGORY_ORDER = ('meta', 'run', 'standalone', 'scan', 'uncertainty')
_CATEGORY_LABEL = {
    'meta':        'META — full catalogue renderer',
    'run':         'RUN-DICT FIGURES — rendered from a D0FUS run dict',
    'standalone':  'STANDALONE FIGURES — parametric / verification '
                   '(explicit physics arguments)',
    'scan':        'SCAN FIGURES — rendered from scan-mode outputs',
    'uncertainty': 'UNCERTAINTY FIGURES — rendered from UQ outputs',
}


def print_figure_catalog(registry=None):
    """Print the grouped figure catalogue (name + one-line description)."""
    registry = registry or build_figure_registry()
    width = max(len(n) for n in registry)
    print("=" * 78)
    print(f"D0FUS figure catalogue — {len(registry)} functions")
    print("=" * 78)
    for cat in _CATEGORY_ORDER:
        entries = {n: e for n, e in registry.items() if e['category'] == cat}
        if not entries:
            continue
        print(f"\n── {_CATEGORY_LABEL[cat]}")
        for name, e in entries.items():
            print(f"  {name:<{width}}  {e['description']}")
    print("\nUsage: --list (catalogue only) | --only name1,name2 | --save-dir DIR")
    print("=" * 78)


def _smoke_test_all(save_dir, dpi=110):
    """Render every individual figure once, numbered, as a visual smoke test.

    Iterates the auto-populated figure registry (so any new plot_* / fig_*
    function is picked up automatically) and renders each individual 'run' and
    'standalone' figure to ``save_dir`` with a zero-padded numeric prefix
    (01_, 02_, ...), so the whole catalogue can be browsed in order. Run-dict
    figures use the ITER demo dict; standalone figures use their default
    arguments; the CICC conductor figure is rendered for both TF and CS by
    building the conductor from the demo run. The composite renderers
    (plot_all, plot_run) are skipped because they would duplicate the
    individual figures and clash with the numbering. Figures that need scan or
    uncertainty datasets are listed and skipped. Each figure is wrapped so one
    failure never aborts the sweep.

    Parameters
    ----------
    save_dir : str   Output directory (created if missing).
    dpi      : int   Resolution hint for figures that do not set their own.
    """
    import re as _re

    registry = build_figure_registry()
    run = demo_run_dict()
    os.makedirs(save_dir, exist_ok=True)
    _COMPOSITE = {"plot_all", "plot_run"}

    renderable, deferred = [], []
    for name in sorted(registry):
        if name in _COMPOSITE:
            continue
        cat = registry[name]["category"]
        if cat == "meta":
            continue
        (renderable if cat in ("run", "standalone") else deferred).append(name)

    total = len(renderable) + len(deferred)
    n_ok = n_skip = n_fail = 0
    idx = 0

    def _new_pngs(before):
        after = {f for f in os.listdir(save_dir) if f.endswith(".png")}
        return [f for f in (after - before) if not _re.match(r"^\d{2,3}_", f)]

    print(f"D0FUS_figures — numbered smoke test ({total} figures) -> {save_dir}")
    for name in renderable:
        idx += 1
        tag = f"{idx:02d}"
        e = registry[name]
        before = {f for f in os.listdir(save_dir) if f.endswith(".png")}
        try:
            if name == "plot_CICC_cross_section":
                for _coil in ("TF", "CS"):
                    e["func"](build_conductor_from_run(run, coil=_coil), save_dir=save_dir)
            elif e["category"] == "run":
                e["func"](run, save_dir=save_dir)
            else:
                try:
                    e["func"](save_dir=save_dir)
                except TypeError:
                    try:
                        e["func"]()
                    except TypeError:
                        print(f"  [{tag}/{total}] {name}  (skipped: needs explicit arguments)")
                        n_skip += 1
                        continue
            new = _new_pngs(before)
            for f in new:
                os.rename(os.path.join(save_dir, f), os.path.join(save_dir, f"{tag}_{f}"))
            if new:
                extra = f"  (+{len(new) - 1} more)" if len(new) > 1 else ""
                print(f"  [{tag}/{total}] {name}  ->  {tag}_{sorted(new)[0]}{extra}")
                n_ok += 1
            else:
                print(f"  [{tag}/{total}] {name}  (no PNG produced)")
                n_skip += 1
        except Exception as ex:
            print(f"  [{tag}/{total}] FAILED {name}: {type(ex).__name__}: {ex}")
            n_fail += 1

    for name in deferred:
        idx += 1
        cat = registry[name]["category"]
        print(f"  [{idx:02d}/{total}] {name}  (skipped: {cat} figure, needs {cat} outputs)")
        n_skip += 1

    print(f"\nSmoke test complete: {n_ok} rendered, {n_skip} skipped, "
          f"{n_fail} failed (of {total}).")
    print(f"Numbered PNGs written to: {save_dir}")
    return n_fail


def _standalone_main():
    parser = argparse.ArgumentParser(
        description="D0FUS_figures.py — stand-alone figure catalogue.\n"
                    "Prints the catalogue, then by default renders a numbered "
                    "smoke test of every figure (one PNG per figure, prefixed "
                    "01_, 02_, ...) so the whole catalogue can be browsed in "
                    "order. Use --save-dir to choose the output folder.")
    parser.add_argument("--save-dir", default=None,
                        help="Directory to save PNG figures "
                             "(suppresses interactive display)")
    parser.add_argument("--list", action="store_true",
                        help="Print the figure catalogue and exit")
    parser.add_argument("--only", default=None,
                        help="Comma-separated figure names to render "
                             "(run-dict figures use the ITER demo dict; "
                             "standalone figures need all-default arguments)")
    args = parser.parse_args()

    registry = build_figure_registry()
    print_figure_catalog(registry)
    if args.list:
        return

    _out = args.save_dir
    if _out is not None:
        os.makedirs(_out, exist_ok=True)

    if args.only:
        wanted = [w.strip() for w in args.only.split(',') if w.strip()]
        run = demo_run_dict()
        for name in wanted:
            if name not in registry:
                print(f"  [skip] unknown figure '{name}' (see catalogue above)")
                continue
            e = registry[name]
            print(f"  rendering {name} ...")
            try:
                if e['category'] in ('run', 'meta'):
                    e['func'](run, save_dir=_out)
                else:
                    # Standalone figures: only callable here when every
                    # physics argument has a default; pass save_dir when the
                    # signature accepts it, otherwise call bare.
                    try:
                        e['func'](save_dir=_out)
                    except TypeError:
                        e['func']()
            except TypeError:
                print(f"  [skip] {name} requires explicit arguments: "
                      f"{name}{e['signature']} — call it from Python or "
                      f"through its execution mode.")
        return

    # Default action: numbered smoke test of the whole figure catalogue,
    # so every figure can be visualised at a glance. Saved (numbered) to
    # --save-dir if given, otherwise to ./D0FUS_figures_catalog/.
    target = _out if _out is not None else os.path.join(os.getcwd(), "D0FUS_figures_catalog")
    _smoke_test_all(target)

# =============================================================================
# UNCERTAINTY-MODE FIGURES
# Appended to support the D0FUS UNCERTAINTY (Monte-Carlo) execution mode.
# =============================================================================
"""
D0FUS_uncertainty_figures.py -- decision-oriented plots for the uncertainty study.

Restyled for the thesis: one restrained, colourblind-safe palette (checked
status + categorical + single-blue slots), recessive axes, and a per-figure
style applied through a context manager so it never leaks into the module's
other (RUN/SCAN/GENETIC) figures. Each figure carries a one-line plain-language
reading note so it stands on its own:

  - fig_robustness : single 100% decomposition bar of the whole Monte-Carlo.
    Green/aqua/blue are the feasible family (as designed / after Tbar retuning /
    on a shorter pulse), warm+violet shares are the binding limit, grey is
    'no solution'. The verdict is over the CONVERGED samples.
  - fig_margins : headroom to each plasma limit (P5-P95 range + P50 dot), the
    colour tracking the status of the P5 tail.
  - scan_feasibility + fig_scan : one-parameter feasibility scans with a single
    'safe zone' band (>= 85%), the design value marked.
  - fig_inputs : distribution of every uncertain input, grouped into thematic
    families on a uniform grid; each histogram carries its analytic marginal and
    the design value, and the model-form switches form a final categorical family.
  - fig_outputs : distribution of the main outputs over the converged samples,
    grouped into families, with the median marked.
"""
# (os, Counter, numpy, matplotlib, pyplot and Patch are all exported by
#  D0FUS_import.py through the wildcard import at the top of this module.)

import functools
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

# --- checked, colourblind-safe palette (status + categorical + one blue) ------
_INK, _INK2, _MUTED = "#1a1a19", "#52514e", "#8a8880"
_GRIDC, _SURF = "#e4e3dd", "#ffffff"
_GOOD, _AQUA, _BLUE, _BLUE_L = "#0ca30c", "#1baf7a", "#2a78d6", "#86b6ef"
_WARN, _SERIOUS, _CRIT, _NOSOL = "#fab219", "#ec835a", "#d03b3b", "#bcb9ae"
# backward-compatible aliases (the traffic-light helper below uses these)
_GREEN, _AMBER, _RED = _GOOD, _WARN, _CRIT

# per-limit binding causes: warm + violet, deliberately distinct from the
# blue/green/aqua "feasible" family and the grey "no solution".
_CAUSE_COL = {"kink": "#d03b3b", "greenwald": "#eb6834",
              "troyon": "#eda100", "build": "#4a3aa7"}
_CAUSE_LAB = {"kink": "kink (q95)", "greenwald": "Greenwald",
              "troyon": "Troyon", "build": "radial build"}

# nice axis names for the scan
_NICE = {'P_fus': r'fusion power  $P_{fus}$', 'R0': r'major radius  $R_0$',
         'a': r'minor radius  $a$', 'Tbar': r'temperature  $\langle T \rangle$'}
_UNIT = {'P_fus': '[MW]', 'R0': '[m]', 'a': '[m]', 'Tbar': '[keV]'}

# Shared thesis-quality style, applied per figure through a context manager so it
# never leaks into the RUN/SCAN/GENETIC figures rendered by the rest of the module.
_UQ_RC = {
    "figure.facecolor": _SURF, "axes.facecolor": _SURF, "savefig.facecolor": _SURF,
    "font.size": 11, "font.family": "DejaVu Sans",
    "axes.edgecolor": _MUTED, "axes.linewidth": 0.9, "axes.labelcolor": _INK2,
    "text.color": _INK, "xtick.color": _MUTED, "ytick.color": _MUTED,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.titlesize": 11, "axes.titleweight": "regular",
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": _GRIDC, "grid.linewidth": 0.8,
}


def _uq_style(fn):
    """Run a figure builder under the uncertainty style, restoring rcParams after."""
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        with plt.rc_context(_UQ_RC):
            return fn(*args, **kwargs)
    return _wrapped


def _lab_col(hexcol):
    """Readable label colour on a filled segment (single luminance rule)."""
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(hexcol)
    return _INK if (0.299 * r + 0.587 * g + 0.114 * b) > 0.6 else "white"


def _save(fig, save_dir, fname):
    """
    Save fig to save_dir/fname.png and close it, so that a study does not
    accumulate open figures. Without save_dir the figure stays open and is
    returned for interactive use.
    """
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, f"{fname}.png"), dpi=150, bbox_inches='tight')
        plt.close(fig)
    return fig


def _zone_color(p):
    return _GREEN if p >= 85 else (_AMBER if p >= 60 else _RED)


# =============================================================================
# Figure 1 -- robustness verdict (three-family decomposition bar)
# =============================================================================
@_uq_style
def fig_robustness(results, save_dir=None):
    """Decompose the Monte-Carlo into three colour families.

      FEASIBLE (green)          : feasible as designed / after operator Tbar
                                  retuning.
      PLASMA STABILITY (warm)   : the kink, Greenwald and Troyon walls, a hard
                                  physics boundary that no engineering relief
                                  removes.
      RADIAL BUILD (cool)       : the radial build (TF and/or CS) does not close
                                  as designed; shaded light to dark by the CS
                                  inductive-flux reduction needed to close it
                                  (25 / 50 / 75%, obtainable via H&CD ramp assist
                                  and/or a shorter pulse), and finally a hard wall
                                  that never closes, which also collects the
                                  non-flux-relievable failures such as a TF that
                                  cannot be built (e.g. under a peak-field scan).

    A grey tail collects draws with no plasma operating point at all (radiation
    exceeding the heating power). The verdict is stated over the whole sample.
    """
    _STAB_COL = {'kink': '#b3261e', 'greenwald': '#e0662f', 'troyon': '#f4b13c'}
    _STAB_LAB = {'kink': 'kink (q95)', 'greenwald': 'Greenwald', 'troyon': 'Troyon'}
    _BUILD_COL = {'f25': '#bcd7f6', 'f50': '#6da7ec', 'f75': '#2a78d6',
                  'wall': '#2b1d5e'}
    _BUILD_LAB = {'f25': 'radial build, 25% flux relief',
                  'f50': 'radial build, 50% flux relief',
                  'f75': 'radial build, 75% flux relief',
                  'wall': 'no radial-build closure'}
    _NOSOL_COL = {'no_operating_point': '#bcb9ae', 'crash': '#7d7059'}
    _NOSOL_LAB = {'no_operating_point': 'no operating point', 'crash': 'solver crash'}

    def _cat(r):
        c = r.get('category')
        if c:
            return c
        if r.get('feasible'):
            return 'feasible'
        if r.get('binding') == 'build' or r.get('failure') == 'no_closure':
            return 'radial_build'
        if r.get('failure') == 'no_operating_point':
            return 'no_operating_point'
        if r.get('failure') == 'crash':
            return 'crash'
        return 'stability'

    def _build_bucket(r):
        if not r.get('build_relieved'):
            return 'wall'
        fc = r.get('flux_cut', 0.0)
        if fc <= 0.25 + 1e-9:
            return 'f25'
        if fc <= 0.5 + 1e-9:
            return 'f50'
        return 'f75'

    all_rows = [r for k in results for r in results[k]]
    n = max(len(all_rows), 1)
    feas_design = feas_ret = 0
    stab, build, nosol = Counter(), Counter(), Counter()
    for r in all_rows:
        c = _cat(r)
        if c == 'feasible':
            if r.get('feasible_as_designed', True):
                feas_design += 1
            else:
                feas_ret += 1
        elif c == 'stability':
            stab[r.get('binding', 'kink')] += 1
        elif c == 'radial_build':
            build[_build_bucket(r)] += 1
        elif c == 'crash':
            nosol['crash'] += 1
        else:
            nosol['no_operating_point'] += 1

    seg = []
    if feas_design:
        seg.append(('feasible as designed', feas_design, _GOOD))
    if feas_ret:
        seg.append(('feasible after retuning', feas_ret, _AQUA))
    for k in ('kink', 'greenwald', 'troyon'):
        if stab.get(k):
            seg.append((_STAB_LAB[k], stab[k], _STAB_COL[k]))
    for k in ('f25', 'f50', 'f75', 'wall'):
        if build.get(k):
            seg.append((_BUILD_LAB[k], build[k], _BUILD_COL[k]))
    for k in ('no_operating_point', 'crash'):
        if nosol.get(k):
            seg.append((_NOSOL_LAB[k], nosol[k], _NOSOL_COL[k]))

    n_feas = feas_design + feas_ret
    n_stab, n_build, n_nos = sum(stab.values()), sum(build.values()), sum(nosol.values())
    p_feas = 100.0 * n_feas / n
    verdict = ("largely feasible" if p_feas >= 85 else
               "marginal" if p_feas >= 60 else "at risk")
    from D0FUS_EXE.D0FUS_uncertainty import wilson_interval
    ci_lo, ci_hi = wilson_interval(n_feas, len(all_rows))

    fig, ax = plt.subplots(figsize=(11.0, 2.7))
    left = 0.0
    for label, count, col in seg:
        w = 100.0 * count / n
        ax.barh(0, w, left=left, color=col, height=0.62, edgecolor=_SURF, linewidth=2)
        if w >= 4:
            ax.text(left + w / 2, 0, f"{w:.0f}%", ha="center", va="center",
                    fontsize=11, fontweight="bold", color=_lab_col(col))
        left += w
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([])
    ax.set_xlabel("share of Monte-Carlo samples  [%]", fontsize=10)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(_MUTED)
    ax.set_title(f"Design robustness: {p_feas:.0f}% feasible  "
                 f"(95% CI {100 * ci_lo:.0f}-{100 * ci_hi:.0f}%, {verdict}, N={n})",
                 fontsize=12.5, fontweight="bold", color=_INK, loc="left", pad=10)
    ax.legend(handles=[Patch(facecolor=c, edgecolor="none", label=l) for l, _, c in seg],
              fontsize=8.5, ncol=min(5, len(seg)), loc="upper center",
              bbox_to_anchor=(0.5, -0.42), frameon=False, handlelength=1.1,
              columnspacing=1.3)
    return _save(fig, save_dir, "uq_robustness")


# =============================================================================
# Figure 2 -- headroom to each limit (margin spread)
# =============================================================================
@_uq_style
def fig_margins(results, save_dir=None):
    """P5-P95 range with a P50 dot for the normalised headroom to each limit.
    0 = at the limit; further right = safer. Colour = status of the P5 tail."""
    rows = [r for k in results for r in results[k] if r.get("converged")]
    margins = {
        "Greenwald":  [r.get("gw_margin", np.nan) for r in rows],
        "Troyon":     [r.get("troyon_margin", np.nan) for r in rows],
        "Kink (q95)": [r.get("kink_margin", np.nan) for r in rows],
    }
    ynames = [k for k in margins
              if np.isfinite(np.asarray(margins[k], float)).any()]
    y = np.arange(len(ynames))[::-1]

    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    ax.axvspan(0, 10, color=_GOOD, alpha=0.05, zorder=0)
    xmax = 0.3
    for yi, name in zip(y, ynames):
        a = np.array([v for v in margins[name] if np.isfinite(v)])
        if a.size == 0:
            continue
        p5, p50, p95 = np.percentile(a, [5, 50, 95])
        xmax = max(xmax, p95)
        col = _CRIT if p5 < 0 else (_WARN if p5 < 0.05 else _GOOD)
        ax.plot([p5, p95], [yi, yi], color=col, lw=7, alpha=0.5,
                solid_capstyle="round", zorder=2)
        ax.plot(p50, yi, "o", color=col, ms=10, zorder=3,
                markeredgecolor=_SURF, markeredgewidth=1.4)
        ax.text(p95 + 0.012, yi, f"P50 {p50:+.2f}", va="center",
                fontsize=9, color=_INK2)
    ax.axvline(0, color=_INK, lw=1.3, zorder=1)
    ax.text(0, len(ynames) - 0.4, "the limit", fontsize=8.5, color=_INK,
            ha="center", va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels(ynames, fontsize=11, color=_INK)
    ax.set_ylim(-0.6, len(ynames) - 0.15)
    ax.set_xlim(min(-0.05, ax.get_xlim()[0]), xmax + 0.09)
    ax.set_xlabel("headroom to the limit   (0 = at the limit, right = safer)",
                  fontsize=10)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.tick_params(left=False)
    ax.set_title("Headroom to each plasma limit under uncertainty",
                 fontsize=12, fontweight="bold", color=_INK, loc="left", pad=10)
    ax.legend(handles=[Patch(facecolor=_GOOD, edgecolor="none", label="comfortable"),
                       Patch(facecolor=_WARN, edgecolor="none", label="tight"),
                       Patch(facecolor=_CRIT, edgecolor="none", label="can reach the limit")],
              fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22),
              frameon=False, handlelength=1.1)
    return _save(fig, save_dir, "uq_margins")


# =============================================================================
# scan_feasibility -- Monte-Carlo feasibility sweep feeding fig_scan
# =============================================================================
def scan_feasibility(uq_file, scan_specs, n_samples=200, n_jobs=-1, combo=None,
                     seed=0, verbose=10):
    """
    Sweep each design parameter and run a Monte-Carlo over all the other uncertain
    inputs at every value. A common LHS sample is reused across a parameter's scan
    points (common random numbers) so the curve is smooth. The whole scan is
    evaluated in ONE parallel pass over all (parameter, point, sample) tasks,
    which avoids opening a separate worker pool at every scan point.

    The share is AS DESIGNED: no Tbar retuning and no CS flux relief (the
    Tbar panel scans the operating temperature itself). The model-form
    envelopes are cycled over the samples (sample i takes combination
    i mod n_combos), so that the share estimates the same mixture of models
    as the main study at no extra cost. A fixed `combo` overrides the cycling.

    scan_specs : {param: (lo, hi, n_points)}
    Returns    : {param: (x_values, P_feasible[%], design_value, n_samples)}
    """
    from dataclasses import asdict
    from D0FUS_EXE import D0FUS_uncertainty as UQ

    base, spec, envelope, controls = UQ.parse_uq_file(uq_file)
    base_dict = asdict(base)
    combos = [combo] if combo else UQ.model_combos(envelope)

    grids, tasks = {}, []
    for p, (lo, hi, npts) in scan_specs.items():
        reduced = {k: v for k, v in spec.items() if k != p}    # exclude scanned input
        names = list(reduced.keys())
        _, X = UQ.sample_lhs(reduced, n_samples, seed=seed)
        xs = np.unique(np.concatenate([np.linspace(lo, hi, npts),
                                       [float(getattr(base, p))]]))   # design value on grid
        grids[p] = (xs, float(getattr(base, p)))
        for x in xs:
            for i in range(n_samples):
                tasks.append((base_dict, names, X[i],
                              {**combos[i % len(combos)], p: x}))

    # Single tqdm bar in place of joblib's per-batch log lines. return_as
    # 'generator' keeps submission order so the per-parameter slicing below holds.
    _gen = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(UQ._uq_worker)(*t) for t in tasks)
    rows = list(tqdm(_gen, total=len(tasks), desc="Feasibility scan",
                     unit="run", disable=(verbose == 0)))

    out, idx = {}, 0
    for p, (xs, nom) in grids.items():
        pf = []
        for _ in xs:
            chunk = rows[idx:idx + n_samples]
            idx += n_samples
            (share, _, _), _ = UQ.feasible_share(chunk, 'as_designed')
            pf.append(share)                                    # over all samples
        out[p] = (xs, np.array(pf), nom, n_samples)
    return out


# =============================================================================
# Figure 3 -- one-parameter feasibility scan
# =============================================================================
@_uq_style
def fig_scan(scan_results, save_dir=None, reference=None):
    """Feasible fraction AS DESIGNED vs each design parameter, with its 95 %
    Wilson band. Single safe-zone reference (>= 85%) instead of a three-band
    traffic light; the design value is marked. `reference` = (share, lo, hi)
    [%] of the main study at the same level (as designed) is drawn at the
    design value for comparison."""
    from D0FUS_EXE.D0FUS_uncertainty import wilson_interval
    params = list(scan_results)
    ncols = 2
    nrows = int(np.ceil(len(params) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 3.4 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, p in zip(axes, params):
        xs, pf, nom, n_s = scan_results[p]
        ci = np.array([wilson_interval(int(round(v * n_s / 100.0)), n_s) for v in pf]) * 100
        ax.axhspan(85, 100, color=_GOOD, alpha=0.07, zorder=0)
        ax.axhline(85, color=_GOOD, lw=1.0, ls=(0, (4, 3)), alpha=0.7, zorder=1)
        ax.fill_between(xs, ci[:, 0], ci[:, 1], color=_BLUE, alpha=0.15, lw=0, zorder=2)
        ax.plot(xs, pf, "-", color=_BLUE, lw=2.2, zorder=3)
        ax.plot(xs, pf, "o", color=_BLUE, ms=4, zorder=4,
                markeredgecolor=_SURF, markeredgewidth=0.8)
        ax.axvline(nom, color=_MUTED, ls="--", lw=1.3, zorder=2)
        ax.annotate("design", xy=(nom, 8), fontsize=8, color=_INK2, ha="center",
                    rotation=90,
                    bbox=dict(boxstyle="round,pad=0.15", fc=_SURF, ec=_GRIDC, alpha=0.9))
        if reference is not None:
            r, r_lo, r_hi = reference
            ax.errorbar([nom], [r], yerr=[[r - r_lo], [r_hi - r]], fmt="D",
                        color=_INK, ms=5, capsize=3, lw=1.2, zorder=5)
        ax.set_xlabel(f"{_NICE.get(p, p)}  {_UNIT.get(p, '')}", fontsize=10)
        ax.set_ylim(0, 100)
        ax.set_xlim(xs.min(), xs.max())
        ax.grid(axis="y", alpha=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("feasible as designed  [%]", fontsize=10)
    if len(axes) > 2:
        axes[2].set_ylabel("feasible as designed  [%]", fontsize=10)
    for ax in axes[len(params):]:
        ax.axis("off")

    fig.suptitle("How feasibility responds to each design choice",
                 fontsize=13, fontweight="bold", color=_INK, x=0.5)
    note = ("as designed: no Tbar retuning, no CS flux relief;  band = 95% interval "
            f"({scan_results[params[0]][3]} samples per point);  "
            "shaded zone = >= 85% feasible;  dashed line = design value")
    if reference is not None:
        note += ";  diamond = main study"
    fig.text(0.5, 0.005, note, ha="center", fontsize=8.5, color=_MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    return _save(fig, save_dir, "uq_scan_feasibility")


# =============================================================================
# Figures 4 & 5 -- input and output distributions, grouped by family
# =============================================================================
# Plain-language labels for the uncertain inputs; the raw name is the fallback.
_IN_NICE = {
    "H": "confinement H", "C_Alpha": r"$C_\alpha$",
    "nu_n_manual": r"density peaking $\nu_n$", "nu_T_manual": r"temp. peaking $\nu_T$",
    "rho_ped": r"pedestal radius $\rho_{ped}$", "n_ped_frac": "pedestal density frac.",
    "T_ped_frac": "pedestal temp. frac.", "eta_WP_acad": "CD wall-plug eff.",
    "gamma_CD_acad": r"CD merit $\gamma_{CD}$", "Ce": r"flux coeff. $C_e$",
    "betaN_limit": r"$\beta_N$ limit", "q_limit": r"kink limit $q_{95}$",
    "Greenwald_limit": "Greenwald limit", "Supra_cost_factor": "SC cost factor",
    "discount_rate": "discount rate", "r_synch": "wall reflectivity",
    "rho_rad_core": "core/edge rad. split",
    "Scaling_Law": "confinement scaling", "Option_Kappa": "elongation model",
    "Bootstrap_choice": "bootstrap model",
}

_OUT_SPEC = [
    ("Q", r"fusion gain  $Q$", ""),
    ("P_elec", "net electric power", "[MW]"),
    ("COE", "cost of electricity", "[EUR/MWh]"),
    ("C_invest", r"capital cost", "[B EUR]"),
    ("beta_N", r"$\beta_N$", ""),
    ("f_bs", "bootstrap fraction", "[%]"),
    ("q95", r"$q_{95}$", ""),
    ("B0", r"$B_0$", "[T]"),
    ("B_CS", "peak CS field", "[T]"),
    ("P_sep", r"$P_{sep}$", "[MW]"),
    ("d_TF", "inboard TF build", "[m]"),
    ("d_CS", "CS thickness", "[m]"),
]

# Family groupings (mirror the [UNCERTAINTY] section structure of the deck).
_IN_FAMILIES = [
    ("Confinement", ["H"]),
    ("Profiles and pedestal",
     ["nu_n_manual", "nu_T_manual", "rho_ped", "n_ped_frac", "T_ped_frac"]),
    ("Helium and composition",
     ["C_Alpha", "f_imp_core[0]", "r_synch", "rho_rad_core"]),
    ("Stability limits", ["betaN_limit", "q_limit", "Greenwald_limit"]),
    ("Flux budget and current drive", ["Ce", "eta_WP_acad", "gamma_CD_acad"]),
    ("Techno-economics", ["Supra_cost_factor", "discount_rate"]),
]
_OUT_FAMILIES = [
    ("Plasma performance", ["Q", "beta_N", "f_bs", "q95"]),
    ("Power exhaust", ["P_sep", "P_elec"]),
    ("Magnets and radial build", ["B0", "B_CS", "d_TF", "d_CS"]),
    ("Techno-economics", ["COE", "C_invest"]),
]


def _trunc_pdf(dist, lo_x, hi_x):
    """Analytic PDF (x, y) for a parsed marginal tuple, for overlay. Returns
    (None, None) for families we do not draw a curve for."""
    try:
        from scipy import stats
    except Exception:
        return None, None
    fam = dist[0]
    xs = np.linspace(lo_x, hi_x, 200)
    if fam == "norm" and len(dist) == 5:              # ('norm', mu, sigma, lo, hi)
        mu, s, lo, hi = dist[1], dist[2], dist[3], dist[4]
        a, b = (lo - mu) / s, (hi - mu) / s
        return xs, stats.truncnorm.pdf(xs, a, b, loc=mu, scale=s)
    if fam == "unif":                                  # ('unif', lo, hi)
        lo, hi = dist[1], dist[2]
        y = np.where((xs >= lo) & (xs <= hi), 1.0 / max(hi - lo, 1e-9), 0.0)
        return xs, y
    return None, None


def _panel(ax, it):
    """Render one small-multiple panel (a histogram or a categorical switch)."""
    if it["kind"] == "switch":
        opts = it["opts"]
        xpos = np.arange(len(opts))
        ax.bar(xpos, np.full(len(opts), 1.0 / len(opts)), color=_BLUE_L,
               edgecolor=_SURF, width=0.66, zorder=2)
        ax.set_xticks(xpos)
        ax.set_xticklabels(opts, fontsize=7.5, rotation=18, ha="right", color=_INK2)
        ax.set_ylim(0, 1)
    else:
        vals = it["vals"]
        ax.hist(vals, bins=30, color=_BLUE, edgecolor=_SURF, linewidth=0.5,
                alpha=0.92, density=True, zorder=2)
        if it.get("dist") is not None:
            xs, ys = _trunc_pdf(it["dist"], vals.min(), vals.max())
            if xs is not None:
                ax.fill_between(xs, ys, color=_INK, alpha=0.06, zorder=1)
                ax.plot(xs, ys, color=_INK, lw=1.6, zorder=3)
        if np.isfinite(it.get("nom", np.nan)):
            ax.axvline(it["nom"], color=_CRIT, ls="--", lw=1.6, zorder=4)
    ax.set_title(it["label"], fontsize=10.5, color=_INK)
    ax.set_yticks([])
    ax.tick_params(labelsize=8)
    for s in ("left", "top", "right"):
        ax.spines[s].set_visible(False)


def _grouped_grid(families, title, note, save_dir, name):
    """Small-multiple grid organised into titled family blocks on a single
    uniform column grid: every panel is the same size and columns stay aligned
    from one family to the next. The number of columns equals the largest
    family, so each family occupies one row (the figure stays wide and short);
    smaller families leave the trailing cells of their row empty."""
    families = [(f, its) for f, its in families if its]
    if not families:
        return None
    ncols = max(len(its) for _, its in families)
    plan = []                                        # ('h', fam) | ('p', chunk)
    for fam, its in families:
        plan.append(("h", fam))
        for i in range(0, len(its), ncols):
            plan.append(("p", its[i:i + ncols]))
    ratios = [0.30 if kind == "h" else 1.0 for kind, _ in plan]
    panel_rows = sum(1 for k, _ in plan if k == "p")
    n_head = len(families)
    figw = 2.65 * ncols
    figh = panel_rows * 2.15 + n_head * 0.5 + 1.1
    fig = plt.figure(figsize=(figw, figh))
    gs = GridSpec(len(plan), ncols, figure=fig, height_ratios=ratios,
                  hspace=0.5, wspace=0.22,
                  left=0.04, right=0.99, top=0.955, bottom=0.05)
    for r, (kind, payload) in enumerate(plan):
        if kind == "h":
            ax = fig.add_subplot(gs[r, :])
            ax.axis("off")
            ax.plot([0, 1], [0.85, 0.85], transform=ax.transAxes,
                    color=_GRIDC, lw=1.1, clip_on=False)
            ax.text(0.0, 0.20, payload, transform=ax.transAxes, ha="left",
                    va="bottom", fontsize=12, fontweight="bold", color=_INK2)
        else:
            for i, it in enumerate(payload):
                ax = fig.add_subplot(gs[r, i])
                _panel(ax, it)
    fig.suptitle(title, fontsize=14, fontweight="bold", color=_INK, y=0.99)
    if note:
        fig.text(0.5, 0.014, note, ha="center", fontsize=9, color=_MUTED)
    return _save(fig, save_dir, name)


@_uq_style
def fig_inputs(names, X, base, spec=None, envelope=None, save_dir=None):
    """Distribution of each uncertain input, grouped into thematic families:
    histogram + analytic marginal with the design value marked, and the
    model-form switches as a final family of equal-weight categorical panels."""
    by_name = {}
    for j, nm in enumerate(names):
        col = np.asarray(X[:, j], float)
        col = col[np.isfinite(col)]
        nom = getattr(base, nm, np.nan)
        try:
            nomf = float(nom)
        except (TypeError, ValueError):
            nomf = np.nan
        label = _IN_NICE.get(nm, nm)
        m = re.match(r"^(\w+)\[(\d+)\]$", nm)
        if m is not None and not np.isfinite(nomf):
            raw = getattr(base, m.group(1), None)
            try:
                nomf = float(str(raw).split(",")[int(m.group(2))].strip())
            except (TypeError, ValueError, IndexError):
                nomf = np.nan
            if m.group(1) == "f_imp_core":
                sp = [s.strip() for s in str(getattr(base, "impurity_species", "")).split(",")]
                try:
                    label = f"core fraction {sp[int(m.group(2))]}"
                except IndexError:
                    pass
        by_name[nm] = dict(kind="hist", label=label, vals=col, nom=nomf,
                           dist=(spec or {}).get(nm))

    families, placed = [], set()
    for fam, keys in _IN_FAMILIES:
        its = [by_name[k] for k in keys if k in by_name and by_name[k]["vals"].size]
        placed.update(keys)
        if its:
            families.append((fam, its))
    leftover = [by_name[k] for k in by_name if k not in placed and by_name[k]["vals"].size]
    if leftover:
        families.append(("Other inputs", leftover))
    sw_items = [dict(kind="switch", label=_IN_NICE.get(sw, sw), opts=list(envelope[sw]))
                for sw in (envelope or {})]
    if sw_items:
        families.append(("Model-form switches (equal weight)", sw_items))

    return _grouped_grid(
        families, "Distribution of the uncertain inputs",
        "histogram = sampled values;  black line = analytic marginal;  "
        "red dashed = design value", save_dir, "uq_inputs")


@_uq_style
def fig_outputs(results, save_dir=None):
    """Distribution of the main outputs over the converged samples, grouped into
    families, with the median marked."""
    rows = [r for k in results for r in results[k] if r.get("converged")]
    if not rows:
        return None
    lab_unit = {k: (lab, unit) for k, lab, unit in _OUT_SPEC}
    by_key = {}
    for key, (lab, unit) in lab_unit.items():
        vals = np.array([r.get(key, np.nan) for r in rows], float)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            by_key[key] = dict(kind="hist", label=f"{lab}  {unit}".strip(),
                               vals=vals, nom=float(np.median(vals)), dist=None)
    families = []
    for fam, keys in _OUT_FAMILIES:
        its = [by_key[k] for k in keys if k in by_key]
        if its:
            families.append((fam, its))
    return _grouped_grid(
        families, "Distribution of the main outputs",
        f"over {len(rows)} converged samples;  red dashed = median",
        save_dir, "uq_outputs")


if __name__ == "__main__":
    _standalone_main()