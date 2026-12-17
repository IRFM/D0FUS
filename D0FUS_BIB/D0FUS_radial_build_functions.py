"""
Radial Build functions definition for the D0FUS - Design 0-dimensional for FUsion Systems project
Created on: Dec 2023
Author: Auclair Timothe

Reference
---------
The Academic (thin-cylinder) and Refined (thick-cylinder + winding pack)
TF/CS models implemented here are derived and benchmarked in:
    Auclair T., Boudes B., Duchateau J.-L., Nardon E., Pittaluga L.,
    Sarazin Y., Sutcliffe F. & Torre A. (2026), "Impact of mechanical
    constraints on tokamak design and implications for high field power
    plants", submitted to Nuclear Fusion, arXiv:2606.07201.
    https://arxiv.org/abs/2606.07201
Equation and appendix numbers quoted in the docstrings below refer to
this paper unless stated otherwise.
"""

#%% Import

# When imported as a module (normal usage in production)
if __name__ != "__main__":
    from .D0FUS_import import *
    from .D0FUS_parameterization import *
    from .D0FUS_physical_functions import (f_nprof, f_Tprof, f_q_profile,
                                           eta_old, eta_spitzer, eta_sauter,
                                           eta_redl, _coulomb_logarithm,
                                           f_Reff, f_Vloop)

# When executed directly (for testing and development)
else:
    import sys
    import os
    
    # Add parent directory to path to allow absolute imports
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    
    # Import using absolute paths for standalone execution
    from D0FUS_BIB.D0FUS_import import *
    from D0FUS_BIB.D0FUS_parameterization import *
    from D0FUS_BIB.D0FUS_physical_functions import (f_nprof, f_Tprof, f_q_profile,
                                                    eta_old, eta_spitzer, eta_sauter,
                                                    eta_redl, _coulomb_logarithm,
                                                    f_Reff, f_Vloop)
    
    # Initialisation of the default config paramters
    cfg = DEFAULT_CONFIG
    
    # Suppress numpy divide/invalid warnings — these are handled via NaN returns
    
#%% ========================================================================
# MODULE-LEVEL UTILITIES
# =========================================================================

def gamma_func(alpha_val, n_val):
    """
    Effective steel area fraction for transverse (axial-face) loading.

    Derived from square-conductor geometry with n_val turns sharing
    the inter-turn load path.  Used by TF winding pack, CS refined,
    and CS CIRCE solvers.

    Parameters
    ----------
    alpha_val : float
        Superconductor packing fraction [-] (0 < alpha < 1).
    n_val : float
        Jacket asymmetry ratio δ_S1 = n · δ_S2, bounded to [0, 1].
        n = 1: square jacket;  n = 0: no steel in the load direction
        (optimal shaping limit).

    Returns
    -------
    gamma : float
        Effective steel fraction [-].  NaN if inputs are out of range.
    """
    if alpha_val <= 0 or alpha_val >= 1:
        return np.nan
    A = 2 * np.pi + 4 * alpha_val * (n_val - 1)
    discriminant = A**2 - 4 * np.pi * (np.pi - 4 * alpha_val)
    if discriminant < 0:
        return np.nan
    val = (A - np.sqrt(discriminant)) / (2 * np.pi)
    if val < 0 or val > 1:
        return np.nan
    return val


# ── TF winding pack grading helpers ──────────────────────────────────

def _build_gamma_inverse_table(n_val, n_pts=2000):
    """
    Pre-compute lookup table for fast inversion of γ(α, n).

    γ is monotonically decreasing in α: α=0 → γ≈1, α→1 → γ→0.
    Table sorted by increasing γ for use with np.interp.

    Parameters
    ----------
    n_val : float
        Conductor geometry factor (same as in gamma_func).
    n_pts : int
        Number of tabulation points.

    Returns
    -------
    gamma_tab : ndarray   γ values, sorted ascending.
    alpha_tab : ndarray   Corresponding α values.
    """
    alpha_arr = np.linspace(0.002, 0.998, n_pts)
    gamma_arr = np.array([gamma_func(a, n_val) for a in alpha_arr])
    valid = np.isfinite(gamma_arr) & (gamma_arr > 0) & (gamma_arr < 1)
    alpha_arr = alpha_arr[valid]
    gamma_arr = gamma_arr[valid]
    idx = np.argsort(gamma_arr)
    return gamma_arr[idx], alpha_arr[idx]


def _invert_gamma(gamma_target, gamma_tab, alpha_tab, alpha_min=0.01):
    """
    Find α such that γ(α, n) = gamma_target via table interpolation.

    Parameters
    ----------
    gamma_target : float    Desired γ value.
    gamma_tab, alpha_tab : ndarray   From _build_gamma_inverse_table.
    alpha_min : float       Hard lower bound on α.

    Returns
    -------
    alpha : float    Conductor fraction satisfying γ(α,n) ≈ gamma_target.
    """
    if gamma_target <= gamma_tab[0]:
        return 0.999
    if gamma_target >= gamma_tab[-1]:
        return alpha_min
    alpha = float(np.interp(gamma_target, gamma_tab, alpha_tab))
    return max(alpha, alpha_min)


# Module-level storage for the last graded WP profile (used by diagnostic plots)
_last_graded_profile = {}


_GRADED_DAMPING = 0.2   # Picard under-relaxation, see _solve_graded_wp


def _solve_graded_wp(R_ext, B_max, J_max, sigma_max, omega, n, ln_term,
                     coef_inboard_tension=0.5,
                     dR=5e-4, alpha_min=0.01, max_iter=60, tol=1e-4):
    """
    Graded TF winding pack: α(R) varies to saturate Tresca everywhere.

    Integrates from R_ext inward using cylindrical Ampere's law.
    σ_z is self-consistent via Picard iteration.

    After convergence, the last profile (R, α arrays and σ_z) is stored
    in the module-level dict _last_graded_profile for diagnostic plotting.

    Parameters
    ----------
    R_ext : float       WP outer radius (= R_0 - a - b) [m].
    B_max : float       Peak toroidal field at R_ext [T].
    J_max : float       Engineering current density (non-steel) [A/m²].
    sigma_max : float   Allowable Tresca stress [Pa].
    omega : float       WP share of the vertical tension f_z,WP [-]
                        (Auclair et al. 2026, Table 1 and Eqs. 23, 45).
    n : float           Conductor geometry factor for γ(α, n).
    ln_term : float     ln((R_0 + a + b) / R_ext).
    coef_inboard_tension : float
                        Inboard share of the total vertical force [-]
                        (1/2 for a Princeton D coil, federici2026iter).
    dR : float          Radial integration step [m].
    alpha_min : float   Minimum conductor fraction [-].
    max_iter : int      Maximum Picard iterations for σ_z.
    tol : float         Relative convergence tolerance on σ_z.

    Returns
    -------
    c_WP : float            Winding pack thickness [m].
    sigma_r_peak : float    Peak radial stress (at bore) [Pa].
    sigma_z : float         Converged vertical stress [Pa].
    sigma_theta : float     Hoop stress [Pa] (= 0).
    Steel_fraction : float  Area-weighted average ⟨1 − α⟩ [-].
    """
    gamma_tab, alpha_tab = _build_gamma_inverse_table(n)

    def sigma_z_fn(R_sep, f_steel):
        denom = R_ext**2 - R_sep**2
        if denom <= 0 or f_steel <= 0:
            return 0.0
        return (omega / f_steel) * coef_inboard_tension * B_max**2 * R_ext**2 \
               / (μ0 * denom) * ln_term

    def integrate(sigma_z):
        # ----------------------------------------------------------------
        # Smeared radial stress profile in the TF inner leg, refined level.
        #
        # Force balance on an axisymmetric annulus of radius R, per unit
        # vertical length, gives the radial stress at R as the total inward
        # Lorentz force from the conductor lying outside R, divided by the
        # cylindrical area at R:
        #
        #     sigma_r(R) = (1 / R) * integral from R to R_ext of
        #                  alpha(R') * J_max * B(R') * R' dR'
        #
        # The integrand is the moment of the Laplace body force; defining
        # M(R) as that integral, the local smeared radial stress is
        # sigma_r(R) = M(R) / R. By construction sigma_r vanishes at the
        # plasma-side free surface R = R_ext (where M = 0), it monotonically
        # grows inward as the load accumulates, and in the thin-shell limit
        # (R_sep -> R_ext) it converges to the magnetic pressure
        # P_mag = B_max**2 / (2 * mu0). For varying alpha(R) this is the
        # natural extension consistent with the uniform-alpha closed form
        # used in the ungraded branch.
        # ----------------------------------------------------------------
        sigma_r_budget = sigma_max - sigma_z
        if sigma_r_budget <= 0:
            return None

        R   = R_ext
        NI  = B_max * 2 * np.pi * R_ext / μ0
        B   = B_max
        sigma_r = 0.0
        M       = 0.0   # Moment integral M(R) of the Laplace body force [Pa.m]

        R_list     = [R]
        alpha_list = []
        sr_list    = [sigma_r]

        while NI > 0 and R > dR:
            gamma_target = sigma_r / sigma_r_budget
            if gamma_target >= 1.0:
                return None
            alpha_val = _invert_gamma(gamma_target, gamma_tab, alpha_tab,
                                      alpha_min)
            alpha_list.append(alpha_val)

            dNI = alpha_val * J_max * 2 * np.pi * R * dR
            if dNI > NI:
                dR_last = NI / (alpha_val * J_max * 2 * np.pi * R)
                dNI = NI
                R_new = R - dR_last
            else:
                R_new = R - dR

            NI_new = NI - dNI
            if R_new <= 0:
                R_new = 1e-4
                NI_new = 0.0

            B_new = μ0 * NI_new / (2 * np.pi * R_new) if R_new > 0 else 0.0

            dR_eff = R - R_new
            # Trapezoidal increment of M(R) over the radial step from R to R_new,
            # integrand alpha * J_max * B * R'. The local smeared sigma_r at
            # the inner-step radius is then M_new / R_new.
            dM       = alpha_val * J_max * 0.5 * (B * R + B_new * R_new) * dR_eff
            M_new    = M + dM
            sigma_r_new = M_new / R_new if R_new > 0 else np.inf

            R   = R_new
            NI  = NI_new
            B   = B_new
            sigma_r = sigma_r_new
            M       = M_new

            R_list.append(R)
            sr_list.append(sigma_r)
            if NI <= 0:
                break

        if len(alpha_list) == 0:
            return None

        R_sep = R_list[-1]

        # Area-weighted average steel fraction
        R_arr     = np.array(R_list)
        alpha_arr = np.array(alpha_list)
        n_seg     = min(len(R_arr) - 1, len(alpha_arr))
        R_mid     = 0.5 * (R_arr[:n_seg] + R_arr[1:n_seg + 1])
        dR_seg    = np.abs(np.diff(R_arr[:n_seg + 1]))
        alpha_seg = alpha_arr[:n_seg]
        denom_area = R_ext**2 - R_sep**2
        f_steel = np.sum((1 - alpha_seg) * 2 * R_mid * dR_seg) \
                  / denom_area if denom_area > 0 else 0.5

        return {'R_sep': R_sep, 'delta_R': R_ext - R_sep,
                'sigma_r_peak': sr_list[-1], 'f_steel': f_steel,
                'R': np.array(R_list), 'alpha': np.array(alpha_list)}

    # Entry point of the Picard iteration.
    #
    # The heuristic guess sigma_z(R_sep_guess, 0.7) with
    # dR_guess = B_max / (0.3 mu0 J_max) is kept only when it is admissible.
    # It collapses at high current density, where dR_guess shrinks, R_sep_guess
    # approaches R_ext and the axial term diverges as 1/(R_ext^2 - R_sep^2);
    # worse, being J-dependent, it made the converged fixed point depend on the
    # design point, so a smooth scan in J returned a jagged thickness.
    # sigma_z = 0 is admissible unconditionally, since it leaves the whole
    # allowable to the radial budget, and it is the same entry point for every
    # design point, which is what makes the scan monotone.
    dR_guess = B_max / (0.3 * μ0 * J_max)
    R_sep_guess = max(R_ext - dR_guess, 0.05)
    sigma_z = 0.0
    if not np.isfinite(sigma_z_fn(R_sep_guess, 0.7)):
        sigma_z = 0.0

    # Picard iteration, damped, with retreat towards the last admissible
    # iterate instead of abandoning. Previously a single inadmissible trial
    # returned NaN, and the caller then fell back silently to the ungraded
    # baseline: the returned thickness jumped upward by tens of percent for a
    # few percent of change in J, which reads as a non-monotonicity of the
    # model although it is purely a solver artefact.
    result = integrate(sigma_z)
    if result is None:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    sigma_z_ok = sigma_z

    for it in range(max_iter):
        R_sep_new = result['R_sep']
        if R_sep_new <= 0:
            return np.nan, np.nan, np.nan, np.nan, np.nan
        sigma_z_new = sigma_z_fn(R_sep_new, result['f_steel'])
        if abs(sigma_z_new - sigma_z_ok) / max(abs(sigma_z_ok), 1e6) < tol:
            sigma_z = sigma_z_new
            break

        # Damped update, backtracked until it lands inside the domain.
        # The damping is deliberately strong: the map sigma_z -> sigma_z_fn is
        # steep near the feasibility edge, where a 0.5 factor lets the iterate
        # oscillate between two attractors and the loop exits on the iteration
        # cap rather than on the tolerance, returning whichever of the two it
        # happened to land on.
        trial = (1.0 - _GRADED_DAMPING) * sigma_z_ok + _GRADED_DAMPING * sigma_z_new
        res_trial = integrate(trial)
        n_back = 0
        while res_trial is None and n_back < 20:
            trial = 0.5 * (sigma_z_ok + trial)      # halve the step
            res_trial = integrate(trial)
            n_back += 1
        if res_trial is None:
            break                                    # keep the last good state
        sigma_z_ok, result = trial, res_trial
        sigma_z = trial
    else:
        # Iteration cap reached without meeting the tolerance: the fixed point
        # was not resolved, so no graded result is claimed. Returning NaN here
        # is deliberate; the caller falls back to the ungraded baseline, which
        # is a valid upper bound, instead of reporting a half-converged value.
        return np.nan, np.nan, np.nan, np.nan, np.nan

    # Final integration with converged σ_z, retreating once more if needed
    final = integrate(sigma_z)
    if final is None:
        final = integrate(sigma_z_ok)
        sigma_z = sigma_z_ok
    if final is None:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    result = final

    # Store profile for diagnostic plots (mutate in place for importers)
    _last_graded_profile.clear()
    _last_graded_profile.update({
        'R': result['R'], 'alpha': result['alpha'], 'sigma_z': sigma_z})

    return (result['delta_R'], result['sigma_r_peak'],
            sigma_z, 0.0, result['f_steel'])


def _find_bracket(residual_fn, d_lo, d_hi, n_pts, return_probes=False):
    """
    Hybrid log+linear probe for root bracketing on a potentially partial domain.

    Scans a hybrid grid (2/3 log-spaced over full range + 1/3 linearly-spaced
    in the upper 60% of the range) and returns ALL nan→finite transitions and
    ALL sign changes of residual_fn.

    The hybrid grid addresses the failure mode where large-d solutions (thick
    LTS windings) fall between consecutive log-spaced points whose spacing
    exceeds 0.5 m.  The linear overlay in the upper portion of the range
    guarantees sub-0.3 m spacing there, at negligible extra cost (+5–7 pts).

    Parameters
    ----------
    residual_fn : callable
        Scalar function f(d) → float or NaN.
    d_lo, d_hi : float
        Search domain bounds (must satisfy d_lo < d_hi, both > 0).
    n_pts : int
        Target number of probe points (actual count may differ slightly
        after deduplication of log and linear grids).
    return_probes : bool
        Also return the probe abscissae and residuals (default False).

    Returns
    -------
    nan_transitions : list of (float, float)
        All brackets (d_left, d_right) around nan→finite transitions,
        ordered by increasing d_left.
    sign_changes : list of (float, float)
        All brackets (d_left, d_right) around sign changes,
        ordered by increasing d_left.
    d_vals, y_vals : ndarray
        Probe abscissae and residuals, only if return_probes is True.
    """
    # Hybrid grid: 2/3 log-spaced (resolution at small d for thin HTS WP)
    # + 1/3 linear in the upper 60% (fills gaps at large d for thick LTS WP)
    if n_pts >= 8:
        n_log = max(n_pts * 2 // 3, 5)
        n_lin = n_pts - n_log
        d_log = np.logspace(np.log10(d_lo), np.log10(d_hi), n_log)
        d_lin = np.linspace(d_hi * 0.4, d_hi, n_lin + 2)[1:-1]
        d_vals = np.unique(np.sort(np.concatenate([d_log, d_lin])))
    else:
        d_vals = np.logspace(np.log10(d_lo), np.log10(d_hi), n_pts)

    y_vals = np.array([residual_fn(d) for d in d_vals])

    nan_transitions = []
    sign_changes    = []
    for i in range(1, len(d_vals)):
        fp, fc = y_vals[i - 1], y_vals[i]
        finite_p, finite_c = np.isfinite(fp), np.isfinite(fc)
        if not finite_p and finite_c:
            nan_transitions.append((d_vals[i - 1], d_vals[i]))
        if finite_p and finite_c and fp * fc < 0:
            sign_changes.append((d_vals[i - 1], d_vals[i]))

    if return_probes:
        return nan_transitions, sign_changes, d_vals, y_vals
    return nan_transitions, sign_changes


def _dip_root(residual_fn, d_probe, y_probe, d_lo, d_hi, select='smallest',
              n_golden=40, tol=1e-5, brentq_xtol=1e-4):
    """
    Root inside a feasible window narrower than the probe spacing.

    Close to a design limit, the window where the residual is negative
    shrinks around the residual minimum. When no probe falls inside it, the
    probes show no sign change. The minimum then lies between the two
    neighbours of the probe with the smallest finite residual. A
    golden-section search on that interval locates it. If it is negative,
    the root between the minimum and the neighbour on the side given by
    ``select`` is returned.

    Parameters
    ----------
    residual_fn : callable
        Scalar function f(d) → float or NaN.
    d_probe, y_probe : ndarray
        Probe abscissae and residuals, in any order.
    d_lo, d_hi : float
        Search domain bounds.
    select : str
        'smallest' (root below the minimum) or 'largest' (root above it).
    n_golden : int
        Golden-section iterations (default 40).
    tol : float
        Absolute tolerance of the golden-section search [m] (default 1e-5).
    brentq_xtol : float
        Absolute tolerance of brentq [m] (default 1e-4).

    Returns
    -------
    d_root : float
        Root of residual_fn, or NaN if the residual minimum is not negative.
    """
    order = np.argsort(d_probe)
    d_all = np.asarray(d_probe, dtype=float)[order]
    y_all = np.asarray(y_probe, dtype=float)[order]
    finite = np.isfinite(y_all)
    if not finite.any():
        return np.nan
    i = int(np.argmin(np.where(finite, y_all, np.inf)))
    lo = d_all[i - 1] if i > 0 else d_lo
    hi = d_all[i + 1] if i < len(d_all) - 1 else d_hi

    def f(d):
        v = residual_fn(d)
        return v if np.isfinite(v) else np.inf

    # Golden-section search of the residual minimum on [lo, hi]
    invphi = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, e = b - invphi * (b - a), a + invphi * (b - a)
    fc, fe = f(c), f(e)
    for _ in range(n_golden):
        if fc <= fe:
            b, e, fe = e, c, fc
            c = b - invphi * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, e, fe
            e = a + invphi * (b - a)
            fe = f(e)
        if b - a < tol:
            break
    d_min, f_min = (c, fc) if fc <= fe else (e, fe)
    if not f_min < 0.0:
        return np.nan

    # Root between the minimum and the neighbour probe on the selected side.
    # Where the residual is undefined at that neighbour, the edge of the
    # defined domain is located first by bisection on finiteness.
    side = lo if select == 'smallest' else hi
    if not np.isfinite(residual_fn(side)):
        a, b = side, d_min                   # a undefined, b defined
        for _ in range(40):
            m = 0.5 * (a + b)
            if np.isfinite(residual_fn(m)):
                b = m
            else:
                a = m
            if abs(b - a) < tol:
                break
        side = b
    if residual_fn(side) <= 0.0:
        return float(side)                   # feasible from the domain edge
    return float(brentq(residual_fn, min(side, d_min), max(side, d_min),
                        xtol=brentq_xtol))


def _bisect_valid_boundary(residual_fn, lo, hi, n_iter=25, tol=1e-6):
    """
    Bisection on the nan/finite boundary of residual_fn.

    Finds the smallest d in [lo, hi] where residual_fn(d) is finite,
    assuming lo is in the nan region and hi is in the finite region.

    Parameters
    ----------
    residual_fn : callable
        Scalar function f(d) → float or NaN.
    lo, hi : float
        Bracket endpoints (lo → NaN, hi → finite).
    n_iter : int
        Maximum bisection iterations.
    tol : float
        Convergence tolerance on hi - lo [m].

    Returns
    -------
    d_min_valid : float
        Approximate boundary between nan and finite regions.
    """
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if np.isfinite(residual_fn(mid)):
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return hi


def _unimodal_smallest_root(residual_fn, d_lo, d_hi,
                            n_golden=60, tol=1e-5):
    """
    Smallest root of a unimodal residual, without any probing grid.

    Intended for the winding-pack Tresca residual, whose shape is fixed by
    physics rather than by the design point. Writing the residual as
    ``f(d) = sigma(d) - sigma_max``, sigma(d) diverges at both ends of the
    admissible interval, for two distinct reasons:

    * as ``d`` decreases towards ``d_alpha`` the conductor fraction alpha
      reaches unity, so no steel is left to carry the load and the residual
      is +inf below that thickness;
    * as ``d -> R_ext`` the bore closes and the Laplace concentration factor
      ``4 Re^2 (Re + 2 Ri) / [3 Ri (Re + Ri)^2]`` diverges as 1/Ri.

    Between the two, sigma(d) has a single interior minimum. Unimodality has
    been checked numerically on the six machines of the chapter-2 TF benchmark
    (5000 points each): sigma is strictly decreasing before the minimum and
    strictly increasing after it, without exception. Consequently the feasible
    domain ``sigma <= sigma_max`` is a single interval, there are exactly two
    roots whenever sigma_max exceeds the minimum and none otherwise, and the
    design point of interest is the lower root.

    The search exploits that structure instead of sampling it:

    1. bisect on the finiteness of the residual to locate the admissibility
       edge ``d_alpha`` (the +inf wall);
    2. locate the interior minimum by golden-section search, which converges
       unconditionally on a unimodal function;
    3. if the residual is still positive at that minimum, no solution exists,
       and NaN is returned explicitly rather than inferred from a grid;
    4. otherwise bisect on ``[d_alpha, d_min]``, where the residual is
       strictly decreasing, so the root is unique and cannot be missed.

    This removes the two failure modes a probing grid has on this residual:
    a root lying in a feasible window narrower than the probe spacing, and
    the larger of the two roots being returned when the smaller is missed.

    Parameters
    ----------
    residual_fn : callable
        Scalar function f(d) -> float, NaN or +/-inf, unimodal in the sense
        described above.
    d_lo, d_hi : float
        Search domain bounds [m], with 0 < d_lo < d_hi.
    n_golden : int
        Golden-section iterations (default 60).
    tol : float
        Absolute tolerance on d [m] (default 1e-5, i.e. 10 microns).

    Returns
    -------
    d_root : float
        Smallest thickness satisfying the criterion, or NaN if the criterion
        cannot be satisfied anywhere in [d_lo, d_hi].
    """
    if not (0 < d_lo < d_hi):
        return np.nan

    def f(d):
        try:
            v = residual_fn(d)
        except Exception:
            return np.inf
        if v is None:
            return np.inf
        v = float(np.real(v))
        return np.inf if np.isnan(v) else v

    # -- 1. admissibility edge: smallest d with a finite residual ----------
    if np.isfinite(f(d_lo)):
        d_alpha = d_lo
    else:
        lo, hi = d_lo, d_hi
        if not np.isfinite(f(hi)):
            return np.nan                      # residual nowhere admissible
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if np.isfinite(f(mid)):
                hi = mid
            else:
                lo = mid
            if hi - lo < tol:
                break
        d_alpha = hi

    if d_alpha >= d_hi:
        return np.nan

    # -- 2. interior minimum by golden-section search ----------------------
    invphi = (np.sqrt(5.0) - 1.0) / 2.0
    lo, hi = d_alpha, d_hi
    c, d = hi - invphi * (hi - lo), lo + invphi * (hi - lo)
    fc, fd = f(c), f(d)
    for _ in range(n_golden):
        if fc <= fd:
            hi, d, fd = d, c, fc
            c = hi - invphi * (hi - lo)
            fc = f(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + invphi * (hi - lo)
            fd = f(d)
        if hi - lo < tol:
            break
    d_min = 0.5 * (lo + hi)
    f_min = f(d_min)

    # -- 3. feasibility ----------------------------------------------------
    if not np.isfinite(f_min) or f_min > 0.0:
        return np.nan                          # criterion never satisfied

    # -- 4. bisection on the strictly decreasing branch --------------------
    lo, hi = d_alpha, d_min
    if f(lo) <= 0.0:
        return lo                              # feasible from the very edge
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return hi


def _adaptive_root_search(residual_fn, d_lo, d_hi,
                          n_probe_1=20, n_probe_2=25,
                          select='smallest', brentq_xtol=1e-4):
    """
    Adaptive 3-pass root search for residual functions with partial NaN domains.

    Factorises the search pattern shared by Winding_Pack_refined, f_CS_refined,
    and f_CS_CIRCE.  Handles non-monotone residuals (e.g. CIRCE where the
    Tresca maximum can jump between bore and outer radius) by collecting
    ALL sign-change brackets and returning the root selected by ``select``.

    Algorithm
    ---------
    Pass 1 — Hybrid probe (n_probe_1 pts) over [d_lo, d_hi]:
        Collects all nan→finite transitions and sign-change brackets.

    Pass 2 — Adaptive refinement around every nan→finite transition:
        For each nan transition detected in Pass 1:
            a. Bisect to pin d_min_valid (~25 bisection steps).
            b. Fine hybrid probe (n_probe_2 pts) on [d_min_valid, d_hi].
            c. Accumulate any new sign-change brackets.
        Pass 2 always runs whenever a nan transition exists, even when
        Pass 1 already returned brackets at larger d, so that roots
        adjacent to a +inf → finite jump (invisible to Pass 1 because the
        bracket detector requires both endpoints to be finite) are not
        missed. Brackets reported by both passes are deduplicated before
        the brentq stage.

    Pass 3 — brentq on every bracket; return best root per ``select``.

    Without any bracket, the residual minimum is searched between the
    neighbours of the best probe (_dip_root): close to a design limit the
    feasible window can be narrower than the probe spacing.

    Worst-case evaluation budget: n_probe_1 + (25 + n_probe_2 + 15) per
    nan transition ~ 85 with a single transition, plus about 60 for the
    minimum search when no bracket is found.

    Parameters
    ----------
    residual_fn : callable
        Scalar function f(d) → float or NaN.
    d_lo, d_hi : float
        Search domain bounds (both > 0, d_lo < d_hi).
    n_probe_1 : int
        Number of probe points for Pass 1 (default: 20).
    n_probe_2 : int
        Number of probe points for Pass 2 per nan transition (default: 25).
    select : str
        Root selection: 'smallest' (default — thinnest feasible WP/CS)
        or 'largest'.
    brentq_xtol : float
        Absolute tolerance for brentq [m] (default: 1e-4 = 0.1 mm).

    Returns
    -------
    d_root : float
        Root of residual_fn, or NaN if no root exists in [d_lo, d_hi].
    """
    if d_lo >= d_hi:
        return np.nan

    # ── Pass 1: coarse hybrid probe ──────────────────────────────────
    nan_transitions, sign_changes, d_probe, y_probe = _find_bracket(
        residual_fn, d_lo, d_hi, n_probe_1, return_probes=True)

    # ── Pass 2: refine around every nan → finite transition ──────────
    # A nan → finite boundary can hide a sign change immediately adjacent
    # to it: in the residual functions used here, structurally infeasible
    # points (alpha out of range, gamma undefined, B exceeding the field
    # limit, etc.) return np.inf, and the bracket detector in _find_bracket
    # requires both endpoints to be finite before flagging a sign change,
    # so the change of sign across an inf → negative jump is invisible to
    # Pass 1. This is harmless for monotone residuals but does hide roots
    # when the residual has two zero crossings, the lower one sitting just
    # past a +inf wall (typical of the TF refined branch with a
    # moment-weighted radial stress). Pass 2 therefore runs unconditionally
    # whenever a nan transition exists, even when Pass 1 already returned
    # brackets at larger d. The fine probe on [d_min_valid, d_hi] picks up
    # the missing low-d sign change inside the strictly finite domain, where
    # brentq can subsequently be applied without infinite endpoints.
    for nt_lo, nt_hi in nan_transitions:
        d_min_valid = _bisect_valid_boundary(residual_fn, nt_lo, nt_hi)
        if d_min_valid >= d_hi:
            continue
        _, new_scs, d2, y2 = _find_bracket(
            residual_fn, d_min_valid, d_hi, n_probe_2, return_probes=True)
        sign_changes.extend(new_scs)
        d_probe = np.concatenate([d_probe, d2])
        y_probe = np.concatenate([y_probe, y2])

    # Pass 1 and Pass 2 may report the same bracket more than once when
    # their probe grids happen to land on adjacent points around the same
    # zero crossing; deduplicate so each root is found at most once by
    # brentq downstream.
    if sign_changes:
        seen = set()
        unique = []
        for lo, hi in sign_changes:
            key = (round(float(lo), 9), round(float(hi), 9))
            if key not in seen:
                seen.add(key)
                unique.append((float(lo), float(hi)))
        sign_changes = unique

    if not sign_changes:
        # No sign change anywhere on the explored domain. Three sub-cases:
        #
        # (a) Residual < 0 everywhere in the valid domain:
        #     stress constraint is satisfied for ALL valid d.
        #     Return the thinnest valid winding pack (d_min_valid).
        #     This can happen for conservative sigma limits with high-Jc HTS.
        #
        # (b) Residual negative only in a window narrower than the probe
        #     spacing, around its minimum: found by _dip_root.
        #
        # (c) Residual > 0 everywhere, or the residual is undefined over
        #     the whole domain: design infeasible → return NaN.
        if select == 'smallest' and nan_transitions:
            d_boundary = _bisect_valid_boundary(
                residual_fn,
                nan_transitions[0][0],
                nan_transitions[0][1])
            y_boundary = residual_fn(d_boundary)
            if np.isfinite(y_boundary) and y_boundary < 0:
                return d_boundary
        return _dip_root(residual_fn, d_probe, y_probe, d_lo, d_hi,
                         select=select, brentq_xtol=brentq_xtol)

    # ── Pass 3: brentq on every bracket, collect all roots ───────────
    roots = []
    for lo, hi in sign_changes:
        try:
            d_root = brentq(residual_fn, lo, hi,
                            xtol=brentq_xtol, full_output=False)
            roots.append(d_root)
        except ValueError:
            continue

    if not roots:
        return np.nan

    return min(roots) if select == 'smallest' else max(roots)


def _unpack_CS_config(config):
    """
    Extract CS-relevant parameters from GlobalConfig.

    Centralises the config → local variable unpacking shared by
    f_CS_ACAD, f_CS_refined, and f_CS_CIRCE.

    Returns
    -------
    dict
        Keys: Gap, I_cond, V_max, f_He_pipe, f_void, f_In_cable,
        T_hotspot, RRR, Marge_T_He, Marge_T_Nb3Sn, Marge_T_NbTi,
        Marge_T_REBCO, Eps, Tet, n_shape_CS, f_swing_usable, SF_CS.
    """
    # f_swing_usable fallback: 0.75 (25% of bipolar swing reserved for control).
    # Used to absorb gracefully any legacy config instance that does not
    # define the field. Set to 1.0 at the call site for benchmarks against
    # existing machines where the published flux is already the hardware
    # full-swing capacity.
    f_swing_usable_val = getattr(config, 'f_swing_usable', 0.75)
    if f_swing_usable_val is None or f_swing_usable_val <= 0 or f_swing_usable_val > 1.0:
        raise ValueError(
            f"GlobalConfig.f_swing_usable must lie in (0, 1], got {f_swing_usable_val}."
        )
    # Steel allowable safety factor for the CS. Backward-compatible default
    # of 1.0 if a legacy GlobalConfig instance lacks the field.
    SF_CS_val = getattr(config, 'SF_CS', 1.0)
    if SF_CS_val is None or SF_CS_val <= 0:
        raise ValueError(
            f"GlobalConfig.SF_CS must be strictly positive, got {SF_CS_val}."
        )
    return dict(
        Gap            = config.Gap,
        # CS conductor current, the TF one when not given
        I_cond         = (config.I_cond_CS if config.I_cond_CS is not None
                          else config.I_cond),
        V_max          = config.V_max,
        f_He_pipe      = config.f_He_pipe,
        f_void         = config.f_void,
        f_In_cable           = config.f_In_cable,
        f_In_WP          = getattr(config, 'f_In_WP', 0.0),
        T_hotspot      = config.T_hotspot,
        RRR            = config.RRR,
        Marge_T_He     = config.Marge_T_He,
        Marge_T_Nb3Sn  = config.Marge_T_Nb3Sn,
        Marge_T_NbTi   = config.Marge_T_NbTi,
        Marge_T_REBCO  = config.Marge_T_REBCO,
        Eps            = config.Eps,
        Tet            = config.Tet,
        n_shape_CS     = config.n_shape_CS,
        # Fraction of the CS bipolar swing usable for the inductive
        # flux budget. Applied in _CS_geometry_init via
        #   ΨCS_capacity = ΨCS_plasma / f_swing_usable.
        f_swing_usable = f_swing_usable_val,
        # Steel allowable safety factor for the CS structural jacket.
        # Applied at the top of each f_CS_* solver as σ_CS ← σ_CS / SF_CS.
        # Static Tresca check only: fatigue is the crack-growth check of
        # f_CS_crack_life.
        SF_CS          = SF_CS_val,
    )


#%% print

if __name__ == "__main__":
    print("##################################################### Steel Model ##########################################################")
    
#%% Steel

def Steel(Chosen_Steel, σ_manual):
    """
    Allowable stress of the coil structural steel.

    σ_lim = 2/3 σ_yield at 4.2 K, after the ITER magnet structural design
    criteria (Jong et al., IEEE SOFE 2007): 316L, σ_yield ≈ 990 MPa, gives
    660 MPa. N50H (CHSN01), σ_yield ≈ 1500 MPa, gives 1000 MPa
    (Sutcliffe et al., IEEE TAS 36, 2025).

    Parameters
    ----------
    Chosen_Steel : str    '316L', 'N50H' or 'Manual'.
    σ_manual     : float  Allowable stress of the 'Manual' option [MPa].

    Returns
    -------
    σ : float  Allowable stress [Pa].
    """
    if Chosen_Steel == '316L':
        σ = 660*1e6        # Mechanical limit of the steel considered in [Pa]
    elif Chosen_Steel == 'N50H':
        σ = 1000*1e6       # Mechanical limit of the steel considered in [Pa]
    elif Chosen_Steel == 'Manual':
        σ = σ_manual*1e6   # Mechanical limit of the steel considered in [Pa]
    else : 
        raise ValueError(
            f"Unknown steel '{Chosen_Steel}'. "
            "Valid options: '316L', 'N50H', 'Manual'."
        )
    return(σ)


def Steel_crack_growth(Chosen_Steel, C_manual, m_manual, gamma_W_manual,
                       K_IC_manual):
    """
    Fatigue crack-growth constants of the CS jacket steel at 4.2 K.

    Paris law with the Walker R-ratio correction, written at the load ratio
    R_ref = 0.1 of the measured constants (CS_CRACK_R_REF):
        da/dN = C_ref [(1 - R_ref) / (1 - R)]^(m (1 - gamma_W)) ΔK^m.

    316L: 316LN values of the ITER material database, used for the EU-DEMO
    CS (Sarasola et al., IEEE TAS 30 (2020) 4200705, Table I) and as the
    PROCESS default. gamma_W = 0.5 and K_IC = 150 MPa m^0.5 as for the
    EU-DEMO 2024 CS (Coleman et al., Nucl. Fusion 65 (2025) 036039). Weld
    residual stress 240 MPa (Sarasola et al. 2020).
    N50H (CHSN01): mean fit at 4.2 K and R = 0.1 of Wu et al., Appl. Sci.
    15 (2025) 5201, with their Walker exponent 0.5, as retained for MADMACS
    (B. Boudes, PhD thesis, Aix-Marseille Univ. 2026, Fig. 4.9). K_IC = 150
    MPa m^0.5 is a design value: CFETR requirement above 130 MPa m^0.5
    (Wang et al., Nucl. Sci. Tech. 37 (2026) 32), 163 to 181 MPa m^0.5
    measured (Wu et al. 2025). Weld residual stress 465 MPa: ITER magnet
    structural design criteria rule, weld residual stress equal to the
    room-temperature yield of the weld, 463 to 465 MPa for the N50 tie-plate
    weld (ITER DDD 11-3, 2013, Table 6-3). Measurements on welded CHSN01
    jackets after winding give 407 MPa at the weld surface and 584 MPa at
    the base-metal surface (B. Boudes, PhD thesis 2026, Section 4.3.1).
    'Manual': the four manual inputs, with the N50H residual stress.

    Parameters
    ----------
    Chosen_Steel   : str    '316L', 'N50H' or 'Manual'.
    C_manual       : float  Paris coefficient at R_ref, 'Manual' only
                            [m/cycle, ΔK in MPa m^0.5].
    m_manual       : float  Paris exponent, 'Manual' only [-].
    gamma_W_manual : float  Walker exponent, 'Manual' only [-].
    K_IC_manual    : float  Fracture toughness, 'Manual' only [MPa m^0.5].

    Returns
    -------
    C_ref     : float  Paris coefficient at R_ref [m/cycle, ΔK in MPa m^0.5].
    m         : float  Paris exponent [-].
    gamma_W   : float  Walker exponent [-].
    K_IC      : float  Fracture toughness [MPa m^0.5].
    sigma_res : float  Weld residual stress [Pa].
    """
    if Chosen_Steel == '316L':
        return 6.5e-13, 3.5, 0.5, 150.0, 240e6
    if Chosen_Steel == 'N50H':
        return 8.79e-15, 4.19, 0.5, 150.0, 465e6
    if Chosen_Steel == 'Manual':
        return C_manual, m_manual, gamma_W_manual, K_IC_manual, 465e6
    raise ValueError(f"Unknown steel '{Chosen_Steel}'. "
                     "Valid options: '316L', 'N50H', 'Manual'.")


def f_CS_fatigue_inputs(config):
    """
    Crack-growth inputs of the CS jacket from GlobalConfig, checked and in
    the units of f_CS_crack_life.

    Returns
    -------
    dict
        C_ref [m/cycle, ΔK in MPa m^0.5], m, gamma_W, K_IC [MPa m^0.5],
        sigma_res [Pa], A_surf and A_emb [m²], c_a, SF_flaw, SF_KIC,
        SF_cycles.
    """
    C_ref, m, gamma_W, K_IC, sigma_res = Steel_crack_growth(
        config.Chosen_Steel_CS, config.C_Paris_manual_CS,
        config.m_Paris_manual_CS, config.gamma_W_manual_CS,
        config.K_IC_manual_CS)
    if config.sigma_res_CS is not None:
        sigma_res = config.sigma_res_CS * 1e6
    fat = dict(C_ref=C_ref, m=m, gamma_W=gamma_W, K_IC=K_IC,
               sigma_res=sigma_res,
               A_surf=config.A_flaw_surf_CS * 1e-6,
               A_emb=config.A_flaw_emb_CS * 1e-6,
               c_a=config.c_a_flaw_CS, SF_flaw=config.SF_flaw_CS,
               SF_KIC=config.SF_KIC_CS, SF_cycles=config.SF_cycles_CS)
    for key in ('C_ref', 'm', 'K_IC', 'A_surf', 'A_emb', 'SF_flaw', 'SF_KIC',
                'SF_cycles'):
        if not (np.isfinite(fat[key]) and fat[key] > 0):
            raise ValueError(f"CS fatigue input {key} = {fat[key]!r} must be "
                             "finite and strictly positive.")
    if not 0.0 < gamma_W <= 1.0:
        raise ValueError(f"CS Walker exponent gamma_W = {gamma_W!r} must lie "
                         "in (0, 1].")
    # Newman-Raju equations hold for a/c <= 2 (NASA TM-85793, 1984)
    if not fat['c_a'] >= 0.5:
        raise ValueError(f"c_a_flaw_CS = {fat['c_a']!r} must be >= 0.5 "
                         "(Newman-Raju range a/c <= 2).")
    if not np.isfinite(sigma_res):
        raise ValueError(f"sigma_res_CS = {config.sigma_res_CS!r} must be finite.")
    return fat

#%% print

if __name__ == "__main__":
    print("##################################################### TF coils number ##########################################################")

#%% Number of TF to satisfy ripple

def Number_TF_coils(R0, a, b, ripple_adm, L_min):
    """
    Find the minimum number of toroidal field (TF) coils required
    to keep the magnetic field ripple below a target value and satisfy
    a minimum toroidal access.

    Model (Wesson, 'Tokamaks', p.169):
        Ripple ≈ ((R0 - a - b)/(R0 + a))**N_TF + ((R0 + a)/(R0 + a + b + Delta))**N_TF
        L_access = 2 * pi * r2 / N_TF

    Limitations
    -----------
    This is a filamentary-coil model (point conductors on the midplane).
    For real D-shaped TF coils, the poloidal extent of the conductor
    provides partial cancellation of the ripple harmonic, reducing the
    actual ripple by typically 20-40% compared to this model (Goldston &
    Rutherford, "Introduction to Plasma Physics", 1995, ch. 14).
    Consequently, this function tends to overestimate the required N_TF
    by 1-2 coils, which is conservative for design purposes.
    For detailed studies, a 3D Biot-Savart calculation with realistic
    coil geometry is recommended.

    Parameters
    ----------
    R0 : float
        Major radius of the plasma [m]
    a : float
        Minor radius of the plasma [m]
    b : float
        Base radial distance between plasma edge and TF coil [m]
    ripple_adm : float
        Maximum admissible ripple (fraction, e.g. 0.01 for 1%)
    L_min : float
        Minimum toroidal access [m]

    Returns
    -------
    N_TF : int
        Minimum integer number of TF coils satisfying ripple <= ripple_adm
        and L_access >= L_min
    ripple_val : float
        Corresponding ripple value
    Delta : float
        Additional margin added to r2 to satisfy both constraints
    """

    N_min = 1
    N_max = 200
    delta_step = 0.01
    delta_max = 6

    if ripple_adm <= 0 or ripple_adm >= 1:
        raise ValueError("ripple_adm must be a fraction between 0 and 1.")
    if b <= 0:
        raise ValueError("b must be positive (coil must be outside the plasma).")
    if L_min <= 0:
        raise ValueError("L_min must be positive.")

    # Delta scanned from 0 to delta_max by steps of delta_step (running sum,
    # as a loop Delta += delta_step would give), N_TF from N_min to N_max:
    # the first Delta with a feasible N_TF, then the smallest such N_TF.
    n_step = int(delta_max / delta_step) + 1
    Delta = np.concatenate(([0.0], np.cumsum(np.full(n_step, delta_step))))
    Delta = Delta[Delta <= delta_max]
    N_TF = np.arange(N_min, N_max + 1)
    r2 = R0 + a + b + Delta[:, None]
    ripple = (((R0 - a - b) / (R0 + a)) ** N_TF.astype(float)
              + ((R0 + a) / r2) ** N_TF.astype(float))
    L_access = 2 * math.pi * r2 / N_TF
    ok = (ripple <= ripple_adm) & (L_access >= L_min)
    rows = np.flatnonzero(ok.any(axis=1))
    if rows.size == 0:
        raise ValueError(f"No N_TF and Delta combination found up to Delta_max={delta_max} m "
                         f"satisfying ripple ≤ {ripple_adm} and L_access ≥ {L_min} m")
    i = int(rows[0])
    j = int(np.argmax(ok[i]))
    return int(N_TF[j]), float(ripple[i, j]), float(Delta[i])
    
#%% TF coil number test

if __name__ == "__main__":
    
    print("="*70)
    print("ITER prediction for the number of TF")
    print("Considering ripple and port minimal size")
    print("="*70)
    
    R0 = 6.2           # [m] major radius
    a = 2.0            # [m] minor radius
    b = 1.2            # [m] base radial distance
    ripple_adm = 0.01  # 1% ripple
    L_min = 3.6        # [m] minimum toroidal access

    N_TF, ripple, Delta = Number_TF_coils(R0, a, b, ripple_adm, L_min)
    r2 = R0 + a + b + Delta

    print(f"Calculated number of TF coils: {N_TF}")
    print(f"ITER TF coils: 18")
    print(f"Additional Delta = {Delta:.3f} m")
    print(f"Ripple = {ripple*100:.3f}%")
    print(f"L_access = {2*math.pi*r2/N_TF:.3f} m")
    print("="*70)

#%% print

if __name__ == "__main__":
    print("##################################################### Jc Model ##########################################################")

#%% Critical Current Density Scaling Laws for Superconductors

"""
Critical Current Density Scaling Laws for Superconductors
==========================================================

The critical current density Jc​(B,T) of a superconductor decreases as the 
magnetic field and temperature approach the material's critical surface, 
bounded by the upper critical field Bc2​ and critical temperature Tc​.
Empirical scaling laws capture this behavior through fits to experimental
data on production-grade conductors.
Nb₃Sn scaling additionally includes strain dependence ε due to the brittleness of
its crystal structure.
REBCO scaling also accounts for the anisotropy of Jc​ with respect to field orientation.

Scaling laws for Nb3Sn, NbTi, and REBCO superconductors used in fusion magnet design:

References
----------
[1] Corato, V. et al. (2016). "Common operating values for DEMO magnets design 
    for 2016". EUROfusion, IDM Ref. EFDA_D_2MMDTG.
    
[2] Fleiter, J. & Ballarino, A. (2014). "Parameterization of the critical surface 
    of REBCO conductors from Fujikura". CERN EDMS 1426239.
    
[3] Bajas, H. & Tommasini, D. (2022). "The SHiP spectrometer magnet – 
    Superconducting options". CERN-SHiP-NOTE-2022-001, EDMS 2440157.
    
[4] Tsuchiya, K. et al. (2017). "Critical current measurement of commercial 
    REBCO conductors at 4.2 K". Cryogenics 85, 1-7.
    
[5] Senatore, C. et al. (2024). "REBCO tapes for applications in ultra-high 
    fields: critical current surface and scaling relations". 
    Supercond. Sci. Technol. 37, 115013.
"""


def J_non_Cu_Nb3Sn(B, T, Eps=-0.006):
    """
    Critical current density for Nb3Sn on non-Cu cross-section.
    
    Formula:
        Jc = (C/B) · s(ε) · (1-t^1.52) · (1-t²) · b^p · (1-b)^q
    
    Parameters
    ----------
    B : float or array
        Magnetic field [T]
    T : float or array
        Temperature [K]
    Eps : float
        Applied strain [-] (default: -0.006, MADMACS convention,
        aligned with GlobalConfig)
        
    Returns
    -------
    J_non_Cu : float or array
        Critical current density [A/m²] on superconducting (non-Cu) area
        
    Reference
    ---------
    Corato et al. (2016), Table 2.1 - EU-DEMO WST strand parameters
    """
    B = np.atleast_1d(np.array(B, dtype=float))
    T = np.atleast_1d(np.array(T, dtype=float))
    
    # EU-DEMO WST strand parameters [Ref. 1]
    Ca1, Ca2 = 50.06, 0.0
    Eps0a = 0.00312
    Bc2m, Tcm = 33.24, 16.34      # [T], [K]
    C = 83075                      # [AT/mm²] on SC area
    p, q = 0.593, 2.156
    
    # Strain function s(ε)  [Eps0a > 0 by definition]
    s_eps = 1 + (Ca1 / (1 - Ca1 * Eps0a)) * (
        Eps0a - np.sqrt(Eps**2 + Eps0a**2)
    )
    
    # Critical temperature and field. The reduced values are clipped below 1
    # inside the formula and kept raw for the mask, which sets Jc = 0 beyond
    # the critical surface.
    Tc0_eps = Tcm * s_eps**(1/3)
    t_raw = T / Tc0_eps
    t = np.clip(t_raw, 0, 1 - 1e-10)
    
    Bc2_T_eps = Bc2m * s_eps * (1 - t**1.52)
    b_raw = B / Bc2_T_eps
    b = np.clip(b_raw, 0, 1 - 1e-10)
    
    # Jc formula
    Jc = (C / B) * s_eps * (1 - t**1.52) * (1 - t**2) * b**p * (1 - b)**q
    Jc = Jc * 1e6  # AT/mm² → A/m²
    Jc = np.where((t_raw >= 1) | (b_raw >= 1) | (B <= 0), 0.0, Jc)
    
    return np.squeeze(Jc)


def J_non_Cu_NbTi(B, T):
    """
    Critical current density for NbTi on non-Cu cross-section.
    
    Formula:
        Jc = (C0/B) · (1 - t^1.7)^γ · b^α · (1-b)^β
    
    Parameters
    ----------
    B : float or array
        Magnetic field [T]
    T : float or array
        Temperature [K]
        
    Returns
    -------
    J_non_Cu : float or array
        Critical current density [A/m²] on NbTi (non-Cu) area
        
    Reference
    ---------
    Corato et al. (2016), Section 2.2 - ITER/EU-DEMO parameters
    """
    B = np.atleast_1d(np.array(B, dtype=float))
    T = np.atleast_1d(np.array(T, dtype=float))
    
    # ITER/EU-DEMO parameters [Ref. 1]
    Tc0, Bc20 = 9.03, 14.61       # [K], [T]
    C0 = 168512                    # [A·T/mm²] on NbTi area
    alpha, beta, gamma = 1.0, 1.54, 2.1
    
    # Reduced values clipped below 1 inside the formula, kept raw for the
    # mask that sets Jc = 0 beyond the critical surface.
    t_raw = T / Tc0
    t = np.clip(t_raw, 0, 1 - 1e-10)
    Bc2_T = Bc20 * (1 - t**1.7)
    b_raw = B / Bc2_T
    b = np.clip(b_raw, 0, 1 - 1e-10)
    
    Jc = (C0 / B) * (1 - t**1.7)**gamma * b**alpha * (1 - b)**beta
    Jc = Jc * 1e6  # A/mm² → A/m²
    Jc = np.where((t_raw >= 1) | (b_raw >= 1) | (B <= 0), 0.0, Jc)
    
    return np.squeeze(Jc)


def J_non_Cu_REBCO(B, T, Tet=0, dataset='Fujikura_2019'):
    """
    Engineering current density for REBCO (non-copper cross-section).

    Multiple datasets are available, selected by the ``dataset`` parameter.
    The default 'Fujikura_2019' reflects the state of the art of modern
    high-performance tapes as of 2024.

    Parameters
    ----------
    B : float or array
        Magnetic field [T].
    T : float or array
        Temperature [K].
    Tet : float
        Field angle [rad]: 0 = B⊥tape (B//c-axis, minimum Ic),
        π/2 = B//tape (B//ab-plane, maximum Ic).
    dataset : str, optional
        REBCO tape dataset:

        'Fujikura_2019' (default)
            Parameters derived from the measurements of Senatore et al.,
            Supercond. Sci. Technol. 37 (2024) 115013 (the paper gives no
            closed-form Jc(B,T,theta) law; see _J_REBCO_Senatore2024).
            Fujikura EuBCO tapes with BHO artificial pinning (19-0007/19-0008).
            p=0.77, q=4.5 (Fig 8a, tape 19-0007); T*=22 K (Table 4, 19-0008);
            Bpeak(20K)=12.5 T (Table 5, 19-0007).
            Non-Cu Jc ~2000 A/mm² at 4.2 K, 19 T, B⊥tape (Fig 9a, 19-0008).
            Representative of modern high-performance APC tapes.

        'SuperOx_2019'
            Parameters derived from Senatore et al. (2024), as above.
            SuperOx YBCO tapes with native Y₂O₃ pinning (#337-R/#287-L).
            p=0.64, q=2.2 (Fig 8b, #337-R); T*=25 K (Table 4, #287-L);
            Bpeak(20K)=17 T (Table 5, #337-R).
            Non-Cu Jc ~2000 A/mm² at 4.2 K, 19 T, B⊥tape (Fig 9a, #337-R).
            Higher T*: retains more Jc at 20 K than Fujikura.
            Representative of modern large-batch native-pinning tapes.

        'Fleiter_2014'
            Fleiter & Ballarino (2014), CERN EDMS 1426239.
            Calibrated on Fujikura 12 mm tape (~2012–2014 vintage).
            Uses irreversibility-field form with angular interpolation.
            OUTDATED: underestimates modern (2019+) tapes by ~2× at 19 T.
            Retained for backward compatibility and conservative bounding.

    Returns
    -------
    Jc : float or array
        Non-copper engineering critical current density [A/m²].

    Notes
    -----
    Batch-to-batch variability: Senatore 2024 reports ±30% spread in Jc
    at 20 K / 20 T across batches of the same manufacturer.  The datasets
    here correspond to specific tape samples tested at UNIGE; actual tape
    performance should be confirmed by the manufacturer for each order.

    References
    ----------
    [2] Fleiter & Ballarino (2014), CERN EDMS 1426239.
    [3] Bajas & Tommasini (2022), CERN-SHiP-NOTE-2022-001, Table 3.
    [5] Senatore et al. (2024), Supercond. Sci. Technol. 37, 115013.
        Open Access: https://doi.org/10.1088/1361-6668/ad7f95
    """
    if dataset == 'Fleiter_2014':
        return _J_REBCO_Fleiter2014(B, T, Tet)
    elif dataset in ('Fujikura_2019', 'SuperOx_2019'):
        return _J_REBCO_Senatore2024(B, T, Tet, dataset)
    else:
        raise ValueError(
            f"Unknown REBCO dataset '{dataset}'. Choose from: "
            "'Fleiter_2014', 'Fujikura_2019', 'SuperOx_2019'."
        )


def _J_REBCO_Fleiter2014(B, T, Tet=0):
    """
    Fleiter & Ballarino (2014) REBCO scaling — Fujikura 12 mm tape (~2012).

    Irreversibility-field model with c-axis / ab-plane angular interpolation.
    Parameters from CERN EDMS 1426239 and Bajas & Tommasini (2022).

    Data vintage caveat: calibrated on ~2012–2014 Fujikura tapes.  Modern
    tapes (2019+) achieve 2–2.5× higher Jc at 19 T / 4.2 K due to improved
    artificial pinning (BHO nanorods).  Use 'Fujikura_2019' or 'SuperOx_2019'
    for modern tape performance.
    """
    B = np.atleast_1d(np.array(B, dtype=float))
    T = np.atleast_1d(np.array(T, dtype=float))
    
    # Geometry (Fujikura 12mm tape)
    w_tape = 12e-3      # Tape width [m]
    t_tape = 100e-6     # Total tape thickness [m]
    # 50 µm Hasteloy, 2 µm Ag, 2 µm REBCO, 40 µm Cu  -> ~ 100 µm in total
    t_tape_wCu = 60e-6  # tape thickness without Copper
    A_tape_non_Cu = w_tape * t_tape_wCu  # Cross-section [m²]
    
    # Fleiter 2014 parameters (Table 3, page 49 of Ref. [3])
    Tc0 = 93.0          # Critical temperature [K]
    n = 1.0
    
    # c-axis (B perpendicular to tape) parameters
    # Note: α scaled to match Tsuchiya (2017) Fujikura data at 12T, 4.2K
    Bi0c = 140.0        # Irreversibility field at T=0 [T]
    Alfc = 3.0e6 * w_tape    # [A·T] - calibrated to give Ic (~800-1000 A/mm² @ 12T)
    pc = 0.5
    qc = 2.5
    gamc = 2.44
    
    # ab-plane (B parallel to tape) parameters
    Bi0ab = 250.0       # [T]
    Alfab = 110e6 * w_tape   # [A·T] - scaled proportionally
    pab = 1.0
    qab = 5.0
    gamab = 1.63
    
    # Temperature exponents for ab-plane irreversibility field
    n1 = 1.4
    n2 = 4.45
    a_Bi = 0.1              # Additive correction in Biab(T) expression
    
    # Angular interpolation parameters. nu = 1.85 as published (Fleiter &
    # Ballarino 2014, listed in Pardo et al., arXiv:2509.06621, App. A).
    Nu = 1.85
    g0, g1, g2, g3 = 0.03, 0.25, 0.06, 0.058
    
    # Reduced temperature
    tred = T / Tc0
    
    # Irreversibility fields
    Bic = Bi0c * (1 - tred**n)
    Biab = Bi0ab * ((1 - tred**n1)**n2 + a_Bi * (1 - tred**n))
    
    # Reduced fields (clipped to avoid singularities)
    bredc = np.clip(B / Bic, 1e-10, 1 - 1e-10)
    bredab = np.clip(B / Biab, 1e-10, 1 - 1e-10)
    
    # Critical currents [A] for each orientation
    Icc = (Alfc / B) * bredc**pc * (1 - bredc)**qc * (1 - tred**n)**gamc
    Icab = (Alfab / B) * bredab**pab * (1 - bredab)**qab * \
           ((1 - tred**n1)**n2 + a_Bi * (1 - tred**n))**gamab
    
    # Angular interpolation between c-axis and ab-plane
    g = g0 + g1 * np.exp(-g2 * np.exp(g3 * T) * B)
    Ic = Icc + (Icab - Icc) / (1 + (np.abs(Tet - np.pi/2) / g)**Nu)
    
    # Convert to engineering Jc on tape cross-section
    Jc = Ic / A_tape_non_Cu
    
    # Zero outside the valid range: above Tc, or above both irreversibility
    # fields (c-axis and ab-plane components both vanish there)
    Jc = np.where((tred >= 1) | (B <= 0) | ((B >= Bic) & (B >= Biab)), 0.0, Jc)
    
    return np.squeeze(Jc)


def _J_REBCO_Senatore2024(B, T, Tet=0, dataset='Fujikura_2019'):
    """
    REBCO Jc law built from the measurements of Senatore et al. (2024).

    The paper provides the ingredients, not a closed-form Jc(B,T,theta) law.
    This function assembles them: exponential T dependence (Eq. 3, Table 4),
    Dew-Hughes pinning-force shape (Sec. 4.3, Fig. 8), a transport anchor
    (Fig. 9a) and a simplified anisotropy (Table 2). Two choices are ours:
    the field is normalised to Birr(T) instead of the paper's Bpeak, with
    Birr(T) fitted so that Bpeak = Birr p/(p+q) reproduces Table 5; and the
    angular dependence is a sin^2 interpolation, not the Hilton fit
    (Eqs. 1-2). Cite as "parameters derived from Senatore et al. (2024)".

    Model: Dew-Hughes pinning-force scaling with exponential T dependence.

        Jc(B,T) = Jc_ref × exp(-(T - T_ref) / T*) × fp(B,T) / fp(B_ref, T_ref)

    where the pinning-force function (proportional to Fp/B) is:
        fp(B,T) = b^(p-1) × (1-b)^q,   b = B / Birr(T)

    and the irreversibility field decreases with temperature as:
        Birr(T) = Birr0 × (1 - (T/Tc)^n1)^n2

    The model is anchored at a reference point (B_ref, T_ref) where
    the non-Cu Jc is known from transport measurements (Fig. 9 of [5]).

    Angular dependence (simplified): at angles other than B⊥tape (Tet≠0),
    the c-axis Jc is multiplied by an empirical anisotropy factor
    Γ(B) = 1 + k × B^m, fitted on Table 2 of [5] (Fujikura; assumed for SuperOx):
        Jc(B,T,θ) = Jc_c(B,T) × [1 + (Γ(B)-1) × sin²(θ)]
    This is a simplified model; for detailed angular studies, the full
    Hilton model (Eq. 1-2 of [5]) should be used.

    Accuracy (validated against Senatore 2024 Fig. 9 and text data):
      - At 4.2 K / 14-19 T: ±10% (anchored at B_ref).
      - At 4.2 K / 6-10 T:  ±20% (fp shape extrapolation from 20-77 K data).
      - At 20 K:  tape-dependent bias due to the fp(B,T)/fp(B_ref,T_ref)
        ratio picking up extra T-dependence through Birr(T).
        SuperOx (Birr0=84 T, small Birr drop 4K→20K):  ±5% at 19 T.
        Fujikura (Birr0=187 T, large Birr drop 4K→20K): −20 to −25% at 19 T.
        This bias is conservative for magnet design (underestimates Jc →
        overestimates required winding-pack thickness).

    Note on the fp/fp_ref factorisation and absence of explicit 1/Birr(T):
        In the standard Dew-Hughes formalism, Jc ∝ Fp_max(T)/Birr(T) × fp(B,T).
        Here, the combined [Fp_max(T)/Birr(T)] variation is implicitly captured
        by exp(-ΔT/T*).  However, T* was measured from total Jc(T) at fixed
        B = 1-6 T (Table 4 of [5]), where the fp ratio is close to 1.
        At higher B (where b = B/Birr deviates more between 4.2 K and 20 K),
        the fp ratio introduces additional T-suppression not absorbed by T*.
        The effect scales with the fractional Birr drop: negligible for tapes
        with low Birr0, significant for tapes with high Birr0.

    Parameters derived from Senatore et al. SST 37 (2024) 115013:
    ----------------------------------------------------------------
    The tape samples differ between figures and tables of the paper; the
    sample behind each value is given in brackets.

    Fujikura_2019 (EuBCO, BHO artificial pinning):
        p=0.77, q=4.5         [Fig 8a, sample 19-0007, fit over 20-77 K;
                               19-0008 gives p=0.74, q=4.4, which changes
                               Jc by < 0.5 % once Birr0 is refitted]
        Birr0=187 T            [our fit: Bpeak = Birr p/(p+q) on Table 5,
                               19-0007; gives Bpeak(20 K) = 12.5 T]
        n1=0.40, n2=1.0       [our fit, Birr temperature dependence]
        T*=22 K                [Table 4, 19-0008: 21.0-24.2 K over 1-6 T]
        Jc_ref=2000 A/mm²     [Fig 9a, 19-0008: non-Cu Jc at 19 T, 4.2 K]
        k_Gamma, m_Gamma      [our fit of Table 2, 19-0008 at 4.2 K:
                               Gamma = 2.0/2.5/2.9/3.4 at 6/10/14/18 T,
                               fit gives 1.94/2.41/2.85/3.26]

    SuperOx_2019 (YBCO, native Y₂O₃ pinning):
        p=0.64, q=2.2         [Fig 8b, sample #337-R]
        Birr0=83.6 T           [our fit on Table 5, #337-R: Bpeak(20 K) = 17 T]
        n1=2.0, n2=2.18       [our fit, Birr temperature dependence]
        T*=25 K                [Table 4, sample #287-L: 23.7-25.5 K]
        Jc_ref=2000 A/mm²     [Fig 9a, #337-R: non-Cu Jc at 19 T, 4.2 K]
        k_Gamma, m_Gamma      [ASSUMED: Table 2 has no SuperOx data]

    Validity: the pinning scaling is fitted at 20-77 K and T* at 1-6 T; use
    at 4.2-20 K and 10-20 T relies on the 19 T / 4.2 K anchor.

    Reference
    ---------
    [5] Senatore C., Bonura M., Bagni T., Supercond. Sci. Technol. 37
        (2024) 115013. https://doi.org/10.1088/1361-6668/ad7f95
    """
    B = np.atleast_1d(np.asarray(B, dtype=float))
    T = np.atleast_1d(np.asarray(T, dtype=float))

    # ── Parameter sets ────────────────────────────────────────────────
    _PARAMS = {
        'Fujikura_2019': dict(
            p=0.77, q=4.5,
            Birr0=187.0, n1=0.40, n2=1.0, Tc=93.0,
            T_star=22.0,
            Jc_ref=2000e6, B_ref=19.0, T_ref=4.2,
            k_Gamma=0.224, m_Gamma=0.80,
        ),
        'SuperOx_2019': dict(
            p=0.64, q=2.2,
            Birr0=83.6, n1=2.0, n2=2.18, Tc=93.0,
            T_star=25.0,
            Jc_ref=2000e6, B_ref=19.0, T_ref=4.2,
            k_Gamma=0.25, m_Gamma=0.75,
        ),
    }

    par = _PARAMS[dataset]
    p, q = par['p'], par['q']
    Birr0, n1, n2, Tc = par['Birr0'], par['n1'], par['n2'], par['Tc']
    T_star = par['T_star']
    Jc_ref, B_ref, T_ref = par['Jc_ref'], par['B_ref'], par['T_ref']

    # ── Irreversibility field Birr(T) ─────────────────────────────────
    def _Birr(T_):
        t = np.clip(T_ / Tc, 0, 1 - 1e-10)
        return Birr0 * np.maximum((1 - t**n1)**n2, 0.0)

    # ── Pinning-force function fp(B,T) ∝ Fp/B ────────────────────────
    def _fp(B_, T_):
        Bi = _Birr(T_)
        b = np.clip(B_ / np.maximum(Bi, 1e-10), 1e-10, 1 - 1e-10)
        return b**(p - 1) * (1 - b)**q

    # Normalisation: fp at the reference (B_ref, T_ref) point
    fp_ref = _fp(B_ref, T_ref)

    # ── c-axis Jc (B ⊥ tape, minimum Ic) ─────────────────────────────
    Jc_c = Jc_ref * np.exp(-(T - T_ref) / T_star) * _fp(B, T) / fp_ref

    # ── Angular dependence (simplified) ───────────────────────────────
    # Anisotropy ratio Γ(B) = Ic(ab-plane) / Ic(c-axis)
    # Fitted on Table 2 of Senatore (2024) at 4.2 K (Fujikura 19-0008).
    # Table 2 has no SuperOx data: the SuperOx values are assumed.
    # Γ increases with B and with T; the T-dependence is neglected here
    # for simplicity (Γ(20K) ≈ 1.3 × Γ(4.2K) at 18 T).
    if np.any(Tet != 0):
        k, m = par['k_Gamma'], par['m_Gamma']
        Gamma = 1.0 + k * np.maximum(B, 0.0)**m
        Jc = Jc_c * (1.0 + (Gamma - 1.0) * np.sin(Tet)**2)
    else:
        Jc = Jc_c

    # ── Zero outside valid range ──────────────────────────────────────
    Jc = np.where((T >= Tc) | (B <= 0) | (B >= _Birr(T)), 0.0, Jc)

    return np.squeeze(Jc)


#%% Current density verification


if __name__ == "__main__":
    # Superconductor Jc scaling laws: NbTi, Nb3Sn, REBCO — MAGLAB benchmark
    import D0FUS_BIB.D0FUS_figures as figs
    figs.plot_Jc_scaling()

#%% Print
        
if __name__ == "__main__":
    print("##################################################### Cu Model ##########################################################")

#%% Copper Stabilizer Sizing for CICC Conductors
"""
Copper Stabilizer Sizing for CICC Conductors
=============================================

This module provides functions to size the copper stabilizer fraction in 
Cable-In-Conduit Conductors (CICC) based on quench protection requirements.

The approach follows the Maddock (adiabatic hot-spot) criterion: during a quench,
the conductor must survive the thermal transient without exceeding a maximum 
temperature. This sets a maximum allowable current density in the copper stabilizer,
which in turn determines the required Cu/SC ratio.

Physical basis:
    - During quench, current transfers from SC to Cu stabilizer
    - Adiabatic assumption: no heat removal during the fast transient
    - Energy balance: ∫ρJ²dt = ∫Cp·dT  →  J²·t_dump = Z(T_hotspot)
    - Joule integral: Z(T) = ∫(Cp/ρ)dT from T_op to T_hotspot

References
----------
[1] Maddock, B. J., et al. (1969). "Superconductive composites: heat transfer 
    and steady state stabilization". Cryogenics 9(4), 261-273.
[2] Mitchell, N., et al. (2008). "The ITER Magnet System". 
    IEEE Trans. Appl. Supercond. 18(2), 435-440.
[3] Torre, A. "Superconductors for Fusion". CEA Lecture Notes.
"""

# =============================================================================
# COPPER MATERIAL PROPERTIES
# =============================================================================

def get_copper_properties(T, B, RRR):
    """
    Copper resistivity and volumetric heat capacity.
    
    Parameters
    ----------
    T : float or ndarray
        Temperature [K]
    B : float
        Magnetic field [T]
    RRR : float
        Residual Resistivity Ratio (GlobalConfig default: 300)
        
    Returns
    -------
    rho : float or ndarray
        Electrical resistivity [Ω·m]
    cp_vol : float or ndarray
        Volumetric heat capacity [J/(m³·K)]
        
    Notes
    -----
    Source: CryoSoft/THEA library (rCopper.m, MAGRCU.m, cCopper.m)
    Valid range: 0.1-1000 K, 0-30 T, RRR 1.5-3000
    
    Includes magnetoresistance effect (Kohler's rule).
    """
    # Clamp inputs to valid range
    TT = np.clip(np.asarray(T, dtype=float), 0.1, 1000.0)
    R = max(1.5, min(RRR, 3000.0))
    BB = max(0.0, min(B, 30.0))
    
    # --- Resistivity ---
    RHO273 = 1.54e-8  # Resistivity at 273 K [Ω·m]
    P1, P2, P3, P4, P5, P6, P7 = 0.1171e-16, 4.49, 3.841e10, -1.14, 50.0, 6.428, 0.4531
    
    # Zero-temperature resistivity (impurity scattering)
    rhoZero = RHO273 / (R - 1.0)
    
    # Ideal resistivity (phonon scattering)
    arg = np.minimum((P5 / TT)**P6, 30.0)
    rhoI = P1 * TT**P2 / (1.0 + P1 * P3 * TT**(P2 + P4) * np.exp(-arg))
    
    # Matthiessen's rule with deviation term
    rhoI0 = P7 * rhoI * rhoZero / (rhoI + rhoZero)
    rho0 = rhoZero + rhoI + rhoI0
    
    # Magnetoresistance (Kohler's rule)
    RHORRR = 2.37e-8
    A1, A2, A3, A4 = 0.382806e-3, 1.32407, 0.167634e-2, 0.789953
    rhoIce = RHO273 + RHORRR / R
    brr = np.minimum(BB * rhoIce / rho0, 40.0e3)
    magR = np.where(brr > 1, A1 * brr**A2 / (1.0 + A3 * brr**A4) + 1.0, 1.0)
    
    rho = magR * rho0
    
    # --- Heat capacity ---
    DENSITY = 8900.0  # kg/m³
    T0, T1 = 10.4529369, 48.26583891
    
    Cp = np.where(
        TT <= T0,
        0.01188007*TT - 0.00050323*TT**2 + 0.00075762*TT**3,
        np.where(
            TT <= T1,
            -5.03283229 + 1.27426834*TT - 0.11610718*TT**2 + 0.00522402*TT**3 - 5.2996e-5*TT**4,
            (-65.07570094*TT / (1.833505318 + TT)**0.518553624 +
             624.7552517*TT**3 / (16.55124429 + TT)**2.855560719 +
             0.529512119*TT**4 / (-0.000101401 + TT)**2.983928329)))
    
    cp_vol = np.maximum(Cp, 0) * DENSITY
    
    if np.ndim(T) == 0:
        return float(rho), float(cp_vol)
    return rho, cp_vol


def compute_quench_integral(T_op, T_hotspot, B, RRR, n_steps=200):
    """
    Joule integral Z(T) = ∫(Cp/ρ)dT for the adiabatic hot-spot criterion.
    
    Parameters
    ----------
    T_op : float
        Operating temperature [K]
    T_hotspot : float
        Maximum allowable hot-spot temperature [K]
    B : float
        Magnetic field [T]
    RRR : float
        Residual Resistivity Ratio (GlobalConfig default: 300)
    n_steps : int
        Number of integration steps (default: 200)
        
    Returns
    -------
    Z : float
        Joule integral [A²·s/m⁴]
        
    Reference
    ---------
    Wilson M.N., "Superconducting Magnets", Oxford (1983), Sec. 9.5
        (adiabatic hot-spot temperature / Z-function).
    Iwasa Y., "Case Studies in Superconducting Magnets", 2nd ed. (2009).
    """
    temp_array = np.linspace(T_op, T_hotspot, n_steps)
    
    # Cp/rho at all temperature points in one array evaluation, then the
    # trapezoidal rule
    rho_arr, cp_arr = get_copper_properties(temp_array, B, RRR)
    Z = np.trapezoid(cp_arr / rho_arr, temp_array)
    
    return Z


# =============================================================================
# MAGNETIC ENERGY CALCULATIONS
# =============================================================================


def _bore_log_integral(R, Z):
    """
    Integral of dR dZ / R over the region enclosed by the closed contour
    (R, Z), by Green's theorem: oint ln(R) dZ, trapezoidal on each segment.
    """
    R_next, Z_next = np.roll(R, -1), np.roll(Z, -1)
    return abs(np.sum(0.5 * (np.log(R) + np.log(R_next)) * (Z_next - Z)))


# Gauss-Legendre rule (nodes and weights on [-1, 1]) of the winding-pack
# depth integral of calculate_E_mag_TF.
_EMAG_GL_T, _EMAG_GL_W = np.polynomial.legendre.leggauss(4)


def calculate_E_mag_TF(B_max, a, b, R0, c, Delta_TF, c_WP, c_BP):
    """
    Magnetic energy stored in the toroidal field, bore and winding pack.

    Axisymmetric limit: B = mu0 NI / (2 pi R), NI being the ampere-turns
    linked at the point. B_max sits on the plasma face of the winding pack,
    at R_e = R0 - a - b - c_BP, behind the backplate cover if any.

    - Bore, enclosed by the plasma face of the winding pack (the cover
      included, it carries no current): B = B_max R_e / R.
    - Winding pack, at depth s from its plasma face: NI falls as in the
      thick cylinder of Winding_Pack_refined (uniform smeared current
      density, docs app:B_thick),
          f(s) = ((R_e - s)^2 - R_i^2) / (R_e^2 - R_i^2),  R_i = R_e - c_WP.
      The winding cross-section is constant along the coil, so f(s) holds
      all around the Princeton-D.
    - Nose: no field.

    With G(s) = iint dR dZ / R over the region enclosed by the contour at
    depth s, an integration by parts gives

        E_mag = (pi (B_max R_e)^2 / mu0) * int_0^c_WP w(s) G(s) ds,
        w(s) = -d(f^2)/ds,  int_0^c_WP w(s) ds = 1,

    the bore integral averaged over the depth of the winding pack. G(s) is
    the Green integral of the coil contour offset by c_BP + s. The 4-point
    Gauss-Legendre rule in s is converged to 1e-8 up to c_WP / R_e = 0.7.

    Parameters
    ----------
    B_max    : float  Peak toroidal field at R_e [T].
    a, b, R0 : float  Plasma minor radius, inboard build, major radius [m].
    c        : float  TF inboard radial thickness [m].
    Delta_TF : float  Outboard port-access clearance [m] (Number_TF_coils).
    c_WP     : float  Winding-pack (current-carrying) thickness [m]. c_WP = 0
                      gives the bore alone, used before c_WP is known.
    c_BP     : float  Backplate cover between the plasma face of the coil
                      and its winding pack [m], 0 without cover (f_TF_cover).

    Returns
    -------
    E_mag : float  Magnetic energy [J], NaN for a non-viable geometry.

    References
    ----------
    Wilson, Superconducting Magnets (1983), ch. 9 (stored energy);
    File, Mills & Sheffield, IEEE Trans. Nucl. Sci. 18 (1971) 277 (shape).
    """
    R_e = R0 - a - b - c_BP
    *_, R_face, Z_face = f_TF_cross_section(a, b, R0, c, Delta_TF)
    if not (np.all(np.isfinite(R_face)) and np.all(R_face > 0) and R_e > 0):
        return np.nan

    def _G(s):
        # Region enclosed by the contour at depth s behind the cover
        return _bore_log_integral(*_offset_contour(R_face, Z_face, -(c_BP + s)))

    E_unit = np.pi * (B_max * R_e)**2 / μ0
    if c_WP <= 0.0:
        return E_unit * _G(0.0)

    # Depth average of G with the weight w(s) of the thick-cylinder profile
    R_i = R_e - c_WP
    s = 0.5 * c_WP * (_EMAG_GL_T + 1.0)
    w = 4.0 * (R_e - s) * ((R_e - s)**2 - R_i**2) / (R_e**2 - R_i**2)**2
    G = np.array([_G(s_k) for s_k in s])
    return E_unit * 0.5 * c_WP * np.sum(_EMAG_GL_W * w * G)



def calculate_E_mag_CS(B_max, r_in_CS, r_out_CS, H_CS):
    """
    Magnetic energy stored in Central Solenoid (bore + winding pack).

    Assumes a long thick solenoid with uniform engineering current density J,
    giving a linear radial field profile:
        B(r) = B_max                           for r < r_in   (bore)
        B(r) = B_max × (r_out - r) / d         for r_in ≤ r ≤ r_out  (winding)
    where d = r_out - r_in.

    The total stored energy (bore + winding) is computed analytically:
        E_mag = (π H B_max² / μ₀) × [r_in²/2 + r_out×d/3 - d²/4]

    Parameters
    ----------
    B_max : float
        Peak magnetic field at CS inner radius [T].
        Mapping to the CS hardware capacity demand follows the
        full bipolar swing convention (uniform J_smear = J_max * alpha thick solenoid):
            B_max = 3 Ψ_CS / [2 π (r_out² + r_out r_in + r_in²)]
        where Ψ_CS is the hardware capacity demand obtained from the
        plasma demand via Ψ_CS = Ψ_plasma / f_swing_usable
        (see _CS_geometry_init).
    r_in_CS : float
        Inner radius of CS winding pack [m].
    r_out_CS : float
        Outer radius of CS winding pack [m].
    H_CS : float
        Total height of CS [m].

    Returns
    -------
    E_mag : float
        Total magnetic energy [J], including bore + winding contributions.

    Notes
    -----
    The bore energy (B uniform at B_max) can dominate for thin CS (r_in >> d).
    For quench protection, the total stored energy is needed because the CS
    self-inductance includes flux linkage through the bore.

    Derivation
    ----------
    E_bore    = B_max²/(2μ₀) × π r_in² H
    E_winding = (πH B_max²)/(μ₀ d²) × ∫_{r_in}^{r_out} (r_out-r)² r dr
              = (πH B_max²/μ₀) × [r_out d/3 - d²/4]
              (using ∫ (Ro-r)² r dr = Ro d³/3 - d⁴/4 via substitution u = Ro-r)
    E_total   = E_bore + E_winding
    """
    d = r_out_CS - r_in_CS
    if d <= 0 or H_CS <= 0:
        return 0.0
    return (np.pi * H_CS * B_max**2 / μ0) * (r_in_CS**2 / 2.0
                                               + r_out_CS * d / 3.0
                                               - d**2 / 4.0)


# =============================================================================
# QUENCH PROTECTION
# =============================================================================

def calculate_t_dump(E_mag, I_cond, V_max, N_sub, tau_h):
    """
    Effective discharge time for hot-spot criterion.
    
    The dump circuit is characterized by:
        - Dump resistor: R_dump = V_max / I_cond
        - Coil inductance: L = 2 × E_mag / I_cond²
        - Discharge time constant: τ_dis = L / (N_sub × R_dump)
    
    The effective time for the adiabatic hot-spot criterion:
        t_dump = τ_h + τ_dis / 2
    
    Parameters
    ----------
    E_mag : float
        Total magnetic energy [J]
    I_cond : float
        Operating current per conductor [A]
    V_max : float
        Maximum voltage to ground [V]
        Typical: 5-10 kV
    N_sub : int or float
        Number of subdivisions in protection circuit.
        Each subdivision has its own dump resistor.
    tau_h : float
        Detection + holding time before discharge [s]
        Typical: 2-5 s (LTS), 10-20 s (HTS)
        
    Returns
    -------
    t_dump : float
        Effective discharge time for hot-spot calculation [s]
        
    Reference
    ---------
    Torre, A. CEA Lecture Notes
    
    Note
    ---------
    Voltage convention :
    V_max here refers to the terminal voltage across the dump resistor
    (i.e. V_terminal = I_cond × R_dump), NOT the voltage to ground.
    For a symmetrically grounded circuit, the voltage to ground is:
        V_to_ground = V_terminal / 2
    ITER TF:  V_terminal ≈ 10–12 kV  →  V_to_ground ≈ 5–6 kV  [Fink 2005]
    ITER CS:  V_terminal ≈  6.3 kV   →  V_to_ground ≈ 3.2 kV  [Duchateau 2009]
    EU DEMO:  V_terminal ≈ 10 kV     →  V_to_ground ≈ 5 kV    [Novello 2019]
    A conservative default of 10 kV (terminal) is chosen
    """
    tau_dis = 2 * E_mag / (I_cond * V_max * N_sub)
    t_dump = tau_h + tau_dis / 2
    return t_dump


# =============================================================================
# CABLE FRACTION SIZING
# =============================================================================

def size_cable_fractions(J_non_Cu, B_peak, T_op, t_dump,
                         T_hotspot, f_He_pipe, f_void, f_In_cable, RRR, f_In_WP=0.0):
    """
    Calculate cable composition based on quench protection
    (adiabatic hot-spot criterion).

    The non-steel cross-section ("wost") of a CICC-like conductor is
    decomposed into four zones at the top level:

        wost = Cable insul. + WP insul. + He pipe   + Active zone
             = f_In_cable   + f_In_WP   + f_He_pipe + f_active
             with f_active = 1 - f_In_cable - f_In_WP - f_He_pipe

    f_In_cable is the turn wrap around each conductor, f_In_WP the
    winding-pack insulation and clearances. Both are inert and additive.

    Inside the active zone, strands (SC + Cu) are packed with an
    interstitial void fraction used for helium cooling in LTS conductors:

        Active zone = Void (interstitial He) + Strands (SC + Cu)
                    = f_void * f_active      + (1 - f_void) * f_active

    Typical values
    --------------
    LTS (Nb3Sn, NbTi) : f_He_pipe ~ 0.05-0.10, f_void = 0.33
    HTS (REBCO)        : f_He_pipe ~ 0.05-0.10, f_void = 0.00

    Parameters
    ----------
    J_non_Cu : float
        Critical current density on non-Cu cross-section [A/m²].
    B_peak : float
        Peak magnetic field at conductor [T].
    T_op : float
        Operating temperature [K].
    t_dump : float
        Effective discharge time [s] (from calculate_t_dump).
    T_hotspot : float
        Maximum allowable hot-spot temperature [K].
    f_He_pipe : float
        Fraction of wost dedicated to the helium cooling pipe/channel [-].
    f_void : float
        Interstitial void fraction inside the active strand bundle [-].
        LTS (NbTi, Nb3Sn): ~0.33;  HTS (REBCO): 0.00.
    f_In_cable : float
        Insulation fraction in wost [-].
    RRR : float
        Copper Residual Resistivity Ratio.

    Returns
    -------
    dict
        f_sc      : float - Superconductor volume fraction (wost) [-]
        f_cu      : float - Copper volume fraction (wost) [-]
        f_He_pipe : float - Helium pipe fraction (wost) [-]
        f_void    : float - Interstitial void fraction (wost) [-]
        f_He      : float - Total helium fraction (pipe + void) (wost) [-]
        f_In_cable      : float - Insulation fraction (wost) [-]
        J_wost    : float - Current density on non-steel area [A/m²]

    Notes
    -----
    "wost" = Without Steel.  All fractions are relative to the non-steel
    cross-section and sum to 1.0:
        f_In_cable + f_He_pipe + f_In_WP + f_void_wost + f_sc + f_cu = 1.0

    References
    ----------
    [1] Wilson M.N., "Superconducting Magnets", Oxford (1983), Sec. 9.5
        - adiabatic hot-spot criterion
    [2] Mitchell et al. (2008) - ITER magnet design
    """
    # Joule integral from T_op to T_hotspot
    Z = compute_quench_integral(T_op, T_hotspot, B_peak, RRR)

    # Maximum Cu current density (adiabatic criterion)
    J_cu_max = np.sqrt(Z / t_dump)

    # Required Cu/SC ratio from quench protection
    ratio_cu_sc = J_non_Cu / J_cu_max

    # ── Hierarchical area decomposition in wost ──
    # Level 1: cable insulation + WP insulation + He pipe + active zone.
    f_active = 1.0 - f_In_cable - f_In_WP - f_He_pipe
    if f_active <= 0.0:
        raise ValueError(
            f"Non-physical cable composition: f_In_cable ({f_In_cable}) + "
            f"f_In_WP ({f_In_WP}) + f_He_pipe ({f_He_pipe}) >= 1. Check the "
            f"input deck: pre-v2.3 decks fold the WP allowance into f_In.")

    # Level 2: inside active zone — interstitial void + strands
    f_strand_in_active = 1.0 - f_void

    # Level 3: inside strands — SC + Cu split by quench protection
    f_sc_in_strand = 1.0 / (1.0 + ratio_cu_sc)
    f_cu_in_strand = 1.0 - f_sc_in_strand

    # ── Convert all fractions to wost reference ──
    f_strand_wost = f_strand_in_active * f_active
    f_void_wost   = f_void * f_active

    f_sc = f_sc_in_strand * f_strand_wost
    f_cu = f_cu_in_strand * f_strand_wost

    # Total helium = dedicated pipe + interstitial void
    f_He_total = f_He_pipe + f_void_wost

    # Current density on non-steel area
    J_wost = J_non_Cu * f_sc

    return {
        "f_sc":      f_sc,
        "f_cu":      f_cu,
        "f_He_pipe": f_He_pipe,
        "f_void":    f_void_wost,
        "f_He":      f_He_total,
        "f_In_cable":      f_In_cable,
        "f_In_WP":     f_In_WP,
        "J_wost":    J_wost,
    }

#%% Print
        
if __name__ == "__main__":
    print("##################################################### J_cable Model ##########################################################")

#%% Final cable current density

# =============================================================================
# CABLE CURRENT DENSITY
# =============================================================================

def _compute_cable_current_density_core(
    sc_type,
    B_peak,
    T_op,
    E_mag,
    I_cond,
    V_max,
    N_sub,
    tau_h,
    f_He_pipe,
    f_void,
    f_In_cable,
    T_hotspot,
    RRR,
    Marge_T_He,
    Marge_T_Nb3Sn,
    Marge_T_NbTi,
    Marge_T_REBCO,
    Eps,
    Tet,
    J_wost_Manual=None,
    f_In_WP=0.0,
):
    """
    Core computation function for cable current density calculations.
    
    This function contains the actual physics calculations for determining
    the overall current density in superconducting cables, including the
    fraction of superconductor, copper, helium, and insulation.
    
    Parameters
    ----------
    sc_type : str
        Superconductor type ('Nb3Sn', 'NbTi', 'REBCO', 'REBCO_Fujikura2019', 'REBCO_SuperOx2019', 'REBCO_Fleiter2014', 'Manual'). 'REBCO' defaults to Fujikura_2019 (Senatore 2024).
    B_peak : float
        Peak magnetic field at conductor location [T]
    T_op : float
        Operating temperature [K]
    E_mag : float
        Magnetic energy stored in the coil system [J]
    I_cond : float
        Conductor current [A]
    V_max : float
        Maximum terminal voltage during quench [V]
    N_sub : int
        Number of subcables in the cable
    tau_h : float
         Detection + holding time before discharge [s]
    f_He : float
        Helium fraction in cable [-]
    f_In_cable : float
        Insulation fraction in cable [-]
    T_hotspot : float
        Maximum allowable hotspot temperature [K]
    RRR : float
        Residual resistivity ratio of copper [-]
    Marge_T_He : float
        Temperature margin for helium cooling [K]
    Marge_T_Nb3Sn : float
        Temperature margin for Nb3Sn superconductor [K]
    Marge_T_NbTi : float
        Temperature margin for NbTi superconductor [K]
    Marge_T_REBCO : float
        Temperature margin for REBCO superconductor [K]
    Eps : float
        Strain for Nb3Sn superconductor [-]
    Tet : float
        Field angle for REBCO [rad]
    J_wost_Manual : float, optional
        Manual override for overall current density [A/m²]
        If provided, skips automatic calculation
    
    Returns
    -------
    dict
        Dictionary containing:
        - 'J_non_Cu': Critical current density on SC area [A/m²]
        - 'J_wost': Overall current density in cable [A/m²]
        - 'f_sc': Superconductor fraction [-]
        - 'f_cu': Copper fraction [-]
        - 'f_He': Helium fraction [-]
        - 'f_In_cable': Insulation fraction [-]
        - 't_dump': Effective discharge time [s]
    
    Notes
    -----
    This is the core computational function that should NOT be called directly.
    Use calculate_cable_current_density() instead, which handles caching.
    
    The function calculates the required current density based on:
    - Critical current density of the superconductor (field and temperature dependent)
    - Thermal stability requirements (hotspot temperature limit)
    - Quench protection constraints (maximum terminal voltage)
    
    "wost" = Without Steel. The steel jacket fraction is sized separately
    based on mechanical stress requirements (Lorentz forces, thermal stress).
    """
    
    # Guard against invalid inputs (NaN propagation prevention)
    if np.isnan(B_peak) or np.isnan(E_mag) or np.isnan(N_sub):
        f_active = 1.0 - f_In_cable - f_He_pipe - f_In_WP
        return {
            'J_non_Cu': 0,
            'J_wost': 0,
            'f_sc': 0,
            'f_cu': 0,
            'f_He_pipe': f_He_pipe,
            'f_void': f_void * f_active,
            'f_He': f_He_pipe + f_void * f_active,
            'f_In_cable': f_In_cable,
            't_dump': np.nan,
        }
    
    # 1. Superconductor critical current density
    if sc_type == "Manual":
        # J_wost is imposed, so the SC / Cu split of the strands is unknown.
        # The input fractions (He pipe, void, insulation) are kept, and the
        # whole strand area is booked as superconductor, so that the cable
        # volumes and masses stay defined.
        f_active = 1.0 - f_In_cable - f_He_pipe - f_In_WP
        return {
            'J_non_Cu': np.nan,
            'J_wost': J_wost_Manual,
            'f_sc': f_active * (1.0 - f_void),
            'f_cu': 0.0,
            'f_He_pipe': f_He_pipe,
            'f_void': f_void * f_active,
            'f_He': f_He_pipe + f_void * f_active,
            'f_In_cable': f_In_cable,
            't_dump': calculate_t_dump(E_mag, I_cond, V_max, N_sub, tau_h),
        }
    elif sc_type == "Nb3Sn":
        T_eff = T_op + Marge_T_He + Marge_T_Nb3Sn
        J_non_Cu = J_non_Cu_Nb3Sn(B_peak, T_eff, Eps)
        
    elif sc_type == "NbTi":
        T_eff = T_op + Marge_T_He + Marge_T_NbTi
        J_non_Cu = J_non_Cu_NbTi(B_peak, T_eff)
        
    elif sc_type == "REBCO":
        T_eff = T_op + Marge_T_He + Marge_T_REBCO
        J_non_Cu = J_non_Cu_REBCO(B_peak, T_eff, Tet, dataset='Fujikura_2019')
        
    elif sc_type == "REBCO_Fujikura2019":
        T_eff = T_op + Marge_T_He + Marge_T_REBCO
        J_non_Cu = J_non_Cu_REBCO(B_peak, T_eff, Tet, dataset='Fujikura_2019')
        
    elif sc_type == "REBCO_SuperOx2019":
        T_eff = T_op + Marge_T_He + Marge_T_REBCO
        J_non_Cu = J_non_Cu_REBCO(B_peak, T_eff, Tet, dataset='SuperOx_2019')
        
    elif sc_type == "REBCO_Fleiter2014":
        T_eff = T_op + Marge_T_He + Marge_T_REBCO
        J_non_Cu = J_non_Cu_REBCO(B_peak, T_eff, Tet, dataset='Fleiter_2014')
        
    else:
        raise ValueError(f"Unknown superconductor: {sc_type}")
    
    # Handle case where SC is beyond critical surface
    if J_non_Cu <= 0:
        f_active = 1.0 - f_In_cable - f_He_pipe - f_In_WP
        return {
            'J_non_Cu': 0,
            'J_wost': 0,
            'f_sc': 0,
            'f_cu': 0,
            'f_He_pipe': f_He_pipe,
            'f_void': f_void * f_active,
            'f_He': f_He_pipe + f_void * f_active,
            'f_In_cable': f_In_cable,
            't_dump': np.inf,
        }
    
    # 2. Effective discharge time
    t_dump = calculate_t_dump(E_mag, I_cond, V_max, N_sub, tau_h)
    
    # 3. Size all non-steel fractions (SC, Cu, He pipe, void, Ins)
    result = size_cable_fractions(
        J_non_Cu=J_non_Cu,
        B_peak=B_peak,
        T_op=T_op,
        t_dump=t_dump,
        T_hotspot=T_hotspot,
        f_He_pipe=f_He_pipe,
        f_void=f_void,
        f_In_cable=f_In_cable,
        RRR=RRR,
        f_In_WP=f_In_WP,
    )
    
    return {
        'J_non_Cu': J_non_Cu,
        'J_wost': result['J_wost'],
        'f_sc': result['f_sc'],
        'f_cu': result['f_cu'],
        'f_He_pipe': result['f_He_pipe'],
        'f_void': result['f_void'],
        'f_He': result['f_He'],
        'f_In_cable': result['f_In_cable'],
        't_dump': t_dump,
    }



# Plain dict cache replacing @lru_cache — a dict is always picklable by
# cloudpickle, unlike lru_cache wrappers whose identity changes on module
# reload (which caused PicklingError in joblib parallel scans). Bounded to
# _CABLE_CACHE_MAX entries, the oldest entry being dropped first, so that a
# long scan or GA run does not grow it without limit.
_cable_density_cache: dict = {}
_cable_density_stats = {'hits': 0, 'misses': 0}
_CABLE_CACHE_MAX = 2000

def _cached_cable_current_density(
    sc_type: str,
    B_peak_rounded: float,
    T_op: float,
    E_mag_rounded: float,
    I_cond: float,
    V_max: float,
    N_sub: int,
    tau_h: float,
    f_He_pipe: float,
    f_void: float,
    f_In_cable: float,
    T_hotspot: float,
    RRR: float,
    Marge_T_He: float,
    Marge_T_Nb3Sn: float,
    Marge_T_NbTi: float,
    Marge_T_REBCO: float,
    Eps: float,
    Tet: float,
    J_wost_Manual: float,
    f_In_WP: float = 0.0,
):
    """
    Cached wrapper for cable current density calculations.
    
    This function provides memoization of expensive cable current density
    calculations. It uses rounded input parameters to improve cache hit rates
    while maintaining sufficient numerical accuracy for engineering design.
    
    Parameters
    ----------
    sc_type : str
        Superconductor type ('Nb3Sn', 'NbTi', 'REBCO', 'REBCO_Fujikura2019', 'REBCO_SuperOx2019', 'REBCO_Fleiter2014', 'Manual'). 'REBCO' defaults to Fujikura_2019 (Senatore 2024).
    B_peak_rounded : float
        Peak magnetic field rounded to 0.01 T precision [T]
    T_op : float
        Operating temperature [K]
    E_mag_rounded : float
        Magnetic energy rounded to 100 kJ precision [J]
    I_cond : float
        Conductor current [A]
    V_max : float
        Maximum terminal voltage during quench [V]
    N_sub : int
        Number of subcables in the cable
    tau_h : float
        Hydraulic time constant [s]
    f_He : float
        Helium fraction in cable [-]
    f_In_cable : float
        Insulation fraction in cable [-]
    T_hotspot : float
        Maximum allowable hotspot temperature [K]
    RRR : float
        Residual resistivity ratio of copper [-]
    Marge_T_He : float
        Temperature margin for helium cooling [K]
    Marge_T_Nb3Sn : float
        Temperature margin for Nb3Sn superconductor [K]
    Marge_T_NbTi : float
        Temperature margin for NbTi superconductor [K]
    Marge_T_REBCO : float
        Temperature margin for REBCO superconductor [K]
    Eps : float
        Strain for Nb3Sn superconductor [-]
    Tet : float
        Field angle for REBCO [rad]
    J_wost_Manual : float
        Manual override for current density [A/m²]
        Use -1.0 to indicate no manual override
    
    Returns
    -------
    dict
        Dictionary containing cable current density results
        (see _compute_cable_current_density_core for details)
    
    Notes
    -----
    This function should NOT be called directly by users. Use the public
    calculate_cable_current_density() function instead.
    
    The cache keeps at most _CABLE_CACHE_MAX entries and drops the oldest
    one first. A copy of the cached dict is returned, so that a caller
    modifying its result cannot alter the cache.
    
    Cache key considerations:
    - All parameters must be hashable (hence conversion of J_wost_Manual)
    - Rounding is applied to continuous variables to increase cache hits
    - String and integer parameters are used directly
    """
    key = (sc_type, B_peak_rounded, T_op, E_mag_rounded, I_cond, V_max, N_sub,
           tau_h, f_He_pipe, f_void, f_In_cable, T_hotspot, RRR, Marge_T_He,
           Marge_T_Nb3Sn, Marge_T_NbTi, Marge_T_REBCO, Eps, Tet, J_wost_Manual, f_In_WP)
    if key in _cable_density_cache:
        _cable_density_stats['hits'] += 1
        return dict(_cable_density_cache[key])
    _cable_density_stats['misses'] += 1
    result = _compute_cable_current_density_core(
        sc_type=sc_type,
        B_peak=B_peak_rounded,
        T_op=T_op,
        E_mag=E_mag_rounded,
        I_cond=I_cond,
        V_max=V_max,
        N_sub=N_sub,
        tau_h=tau_h,
        f_He_pipe=f_He_pipe,
        f_void=f_void,
        f_In_cable=f_In_cable,
        T_hotspot=T_hotspot,
        RRR=RRR,
        Marge_T_He=Marge_T_He,
        Marge_T_Nb3Sn=Marge_T_Nb3Sn,
        Marge_T_NbTi=Marge_T_NbTi,
        Marge_T_REBCO=Marge_T_REBCO,
        Eps=Eps,
        Tet=Tet,
        J_wost_Manual=J_wost_Manual if J_wost_Manual > 0 else None,
        f_In_WP=f_In_WP,
    )
    if len(_cable_density_cache) >= _CABLE_CACHE_MAX:
        del _cable_density_cache[next(iter(_cable_density_cache))]   # oldest entry
    _cable_density_cache[key] = result
    return dict(result)


def default_f_void(sc_type):
    """
    Interstitial void fraction of the strand bundle when the deck does not
    give it: REBCO tapes are stacked without void, LTS round strands are
    cabled in a CICC with about 33 % void.
    """
    return 0.00 if "REBCO" in sc_type else 0.33


def calculate_cable_current_density(
    sc_type,
    B_peak,
    T_op,
    E_mag,
    I_cond,
    V_max,
    N_sub,
    tau_h,
    f_He_pipe,
    f_void,
    f_In_cable,
    T_hotspot,
    RRR,
    Marge_T_He,
    Marge_T_Nb3Sn,
    Marge_T_NbTi,
    Marge_T_REBCO,
    Eps,
    Tet,
    J_wost_Manual=None,
    f_In_WP=0.0,
):
    """
    Calculate current density on the non-steel part of the conductor.
    
    This function integrates:
    1. Superconductor J_non_Cu calculation (with technology-specific temperature margins)
    2. Discharge time from quench protection circuit
    3. Copper fraction sizing (Maddock criterion)
    4. Final composition and current density (excluding steel jacket)
    
    Conductor hierarchy (CICC-like model):
        - Strand = SC + Cu
        - Active zone = Strands + Interstitial void (f_void)
        - Non-steel (wost) = Insulation + He pipe + Active zone
        - Conductor = Non-steel + Steel jacket (steel sized separately)
    
    Parameters
    ----------
    sc_type : str
        Superconductor type: "NbTi", "Nb3Sn", "REBCO" (=Fujikura_2019),
        "REBCO_Fujikura2019", "REBCO_SuperOx2019", "REBCO_Fleiter2014",
        or "Manual"
    B_peak : float
        Peak magnetic field at conductor [T]
        Automatically rounded to 0.01 T for caching
    T_op : float
        Operating temperature [K]
    E_mag : float
        Total magnetic energy of the coil [J]
        Automatically rounded to 100 kJ for caching
    I_cond : float
        Operating current per conductor [A]
    V_max : float
        Maximum terminal voltage during dump, V_max = I × R_dump [V]
        (NOT the voltage to ground; GlobalConfig production value 10 kV)
    N_sub : int or float, optional
        Number of protection subdivisions (default: 6)
        Automatically converted to integer
    tau_h : float
        Detection + delay time [s] (GlobalConfig production values:
        3.0 s for LTS, 10.0 s for HTS)
    f_He : float, optional
        Helium void fraction in cable (default: 0.30)
    f_In_cable : float, optional
        Insulation fraction in non-steel area (default: 0.10)
    T_hotspot : float, optional
        Maximum hot-spot temperature [K] (default: 250 K)
    RRR : float, optional
        Copper residual resistivity ratio (GlobalConfig default: 300)
    Marge_T_He : float
        Helium temperature margin [K] (GlobalConfig production value 0.3,
        from 10-bar supercritical He operation)
    Marge_T_Nb3Sn : float, optional
        Nb3Sn-specific temperature margin [K] (default: 1.5)
    Marge_T_NbTi : float
        NbTi-specific temperature margin [K] (GlobalConfig production
        value 1.5)
    Marge_T_REBCO : float
        REBCO-specific temperature margin [K] (GlobalConfig production
        value 5.0)
    Eps : float
        Effective axial strain for Nb3Sn (GlobalConfig production value
        -0.006, MADMACS convention)
    Tet : float, optional
        Field angle for REBCO [rad] (default: 0)
    J_wost_Manual : float, optional
        Manual override for overall current density [A/m²]
        If None, current density is calculated automatically
        
    Returns
    -------
    dict
        Dictionary containing:
        - 'J_non_Cu': Critical current density on SC area [A/m²]
        - 'J_wost': Current density on non-steel area [A/m²]
        - 'f_sc': SC volume fraction (wost) [-]
        - 'f_cu': Cu volume fraction (wost) [-]
        - 'f_He': He volume fraction (wost) [-]
        - 'f_In_cable': Insulation volume fraction (wost) [-]
        - 't_dump': Effective discharge time [s]
        
    Notes
    -----
    Parameter rounding strategy for caching:
    - B_peak: Rounded to 0.01 T (10 mT precision)
    - E_mag: Rounded to 100 kJ (0.1 MJ precision)
    - N_sub: Converted to integer
    
    These rounding levels balance cache efficiency with numerical accuracy
    requirements for tokamak magnet design.
    
    "wost" = Without Steel. The steel jacket fraction is sized separately
    based on mechanical stress requirements (Lorentz forces, thermal stress).
    
    The function returns zero current density if any critical input
    (B_peak, E_mag, N_sub) is NaN, preventing error propagation in
    iterative calculations.
    
    See Also
    --------
    clear_cable_cache : Clear the calculation cache
    get_cache_stats : Retrieve cache performance statistics
    """
    
    # f_void = None (GlobalConfig default): value of the conductor technology
    if f_void is None:
        f_void = default_f_void(sc_type)

    # Guard against invalid inputs (NaN propagation prevention)
    if np.isnan(B_peak) or np.isnan(E_mag) or np.isnan(N_sub):
        f_active = 1.0 - f_In_cable - f_He_pipe - f_In_WP
        return {
            'J_non_Cu': 0,
            'J_wost': 0,
            'f_sc': 0,
            'f_cu': 0,
            'f_He_pipe': f_He_pipe,
            'f_void': f_void * f_active,
            'f_He': f_He_pipe + f_void * f_active,
            'f_In_cable': f_In_cable,
            't_dump': np.nan,
        }
    
    # Round continuous parameters for improved cache hit rate.
    # NOTE: rounding introduces step discontinuities at bin boundaries.
    # B_peak: ±0.005 T bins → negligible impact (< 0.1% on Jc).
    # E_mag:  ±50 kJ bins → can cause J_wost jumps of ~1-2% at boundaries
    # (e.g. E_mag = 1.049 GJ vs 1.051 GJ map to different cache keys).
    # This is acceptable for design-point evaluations but may create
    # artefacts in fine-grained sensitivity scans over E_mag.
    B_peak_rounded = round(B_peak, 2)
    E_mag_rounded = round(E_mag / 1e5) * 1e5

    # Convert manual override to cache-compatible format
    J_wost_Manual_val = J_wost_Manual if J_wost_Manual is not None else -1.0
    
    # Call cached computation with rounded parameters
    return _cached_cable_current_density(
        sc_type=sc_type,
        B_peak_rounded=B_peak_rounded,
        T_op=T_op,
        E_mag_rounded=E_mag_rounded,
        I_cond=I_cond,
        V_max=V_max,
        N_sub=int(N_sub),
        tau_h=tau_h,
        f_He_pipe=f_He_pipe,
        f_void=f_void,
        f_In_cable=f_In_cable,
        T_hotspot=T_hotspot,
        RRR=RRR,
        Marge_T_He=Marge_T_He,
        Marge_T_Nb3Sn=Marge_T_Nb3Sn,
        Marge_T_NbTi=Marge_T_NbTi,
        Marge_T_REBCO=Marge_T_REBCO,
        Eps=Eps,
        Tet=Tet,
        J_wost_Manual=J_wost_Manual_val,
        f_In_WP=f_In_WP,
    )


def clear_cable_cache():
    """
    Clear the cable current density calculation cache.
    
    This function should be called when global parameters or material
    properties have been modified, ensuring that subsequent calculations
    use updated values rather than stale cached results.
    
    Examples
    --------
    >>> # After changing material properties or global constants
    >>> clear_cable_cache()
    >>> # Next calculation will use fresh values
    
    Notes
    -----
    Typical scenarios requiring cache clearing:
    - Modification of superconductor critical surface parameterization
    - Changes to material property databases (Cu resistivity, He properties)
    - Updates to quench protection algorithms
    - Switching between different design standards or safety factors
    
    The cache will automatically rebuild as new calculations are performed.
    """
    _cable_density_cache.clear()
    _cable_density_stats['hits'] = 0
    _cable_density_stats['misses'] = 0


def get_cache_stats():
    """
    Retrieve cache performance statistics.
    
    Returns
    -------
    dict
        Dictionary containing:
        - 'hits': Number of cache hits (reused calculations)
        - 'misses': Number of cache misses (new calculations required)
        - 'hit_rate': Cache hit rate as a fraction [0, 1]
    
    Notes
    -----
    A low hit rate means that the conductor is rarely sized twice with the
    same rounded inputs. The cache size is set by _CABLE_CACHE_MAX.
    """
    total = _cable_density_stats['hits'] + _cable_density_stats['misses']
    return {
        'hits':     _cable_density_stats['hits'],
        'misses':   _cable_density_stats['misses'],
        'hit_rate': _cable_density_stats['hits'] / total if total > 0 else 0
    }

#%% CS height

def f_H_CS(Z_TF_bore_half):
    """
    Total height of the central solenoid [m]: the TF winding-pack inside height.

    Same reference as PROCESS (z_cs_half = z_tf_inside_half) and as Duchateau
    et al., Fusion Eng. Des. 89 (2014) 2606, Sec. 5.2, which builds H_CS from
    the TF inner line. No derating factor: on the EU-DEMO 2017 deck the rule
    returns 17.08 m against the 17.92 m of CS space allocated in Baseline 2018
    [Sarasola et al., IEEE TAS 30(4) 4200705 (2020)], i.e. -4.7 %.

    H_CS does not enter the CS radial sizing, the flux capacity
    Psi_CS = (2 pi / 3) B_CS (R_e^2 + R_e R_i + R_i^2) being the
    infinite-solenoid expression. It sets the stored energy, the axial stress
    and every extensive quantity: ampere-turns, turns, conductor length,
    volume, mass, cost. Single source of truth, no consumer may re-derive it.

    Parameters
    ----------
    Z_TF_bore_half : float
        Inside half-height of the TF winding pack [m], i.e. max(Z_in) of the
        inner contour returned by f_TF_cross_section.

    Returns
    -------
    float
        CS total height [m], NaN if the input is not usable.
    """
    if Z_TF_bore_half is None or not np.isfinite(Z_TF_bore_half):
        return np.nan
    if Z_TF_bore_half <= 0.0:
        return np.nan
    return 2.0 * float(Z_TF_bore_half)


def f_H_CS_module(H_CS, N_sub_CS):
    """
    Height of one CS module [m]: H_CS / N_sub_CS.

    Inter-module gaps are ignored, being about 4 % of the module height on ITER
    [DDD11-3, ITER_D_2NHKHH v3.0, Table 4-2]. The gaps drawn in the figures are
    cosmetic.

    Parameters
    ----------
    H_CS : float      CS total height [m].
    N_sub_CS : int    Number of CS modules [-].

    Returns
    -------
    float
        Module height [m], NaN if the inputs are not usable.
    """
    if H_CS is None or not np.isfinite(H_CS) or H_CS <= 0.0:
        return np.nan
    return float(H_CS) / max(int(N_sub_CS), 1)


#%% Coil-scale (overall) current densities

# =============================================================================
# CURRENT DENSITY SCALES
# =============================================================================
#
# The current density of a superconducting magnet can be quoted on several
# reference cross-sections. From the smallest to the largest:
#
#   J_SC       intrinsic critical current density of the superconducting
#              material alone (filaments for LTS, REBCO layer for HTS).
#   J_non_Cu   critical current density on the non-copper cross-section,
#              adding the strand matrix (Nb3Sn) or the substrate and buffer
#              layers (REBCO). This is what the scaling laws return, and what
#              manufacturers tabulate against B and T. In D0FUS it is the
#              'J_non_Cu' entry of calculate_cable_current_density().
#   J_strand   strand (or tape) current density, adding the copper stabiliser
#              carried inside the strand.
#   J_wost     engineering current density "without steel", on the full CICC
#              cross-section minus the steel jacket. It includes the strands,
#              the interstrand helium void, the dedicated helium channel and
#              the electrical insulation. This is the 'J_wost' entry of
#              calculate_cable_current_density() and the quantity the radial
#              build solvers are driven by.
#   J_coil     overall coil current density, on the full coil cross-section
#              including the steel jacket, the structural case and any extra
#              insulation. This is the quantity that appears in the magnet
#              current-carrying capability of the whole inboard leg.
#
# The two functions below return J_coil for the TF and CS systems. Both follow
# from Ampere's law and the converged radial build alone: no assumption on the
# internal composition of the conductor is required, so they hold for every
# TF/CS model implemented in D0FUS (academic, refined, CIRCE).

def f_J_coil_TF(B_max_TF, R_TF_out, c_TF, c_BP):
    """
    Overall current density of the TF inboard leg (J_coil scale).

    The reference cross-section is the FULL inboard leg of the TF system,
    winding pack + steel nose + backplate, in contrast with J_wost which is
    referenced to the non-steel part of the conductor only.

    Wedged (or bucked) TF coils fill the whole toroidal sector at any radius,
    so the inboard cross-section summed over the N_TF coils is the annulus
    between R_TF_out - c_TF and R_TF_out. Ampere's law on the toroidal path at
    the high-field face of the winding pack, behind the backplate cover c_BP,
    gives the total ampere-turns, hence

        N I_tot = 2 pi (R_TF_out - c_BP) B_max_TF / mu0
        A_tot   = pi (R_TF_out^2 - (R_TF_out - c_TF)^2)
        J_coil  = N I_tot / A_tot
                = 2 (R_TF_out - c_BP) B_max_TF / [mu0 (R_TF_out^2 - (R_TF_out - c_TF)^2)]

    Consistency. For the refined model the winding-pack solver defines
    alpha = 2 B_max R_ext / (mu0 J_wost (R_ext^2 - R_sep^2)), i.e. alpha is
    exactly the ratio of the WP-smeared current density to J_wost. Evaluating
    the expression above at the winding-pack face (R_TF_out = R_ext, c_BP = 0)
    with c_TF = c_WP therefore returns alpha * J_wost identically. For the
    academic model the WP is sized from
    S_cond = N I_tot / J_wost, so the same expression with c_TF = c_WP returns
    J_wost identically. Both identities were verified numerically to machine
    precision.

    Parameters
    ----------
    B_max_TF : float
        Peak toroidal field at the inboard conductor face [T].
    R_TF_out : float
        Radius of the plasma-facing TF face, R0 - a - b [m].
    c_TF : float
        Total inboard radial thickness of the coil [m]. Pass the converged
        c (WP + nose + backplate) for J_coil, or c_WP alone for the
        winding-pack-scale density.
    c_BP : float
        Backplate cover in front of the winding pack [m] (f_TF_cover).
        B_max_TF sits at R_TF_out - c_BP.

    Returns
    -------
    float
        Overall current density [A/m^2], NaN if the geometry is degenerate.
    """
    if (B_max_TF is None or R_TF_out is None or c_TF is None):
        return np.nan
    B_max_TF = float(B_max_TF)
    R_TF_out = float(R_TF_out)
    c_TF     = float(c_TF)
    if not (np.isfinite(B_max_TF) and np.isfinite(R_TF_out) and np.isfinite(c_TF)):
        return np.nan
    R_in = R_TF_out - c_TF
    if R_TF_out <= 0.0 or c_TF <= 0.0 or R_in < 0.0:
        return np.nan
    A_tot = np.pi * (R_TF_out**2 - R_in**2)
    if A_tot <= 0.0:
        return np.nan
    return (2.0 * np.pi * (R_TF_out - c_BP) * B_max_TF / μ0) / A_tot


def f_J_coil_CS(B_CS, d_CS):
    """
    Overall current density of the CS winding pack (J_coil scale).

    The CS is modelled as a thick solenoid of radial thickness d_CS and
    height H_CS. Ampere's law on an axial path through the bore gives
    N I_tot = B_CS H_CS / mu0, and the reference cross-section is
    A = H_CS d_CS, so H_CS cancels:

        J_coil = B_CS / (mu0 d_CS)

    The CS models carry no separate structural case, so this cross-section
    already includes the steel jacket: it is the J_coil scale of the CS.

    Consistency. f_CS_refined and f_CS_CIRCE define
    alpha = B_CS / (mu0 J_wost d), so the expression above returns
    alpha * J_wost identically, i.e. the same smeared current density
    J_smear that enters the mechanical model (curl B = mu0 J_smear).

    Parameters
    ----------
    B_CS : float
        Peak field at the CS bore [T], full bipolar swing convention.
    d_CS : float
        CS winding-pack radial thickness [m].

    Returns
    -------
    float
        Overall current density [A/m^2], NaN if the geometry is degenerate.
    """
    if B_CS is None or d_CS is None:
        return np.nan
    B_CS = float(B_CS)
    d_CS = float(d_CS)
    if not (np.isfinite(B_CS) and np.isfinite(d_CS)) or d_CS <= 0.0:
        return np.nan
    return B_CS / (μ0 * d_CS)

#%% Coil-scale current density test


#%% Without Steel current density test

"""
Verification benchmark for cable current density calculations.

Definitions
---------------
J_wost : Current density in winding pack without steel [A/m²]
f_sc   : Fraction of non-copper material (SC filaments + matrix/substrate + solder)
f_cu   : Fraction of copper (stabilizer + matrix + structural Cu)
f_He   : Fraction of helium (void)
f_In_cable   : Fraction of insulation/gaps (cable level only)

References
----------
[1] JT-60SA TF Conductor
    - Sborchia et al., "The toroidal field coils for the JT-60SA tokamak",
      Fusion Engineering and Design 86 (2011) 572-579
    - JT-60SA Technical Design Report (2009)
    
[2] ITER TF Conductor
    - Mitchell et al., "The ITER magnet system", 
      Supercond. Sci. Technol. 25 (2012) 095004
    - ITER Design Description Document (DDD 1.1 - Magnet)
    
[3] SPARC CSMC (PIT VIPER cable)
    - Hartwig et al., "The SPARC Toroidal Field Model Coil Program" (Context on VIPER),
      IEEE Trans. Appl. Supercond. (2024)
    - CFS Press Release, "CFS Second Breakthrough... PIT VIPER", Oct 2024
    - Salazar et al., "Fiber optic quench detection... on VIPER cable",
      Supercond. Sci. Technol. 34 (2021)
    - SPARC CSMC Test parameters (nominal design values)
"""

if __name__ == "__main__":
    
    results = []
    
    # -- Unpack superconductor parameters from global configuration --
    T_hotspot     = cfg.T_hotspot
    RRR           = cfg.RRR
    Marge_T_He    = cfg.Marge_T_He
    Marge_T_Nb3Sn = cfg.Marge_T_Nb3Sn
    Marge_T_NbTi  = cfg.Marge_T_NbTi
    Marge_T_REBCO = cfg.Marge_T_REBCO
    Eps           = cfg.Eps
    Tet           = cfg.Tet
    
    # =========================================================================
    # JT-60SA TF (NbTi CICC) - [1]
    # =========================================================================
    # Conductor geometry [Sborchia 2011, Table 1]:
    #   - Rectangular jacket: 22 × 26 mm² (outer dimensions)
    #   - Wall thickness: 2 mm (316LN stainless steel)
    #   - Cable space: 18 × 22 mm²
    jacket_w = 22.0              # mm [Sborchia 2011]
    jacket_h = 26.0              # mm [Sborchia 2011]
    wall = 2.0                   # mm [Sborchia 2011]
    cable_w = jacket_w - 2*wall  # 18 mm
    cable_h = jacket_h - 2*wall  # 22 mm
    A_cable = cable_w * cable_h  # 396 mm²
    # Strand composition [Sborchia 2011, Table 2]:
    #   - Total: 486 strands
    #   - 324 NbTi strands (2/3) + 162 pure Cu strands (1/3)
    #   - Strand diameter: 0.81 mm
    #   - Cu:non-Cu ratio in NbTi strand: ~2.0
    n_NbTi = 324                 # [Sborchia 2011]
    n_Cu = 162                   # [Sborchia 2011]
    d_strand = 0.81              # mm [Sborchia 2011]
    Cu_nonCu = 2.0               # Typical value
    A_strand = np.pi * (d_strand/2)**2  # 0.515 mm²
    A_NbTi = n_NbTi * A_strand          # 166.9 mm²
    A_Cu_pure = n_Cu * A_strand         # 83.4 mm²
    f_NbTi = 1/(1+Cu_nonCu)             # 33.3% (NbTi in SC strand)
    A_nonCu = A_NbTi * f_NbTi           # 55.6 mm² (NbTi filaments)
    A_Cu_matrix = A_NbTi * (1-f_NbTi)   # 111.3 mm² (Cu in SC strand)
    A_Cu_tot = A_Cu_matrix + A_Cu_pure  # 194.7 mm²
    # Void fraction [Sborchia 2011]:
    void = 0.33                  # [Sborchia 2011, measured]
    A_He = void * A_cable        # 130.7 mm²
    # Operating parameters:
    I_op = 25.7e3                # A [Sborchia 2011]
    B_peak = 5.65                # T [JT-60SA TDR]
    J_wost_ref  = I_op / (A_cable * 1e-6)  # 64.9 MA/m²
    
    # JT-60SA: NbTi CICC — rectangular cable, no central pipe, LTS void = 0.33
    calc = calculate_cable_current_density(
            sc_type="NbTi",
            B_peak=B_peak,
            T_op=4.2,
            E_mag=1.06e9,
            I_cond=I_op,
            V_max=5e3,
            N_sub=3,
            tau_h=1.0,
            f_He_pipe=0.00,
            f_void=0.33,
            f_In_cable=0.05,
            T_hotspot=T_hotspot,
            RRR=RRR,
            Marge_T_He=Marge_T_He,
            Marge_T_Nb3Sn=Marge_T_Nb3Sn,
            Marge_T_NbTi=Marge_T_NbTi,
            Marge_T_REBCO=Marge_T_REBCO,
            Eps=Eps,
            Tet=Tet
            )

    
    results.append({
        "name": "JT-60SA TF", "ref": "[1]", "sc": "NbTi", "B": B_peak,
        "J_ref": J_wost_ref, "f_sc_ref": A_nonCu/A_cable, "f_cu_ref": A_Cu_tot/A_cable,
        "f_He_ref": void, "f_In_ref": 1 - A_nonCu/A_cable - A_Cu_tot/A_cable - void,
        "J_calc": calc['J_wost'], "f_sc_calc": calc['f_sc'], "f_cu_calc": calc['f_cu'],
        "f_He_calc": calc['f_He'], "f_In_calc": calc['f_In_cable'],
    })
    
    # =========================================================================
    # ITER TF (Nb3Sn CICC) - [2]
    # =========================================================================
    # Conductor geometry [Mitchell 2012]:
    #   - Circular jacket: Ø 43.7 mm
    #   - Wall thickness: 2 mm
    #   - Central cooling spiral: Ø 10 mm
    D_jacket = 43.7              # mm [Mitchell 2012]
    wall = 2.0                   # mm [Mitchell 2012]
    D_spiral = 10.0              # mm [Mitchell 2012]
    D_int = D_jacket - 2*wall    # 39.7 mm
    A_jacket = np.pi * (D_int/2)**2      # 1237 mm²
    A_spiral = np.pi * (D_spiral/2)**2   # 78.5 mm²
    A_cable = A_jacket - A_spiral        # 1159 mm² (cable space)
    A_wost = A_jacket                    # 1237 mm²
    # Strand composition [Mitchell 2012]:
    #   - 900 Nb3Sn strands + 522 pure Cu strands
    #   - Strand diameter: 0.82 mm
    #   - Cu:non-Cu ratio: 1.0
    n_Nb3Sn = 900                # [Mitchell 2012]
    n_Cu = 522                   # [Mitchell 2012]
    d_strand = 0.82              # mm [Mitchell 2012]
    Cu_nonCu = 1.0               # [ITER DDD]
    A_strand = np.pi * (d_strand/2)**2  # 0.528 mm²
    A_Nb3Sn = n_Nb3Sn * A_strand        # 475.3 mm²
    A_Cu_pure = n_Cu * A_strand         # 275.7 mm²
    f_Nb3Sn = 1/(1+Cu_nonCu)            # 50%
    A_nonCu = A_Nb3Sn * f_Nb3Sn         # 237.6 mm²
    A_Cu_matrix = A_Nb3Sn * (1-f_Nb3Sn) # 237.6 mm²
    A_Cu_tot = A_Cu_matrix + A_Cu_pure  # 513.3 mm²
    # Void fraction:
    void = 0.33                  # [Mitchell 2012]
    A_He = void * A_cable        # 382.5 mm² (interstitial)
    # He pipe (central spiral) fraction in wost:
    f_He_pipe_ITER = A_spiral / A_wost   # ~0.063
    # Operating parameters:
    I_op = 68.0e3                # A [Mitchell 2012]
    B_peak = 11.8                # T [ITER DDD]
    J_wost_ref  = I_op / (A_wost * 1e-6)  # 54.9 MA/m²
    
    # ITER TF: Nb3Sn CICC — central spiral pipe + LTS interstitial void
    calc = calculate_cable_current_density(
        sc_type="Nb3Sn",
        B_peak=B_peak,
        T_op=4.2,
        E_mag=41e9,
        I_cond=I_op,
        V_max=10e3,
        N_sub=9,
        tau_h=5.0,
        f_He_pipe=f_He_pipe_ITER,
        f_void=0.33,
        f_In_cable=0.05,
        T_hotspot=T_hotspot,
        RRR=RRR,
        Marge_T_He=Marge_T_He,
        Marge_T_Nb3Sn=Marge_T_Nb3Sn,
        Marge_T_NbTi=Marge_T_NbTi,
        Marge_T_REBCO=Marge_T_REBCO,
        Eps=Eps,
        Tet=Tet
    )
    
    # Reference He: central spiral + interstitial void (total)
    f_He_ref_ITER = (A_spiral + A_He) / A_wost
    results.append({
        "name": "ITER TF", "ref": "[2]", "sc": "Nb3Sn", "B": B_peak,
        "J_ref": J_wost_ref, "f_sc_ref": A_nonCu/A_wost, "f_cu_ref": A_Cu_tot/A_wost,
        "f_He_ref": f_He_ref_ITER,
        "f_In_ref": 1 - A_nonCu/A_wost - A_Cu_tot/A_wost - f_He_ref_ITER,
        "J_calc": calc['J_wost'], "f_sc_calc": calc['f_sc'], "f_cu_calc": calc['f_cu'],
        "f_He_calc": calc['f_He'], "f_In_calc": calc['f_In_cable'],
    })
    
    # =========================================================================
    # SPARC CS (PIT VIPER REBCO) - [3]
    # =========================================================================
    # Geometry:
    #   - Copper Jacket OD: ~26 mm
    #   - Turn Insulation: Essential for CS stack. Assumed 0.5 mm (fiberglass tape).
    #   - NOTE: This creates a ~5-8% insulation fraction area.
    D_core_out = 26.0            # mm (Conductor OD)
    t_ins = 0.5                  # mm (Turn insulation)
    D_wost = D_core_out + 2*t_ins # 27.0 mm
    A_wost = np.pi * (D_wost/2)**2 # 572.5 mm²
    # Internal components (same as before)
    D_core = 22.0
    D_cool = 6.0
    A_core = np.pi * (D_core/2)**2
    A_cool = np.pi * (D_cool/2)**2
    A_jacket_cu = np.pi/4 * (D_core_out**2 - D_core**2)
    # Tape Stack (PIT VIPER 50kA Class)
    n_tapes = 120
    w_tape = 4.0
    t_tape = 0.100
    A_tapes = n_tapes * (w_tape * t_tape) # 48.0 mm²
    # Fractions within tape
    f_nonCu_tape = 0.55
    f_Cu_tape = 0.45
    A_nonCu_tape = A_tapes * f_nonCu_tape
    A_Cu_tape = A_tapes * f_Cu_tape
    # Channels & Solder
    A_channels = 160.0
    A_solder = A_channels - A_tapes
    # Aggregates
    A_Cu_core = A_core - A_cool - A_channels
    A_Cu_tot = A_Cu_core + A_jacket_cu + A_Cu_tape
    A_nonCu_tot = A_nonCu_tape + A_solder # Solder + SC/Substrate
    A_He = A_cool # Central channel
    # Operating Parameters (Design Values)
    # Using the FULL SPARC CS design requirement, not just the model coil limit.
    I_op = 50.0e3    # A
    B_peak = 24.0    # T [Design requirement for SPARC CS]
    J_wost_ref  = I_op / (A_wost * 1e-6) # 87.3 MA/m²
    
    # SPARC CS: REBCO — central cooling pipe only, no interstitial void (HTS)
    # sc_type="REBCO" → Fujikura_2019 (Senatore 2024), consistent with SPARC tape choice
    calc = calculate_cable_current_density(
        sc_type="REBCO",
        B_peak=B_peak,
        T_op=20.0,
        E_mag=0.5e9,
        I_cond=I_op,
        V_max=5e3,
        N_sub=6,
        tau_h=10,
        f_He_pipe=0.05,
        f_void=0.00,
        f_In_cable= 0.07,
        T_hotspot=T_hotspot,
        RRR=RRR,
        Marge_T_He=Marge_T_He,
        Marge_T_Nb3Sn=Marge_T_Nb3Sn,
        Marge_T_NbTi=Marge_T_NbTi,
        Marge_T_REBCO=Marge_T_REBCO,
        Eps=Eps,
        Tet=Tet
    )
    
    results.append({
        "name": "SPARC CS", "ref": "[3]", "sc": "REBCO", "B": B_peak,
        "J_ref": J_wost_ref, "f_sc_ref": A_nonCu_tot/A_wost, "f_cu_ref": A_Cu_tot/A_wost,
        "f_He_ref": A_He/A_wost, "f_In_ref": 1 - (A_nonCu_tot + A_Cu_tot + A_He)/A_wost,
        "J_calc": calc['J_wost'], "f_sc_calc": calc['f_sc'], "f_cu_calc": calc['f_cu'],
        "f_He_calc": calc['f_He'], "f_In_calc": calc['f_In_cable'],
    })
    
    # =========================================================================
    # Print summary
    # =========================================================================
    print("\n" + "="*90)
    print("CABLE CURRENT DENSITY BENCHMARK")
    print("="*90)
    print(f"\n{'Machine':<14} {'Type':<6} {'SC':<7} {'B[T]':<6} {'J_wost[MA/m²]':<14} "
          f"{'f_sc[%]':<9} {'f_cu[%]':<9} {'f_He[%]':<9} {'f_In_cable[%]':<9}")
    print("-"*90)
    
    for r in results:
        # Ligne référence
        print(f"{r['name']:<14} {'Ref':<6} {r['sc']:<7} {r['B']:<6.2f} "
              f"{r['J_ref']/1e6:<14.1f} "
              f"{r['f_sc_ref']*100:<9.1f} {r['f_cu_ref']*100:<9.1f} "
              f"{r['f_He_ref']*100:<9.1f} {r['f_In_ref']*100:<9.1f}")
        # Ligne calculée
        print(f"{'':<14} {'Calc':<6} {'':<7} {'':<6} "
              f"{r['J_calc']/1e6:<14.1f} "
              f"{r['f_sc_calc']*100:<9.1f} {r['f_cu_calc']*100:<9.1f} "
              f"{r['f_He_calc']*100:<9.1f} {r['f_In_calc']*100:<9.1f}")
        print("-"*90)

if __name__ == "__main__":
    # Worst-case cable current density vs field under quench protection
    import D0FUS_BIB.D0FUS_figures as figs
    figs.plot_cable_current_density(cfg=cfg)

#%% Print
        
if __name__ == "__main__":
    print("##################################################### CIRCE Model ##########################################################")
    
#%% CIRCE 0D module

"""
F_CIRCE0D - Analytical stress solver for multilayer thick cylinders
Developed by B.Boudes
Addapted by T.Auclair
====================================================================

This module implements the analytical solution for the elasticity problem of
concentric cylinder stacks subjected to:
- Internal and external pressures (Pi, Pe)
- Electromagnetic body loads (J × B) with linear radial profile

Theory
------
For each layer, the Lorentz body force is modeled as:
    f_r(r) = J(r) × B(r) ≈ K1·r + K2

where K1 and K2 depend on the field configuration (increasing/decreasing).

The axisymmetric equilibrium equation:
    dσr/dr + (σr - σθ)/r + f_r = 0

is solved analytically with Hooke's law, yielding expressions for σr, σθ, 
and ur as functions of integration constants.

Boundary conditions are:
- σr(ri) = -Pi  (internal pressure)
- σr(re) = -Pe  (external pressure)
- Continuity of ur at interfaces

The code handles multilayer structures where each layer can have different:
- Young's modulus E (e.g., conductor vs structural steel)
- Current density J (can be zero for passive layers)
- Magnetic field B
- Field profile configuration

References
----------
- Timoshenko & Goodier, "Theory of Elasticity"
- CIRCE B.Boudes (CEA)

"""


@dataclass
class LayerResult:
    """Results for a single layer."""
    r: np.ndarray          # Radial positions [m]
    sigma_r: np.ndarray    # Radial stress [Pa]
    sigma_t: np.ndarray    # Hoop stress [Pa]
    u_r: np.ndarray        # Radial displacement [m]


def compute_body_load_coefficients(
    J: float, 
    B: float, 
    r_inner: float, 
    r_outer: float, 
    config: int
) -> Tuple[float, float]:
    """
    Compute K1 and K2 coefficients for the linear body load profile.

    The loading function f(r) = K1·r + K2 enters the equilibrium equation as:
        dσr/dr + (σr - σθ)/r = f(r)
    i.e. f(r) appears on the RHS.  The physical (outward) Lorentz body force
    is b_r(r) = -f(r).

    Parameters
    ----------
    J : float
        Average current density in the layer [A/m²]
    B : float
        Characteristic magnetic field [T]
    r_inner : float
        Inner radius of the layer [m]
    r_outer : float
        Outer radius of the layer [m]
    config : int
        Field profile configuration (see Notes for sign details):
        - 1 : f(r) = J·B·(r - r_inner)/dr  → net outward body force b_r
              is INWARD (compressive loading, max at r_outer).
        - else (0 or 2) : f(r) = J·B·(r - r_outer)/dr  → net outward body
              force b_r is OUTWARD (expansive loading, max at r_inner).
              This is the standard CS solenoid profile (J × B pushes outward).

    Returns
    -------
    K1, K2 : float
        Linear profile coefficients for f(r) = K1·r + K2

    Notes
    -----
    For an infinite solenoid with uniform J, B(r) is linear.

    Config 1:
        f(r) = J·B·(r - r_inner)/dr   → f = 0 at r_inner, J·B at r_outer
        b_r  = -f  → max inward force at r_outer.

    Config 2 (or 0, default):
        f(r) = J·B·(r - r_outer)/dr   → f = -J·B at r_inner, 0 at r_outer
        b_r  = -f  → max outward force J·B at r_inner, zero at r_outer.
        Physically: the CS winding is pushed outward by J × B where B is
        strongest (inner radius).  This is the correct loading for a
        solenoid with B decreasing outward.

    For passive layers (J=0 or B=0), both K1 and K2 are zero.
    """
    dr = r_outer - r_inner

    # Handle passive layers (no electromagnetic load)
    if J == 0 or B == 0 or dr == 0:
        return 0.0, 0.0

    K1 = J * B / dr

    if config == 1:
        # f(r) zero at r_inner, positive at r_outer → inward body force
        K2 = -J * B * r_inner / dr
    else:
        # f(r) negative at r_inner, zero at r_outer → outward body force (CS)
        K2 = -J * B * r_outer / dr
    
    return K1, K2


def _build_continuity_rhs_core(
    ri: float, r0: float, re: float,
    E_prev: float, E_curr: float, nu: float,
    J_prev: float, B_prev: float, J_curr: float, B_curr: float,
    config: List[int]
) -> float:
    """
    Core body-load and jump terms of the radial displacement continuity equation.

    Computes: term_ext - term_int + jump_term, which is common to all interface
    types (first, middle, last).  Boundary pressure contributions are added
    by the calling function.

    Parameters
    ----------
    ri, r0, re : float
        Inner, interface, and outer radii of the two adjacent layers [m].
    E_prev, E_curr : float
        Young's modulus of inner and outer layer [Pa].
    nu : float
        Poisson's ratio (assumed equal in both layers) [-].
    J_prev, B_prev, J_curr, B_curr : float
        Current density [A/m²] and magnetic field [T] in each layer.
    config : List[int]
        Configuration flags for body-load computation in each layer.
    """
    K1_prev, K2_prev = compute_body_load_coefficients(J_prev, B_prev, ri, r0, config[0])
    K1_curr, K2_curr = compute_body_load_coefficients(J_curr, B_curr, r0, re, config[1])

    # Contribution from outer layer
    term_ext = (
        (1 + nu) / E_curr * re**2 * (K1_curr * (nu + 3) / 8 + K2_curr * (nu + 2) / (3 * (re + r0))) +
        (1 - nu) / E_curr * (
            (K2_curr * (nu + 2) / 3) * (re**2 + r0**2 + re * r0) / (re + r0) +
            (re**2 + r0**2) * K1_curr * (nu + 3) / 8
        )
    )

    # Contribution from inner layer
    term_int = (
        (1 + nu) / E_prev * ri**2 * (K1_prev * (nu + 3) / 8 + K2_prev * (nu + 2) / (3 * (r0 + ri))) +
        (1 - nu) / E_prev * (
            (K2_prev * (nu + 2) / 3) * (r0**2 + ri**2 + r0 * ri) / (r0 + ri) +
            (r0**2 + ri**2) * K1_prev * (nu + 3) / 8
        )
    )

    # Jump terms at interface (discontinuity in material properties)
    jump_term = (
        (1 - nu**2) / 8 * r0**2 * (K1_prev / E_prev - K1_curr / E_curr) +
        (1 - nu**2) / 3 * r0 * (K2_prev / E_prev - K2_curr / E_curr)
    )

    return term_ext - term_int + jump_term


def _build_continuity_rhs_first(
    ri: float, r0: float, re: float,
    E_prev: float, E_curr: float, nu: float,
    J_prev: float, B_prev: float, J_curr: float, B_curr: float,
    Pi: float, config: List[int]
) -> float:
    """
    RHS of the continuity equation for the first interface.

    Adds internal pressure Pi contribution to the common core terms.
    """
    rhs = _build_continuity_rhs_core(ri, r0, re, E_prev, E_curr, nu,
                                      J_prev, B_prev, J_curr, B_curr, config)
    # Internal pressure term: Pi acts on the inner surface of the first layer
    pressure_term = -Pi * (-2 * ri**2) / (E_prev * (r0**2 - ri**2))
    return rhs + pressure_term


def _build_continuity_rhs_last(
    ri: float, r0: float, re: float,
    E_prev: float, E_curr: float, nu: float,
    J_prev: float, B_prev: float, J_curr: float, B_curr: float,
    Pe: float, config: List[int]
) -> float:
    """
    RHS of the continuity equation for the last interface.

    Adds external pressure Pe contribution to the common core terms.
    """
    rhs = _build_continuity_rhs_core(ri, r0, re, E_prev, E_curr, nu,
                                      J_prev, B_prev, J_curr, B_curr, config)
    # External pressure term: Pe acts on the outer surface of the last layer
    pressure_term = -Pe * (-2 * re**2) / (E_curr * (re**2 - r0**2))
    return rhs + pressure_term


def _build_continuity_rhs_middle(
    ri: float, r0: float, re: float,
    E_prev: float, E_curr: float, nu: float,
    J_prev: float, B_prev: float, J_curr: float, B_curr: float,
    config: List[int]
) -> float:
    """
    RHS of the continuity equation for internal interfaces.

    No pressure terms (pressures are at boundaries only).
    """
    return _build_continuity_rhs_core(ri, r0, re, E_prev, E_curr, nu,
                                       J_prev, B_prev, J_curr, B_curr, config)


def _build_stiffness_row_first(
    ri: float, r0: float, re: float,
    E_prev: float, E_curr: float, nu: float
) -> List[float]:
    """
    Build the first row of the stiffness matrix.
    
    Coefficients for [P1, P2] (P0 = Pi is not a variable).
    """
    # Diagonal coefficient (continuity at interface 1)
    diag = (
        ((1 + nu) * re**2 + (1 - nu) * r0**2) / (E_curr * (re**2 - r0**2)) +
        ((1 + nu) * ri**2 + (1 - nu) * r0**2) / (E_prev * (r0**2 - ri**2))
    )
    
    # Off-diagonal coefficient (coupling with P2)
    off_diag = (-2 * re**2) / (E_curr * (re**2 - r0**2))
    
    return [diag, off_diag]


def _build_stiffness_row_last(
    ri: float, r0: float, re: float,
    E_prev: float, E_curr: float, nu: float
) -> List[float]:
    """
    Build the last row of the stiffness matrix.
    
    Coefficients for [P_{n-2}, P_{n-1}] (P_n = Pe is not a variable).
    """
    # Off-diagonal coefficient (coupling with P_{n-2})
    off_diag = (-2 * ri**2) / (E_prev * (r0**2 - ri**2))
    
    # Diagonal coefficient
    diag = (
        ((1 + nu) * re**2 + (1 - nu) * r0**2) / (E_curr * (re**2 - r0**2)) +
        ((1 + nu) * ri**2 + (1 - nu) * r0**2) / (E_prev * (r0**2 - ri**2))
    )
    
    return [off_diag, diag]


def _build_stiffness_row_middle(
    ri: float, r0: float, re: float,
    E_prev: float, E_curr: float, nu: float
) -> List[float]:
    """
    Build an intermediate row of the stiffness matrix.
    
    Tridiagonal coefficients for [P_{i-1}, P_i, P_{i+1}].
    """
    # Sub-diagonal coefficient
    sub_diag = (-2 * ri**2) / (E_prev * (r0**2 - ri**2))
    
    # Diagonal coefficient
    diag = (
        ((1 + nu) * re**2 + (1 - nu) * r0**2) / (E_curr * (re**2 - r0**2)) +
        ((1 + nu) * ri**2 + (1 - nu) * r0**2) / (E_prev * (r0**2 - ri**2))
    )
    
    # Super-diagonal coefficient
    super_diag = (-2 * re**2) / (E_curr * (re**2 - r0**2))
    
    return [sub_diag, diag, super_diag]


def compute_layer_stresses(
    r: np.ndarray,
    ri: float, re: float,
    P_inner: float, P_outer: float,
    K1: float, K2: float,
    E: float, nu: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute stresses and displacements within a single layer.
    
    Parameters
    ----------
    r : np.ndarray
        Radial positions [m]
    ri, re : float
        Inner and outer radii of the layer [m]
    P_inner, P_outer : float
        Pressures at inner and outer interfaces [Pa]
    K1, K2 : float
        Body load profile coefficients
    E : float
        Young's modulus [Pa]
    nu : float
        Poisson's ratio [-]
        
    Returns
    -------
    sigma_r, sigma_t, u_r : np.ndarray
        Radial stress, hoop stress [Pa] and radial displacement [m]
        
    Notes
    -----
    Generalized Lamé solution with linear body load.
    For passive layers (K1=K2=0), this reduces to the classical Lamé solution.
    """
    # Integration constants (modified Lamé equations)
    C1 = (
        K1 * (nu + 3) / 8 + 
        K2 * (nu + 2) / (3 * (re + ri)) - 
        (P_inner - P_outer) / (re**2 - ri**2)
    )
    
    C2 = (
        (K2 * (nu + 2) / 3) * (re**2 + ri**2 + re * ri) / (re + ri) +
        (P_outer * re**2 - P_inner * ri**2) / (re**2 - ri**2) +
        (re**2 + ri**2) * K1 * (nu + 3) / 8
    )
    
    # Radial stress: σr = A/r² + B·r² + C·r + D
    sigma_r = (
        re**2 * ri**2 / r**2 * C1 + 
        K1 * (nu + 3) / 8 * r**2 + 
        K2 * (nu + 2) / 3 * r - 
        C2
    )
    
    # Hoop stress: σθ = -A/r² + B'·r² + C'·r + D
    sigma_t = (
        -re**2 * ri**2 / r**2 * C1 + 
        K1 * (3 * nu + 1) / 8 * r**2 + 
        K2 * (2 * nu + 1) / 3 * r - 
        C2
    )
    
    # Radial displacement (generalized plane strain Hooke's law)
    u_r = r / E * (
        -re**2 * ri**2 / r**2 * C1 * (1 + nu) + 
        (1 - nu**2) / 8 * K1 * r**2 +
        (1 - nu**2) / 3 * K2 * r - 
        C2 * (1 - nu)
    )
    
    return sigma_r, sigma_t, u_r


def F_CIRCE0D(
    n_points: int,
    R: List[float],
    J: List[float],
    B: List[float],
    Pi: float,
    Pe: float,
    E: List[float],
    nu: float,
    config: List[int]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Main stress solver for multilayer cylinders.
    
    Solves the axisymmetric elasticity problem for a stack of n concentric
    cylinders subjected to pressures and electromagnetic body loads (J × B).
    
    This function supports heterogeneous structures where:
    - Active layers (conductors) have J > 0 and experience Lorentz forces
    - Passive layers (structural) have J = 0 and only transmit stresses
    
    Parameters
    ----------
    n_points : int
        Number of radial discretization points per layer
    R : List[float]
        Interface radii [m], length (n_layers + 1)
        R = [r0, r1, r2, ..., rn] where r0 is the inner radius
    J : List[float]
        Current densities per layer [A/m²]
        Use J=0 for passive/structural layers
    B : List[float]
        Characteristic magnetic fields per layer [T]
        For passive layers, this value is irrelevant (multiplied by J=0)
    Pi : float
        Internal pressure (at r = R[0]) [Pa]
    Pe : float
        External pressure (at r = R[-1]) [Pa]
    E : List[float]
        Young's moduli per layer [Pa]
        Typical values: ~50 GPa for smeared conductor, ~200 GPa for steel
    nu : float
        Poisson's ratio (assumed identical for all layers) [-]
    config : List[int]
        Field profile configuration per layer:
        - 1 : Decreasing field (max at r_inner)
        - 2 : Increasing field (max at r_outer)
        For passive layers, this value is irrelevant
        
    Returns
    -------
    sigma_r : np.ndarray
        Radial stress over the entire domain [Pa]
    sigma_t : np.ndarray
        Hoop stress over the entire domain [Pa]
    u_r : np.ndarray
        Radial displacement over the entire domain [m]
    r_vec : np.ndarray
        Corresponding radial positions [m]
    P : np.ndarray
        Pressures at interfaces (including Pi and Pe) [Pa]
        
    Raises
    ------
    ValueError
        If input dimensions are inconsistent
        
    Examples
    --------
    >>> # Two-layer case: conductor + steel jacket
    >>> R = [1.0, 1.5, 1.7]           # radii [m]
    >>> J = [50e6, 0.0]               # current density: conductor, passive steel
    >>> B = [13.0, 0.0]               # magnetic field [T]
    >>> E = [50e9, 200e9]             # Young's modulus: smeared conductor, steel
    >>> sigma_r, sigma_t, u_r, r, P = F_CIRCE0D(50, R, J, B, 0, 0, E, 0.3, [1, 1])
    """
    n_layers = len(E)
    
    # Input check
    if len(R) != n_layers + 1:
        raise ValueError(f"R must have {n_layers + 1} elements, got {len(R)}")
    if len(J) != n_layers or len(B) != n_layers or len(config) != n_layers:
        raise ValueError("J, B, and config must have the same number of elements as E")
    
    # --- Solve for interface pressures ---
    
    if n_layers == 1:
        # Trivial case: single layer, no internal interfaces
        P = np.array([Pi, Pe])
        
    elif n_layers == 2:
        # Two-layer case: single unknown pressure P1
        # Scalar system: MG * P1 = MD
        
        ri, r0, re = R[0], R[1], R[2]
        E_prev, E_curr = E[0], E[1]
        
        # Stiffness matrix (scalar)
        MG = (
            ((1 + nu) * re**2 + (1 - nu) * r0**2) / (E_curr * (re**2 - r0**2)) +
            ((1 + nu) * ri**2 + (1 - nu) * r0**2) / (E_prev * (r0**2 - ri**2))
        )
        
        # Right-hand side (body loads + boundary pressures)
        MD = _build_continuity_rhs_first(
            ri, r0, re, E_prev, E_curr, nu,
            J[0], B[0], J[1], B[1], Pi, [config[0], config[1]]
        )
        MD += -Pe * (-2 * re**2) / (E_curr * (re**2 - r0**2))
        
        P1 = MD / MG
        P = np.array([Pi, P1, Pe])
        
    else:
        # General case: n_layers - 1 unknown pressures
        # Tridiagonal matrix system: MG @ P_vec = MD
        
        n_unknowns = n_layers - 1
        MG = np.zeros((n_unknowns, n_unknowns))
        MD = np.zeros(n_unknowns)
        
        for i in range(n_unknowns):
            # Interface i+1 is between layer i and layer i+1
            ri = R[i]
            r0 = R[i + 1]
            re = R[i + 2]
            E_prev = E[i]
            E_curr = E[i + 1]
            
            if i == 0:
                # First interface
                row = _build_stiffness_row_first(ri, r0, re, E_prev, E_curr, nu)
                MG[i, i:i+2] = row
                MD[i] = _build_continuity_rhs_first(
                    ri, r0, re, E_prev, E_curr, nu,
                    J[i], B[i], J[i+1], B[i+1], Pi,
                    [config[i], config[i+1]]
                )
                
            elif i == n_unknowns - 1:
                # Last interface
                row = _build_stiffness_row_last(ri, r0, re, E_prev, E_curr, nu)
                MG[i, i-1:i+1] = row
                MD[i] = _build_continuity_rhs_last(
                    ri, r0, re, E_prev, E_curr, nu,
                    J[i], B[i], J[i+1], B[i+1], Pe,
                    [config[i], config[i+1]]
                )
                
            else:
                # Intermediate interface
                row = _build_stiffness_row_middle(ri, r0, re, E_prev, E_curr, nu)
                MG[i, i-1:i+2] = row
                MD[i] = _build_continuity_rhs_middle(
                    ri, r0, re, E_prev, E_curr, nu,
                    J[i], B[i], J[i+1], B[i+1],
                    [config[i], config[i+1]]
                )
        
        # Solve linear system
        P_internal = np.linalg.solve(MG, MD)
        P = np.concatenate([[Pi], P_internal, [Pe]])
    
    # --- Compute stresses and displacements per layer ---
    
    sigma_r_list = []
    sigma_t_list = []
    u_r_list = []
    r_list = []
    
    for i in range(n_layers):
        ri = R[i]
        re = R[i + 1]
        
        K1, K2 = compute_body_load_coefficients(J[i], B[i], ri, re, config[i])
        
        r = np.linspace(ri, re, n_points)
        
        sigma_r, sigma_t, u_r = compute_layer_stresses(
            r, ri, re, P[i], P[i+1], K1, K2, E[i], nu
        )
        
        sigma_r_list.append(sigma_r)
        sigma_t_list.append(sigma_t)
        u_r_list.append(u_r)
        r_list.append(r)
    
    # Concatenate results
    sigma_r_total = np.concatenate(sigma_r_list)
    sigma_t_total = np.concatenate(sigma_t_list)
    u_r_total = np.concatenate(u_r_list)
    r_vec = np.concatenate(r_list)
    
    return sigma_r_total, sigma_t_total, u_r_total, r_vec, P


def compute_von_mises_stress(sigma_r: np.ndarray, sigma_t: np.ndarray) -> np.ndarray:
    """
    Compute von Mises equivalent stress in axisymmetric conditions.
    
    For an axisymmetric stress state (σr, σθ, σz=0):
        σ_VM = sqrt(σr² + σθ² - σr·σθ)
    
    Parameters
    ----------
    sigma_r : np.ndarray
        Radial stress [Pa]
    sigma_t : np.ndarray
        Hoop stress [Pa]
        
    Returns
    -------
    sigma_vm : np.ndarray
        von Mises stress [Pa]
    """
    return np.sqrt(sigma_r**2 + sigma_t**2 - sigma_r * sigma_t)


def compute_tresca_stress(sigma_r: np.ndarray, sigma_t: np.ndarray) -> np.ndarray:
    """
    Compute Tresca equivalent stress in axisymmetric conditions.
    
    Parameters
    ----------
    sigma_r : np.ndarray
        Radial stress [Pa]
    sigma_t : np.ndarray
        Hoop stress [Pa]
        
    Returns
    -------
    sigma_tresca : np.ndarray
        Tresca stress [Pa]
    """
    sigma_z = np.zeros_like(sigma_r)  # Zero axial stress
    
    # Principal stress differences
    diff1 = np.abs(sigma_r - sigma_t)
    diff2 = np.abs(sigma_t - sigma_z)
    diff3 = np.abs(sigma_z - sigma_r)
    
    return np.maximum(np.maximum(diff1, diff2), diff3)


#%% TEST CASES CIRCE


if __name__ == "__main__":
    # CIRCE0D stress solver verification: Lame, CS 3-layer, composite
    import D0FUS_BIB.D0FUS_figures as figs
    figs.plot_CIRCE_stress_verification()

#%% print

if __name__ == "__main__":
    print("##################################################### TF Model ##########################################################")
    
#%% Academic model

def f_TF_academic(a, b, R0, σ_TF, J_max_TF, B_max_TF, Choice_Buck_Wedg,
                  coef_inboard_tension, F_CClamp, delta_port=0.0, SF_TF=1.0):
    """
    Calculate the thickness of the TF coil using a 2-layer thin cylinder model.

    Layer 1 (WP):   conductor annulus sized by NI / J_max_TF.
    Layer 2 (Nose): steel casing sized by Tresca (radial pressure or hoop).

    The vertical tension at the midplane is obtained from the Maxwell stress
    integral through the toroidal bore:
        T_separating = π B0² R0² / μ0 × ln(R2/R1)

    Parameters
    ----------
    a : float
        Minor radius [m].
    b : float
        First Wall + Breeding Blanket + Neutron Shield + Gaps [m].
    R0 : float
        Major radius [m].
    σ_TF : float
        Design allowable stress of the TF steel (Tresca limit, typically
        ~2/3 of the 4 K yield strength per ITER SDC-IC conventions) [Pa].
    J_max_TF : float
        Maximum current density of the chosen Supra + Cu + He [A/m²].
    B_max_TF : float
        Maximum magnetic field at TF inner conductor [T].
    Choice_Buck_Wedg : str
        Mechanical option: 'Bucking', 'Plug', or 'Wedging'.
    coef_inboard_tension : float
        Fraction of total tension carried by inboard leg [-].
    F_CClamp : float
        Clamping force subtracted from tension [N].
    delta_port : float, optional
        Additional radial margin between the blanket outer edge and the
        TF outer-leg conductor [m], driven by toroidal-ripple and minimum
        port-access constraints. Pushes R2 outward so that the F_z log
        term ln(R2 / R1) reflects the actual outer-leg position. Default:
        0.0 (matches the original analytic formula).
    SF_TF : float, optional
        Safety factor applied to the steel mechanical allowable σ_TF.
        Captures the realistic CICC packing penalty (unfilled WP envelope,
        inter-pancake plates, helium manifolds, ground insulation), plus
        stress concentrations, weld efficiency and manufacturing tolerances
        not represented in the idealised area model. The effective allowable
        used by the solver is σ_TF / SF_TF. Default 1.0 (no margin).
        Realistic engineering value ≈ 1.5 for large-magnet CICC designs.

    Returns
    -------
    c : float
        Total TF inboard radial thickness (WP + Nose) [m].
    c_WP : float
        Winding pack thickness [m].
    c_Nose : float
        Structural nose thickness [m].
    σ_z : float
        Axial (vertical) stress in the nose [Pa].
    σ_theta : float
        Hoop stress in the nose [Pa].
    σ_r : float
        Radial stress in the nose [Pa].
    Steel_fraction : float
        Nose / total thickness ratio [-].

    References
    ----------
    Auclair T., Boudes B., Duchateau J.-L., Nardon E., Pittaluga L.,
    Sarazin Y., Sutcliffe F. & Torre A. (2026), "Impact of mechanical
    constraints on tokamak design and implications for high field power
    plants", submitted to Nuclear Fusion, arXiv:2606.07201.
    https://arxiv.org/abs/2606.07201
        Thin-cylinder model: Section 2; F_z derivation: Appendix C;
        first-order thickness expressions: Appendix A.
    Freidberg J.P. et al., Phys. Plasmas 22 (2015) 070901.
    """

    # Apply safety factor on the steel mechanical allowable.
    # All downstream stress balances (Tresca, F_z, hoop) use σ_TF
    # divided by SF_TF, so the solver sizes the structure to saturate
    # the reduced allowable. The resulting thickness is self-consistently
    # larger in a non-linear way (axial and radial contributions couple).
    σ_TF = σ_TF / SF_TF
    
    def f_B0(Bmax, a, b, R0):
        """
        
        Estimate the magnetic field in the centre of the plasma
        
        Parameters
        ----------
        Bmax : The magnetic field at the inboard of the Toroidal Field (TF) coil [T]
        a : Minor radius [m]
        b : Thickness of the First Wall+ the Breeding Blanket+ The Neutron shield+ The Vacuum Vessel + Gaps [m]
        R0 : Major radius [m]

        Returns
        -------
        B0 : The estimated central magnetic field [T]
        
        """
        B0 = Bmax*(1-((a+b)/R0))
        return B0

    # 1. Calculate the central magnetic field B0 based on geometry and maximum field
    B0 = f_B0(B_max_TF, a, b, R0)

    # 2. Inner (inboard leg) and outer (outboard leg) radii
    R1_0 = R0 - a - b
    R2_0 = R0 + a + b

    # 3. Effective number of turns NI required to generate B0
    NI = 2 * np.pi * R0 * B0 / μ0

    # 4. Conductor cross-section required to provide the desired current
    S_cond = NI / J_max_TF

    # 5. Inner layer thickness c1 derived from the circular cross-section
    c_WP = R1_0 - np.sqrt(R1_0**2 - S_cond / np.pi)

    # 6. Calculate new radii after adding c1.
    #    delta_port shifts R2 outward to capture the ripple and port-access
    #    margin between the blanket outer edge and the TF outer-leg conductor.
    R1 = R1_0 - c_WP  # Effective inner radius
    R2 = R2_0 + c_WP + delta_port  # Effective outer radius

    # 7. Vertical separating force from Maxwell stress integral through midplane:
    #    T_sep = π B0² R0² / μ0 × ln(R2/R1),  corrected by clamping and inboard fraction.
    if (R2 > 0) and (R1 > 0) and (R2 / R1 > 0):
        # Inboard tension, net of the clamping force and clipped at zero
        # tension (same convention as the Refined model).
        T = max(0.0, (np.pi * B0**2 * R0**2) / μ0 * math.log(R2 / R1) - F_CClamp) * coef_inboard_tension
    else:
        # Invalid geometric conditions
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    # 8. Radial pressure P due to the magnetic field B_max_TF
    P = B_max_TF**2 / (2 * μ0)

    # 9. Mechanical option choice: "bucking" or "wedging"
    if Choice_Buck_Wedg in ("Bucking", "Plug"):
        # Bucking, thin-shell closed form (paper, Appendix A.2): the nose
        # reacts the inboard tension T in series with the radial magnetic
        # pressure P (Tresca: σ_z + σ_r ≤ σ_TF → σ_z ≤ σ_TF − P):
        #   c_Nose = T / (2π R1 (σ_TF − P)),
        # which with the default equal split (1/2) and no clamping gives the
        # paper form B0²R0² ln(R2/R1) / (4 μ0 R1 (σ_TF − P)).
        c_Nose = T / (2 * np.pi * R1 * (σ_TF - P))
        σ_r = P  # Radial stress
        σ_z = T / (2 * np.pi * R1 * c_Nose) if c_Nose > 0 else 0.0  # Axial stress (no nose when fully clamped)
        σ_theta = 0

    elif Choice_Buck_Wedg == "Wedging":
        # Wedging, thin-shell closed form (paper, Appendix A.1): Tresca
        # superposition of the hoop demand and the tension demand,
        #   c_Nose = B0²R0² / (2 μ0 R1 σ_TF) + T / (2π R1 σ_TF),
        # which with the default equal split (1/2) and no clamping gives the
        # paper form B0²R0² / (2 μ0 R1 σ_TF) × (1 + ln(R2/R1)/2).
        c_Nose = (B0**2 * R0**2) / (2 * μ0 * R1 * σ_TF) + T / (2 * np.pi * R1 * σ_TF)
        σ_theta = P * R1 / c_Nose  # Circumferential stress
        σ_z = T / (2 * np.pi * R1 * c_Nose)  # Axial stress
        σ_r = 0
        
    else:
        raise ValueError("Choose 'Bucking' or 'Wedging' as the mechanical option.")

    # 10. Total thickness c (sum of the two layers)
    c = c_WP + c_Nose

    # Verify that c_WP is valid
    if c is None or np.isnan(c) or c < 0 or c > (c_WP + c_Nose) or c > R0 - a - b:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    
    Steel_fraction = c_Nose / c

    return c, c_WP, c_Nose, σ_z, σ_theta, σ_r, Steel_fraction

    
#%% Refined model

def Winding_Pack_refined(R_0, a, b, sigma_max, J_max, B_max, omega, n,
                       grading=False, delta_port=0.0, F_CClamp=0.0,
                       coef_inboard_tension=0.5):

    """
    Computes the winding pack thickness and stress ratio under Tresca criterion.

    When grading=False (default):
        Uniform α. Log-spaced adaptive bracket search + brentq root-finding.
        Tresca is satisfied at the most loaded point only.

    When grading=True:
        Radially varying α(R). Tresca is saturated at every radius.
        Uses inward radial integration with self-consistent σ_z (Picard).
        Typically reduces c_WP by 8 to 25% depending on B_max.
        A strict-refinement guarantee is enforced: the graded result is
        compared against the ungraded analytical baseline and the smaller
        c_WP is returned. The ungraded solver acts as a safety net when
        the graded radial integration converges on an unphysical state
        (e.g. NI(R) reaching R = 0 before being consumed, which would
        otherwise propagate as c_WP ≈ R_ext, TF occupying all the
        inboard radial budget). Grading can therefore never degrade the
        ungraded baseline.

    Radial stress convention (shared by both modes):
        The smeared radial stress at any radius R inside the winding pack
        is obtained from a force balance on the cylindrical annulus
        outside R, giving

            sigma_r(R) = (1 / R) * integral from R to R_ext of
                         alpha(R') * J_max * B(R') * R' dR'.

        For uniform alpha (ungraded branch) this admits the closed form

            sigma_r(R_sep) = f_Laplace(R_sep, R_ext) * P_mag,

        with P_mag = B_max**2 / (2 * mu0) the magnetic pressure at the
        high-field face and f_Laplace a purely geometric factor that goes
        to unity in the thin-shell limit R_sep -> R_ext. For varying
        alpha(R) (graded branch) the same integral is built up
        trapezoidally during the inward radial sweep. The peak stress in
        the structural steel is in both cases obtained by scaling the
        smeared bore value with 1 / gamma(alpha, n).

    Args:
        R_0: Major radius [m]
        a: Plasma minor radius [m]
        b: Radial build from plasma edge to TF inner face [m]
        sigma_max: Maximum allowable Tresca stress [Pa]
        J_max: Maximum engineering current density [A/m²]
        B_max: Peak magnetic field [T]
        omega: WP share of the vertical tension, f_z_WP [dimensionless].
            This is the parameter f_z,WP of Auclair et al. (2026), Table 1
            and Eq. 23: the fraction of the inboard-leg tension carried by
            the winding-pack steel, the complement (1 - f_z_WP) being
            reacted by the nose. The inboard share of the total vertical
            force is coef_inboard_tension (1/2 in Eq. 23, the 2 mu0
            denominator). Typical: 0.4-0.6; total inboard thickness is
            weakly sensitive to it (paper, Appendix M).
        n: Geometric factor for gamma (steel area fraction) [dimensionless]
        grading: bool, optional
            If True, use radially graded α(R) model. Default: False.
        delta_port: float, optional
            Additional radial margin between the blanket outer edge and the
            TF outer-leg conductor [m]. Sized to satisfy a maximum toroidal
            field ripple at the plasma edge and a minimum port-access width,
            typically computed by Number_TF_coils(). Enters the F_z log
            argument as ln((R_0 + a + b + delta_port) / (R_0 - a - b)),
            increasing the predicted vertical tension. Default: 0.0
            (matches Eq. 5 of Auclair et al. (2026), arXiv:2606.07201,
            slightly non-conservative).
        F_CClamp: float, optional
            External clamping (pre-compression) force [N], subtracted from
            the TOTAL vertical separating force N_coil x F_z before the
            WP/nose tension partition, F_z' = F_z - F_z_PC, following the
            pre-compression convention of Auclair et al. (2026) and the
            same convention as f_TF_academic. Implemented as a rescaling
            of the logarithmic tension term. Clipped so that the residual
            tension cannot become negative. Default: 0.0.
        coef_inboard_tension: float, optional
            Inboard share of the total vertical force N_coil x F_z [-],
            shared with Nose_refined. Default 0.5, the equal
            inboard/outboard split of a Princeton D coil (Auclair et al.
            2026, Eq. 23).

    Returns:
        winding_pack_thickness: R_ext - R_sep [m]
        sigma_r: Radial stress at solution [Pa]
        sigma_z: Axial stress at solution [Pa]
        sigma_theta: Hoop stress at solution [Pa]
        Steel_fraction: 1 - alpha (structural fraction) [-]
            For graded: area-weighted average ⟨1 - α⟩.

    Limitations:
        The axial stress σ_z accounts for the vertical component of the
        in-plane Lorentz force (centering force), but does NOT include:
        - The overturning moment (out-of-plane torque from I_TF × B_poloidal).
          For high aspect ratio (A > 3), this contributes < 5% of σ_z.
          For low aspect ratio (A < 2.5, e.g. spherical tokamaks), the
          overturning bending stress can reach 10-20% of σ_z and should
          be evaluated with a dedicated structural model.
        - Thermal stresses from cool-down (typically 30-50 MPa for LTS,
          higher for HTS due to CTE mismatch).
        These omissions make the present model slightly non-conservative
        for compact / low-A designs.
    """

    R_ext = R_0 - a - b

    # Check J_max before proceeding
    if J_max is None or J_max <= 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    if R_ext <= 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan
        # raise ValueError("R_ext must be positive. Check R_0, a, and b.")

    ln_term = np.log((R_0 + a + b + delta_port) / (R_ext))
    if ln_term <= 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan
        # raise ValueError("Invalid logarithmic term: ensure R_0 + a + b > R_0 - a - b")

    # Clamping (pre-compression) offset: F_z' = F_z - F_CClamp, applied to
    # the total vertical force N_coil x F_z = pi B_max^2 R_ext^2 ln_term / mu0
    # (thin-shell B0 R0 = B_max R_ext). Since every tension term downstream
    # (ungraded and graded) is linear in ln_term, the offset is implemented
    # as a rescaling of ln_term, clipped at zero tension.
    if F_CClamp > 0.0:
        F_z_tot = np.pi * B_max**2 * R_ext**2 * ln_term / μ0
        ln_term = ln_term * max(0.0, 1.0 - F_CClamp / F_z_tot)

    # === Ungraded analytical solution ===
    # Always computed: used directly when grading=False, and as the
    # mandatory fallback baseline when grading=True to enforce the
    # strict-refinement principle (see docstring).
    def alpha(R_sep):
        denom = R_ext**2 - R_sep**2
        if denom <= 0:
            return np.nan
        val = (2 * B_max / (μ0 * J_max)) * (R_ext / denom)
        if np.iscomplex(val) or val < 0 or val > 1 :
            return np.nan
        return val

    def sigma_r_smeared_bore(R_sep):
        """
        Smeared radial stress at the WP bore (R = R_sep), uniform-alpha leg.

        Derived from the equilibrium relation for an axisymmetric thick
        cylinder carrying a uniform Lorentz body force,

            sigma_r(R) = (1 / R) * integral from R to R_ext of
                         J * B(R') * R' dR',

        evaluated at the bore R = R_sep, with B(R) given by Ampere's law
        inside the conductor. The closed form factorises the magnetic
        pressure at the high-field face,

            P_mag = B_max**2 / (2 * mu0),

        from a purely geometric concentration factor,

            f_Laplace(r_i, r_e) = 4 r_e**2 (r_e + 2 r_i)
                                  / [3 r_i (r_e + r_i)**2],

        so that sigma_r,smeared(r_i) = f_Laplace * P_mag. The factor tends
        to unity in the thin-shell limit r_i -> r_e (Maxwell pressure
        recovered) and grows monotonically as r_i decreases, reflecting
        the volumetric J x B load being borne by an inner surface of
        shrinking area. The peak stress in the structural steel is then
        obtained downstream by scaling with 1 / gamma(alpha, n).

        Returns
        -------
        float
            Bore-smeared radial stress [Pa], or +inf if R_sep is degenerate.
        """
        if R_sep <= 0:
            return np.inf
        P_mag     = B_max**2 / (2.0 * μ0)
        f_Laplace = (4.0 * R_ext**2 * (R_ext + 2.0 * R_sep)
                     / (3.0 * R_sep * (R_ext + R_sep)**2))
        return f_Laplace * P_mag

    def tresca_residual(R_sep):
        a_val = alpha(R_sep)
        if np.isnan(a_val):
            return np.inf
        g_val = gamma_func(a_val, n)
        if np.isnan(g_val):
            return np.inf
        try:
            # Radial stress in the steel = bore-smeared sigma_r divided by gamma.
            sigma_r = sigma_r_smeared_bore(R_sep) / g_val
            denom_z = R_ext**2 - R_sep**2
            if denom_z <= 0:
                return np.inf
            sigma_z = (omega / (1 - a_val)) * coef_inboard_tension * B_max**2 * R_ext**2 / (μ0 * denom_z) * ln_term
            val = sigma_r + sigma_z - sigma_max
            return np.sign(val) * np.log1p(abs(val))
        except Exception:
            return np.inf

    # === Root search ===
    # Search variable: WP thickness d = R_ext - R_sep (not R_sep directly).
    # Hybrid log+linear probing with exhaustive bracket collection handles
    # both thin HTS (d ~ cm) and thick LTS (d ~ m) solutions, including
    # narrow valid islands at high field that pure log spacing can miss.
    # Typical call budget: ~35 evaluations (Pass 1 success) to ~85 (worst case).

    d_lo = 1e-3                # Minimum WP thickness [m]
    d_hi = R_ext - 1e-3        # Maximum WP thickness (nearly solid cylinder)

    if d_lo >= d_hi:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    def residual_vs_d(d):
        """Tresca residual as a function of WP thickness d = R_ext - R_sep."""
        return tresca_residual(R_ext - d)

    # The Tresca residual of this branch is unimodal in d (see
    # _unimodal_smallest_root), so the smallest root is obtained by locating
    # the interior minimum and bisecting on the decreasing side. This replaces
    # the probing grid, which could miss a root sitting in a feasible window
    # narrower than the probe spacing and then return the larger root instead.
    d_solution = _unimodal_smallest_root(residual_vs_d, d_lo, d_hi)

    if np.isnan(d_solution):
        result_ungraded = (np.nan, np.nan, np.nan, np.nan, np.nan)
    else:
        R_sep_solution = R_ext - d_solution

        # Final stress calculation for the ungraded solution
        a_val = alpha(R_sep_solution)
        g_val = gamma_func(a_val, n)

        if np.isnan(a_val) or np.isnan(g_val):
            result_ungraded = (np.nan, np.nan, np.nan, np.nan, np.nan)
        else:
            try:
                # Radial stress in the steel = bore-smeared sigma_r divided by gamma,
                # using the same moment-weighted Laplace expression as the residual
                # so that the reported solution is exactly consistent with the
                # Tresca check that selected it.
                sigma_r = sigma_r_smeared_bore(R_sep_solution) / g_val
                sigma_z = (omega / (1 - a_val)) * coef_inboard_tension * B_max**2 * R_ext**2 / (μ0 * (R_ext**2 - R_sep_solution**2)) * ln_term
                sigma_theta = 0
                winding_pack_thickness = R_ext - R_sep_solution
                Steel_fraction = (1 - a_val)
                result_ungraded = (winding_pack_thickness, sigma_r, sigma_z,
                                   sigma_theta, Steel_fraction)
            except Exception:
                result_ungraded = (np.nan, np.nan, np.nan, np.nan, np.nan)

    # Ungraded path: return immediately.
    if not grading:
        return result_ungraded

    # === Graded branch with strict-refinement guarantee ===
    # The graded radial-integration solver _solve_graded_wp can in some
    # regimes return a converged-but-unphysical result, where the inward
    # integration of NI(R) consumes the available radial space before
    # depleting the ampere-turns (R reaches the cylinder centre with
    # NI > 0). This propagates as c_WP ≈ R_ext, effectively reporting a
    # TF that occupies all the inboard space.
    #
    # To prevent the graded model from ever degrading the ungraded
    # baseline, we compute both and return the smaller c_WP. The
    # ungraded analytical solver is robust on the same domain and acts
    # as a safety net. Where the graded model legitimately improves the
    # result, the gain is preserved; otherwise, the ungraded result is
    # returned unchanged.
    result_graded = _solve_graded_wp(R_ext, B_max, J_max, sigma_max,
                                     omega, n, ln_term,
                                     coef_inboard_tension=coef_inboard_tension)

    c_ungraded = result_ungraded[0]
    c_graded   = result_graded[0]

    # The fallback must never be silent. Grading can only lower the stress at a
    # given thickness, so a converged graded solution is necessarily at most the
    # ungraded baseline. Returning the baseline therefore means the graded
    # solver did not deliver, and the caller is reporting an ungraded result
    # under a graded label. Left unsignalled, that shows up in a scan as a step
    # of several tens of percent in the returned thickness for a few percent of
    # change in the inputs, which reads as a non-monotonicity of the model.
    if not np.isfinite(c_graded):
        warnings.warn(
            "TF graded winding-pack solver did not converge "
            f"(B_max={B_max:.1f} T, J={J_max/1e6:.0f} MA/m2, "
            f"sigma={sigma_max/1e6:.0f} MPa); falling back to the ungraded "
            "baseline, which is an upper bound. The returned thickness is "
            "therefore NOT a graded result.",
            RuntimeWarning, stacklevel=2)
        return result_ungraded
    if not np.isfinite(c_ungraded):
        return result_graded
    if c_graded <= c_ungraded:
        return result_graded
    warnings.warn(
        "TF graded winding-pack solution exceeds the ungraded baseline "
        f"({c_graded:.3f} m vs {c_ungraded:.3f} m); this is not physical and "
        "indicates a solver failure. Falling back to the baseline.",
        RuntimeWarning, stacklevel=2)
    return result_ungraded

def Nose_refined(R_ext_Nose, sigma_max, omega, B_max, R_0, a, b,
               coef_inboard_tension, delta_port=0.0, F_CClamp=0.0):
    """
    Compute the inner radius of the TF nose (inner structural casing).

    Analytical thick-cylinder model: finds the inner radius Ri such that
    the Tresca stress at Ri equals sigma_max.

    The caller computes the nose thickness as:
        c_Nose = R_ext_Nose - Nose_refined(R_ext_Nose, ...)

    Parameters
    ----------
    R_ext_Nose : float
        External radius of the nose region [m].
        Typically R_ext_Nose = R0 - a - b - c_WP.
    sigma_max : float
        Maximum allowable Tresca stress [Pa].
    omega : float
        WP share of the vertical tension f_z,WP [-] (Auclair et al. 2026,
        Table 1). The nose reacts the complementary share (1 - f_z,WP)
        of the inboard-leg tension. Typical: 0.4-0.6.
    B_max : float
        Peak magnetic field at the TF inboard conductor (R0 - a - b) [T].
    R_0 : float
        Plasma major radius [m].
    a : float
        Plasma minor radius [m].
    b : float
        Radial build from plasma edge to TF inner face [m].
    coef_inboard_tension : float
        Inboard share of the total vertical force N_coil x F_z [-], the
        same share as in Winding_Pack_refined. 1/2 for a Princeton D coil
        (Auclair et al. 2026, Eq. 23).
    F_CClamp : float, optional
        External clamping (pre-compression) force [N], subtracted from the
        TOTAL vertical separating force before the WP/nose partition
        (same convention as Winding_Pack_refined and f_TF_academic).
        Default: 0.0.
    delta_port : float, optional
        Additional radial margin between the blanket outer edge and the
        TF outer-leg conductor [m], driven by toroidal-ripple and minimum
        port-access constraints. Enters the F_z log argument as
        ln((R_0 + a + b + delta_port) / (R_0 - a - b)). Default: 0.0.

    Returns
    -------
    Ri : float
        Inner radius of the nose [m].
        Returns NaN if no valid solution exists (stress too high).
    """
    
    # Centering pressure transmitted from WP to nose outer surface.
    # The magnetic pressure B_max²/(2μ0) acts at R_TF.  By cylindrical membrane
    # force balance (P × r = const for the centering force), the contact pressure
    # at R_nose is amplified by the circumference ratio R_TF / R_nose.
    P = (B_max**2) / (2 * μ0) * (R_0 - a - b) / R_ext_Nose
    
    # Logarithmic term entering F_z. The numerator uses the actual TF outer-leg
    # location (R_0 + a + b + delta_port), not just the blanket outer edge,
    # to capture the ripple and port-access margin (see Number_TF_coils()).
    log_term = np.log((R_0 + a + b + delta_port) / (R_0 - a - b))

    # Clamping (pre-compression) offset, consistent with Winding_Pack_refined:
    # F_z' = F_z - F_CClamp on the total vertical force, with the same
    # thin-shell evaluation B0 R0 = B_max (R_0 - a - b). The nose tension
    # term below is linear in log_term, so the offset is a rescaling.
    if F_CClamp > 0.0:
        F_z_tot = np.pi * B_max**2 * (R_0 - a - b)**2 * log_term / μ0
        log_term = log_term * max(0.0, 1.0 - F_CClamp / F_z_tot)
    
    # Tresca at the nose bore, sigma_z - sigma_theta = sigma_max, with the
    # Lame hoop stress of a cylinder under external pressure P,
    #   sigma_theta(Ri) = -2 P R_ext_Nose^2 / (R_ext_Nose^2 - Ri^2),
    # and the axial stress of the nose share of the vertical force,
    #   sigma_z = F_nose / (pi (R_ext_Nose^2 - Ri^2)),
    #   F_nose  = (1 - omega) coef pi B_max^2 R_ext^2 ln(R2/R1) / mu0.
    # F_nose is a share of the same total force as the WP sigma_z (Auclair
    # et al. 2026, Eqs. 5 and 23), written with B_max R_ext = B0 R0 at the
    # conductor radius R_ext = R_0 - a - b, not with the nose radius.
    R_ext = R_0 - a - b
    term_intermediate = (2 * P * R_ext_Nose**2
                         + (1 - omega) * coef_inboard_tension * B_max**2 * R_ext**2
                         * log_term / μ0) / sigma_max
    term = R_ext_Nose**2 - term_intermediate
    if term < 0:
        # raise ValueError("Negative value under square root. Check your input parameters.")
        return(np.nan)
    
    Ri = np.sqrt(term)
    
    return Ri

def f_TF_refined(a, b, R0, σ_TF, J_max_TF, B_max_TF, Choice_Buck_Wedg, omega, n,
               c_BP, coef_inboard_tension, F_CClamp, TF_grading=False,
               delta_port=0.0, SF_TF=1.0, kappa=None, f_case_min=0.0):
    
    """
    Calculate the thickness of the TF coil using a 2 layer thick cylinder model 

    Parameters:
    a : Minor radius (m)
    b : 1rst Wall + Breeding Blanket + Neutron Shield + Gaps (m)
    R0 : Major radius (m)
    σ_TF : Design allowable stress of the TF steel (Tresca limit) (Pa)
    J_max_TF : Maximum current density of the chosen Supra + Cu + He (A/m²)
    B_max_TF : Maximum magnetic field (T)
    Choice_Buck_Wedg : Mechanical configuration ('Bucking', 'Wedging', 'Plug')
    omega : WP share of the vertical tension f_z,WP [-]
        (Auclair et al. 2026, Table 1 and Eq. 23)
    n : Conductor geometry factor for γ(α, n) [-]
    c_BP : Backplate cover on the plasma side of the winding pack (m),
        all mechanical options. B_max sits behind it, at R0 - a - b - c_BP
        (f_TF_cover, f_B0)
    coef_inboard_tension : Inboard share of the total vertical force [-]
        (keep 0.5 for consistency with the WP sigma_z; see Nose_refined)
    F_CClamp : Clamping (pre-compression) force [N], subtracted from the
        total vertical separating force N_coil x F_z before the WP/nose
        tension partition (F_z' = F_z - F_z_PC, pre-compression convention
        of Auclair et al. 2026). Propagated to both Winding_Pack_refined
        and Nose_refined.
    TF_grading : bool, optional
        If True, use radially graded α(R) in the WP. Default: False.
    delta_port : float, optional
        Additional radial margin between the blanket outer edge and the
        TF outer-leg conductor [m], required to satisfy a target toroidal
        field ripple and a minimum port-access width. Typically obtained
        from Number_TF_coils(R0, a, b, ripple_adm, L_min). Propagated to
        Winding_Pack_refined and Nose_refined so that F_z and σ_z are
        evaluated with the actual outer-leg position rather than the
        blanket outer edge. Default: 0.0 (paper convention).
    SF_TF : float, optional
        Safety factor applied to the steel mechanical allowable σ_TF before
        the WP and Nose stress balances. Captures the realistic CICC packing
        penalty (unfilled WP envelope, inter-pancake plates, helium
        manifolds, ground insulation), plus stress concentrations, weld
        efficiency and manufacturing tolerances not represented in the
        idealised area model. The effective allowable propagated to
        Winding_Pack_refined and Nose_refined is σ_TF / SF_TF. Default 1.0
        (no margin). Realistic engineering value ≈ 1.5 for large-magnet
        CICC designs.
    kappa : float or None, optional
        Plasma elongation, used only by the optional casing floor below.
        Default None, which disables the floor whatever f_case_min is.
    f_case_min : float, optional
        Opt-in empirical floor on the casing, expressed as a fraction of the
        plasma height, c_case_min = f_case_min * 2 kappa a. Default 0.0, i.e.
        inactive. See the annotation at the floor itself: it is a one-parameter
        fit on three published decompositions, offered as a convenience and not
        as part of the mechanical model. Without it the returned thickness is a
        lower bound on the built one, reached when the casing is stress-driven.

    Returns:
    c : TF total inboard radial thickness [m]
    c_WP : Winding pack thickness [m]
    c_Nose : Nose thickness [m]
    σ_z, σ_theta, σ_r : Stress components [Pa]
    Steel_fraction : Average structural fraction [-]
    
    """
    
    debuging = 'Off'

    # Apply safety factor on the steel mechanical allowable. Both the
    # Winding_Pack_refined and Nose_refined sub-solvers receive the reduced
    # value, so the WP/Nose split is sized consistently against σ_TF / SF_TF.
    # The non-linear coupling between c_WP (which sets R_ext, hence B and J)
    # and c_Nose (which sees the resulting vertical force) means the total
    # thickness response to SF_TF is not affine in 1/SF_TF.
    σ_TF = σ_TF / SF_TF
    
    if Choice_Buck_Wedg == "Wedging":
        
        # Backplate cover on the plasma side, as in ITER [Sborchia 2008]: the
        # winding pack, with B_max on its face, starts at R0 - a - b - c_BP.
        b_WP = b + c_BP

        c_WP, σ_r, σ_z, σ_theta, Steel_fraction  = Winding_Pack_refined( R0, a, b_WP, σ_TF, J_max_TF, B_max_TF, omega, n, grading=TF_grading, delta_port=delta_port, F_CClamp=F_CClamp, coef_inboard_tension=coef_inboard_tension)
        
        # Vérification que c_WP est valide
        if c_WP is None or np.isnan(c_WP) or c_WP < 0:
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
        
        c_Nose = R0 - a - b_WP - c_WP - Nose_refined(R0 - a - b_WP - c_WP, σ_TF, omega, B_max_TF, R0, a, b_WP,
                                          coef_inboard_tension, delta_port=delta_port, F_CClamp=F_CClamp)

        # Vérification que c_Nose est valide
        if c_Nose is None or np.isnan(c_Nose) or c_Nose < 0:
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
        
        # Optional minimum radial casing, DISABLED BY DEFAULT.
        #
        # Rationale and status. An earlier revision applied this floor
        # unconditionally, on the grounds that the criterion under-predicted
        # the JT-60SA inboard leg by 42 %. That premise was wrong. The 0.41 m
        # taken as the published JT-60SA thickness had no traceable source and
        # described the pre-rebaselining 90-turn design; Nannini et al., IEEE
        # Trans. Appl. Supercond. 20(3) 521 (2010), Fig. 1, dimensions the
        # as-built inboard leg between R = 1.065 m and R = 1.320 m, i.e.
        # 0.255 m, with the dimension chain 64 + 5 + 144 + 3 + 10 + 20 giving
        # 0.246 m and the text quoting a 0.235 m wedged radial length. Against
        # 0.25 m the criterion alone returns 0.240 m, i.e. -4 %, so there is no
        # deficit to correct and the floor is retired.
        #
        # The physical observation behind it survives and is documented in the
        # sources: the casing of a small machine is not stress-driven. Tsuchiya
        # et al. (2008) report a case Tresca of 280 MPa against a 547 MPa
        # allowable and state that the "coil case has margin of mechanical
        # strength"; Nannini et al. (2010) write that "the stresses are
        # relatively low in the casing". Its thickness is set instead by weld
        # access and distortion control, by the machining of the wedge faces,
        # by helium manifolds and ground insulation, and by the case acting as
        # the primary structure of the whole magnet system. None of these
        # shrink with the field, so the criterion returns a LOWER BOUND on the
        # built thickness, reached when the casing is stress-driven.
        #
        # The floor below is kept as an opt-in for users who need a single
        # number rather than a lower bound. It is a fit on three published
        # decompositions normalised by the plasma height 2 kappa a (ratios
        # 0.041, 0.058, 0.058), i.e. one parameter on three points, and it is
        # not part of the model. It is active only if BOTH kappa is not None
        # and f_case_min > 0; both defaults now make it inert.
        if kappa is not None and f_case_min > 0.0 and np.isfinite(c_Nose):
            c_case_min = f_case_min * 2.0 * kappa * a
            c_Nose = max(c_Nose, c_case_min - c_BP)

        # Vérification que la somme ne dépasse pas R0 - a - b - c_BP
        if (c_WP + c_Nose) > (R0 - a - b_WP):
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
        
        # Epaisseur totale de la bobine
        c  = c_WP + c_Nose + c_BP
        
        if __name__ == "__main__" and debuging == 'On':
            
            print(f'Winding pack width : {c_WP}')
            print(f'Nose width : {c_Nose}')
            print(f'Backplate width : {c_BP}')
    
    elif Choice_Buck_Wedg == "Bucking" or Choice_Buck_Wedg == "Plug":
        
        # Same plasma-side backplate as in wedging: a bucked coil keeps its
        # case wall on the plasma side, only the nose is replaced by the CS
        # support. The winding pack, with B_max on its face, starts at
        # R0 - a - b - c_BP.
        b_WP = b + c_BP

        c_WP, σ_r, σ_z, σ_theta, Steel_fraction = Winding_Pack_refined(R0, a, b_WP, σ_TF, J_max_TF, B_max_TF, omega, n, grading=TF_grading, delta_port=delta_port, F_CClamp=F_CClamp, coef_inboard_tension=coef_inboard_tension)
        
        c_Nose = 0
        
        # Vérification que c_WP est valide
        if c_WP is None or np.isnan(c_WP) or c_WP < 0 or c_WP > R0 - a - b_WP :
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

        c = c_WP + c_BP
        
    else : 
        print( "Choose a valid mechanical configuration" )
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    return c, c_WP, c_Nose, σ_z, σ_theta, σ_r, Steel_fraction


def f_TF_cover(Radial_build_model, c_BP):
    """
    Backplate cover between the plasma face of the TF coil and its winding
    pack [m].

    The refined builds contain it for every mechanical option (f_TF_refined:
    c = c_WP + c_Nose + c_BP in wedging, c = c_WP + c_BP in bucking and plug).
    B_max then sits on the winding pack, behind the cover, at
    R0 - a - b - c_BP. The academic build has no cover.
    """
    if Radial_build_model in ("refined", "CIRCE"):
        return c_BP
    return 0.0


#%% TF Benchmark
if __name__ == "__main__":
    # TF coil benchmark table: D0FUS vs published references
    import D0FUS_BIB.D0FUS_figures as figs
    figs.plot_TF_benchmark_table(cfg=cfg)

#%% TF plot
    
if __name__ == "__main__":
    # TF winding-pack thickness vs B_max — Academic vs refined
    # No explicit parameters: uses plot_TF_thickness_vs_field defaults
    # (Giannini 2023: a=2.0, b=2.7, R0=9.0, σ_TF=867 MPa, J=60 MA/m²)
    import D0FUS_BIB.D0FUS_figures as figs
    figs.plot_TF_thickness_vs_field(cfg=cfg)

#%% TF Grading

if __name__ == "__main__":
    print("##################################################### TF Grading ##########################################################")
    # TF winding-pack grading: thickness, reduction, and α(R) profile
    # No explicit parameters: uses figures.py defaults
    import D0FUS_BIB.D0FUS_figures as figs
    figs.plot_TF_grading_thickness_vs_field(cfg=cfg)
    figs.plot_TF_grading_reduction(cfg=cfg)
    figs.plot_TF_grading_alpha_profile(cfg=cfg)

#%% Print
        
if __name__ == "__main__":
    print("##################################################### CS Model ##########################################################")

#%% Resistivity and effective resistance
# NOTE: All plasma resistivity functions (eta_old, eta_spitzer, eta_sauter,
# eta_redl, _coulomb_logarithm) and the effective resistance / loop voltage
# functions (f_Reff, f_Vloop) now live in D0FUS_physical_functions.py.
# They are imported at module level.

if __name__ == "__main__":
    # Plasma resistivity: Wesson / Spitzer / Sauter / Redl — ITER-like parameters
    import D0FUS_BIB.D0FUS_figures as figs
    figs.plot_resistivity_models()
    
#%% Magnetic flux calculation

def f_Psi_PI(R0, E_BD=0.25):
    """
    Plasma initiation flux from Faraday's law.

    During plasma breakdown, the central solenoid imposes a toroidal
    loop voltage V_loop = 2 pi R0 E_phi to ionise the filling gas and
    burn through low-Z impurities.  Integrating Faraday's law over the
    breakdown duration t_BD gives the consumed flux:

        Psi_PI = V_loop * t_BD = 2 pi R0 * (E_phi * t_BD)

    Because only the product E_phi * t_BD is unknown ,
    this product is lumped into a single calibration
    parameter E_BD [V.s/m].  The formula reduces to:

        Psi_PI = 2 pi R0 * E_BD

    The geometric factor 2 pi R0 captures the machine-size scaling
    (larger toroidal circumference requires more flux for the same
    breakdown conditions).  All breakdown physics (fill pressure,
    error field level, pre-ionisation, impurity content) is absorbed
    into E_BD.

    Calibration:
        ITER (R0=6.2 m): Psi_PI ~ 10 Wb  =>  E_BD ~ 0.26 V.s/m.
        Default E_BD = 0.25 is calibrated on this reference.

    Note: Psi_PI is typically < 5% of the total CS flux budget,
    so the result is weakly sensitive to the choice of E_BD.

    Parameters
    ----------
    R0 : float
        Plasma major radius [m].
    E_BD : float, optional
        Breakdown calibration parameter [V.s/m]. Default: 0.25.
        Product of the toroidal electric field at breakdown [V/m]
        and the breakdown duration [s].

    Returns
    -------
    Psi_PI : float
        Flux consumed during plasma initiation [Wb].

    References
    ----------
    Lloyd et al., Plasma Phys. Control. Fusion 33(11), 1441 (1991).
        Breakdown electric field requirements in tokamaks.
    Shimada et al., Nucl. Fusion 47, S1 (2007).
        ITER reference flux budget (Psi_PI ~ 10 Wb).
    """
    return 2.0 * np.pi * R0 * E_BD


def f_Psi_ind(R0, a, kappa, li, Ip):
    """
    Inductive flux consumed to build the plasma current (self-inductance).

    The flux stored in the poloidal magnetic field of a current-carrying
    torus is Psi_ind = Lp * Ip, where Lp = L_ext + L_int.

    External inductance: Hirshman & Neilson (1986) fit
    --------------------------------------------------
    L_ext is computed from the Hirshman & Neilson fit, which is exact
    for an axisymmetric current ring at finite inverse aspect ratio
    epsilon = a/R0 and accounts for elongation:

        aeps = (1 + 1.81 sqrt(eps) + 2.05 eps) ln(8/eps)
               - (2 + 9.25 sqrt(eps) - 1.21 eps)
        beps = 0.73 sqrt(eps) (1 + 2 eps^4 - 6 eps^5 + 3.7 eps^6)

        L_ext = mu0 R0 * aeps * (1 - eps) / (1 - eps + beps * kappa)

    This replaces the Neumann large-aspect-ratio formula
    L_ext = mu0 R0 [ln(8 R0 / (a sqrt(kappa))) - 2], which underestimates
    L_ext by ~8% for ITER (eps = 0.32) and fails qualitatively for
    spherical tokamaks (eps > 0.4).

    Internal inductance
    -------------------
        L_int = mu0 R0 li / 2

    where li = li(3) is the normalised internal inductance returned by
    the q-profile dispatcher (f_q_profile_academic or f_q_profile_refined,
    depending on config.q_profile_mode).

    Parameters
    ----------
    R0 : float
        Plasma major radius [m].
    a : float
        Plasma minor radius [m].
    kappa : float
        Plasma elongation [-].
    li : float
        Normalised internal inductance li(3) [-].
    Ip : float
        Plasma current [A].

    Returns
    -------
    Psi_ind : float
        Inductive flux [Wb].
    Lp : float
        Total plasma self-inductance [H].

    References
    ----------
    Hirshman S.P. & Neilson G.H., Phys. Fluids 29, 790 (1986).
        External inductance fit (exact at finite epsilon).
    Freidberg, Plasma Physics and Fusion Energy, Cambridge (2007), ch. 11.
    Wesson, Tokamaks, 4th ed., Oxford (2011), Sec. 3.9.
    """
    if a <= 0.0 or R0 <= 0.0:
        return (np.nan, np.nan)

    eps = a / R0

    # Hirshman & Neilson (1986) fit for external inductance
    sqrt_eps = math.sqrt(eps)
    aeps = ((1.0 + 1.81 * sqrt_eps + 2.05 * eps) * math.log(8.0 / eps)
            - (2.0 + 9.25 * sqrt_eps - 1.21 * eps))
    beps = 0.73 * sqrt_eps * (1.0 + 2.0*eps**4 - 6.0*eps**5 + 3.7*eps**6)

    L_ext = μ0 * R0 * aeps * (1.0 - eps) / (1.0 - eps + beps * kappa)

    # Internal inductance
    L_int = μ0 * R0 * li / 2.0

    Lp = L_ext + L_int
    return Lp * Ip, Lp


def f_Psi_res(R0, Ip, Ce=0.45):
    """
    Resistive flux consumed during plasma current ramp-up (Ejima formula).

    During current ramp-up, the toroidal electric field must overcome
    both the inductive back-EMF (accounted for in Psi_ind = Lp * Ip)
    and the Ohmic dissipation in the resistive plasma.  The flux lost
    to Ohmic dissipation is Psi_res.

    Dimensional analysis shows that this flux is independent of the
    plasma resistivity eta and minor radius a.  The resistive loop
    voltage scales as V_res ~ 2 pi R0 * eta * Ip / (pi a^2), and the
    ramp-up duration scales as the resistive diffusion time
    tau_R ~ mu0 a^2 / eta.  Their product:

        Psi_res ~ V_res * tau_R  ~  mu0 * R0 * Ip

    where eta and a cancel.  The result depends only on R0 and Ip,
    up to a dimensionless coefficient Ce:

        Psi_res = Ce * mu0 * R0 * Ip

    Ce is an empirical calibration coefficient.  It absorbs the effects
    of current profile evolution during the ramp (skin effect), ramp
    rate, early auxiliary heating (which reduces eta and hence Ce),
    and sawtooth-induced reconnection.

    Calibration:
        Doublet III (Ejima 1982):  Ce ~ 0.4  (original measurement).
        ITER (design basis):      Ce ~ 0.45 (default).

    Parameters
    ----------
    R0 : float
        Plasma major radius [m].
    Ip : float
        Flat-top plasma current [A].
    Ce : float, optional
        Ejima coefficient [-]. Default: 0.45 (ITER design basis).
        Lower values (~ 0.30) are sometimes assumed for reactor
        scenarios with early auxiliary heating during ramp-up,
        but lack experimental validation at reactor scale.

    Returns
    -------
    Psi_res : float
        Resistive flux consumed during current ramp-up [Wb].

    References
    ----------
    Ejima et al., Nucl. Fusion 22(10), 1341 (1982).
        Original measurement on Doublet III and dimensional argument.
    Shimada et al., Nucl. Fusion 47, S1 (2007).
        ITER flux budget with Ce = 0.45.
    """
    return Ce * μ0 * R0 * Ip


def f_Psi_PF(Ip, R0, a, kappa, beta_p, li):
    """
    PF flux contribution from the Shafranov equilibrium vertical field.

    Physical model
    --------------
    Toroidal force balance (Shafranov) requires a vertical field B_V that
    counteracts the hoop force, the tyre-tube force, and the 1/R field
    gradient:

        B_V = (mu0 Ip) / (4 pi R0)
              * [beta_p + li/2 - 3/2 + ln(8 R0 / (a sqrt(kappa)))]

    The flux linked to the plasma is the integral of B_V over the full
    disk up to the magnetic axis at R_0:

        Psi_PF = pi * R0^2 * B_V

    Under the null-field breakdown assumption, the PF coils are configured
    so that the stray field of the finite-length CS is compensated over a
    wide region around R_0 (a few mT). The flux made available to the
    plasma at R_0 is then, to a very good approximation, equal to the
    on-axis flux of an infinite solenoid evaluated just outside the CS
    outer surface. The Shafranov B_V is a fully independent contribution
    that adds linearly and is integrated over the full disk up to the
    magnetic axis.

    Parameters
    ----------
    Ip : float
        Plasma current [A].
    R0 : float
        Plasma major radius [m].
    a : float
        Plasma minor radius [m].
    kappa : float
        Plasma elongation [-].
    beta_p : float
        Poloidal beta [-]. Use f_beta_P() from D0FUS_physical_functions.
    li : float
        Normalised internal inductance li(3) [-].

    Returns
    -------
    Psi_PF : float
        PF flux contribution [Wb].
    B_V : float
        Shafranov vertical field [T].

    References
    ----------
    Shafranov V.D., Reviews of Plasma Physics, vol. 2 (1966).
    Maviglia F., private communication, EUROfusion (April 2026).
    """
    a_eff = a * math.sqrt(kappa)
    B_V = (μ0 * Ip) / (4.0 * np.pi * R0) * (
        beta_p + li / 2.0 - 1.5 + math.log(8.0 * R0 / a_eff)
    )
    Psi_PF = np.pi * R0**2 * B_V
    return Psi_PF, B_V


def Magnetic_flux(Ip, I_Ohm, R0, a, κ, li, Ce, Temps_Plateau,
                  E_BD, beta_p,
                  nbar, Tbar, Z_eff, q, nu_T, nu_n, eta_model,
                  rho_ped=1.0, n_ped_frac=0.0, T_ped_frac=0.0,
                  Vprime_data=None, trapped_fraction_model='Sauter2002'):
    """
    Assemble the four magnetic flux components for a tokamak plasma scenario.

    Flux budget:  Ψ_CS = Ψ_PI + Ψ_RampUp + Ψ_plateau - Ψ_PF

    Each term is computed by a dedicated function with its own docstring:
        f_Psi_PI   — plasma initiation (Faraday + calibration E_BD)
        f_Psi_ind  — inductive ramp-up (Hirshman & Neilson 1986)
        f_Psi_res  — resistive ramp-up (Ejima scaling)
        f_Vloop    — flat-top loop voltage (neoclassical conductance)
        f_Psi_PF   — PF coil contribution (Shafranov vertical field)

    Parameters
    ----------
    Ip : float
        Plasma current [MA].
    I_Ohm : float
        Ohmic plasma current at flat-top [MA].
    R0 : float
        Plasma major radius [m].
    a : float
        Plasma minor radius [m].
    κ : float
        Plasma elongation [-].
    li : float
        Normalised internal inductance li(3) [-].
    Ce : float
        Ejima coefficient [-].
    Temps_Plateau : float
        Flat-top (burn) duration [s].
    E_BD : float
        Breakdown calibration parameter [V.s/m].
    beta_p : float
        Poloidal beta [-]. Use f_beta_P() from D0FUS_physical_functions.
    nbar : float
        Volume-averaged electron density [1e20 m^-3].
    Tbar : float
        Volume-averaged electron temperature [keV].
    Z_eff : float
        Effective ionic charge [-].
    q : float
        Safety factor at 95%% flux surface [-].
    nu_T : float
        Temperature profile peaking exponent [-].
    nu_n : float
        Density profile peaking exponent [-].
    eta_model : str
        Resistivity model: 'spitzer', 'sauter', 'redl' (recommended).
    rho_ped, n_ped_frac, T_ped_frac : float, optional
        Pedestal parameters (passed to f_Vloop).
    Vprime_data : tuple or None, optional
        Miller volume derivative data (passed to f_Vloop).
    trapped_fraction_model : str, optional
        Geometric trapped fraction of the neoclassical resistivity
        (passed to f_Vloop).

    Returns
    -------
    ΨPI : float
        Plasma initiation flux [Wb].
    ΨRampUp : float
        Total ramp-up flux (inductive + resistive) [Wb].
    Ψplateau : float
        Flat-top flux [Wb].
    ΨPF : float
        PF coil flux contribution [Wb].
    Vloop : float
        Steady-state loop voltage [V].
    """

    # --- Unit conversion: MA -> A ---
    Ip_A    = Ip    * 1e6
    I_Ohm_A = I_Ohm * 1e6

    # --- 1. Plasma initiation flux ---
    ΨPI = f_Psi_PI(R0, E_BD=E_BD)

    # --- 2. Ramp-up flux = inductive + resistive ---
    Ψind, _Lp = f_Psi_ind(R0, a, κ, li, Ip_A)
    Ψres      = f_Psi_res(R0, Ip_A, Ce)
    ΨRampUp   = Ψind + Ψres

    # --- 3. Flat-top flux = V_loop × t_burn ---
    Vloop    = f_Vloop(I_Ohm, a, κ, R0, Tbar, nbar, Z_eff, q,
                       nu_T, nu_n, eta_model,
                       rho_ped=rho_ped, n_ped_frac=n_ped_frac,
                       T_ped_frac=T_ped_frac, Vprime_data=Vprime_data,
                       trapped_fraction_model=trapped_fraction_model)
    Ψplateau = Vloop * Temps_Plateau

    # --- 4. PF coil contribution (Shafranov vertical field) ---
    ΨPF, _BV = f_Psi_PF(Ip_A, R0, a, κ, beta_p, li)

    return (ΨPI, ΨRampUp, Ψplateau, ΨPF, Vloop)

#%% Flux generation benchmark — ITER Q=10

if __name__ == "__main__":

    p = dict(a=2.00, b=1.25, c=0.90, R0=6.2, Ip=15.0, κ=1.70,
             nbar=1.0, Tbar=8.0, Li=0.80, beta_p=0.65,
             Z_eff=1.7, q=3.0, nu_T=1.0, nu_n=0.1,
             I_Ohm=10.0, Ce=0.45, Temps_Plateau=400)

    ΨPI, ΨRampUp, Ψplateau, ΨPF, Vloop = Magnetic_flux(
        p["Ip"], p["I_Ohm"], p["R0"], p["a"], p["κ"], p["Li"],
        p["Ce"], p["Temps_Plateau"],
        E_BD=0.25, beta_p=p["beta_p"],
        nbar=p["nbar"], Tbar=p["Tbar"],
        Z_eff=p["Z_eff"], q=p["q"], nu_T=p["nu_T"], nu_n=p["nu_n"],
        eta_model='redl')
    Ψtot = ΨPI + ΨRampUp + Ψplateau

    # ref = 0 means no published reference available
    data = [
        ("Ψ_PI",       ΨPI,          0,   ""),
        ("Ψ_rampup",   ΨRampUp,      0,   ""),
        ("Ψ_PI+rampup",ΨPI+ΨRampUp, 210,  "Polevoi NF 55 (2015)"),
        ("Ψ_plateau",  Ψplateau,     30,  "Polevoi NF 55 (2015)"),
        ("Ψ_total",    Ψtot,        240,  "Polevoi NF 55 (2015)"),
        ("Ψ_PF",       ΨPF,          73,  "Duchateau FED 89 (2014)"),
        ("Ψ_CS",       Ψtot - ΨPF,   0,   ""),
        ("V_loop [mV]",Vloop*1e3,     0,   ""),
    ]

    print("\n  ITER Q=10 Flux Benchmark [Wb]")
    print(f"  {'':>16} {'D0FUS':>8} {'ref':>8}  source")
    print("  " + "-" * 58)
    for name, val, ref, src in data:
        r = f"{ref:.0f}" if ref else "—"
        print(f"  {name:>16} {val:>8.1f} {r:>8}  {src}")
    print()
        
#%% ===========================================================================
# CS ACADEMIC MODEL
# =============================================================================


def _CS_geometry_init(ΨPI, ΨRampUp, Ψplateau, ΨPF, a, b, c, R0, κ,
                      Choice_Buck_Wedg, Gap, config=None):
    """
    Common geometry initialization for CS models (ACAD, refined, CIRCE).

    Computes the CS outer radius, the CS hardware flux capacity demand,
    and the CS total height.

    Plasma inductive budget
    -----------------------
    The flux the plasma effectively consumes from the CS is

        ΨCS_plasma = ΨPI + ΨRampUp + Ψplateau - ΨPF,

    where ΨPF integrates the Shafranov vertical field over the full disk
    up to R_0 (see f_Psi_PF). Under the null-field breakdown assumption
    (PF coils compensate the CS stray field at R_0 to enable plasma
    initiation), the flux available to the plasma at R_0 is, to a very
    good approximation, equal to the flux of the CS evaluated just
    outside its outer surface (infinite-solenoid value), so no geometric
    correction factor is applied to the plasma demand itself.

    Hardware capacity demand
    ------------------------
    The CS hardware swings over the full bipolar range -I_max → +I_max
    and delivers a total flux capacity ΨCS_capacity. A fraction
    (1 - f_swing_usable) of this capacity is reserved for plasma control
    during the discharge (vertical stabilization, error-field correction,
    shape feedback) and is not available for the inductive budget. The
    hardware capacity that must be designed is therefore

        ΨCS_capacity = ΨCS_plasma / f_swing_usable,

    which is the value returned as ΨCS by this routine and consumed by
    the downstream solvers (f_CS_ACAD, f_CS_refined, f_CS_CIRCE) under the
    full-bipolar-swing geometric formula
        ΨCS_capacity = (2π / 3) B_CS (R_e² + R_e R_i + R_i²).

    Parameters
    ----------
    ΨPI, ΨRampUp, Ψplateau, ΨPF : float
        Flux components [Wb].
    a, b, c, R0 : float
        Radial build geometry [m].
    κ : float
        Plasma elongation [-].
    Choice_Buck_Wedg : str
        Mechanical configuration: 'Bucking', 'Wedging', or 'Plug'.
    Gap : float
        Radial gap between TF and CS [m], used only for 'Wedging'.
    config : GlobalConfig or None
        If provided, the H_CS and f_swing_usable overrides are read
        from it. Default f_swing_usable = 0.75 (25% control reserve).

    Returns
    -------
    RCS_ext : float or None
        CS outer radius [m].  None if invalid geometry.
    ΨCS : float
        CS hardware flux capacity demand [Wb] (= plasma demand divided
        by f_swing_usable).
    H_CS : float
        CS total height [m].
    """
    if Choice_Buck_Wedg in ('Bucking', 'Plug'):
        RCS_ext = R0 - a - b - c
    elif Choice_Buck_Wedg == 'Wedging':
        RCS_ext = R0 - a - b - c - Gap
    else:
        return None, np.nan, np.nan

    if RCS_ext <= 0.0:
        return None, np.nan, np.nan

    # Plasma inductive flux budget consumed from the CS
    ΨCS_plasma = ΨPI + ΨRampUp + Ψplateau - ΨPF

    # Convert to hardware capacity demand by accounting for the swing
    # fraction reserved to plasma control
    f_swing_usable = getattr(config, 'f_swing_usable', 0.75) if config is not None else 0.75
    if f_swing_usable is None or f_swing_usable <= 0 or f_swing_usable > 1.0:
        raise ValueError(
            f"GlobalConfig.f_swing_usable must lie in (0, 1], got {f_swing_usable}."
        )
    ΨCS = ΨCS_plasma / f_swing_usable

    # CS height: use override if provided, otherwise default formula
    H_CS_override = getattr(config, 'H_CS', None) if config is not None else None
    if H_CS_override is not None and H_CS_override > 0:
        H_CS = H_CS_override
    else:
        H_CS = 2 * (κ * a + b + 1)

    return RCS_ext, ΨCS, H_CS

#%% CS fatigue: crack growth in the conductor jacket
# =============================================================================
# Linear elastic fracture mechanics after the ITER magnet structural design
# criteria (Jong et al., IEEE SOFE 2007; ITER DDD 11-3, 2013), as applied to
# the EU-DEMO CS by Sarasola et al., IEEE TAS 30 (2020) 4200705:
#   - two initial flaws in the jacket wall, a semi-elliptical surface crack
#     and an elliptical embedded crack centred in the wall, areas multiplied
#     by SF_flaw, aspect ratio c/a.
#   - stress-intensity factors of Newman & Raju, NASA TM-85793 (1984), for a
#     plate with the thickness of the wall and the width of the conductor
#     cell, crack plane normal to the hoop stress (Sarasola et al. 2020).
#   - Paris law (Paris & Erdogan, J. Basic Eng. 85, 1963) with the Walker
#     R-ratio correction (Walker, ASTM STP 462, 1970), written at the load
#     ratio R_ref of the measured constants.
#   - two-point growth: the depth a and the half-length c grow independently,
#     from ΔK at the depth tip and at the surface or end tip (ITER DDD 11-3,
#     p. 6-85).
#   - failure at the first of: wall breach, c reaching the plate half-width,
#     K_max = K_IC / SF_KIC at either tip (ITER DDD 11-3, p. 6-86).
# A closed crack does not grow (Elber, ASTM STP 486, 1971): only the tensile
# part of the local cycle counts. Both tips scale with the same stress, so
# the crack path does not depend on the stress level. The growth is therefore
# integrated once per geometry in reduced cycles n = N C_eff Δσ^m, with
# x = ln(a) as variable and a fixed number of RK4 steps: the life is smooth
# in every input and has no cycle cap.
# =============================================================================

CS_CRACK_R_REF = 0.1     # Load ratio of the measured Paris constants [-]
                         # (Wu et al. 2025; Sarasola et al. 2020, Table I)
_CS_CRACK_STEPS = 32     # RK4 steps in ln(a), initial flaw to breach. Life
                         # converged to 1e-6 (ITER DDD-like and EU-DEMO cases)
_CS_NAN = (np.nan,) * 9  # Output of a failed CS solve (f_CS_ACAD, f_CS_refined,
                         # f_CS_CIRCE)
_CS_FATIGUE_SOLVES = 12  # CS solves allowed to set the fatigue cap
_CS_FATIGUE_LIFE_TOL = 1.01   # Accepted life over the requirement [-]


def f_CS_stress_cycles(Operation_mode, T_life, Av, Util_factor, Dwell_factor,
                       t_plateau, N_pulse=None):
    """
    Stress cycles of the CS over the plant life.

    The number of pulses is the burn time of the plant life divided by the
    flat-top duration, with the conventions of f_lifetime_to_years and
    f_availability_schedule (8760 h per year):
        N_pulse = T_life x 8760 x 3600 x Av x Util_factor x Dwell_factor
                  / t_plateau.
    Each pulse gives two stress cycles: the current swings from 0 to +I_max,
    through 0 to -I_max, and back to 0 (ITER DDD 11-3, p. 6-82; Sarasola et
    al. 2020).

    Parameters
    ----------
    Operation_mode : str    'Pulsed' or 'Steady-State'.
    T_life         : float  Plant operational life [yr].
    Av             : float  Plant availability [-].
    Util_factor    : float  Utilisation factor [-].
    Dwell_factor   : float  Burn fraction of the pulse cycle [-].
    t_plateau      : float  Flat-top duration [s].
    N_pulse        : float  Design pulses, None to derive them as above [-].

    Returns
    -------
    N_cycle : float  Stress cycles [-]. 0 in steady state, no check.
    """
    if Operation_mode != 'Pulsed':
        return 0.0
    if N_pulse is None:
        if not t_plateau > 0.0:
            return np.inf   # vanishing flat-top: unbounded pulse count
        N_pulse = (T_life * 8760.0 * 3600.0 * Av * Util_factor * Dwell_factor
                   / t_plateau)
    elif not N_pulse >= 0.0:
        raise ValueError(f"N_pulse_CS = {N_pulse!r} must be >= 0.")
    return 2.0 * N_pulse


def f_CS_jacket(I_cond, J_wost, Steel_fraction, n_shape):
    """
    Jacket wall and plate half-width of the CS conductor, from the cell
    model behind gamma_func.

    A round non-steel core of radius r = (A_wost / π)^(1/2), with
    A_wost = I_cond / J_wost, sits in a rectangular steel cell of
    (2r + 2δ) x (2r + 2nδ), n = n_shape. The non-steel fraction of that cell,
    alpha = 1 - Steel_fraction, gives gamma = gamma_func(alpha, n) =
    δ / (r + δ): the wall facing R is δ = gamma r / (1 - gamma), the wall
    facing z is n δ. The thinner wall carries the crack, in a plate whose
    half-width is half the cell side along that wall. The turn insulation
    sits inside the cell, which slightly underestimates the wall
    (conservative for breach).

    Parameters
    ----------
    I_cond         : float  Conductor current [A].
    J_wost         : float  Current density on the non-steel section [A/m²].
    Steel_fraction : float  Steel fraction of the winding [-].
    n_shape        : float  Conductor shape factor n_shape_CS [-].

    Returns
    -------
    t_jacket : float  Wall thickness [m]. 0 when the core does not fit in
                      the cell (alpha >= π/4), NaN for undefined inputs.
    b_plate  : float  Plate half-width [m].
    """
    alpha = 1.0 - Steel_fraction
    if not (I_cond > 0.0 and J_wost > 0.0 and 0.0 < alpha < 1.0
            and n_shape >= 0.0):
        return np.nan, np.nan
    r = math.sqrt(I_cond / J_wost / math.pi)
    if alpha >= 0.25 * math.pi:
        return 0.0, r        # gamma_func undefined: the core touches the cell
    gamma = gamma_func(alpha, n_shape)
    delta = gamma * r / (1.0 - gamma)
    return min(1.0, n_shape) * delta, r + max(1.0, n_shape) * delta


def _cs_unit_sif(a, c, t, b, embedded):
    """
    Stress-intensity factors per unit remote tension at the two tips of a
    crack in a finite plate, Newman & Raju, NASA TM-85793 (1984), tension
    only.

    Parameters
    ----------
    a, c     : float  Semi-axes [m]: a through the thickness, c along the width.
    t        : float  Plate thickness for the surface crack, half-thickness
                      for the embedded crack centred in the plate (NR84) [m].
    b        : float  Plate half-width [m].
    embedded : bool   Embedded elliptical crack (True) or semi-elliptical
                      surface crack (False).

    Returns
    -------
    k_a, k_c : float  K / sigma at the depth tip (phi = π/2) and at the
                      surface or end tip (phi = 0) [m^0.5].
    """
    at2 = (a / t)**2
    at4 = at2 * at2
    if a <= c:
        r = a / c
        Q = 1.0 + 1.464 * r**1.65
        if embedded:
            r15 = r**1.5
            M = 1.0 + 0.05 / (0.11 + r15) * at2 + 0.29 / (0.23 + r15) * at4
            g_c = 1.0 - at4 * math.sqrt(2.6 - 2.0 * a / t) / (1.0 + 4.0 * r)
        else:
            M = (1.13 - 0.09 * r + (-0.54 + 0.89 / (0.2 + r)) * at2
                 + (0.5 - 1.0 / (0.65 + r) + 14.0 * (1.0 - r)**24) * at4)
            g_c = 1.1 + 0.35 * at2
        f_a, f_c = 1.0, math.sqrt(r)
    else:
        s = c / a
        Q = 1.0 + 1.464 * s**1.65
        if embedded:
            r15 = (a / c)**1.5
            M = (math.sqrt(s) + 0.05 / (0.11 + r15) * at2
                 + 0.29 / (0.23 + r15) * at4)
            g_c = 1.0 - at4 * math.sqrt(2.6 - 2.0 * a / t) / (1.0 + 4.0 * a / c)
        else:
            M = (math.sqrt(s) * (1.0 + 0.04 * s) + 0.2 * s**4 * at2
                 - 0.11 * s**4 * at4)
            g_c = 1.1 + 0.35 * s * at2
        f_a, f_c = math.sqrt(s), 1.0
    # Finite-width correction, singular only at c = b with a = t: capped
    cos_w = math.cos(0.5 * math.pi * c / b * math.sqrt(a / t))
    base = math.sqrt(math.pi * a / Q) * M / math.sqrt(max(cos_w, 1e-12))
    return base * f_a, base * g_c * f_c


def _cs_rk4(x, c, n, h, t, b, m, embedded):
    """
    One RK4 step of the reduced two-point growth in x = ln(a):
    dc/dx = a (k_c / k_a)^m and dn/dx = a / k_a^m, n the reduced cycles.
    Returns (c, n) at x + h.
    """
    def rates(x, c):
        a = math.exp(x)
        k_a, k_c = _cs_unit_sif(a, c, t, b, embedded)
        return a * (k_c / k_a)**m, a / k_a**m
    c1, n1 = rates(x, c)
    c2, n2 = rates(x + 0.5 * h, c + 0.5 * h * c1)
    c3, n3 = rates(x + 0.5 * h, c + 0.5 * h * c2)
    c4, n4 = rates(x + h, c + h * c3)
    return (c + h / 6.0 * (c1 + 2.0 * c2 + 2.0 * c3 + c4),
            n + h / 6.0 * (n1 + 2.0 * n2 + 2.0 * n3 + n4))


@lru_cache(maxsize=128)
def _cs_crack_path(a0, c0, t, b, m, embedded):
    """
    Reduced crack path from the initial flaw to its geometric end, a = t
    (breach) or c = b (half-width), whichever comes first. It does not
    depend on the stress level.

    Returns
    -------
    tuple of nodes (x, c, n, k_max): x = ln(a), c [m], n the reduced cycles
    integral of da / k_a^m, k_max = max(k_a, k_c) [m^0.5]. A flaw already at
    a limit gives a single node with n = 0.
    """
    if not (a0 < t and c0 < b):
        return ((math.log(a0), c0, 0.0, np.inf),)
    x0 = math.log(a0)
    h = (math.log(t) - x0) / _CS_CRACK_STEPS
    x, c, n = x0, c0, 0.0
    nodes = [(x, c, n, max(_cs_unit_sif(a0, c0, t, b, embedded)))]
    for i in range(_CS_CRACK_STEPS):
        c_new, n_new = _cs_rk4(x, c, n, h, t, b, m, embedded)
        if c_new >= b:
            # c reaches the half-width inside the step: partial RK4 step
            s = brentq(lambda s: _cs_rk4(x, c, n, s, t, b, m, embedded)[0] - b,
                       0.0, h, xtol=1e-12)
            c_s, n_s = _cs_rk4(x, c, n, s, t, b, m, embedded)
            nodes.append((x + s, c_s, n_s,
                          max(_cs_unit_sif(math.exp(x + s), c_s, t, b, embedded))))
            return tuple(nodes)
        x, c, n = x0 + (i + 1) * h, c_new, n_new
        nodes.append((x, c, n, max(_cs_unit_sif(math.exp(x), c, t, b, embedded))))
    return tuple(nodes)


def _cs_reduced_life(path, kappa, t, b, m, embedded):
    """
    Reduced cycles to failure along a crack path: to its geometric end, or
    to the first point where k_max reaches kappa = (K_IC / SF_KIC) / sigma_hi.
    The crossing is solved inside its RK4 step, so the result is smooth in
    kappa.
    """
    if path[0][3] >= kappa:
        return 0.0
    for j in range(1, len(path)):
        if path[j][3] >= kappa:
            x, c, n = path[j - 1][:3]

            def excess(s):
                c_s = _cs_rk4(x, c, n, s, t, b, m, embedded)[0]
                return max(_cs_unit_sif(math.exp(x + s), c_s, t, b,
                                        embedded)) - kappa
            h = path[j][0] - x
            if excess(h) <= 0.0:
                return path[j][2]   # crossing at the node itself (rounding)
            s = brentq(excess, 0.0, h, xtol=1e-12)
            return _cs_rk4(x, c, n, s, t, b, m, embedded)[1]
    return path[-1][2]


def _cs_flaws(t_jacket, fat):
    """
    Initial flaws: (a0, c0, NR84 thickness, embedded) for the surface crack
    (half-ellipse of area SF_flaw A_surf) and the embedded crack centred in
    the wall (ellipse of area SF_flaw A_emb, NR84 half-thickness).
    """
    c_a = fat['c_a']
    a_s = math.sqrt(2.0 * fat['SF_flaw'] * fat['A_surf'] / (math.pi * c_a))
    a_e = math.sqrt(fat['SF_flaw'] * fat['A_emb'] / (math.pi * c_a))
    return ((a_s, c_a * a_s, t_jacket, False),
            (a_e, c_a * a_e, 0.5 * t_jacket, True))


def _cs_walker_prefactor(fat):
    """C_ref (1 - R_ref)^(m (1 - gamma_W)): Paris coefficient at R = 0 [m/cycle]."""
    return fat['C_ref'] * (1.0 - CS_CRACK_R_REF)**(fat['m'] * (1.0 - fat['gamma_W']))


def f_CS_crack_life(sigma_theta_min, sigma_theta_max, t_jacket, b_plate, fat):
    """
    Crack-growth life of the CS jacket, before the safety factor on cycles.

    The local stress at the crack is the weld residual stress plus the steel
    hoop stress at the CS bore. Only the tensile part of the cycle counts
    (crack closure, Elber 1971):
        sigma_hi = sigma_res + sigma_theta_max,
        sigma_lo = max(sigma_res + sigma_theta_min, 0).
    ΔK follows from Δσ = sigma_hi - sigma_lo, K_max from sigma_hi, and the
    Walker correction from R = sigma_lo / sigma_hi:
        da/dN = C_ref [(1 - R_ref) / (1 - R)]^(m (1 - gamma_W)) ΔK^m.

    Parameters
    ----------
    sigma_theta_min : float  Steel hoop stress at the bore at I = 0, residual
                             stress excluded [Pa].
    sigma_theta_max : float  Same at I = ±I_max [Pa].
    t_jacket        : float  Jacket wall thickness [m] (f_CS_jacket).
    b_plate         : float  Plate half-width [m] (f_CS_jacket).
    fat             : dict   Crack-growth inputs (f_CS_fatigue_inputs).

    Returns
    -------
    N_life : float  Stress cycles to failure, minimum over the surface and
                    embedded flaws [-]. inf when the crack stays closed or
                    the stress does not cycle, NaN for undefined inputs.
    """
    s_res = fat['sigma_res'] * 1e-6
    s_hi = s_res + sigma_theta_max * 1e-6
    s_lo = s_res + sigma_theta_min * 1e-6
    if not (np.isfinite(s_hi) and np.isfinite(s_lo)):
        return np.nan
    if s_hi <= 0.0:
        return np.inf            # crack closed over the whole cycle
    s_lo = max(s_lo, 0.0)        # compressive part does not propagate
    if s_hi <= s_lo:
        return np.inf            # no stress cycle
    if not (np.isfinite(t_jacket) and np.isfinite(b_plate)):
        return np.nan
    m, gamma_W = fat['m'], fat['gamma_W']
    rate = (_cs_walker_prefactor(fat) * s_hi**(m * (1.0 - gamma_W))
            * (s_hi - s_lo)**(m * gamma_W))         # C_eff Δσ^m [m/cycle]
    kappa = fat['K_IC'] / fat['SF_KIC'] / s_hi
    N_life = np.inf
    for a0, c0, t, embedded in _cs_flaws(t_jacket, fat):
        path = _cs_crack_path(a0, c0, t, b_plate, m, embedded)
        N_life = min(N_life,
                     _cs_reduced_life(path, kappa, t, b_plate, m, embedded) / rate)
    return N_life


def f_CS_fatigue_allowable(N_target, sigma_theta_min, t_jacket, b_plate, fat):
    """
    Allowable peak hoop stress: the sigma_theta_max for which
    f_CS_crack_life equals N_target, at fixed sigma_theta_min and geometry.

    The life decreases strictly with sigma_theta_max. While the crack ends on
    a geometric limit, the reduced cycles n_end are fixed and
        N = n_end / (C_0 sigma_hi^(m (1 - gamma_W)) Δσ^(m gamma_W)),
    with C_0 = C_ref (1 - R_ref)^(m (1 - gamma_W)), solved by Newton in
    ln(Δσ) (a quadratic in Δσ for gamma_W = 0.5). Where K_IC ends the growth
    first, a bracketed root search on ln N follows. The allowable is the
    lower of the surface and embedded flaws.

    Parameters
    ----------
    N_target        : float  Required stress cycles, SF_cycles included [-].
    sigma_theta_min : float  Steel hoop stress at the bore at I = 0 [Pa].
    t_jacket, b_plate, fat : as in f_CS_crack_life.

    Returns
    -------
    sigma_fat : float  Allowable steel hoop stress at I = ±I_max, residual
                       stress excluded [Pa]. inf without requirement. When no
                       stress cycle meets N_target (flaw at a limit, or K_IC
                       reached at the initial flaw under sigma_lo), the value
                       that cancels the cycle, sigma_lo - sigma_res.
    """
    if not N_target > 0.0:
        return np.inf
    s_res = fat['sigma_res'] * 1e-6
    s_lo = max(s_res + sigma_theta_min * 1e-6, 0.0)
    if not (np.isfinite(s_lo) and np.isfinite(t_jacket) and np.isfinite(b_plate)):
        return np.nan
    m, gamma_W = fat['m'], fat['gamma_W']
    K_lim = fat['K_IC'] / fat['SF_KIC']
    C_0 = _cs_walker_prefactor(fat)

    def ln_life(s_hi, path, t, embedded):
        n_end = _cs_reduced_life(path, K_lim / s_hi, t, b_plate, m, embedded)
        return (math.log(n_end) - math.log(C_0) - m * (1.0 - gamma_W) * math.log(s_hi)
                - m * gamma_W * math.log(s_hi - s_lo))

    s_hi_allow = np.inf
    for a0, c0, t, embedded in _cs_flaws(t_jacket, fat):
        path = _cs_crack_path(a0, c0, t, b_plate, m, embedded)
        n_geo, k_0 = path[-1][2], path[0][3]
        if not np.isfinite(N_target) or n_geo <= 0.0 or k_0 * s_lo >= K_lim:
            s_hi_allow = min(s_hi_allow, s_lo)      # no admissible cycle
            continue
        # Geometric end: (1 - gamma_W) ln(s_lo + e^u) + gamma_W u = L, with
        # u = ln Δσ. Increasing and convex in u: Newton from u = L converges
        # monotonically.
        L = math.log(n_geo / (N_target * C_0)) / m
        u = L
        for _ in range(60):
            e_u = math.exp(u)
            F = (1.0 - gamma_W) * math.log(s_lo + e_u) + gamma_W * u - L
            du = F / ((1.0 - gamma_W) * e_u / (s_lo + e_u) + gamma_W)
            u -= du
            if abs(du) < 1e-12:
                break
        s_geo = s_lo + math.exp(u)
        k_top = max(node[3] for node in path)
        if s_geo * k_top < K_lim:
            s_hi_allow = min(s_hi_allow, s_geo)
            continue
        # K_IC ends the growth before the geometric limit at s_geo
        ln_target = math.log(N_target)
        lo = max(K_lim / k_top, s_lo * (1.0 + 1e-12) + 1e-12)
        while ln_life(lo, path, t, embedded) <= ln_target:
            lo = s_lo + 0.5 * (lo - s_lo)           # K_lim / k_top <= s_lo
        hi = min(s_geo, K_lim / k_0 * (1.0 - 1e-12))
        if ln_life(hi, path, t, embedded) >= ln_target:
            s_hi_allow = min(s_hi_allow, hi)        # K_IC reached at the very end
            continue
        s_hi_allow = min(s_hi_allow, brentq(
            lambda s: ln_life(s, path, t, embedded) - ln_target, lo, hi,
            xtol=1e-9))
    return (s_hi_allow - s_res) * 1e6


def f_CS_fatigue_sizing(f_CS, cs_args, N_required, fat, I_cond, n_shape):
    """
    CS solution with the crack-growth check: static sizing, then a cap on
    the peak hoop stress when the life of the static design falls short.

    The static solution meets Tresca <= σ_lim / SF_CS. If its life is below
    N_required, the cap starts at f_CS_fatigue_allowable evaluated at the
    static jacket wall and σ_theta_min. More steel thickens the wall and, in
    bucking, makes σ_theta_min less compressive, so this first cap is
    conservative. With a thin static wall it can be far too low, even below
    any reachable peak hoop stress. The cap is then corrected by a bracketed
    secant (Illinois) on ln N_life - ln N_required, each step a CS solve
    under the cap and a life at the wall of that solution. The CS kept is
    the thinnest found whose own life meets N_required, within 1 %.

    Parameters
    ----------
    f_CS       : callable  f_CS_ACAD, f_CS_refined or f_CS_CIRCE.
    cs_args    : tuple     Positional arguments of f_CS.
    N_required : float     Required stress cycles, SF_cycles included [-].
                           0: no check.
    fat        : dict      Crack-growth inputs (f_CS_fatigue_inputs).
    I_cond     : float     CS conductor current [A].
    n_shape    : float     Conductor shape factor n_shape_CS [-].

    Returns
    -------
    cs_out    : tuple  The nine outputs of f_CS for the CS kept, NaN when no
                       CS meets the life.
    t_jacket  : float  Jacket wall of that CS [m].
    N_life    : float  Its crack-growth life, before SF_cycles [-]. NaN
                       without check or without CS.
    sigma_fat : float  Cap on σ_theta_max [Pa]. inf when fatigue does not
                       size the CS, NaN when no CS meets the life.
    """
    def solve(cap):
        out = f_CS(*cs_args) if cap == np.inf else f_CS(*cs_args, sigma_fat=cap)
        t, b = f_CS_jacket(I_cond, out[6], out[4], n_shape)
        if not np.isfinite(out[0]):
            return out, t, b, np.nan
        return out, t, b, f_CS_crack_life(out[7], out[8], t, b, fat)

    out, t, b, N = solve(np.inf)
    if not (N_required > 0.0 and np.isfinite(out[0])):
        return out, t, np.nan, np.inf
    if not N < N_required:      # life met (inf included) or undefined (NaN)
        return out, t, N, np.inf

    def F(N):                   # ln N_life - ln N_required
        return math.log(N / N_required) if N > 0.0 else -np.inf

    hi, F_hi = out[8], F(N)     # cap of the static design: life too short
    lo, F_lo, kept = None, None, None    # cap meeting the life, its CS
    cap_nan = None              # largest cap without CS solution
    cap = min(f_CS_fatigue_allowable(N_required, out[7], t, b, fat), hi)
    side = 0                    # Illinois: end kept twice in a row
    for _ in range(_CS_FATIGUE_SOLVES):
        o, t, b, N = solve(cap)
        if not np.isfinite(o[0]):
            cap_nan = cap
        elif N >= N_required:
            lo, F_lo, kept = cap, F(N), (o, t, N)
            if side == 1 and np.isfinite(F_hi):
                F_hi *= 0.5
            side = 1
        else:
            hi, F_hi = cap, F(N)
            if side == -1 and F_lo is not None and np.isfinite(F_lo):
                F_lo *= 0.5
            side = -1
        if lo is not None and (F(kept[2]) <= math.log(_CS_FATIGUE_LIFE_TOL)
                               or hi - lo < 1e4):
            break
        # Next cap
        if lo is None and cap_nan is None:
            # Finite CS, life still short: allowable at its own geometry
            cap = min(f_CS_fatigue_allowable(N_required, o[7], t, b, fat),
                      cap - max(1e6, 0.02 * abs(cap)))
        elif lo is None:
            if hi - cap_nan < 5e5:
                break           # no reachable cap meets the life (0.5 MPa)
            cap = 0.5 * (cap_nan + hi)
        elif np.isfinite(F_lo) and np.isfinite(F_hi):
            cap = (lo * F_hi - hi * F_lo) / (F_hi - F_lo)
            cap = min(max(cap, lo + 1e-3 * (hi - lo)), hi - 1e-3 * (hi - lo))
        else:
            cap = 0.5 * (lo + hi)
    if kept is None:
        return _CS_NAN, np.nan, np.nan, np.nan
    return kept[0], kept[1], kept[2], lo


def f_CS_ACAD(ΨPI, ΨRampUp, Ψplateau, ΨPF, a, b, c, R0, B_max_TF, B_max_CS, σ_CS,
              Supra_choice_CS, Jc_manual, T_Helium, Choice_Buck_Wedg, κ, N_sub_CS, tau_h,
              config: GlobalConfig, *, sigma_fat=np.inf):
    """
    Calculate the Central Solenoid (CS) thickness using the thin-solenoid 
    approximation and a 2-layer model (superconductor + steel structure).
    
    Flux inversion uses the exact thick-solenoid integral:
        Ψ = (2/3) π μ₀ J (R_e³ − R_i³)
    Peak field from Ampere's law (exact for uniform J_smear thick solenoid):
        B_CS = μ₀ J_wost (R_ext − R_int)
    
    Iteration on J_wost(B_CS, E_mag) since B_CS and E_mag depend on R_int.

    Parameters
    ----------
    ΨPI : float
        Plasma initiation flux (Wb)
    ΨRampUp : float
        Current ramp-up flux swing (Wb)
    Ψplateau : float
        Flat-top operational flux (Wb)
    ΨPF : float
        Poloidal field coil contribution (Wb)
    a : float
        Plasma minor radius (m)
    b : float
        Cumulative radial build: 1st wall + breeding blanket + neutron shield + gaps (m)
    c : float
        Toroidal field (TF) coil radial thickness (m)
    R0 : float
        Major radius (m)
    B_max_TF : float
        Maximum TF coil magnetic field (T)
    B_max_CS : float
        Maximum CS magnetic field (T)
    σ_CS : float
        Yield strength of CS structural steel (Pa)
    Supra_choice_CS : str
        Superconductor type identifier for Jc calculation
    Jc_manual : float
        If needed, manual current density
    T_Helium : float
        Helium coolant temperature (K)
    Choice_Buck_Wedg : str
        Mechanical support configuration: 'Bucking', 'Wedging', or 'Plug'
    κ : float
        Plasma elongation
    sigma_fat : float, keyword-only
        Fatigue allowable on the peak hoop stress σ_theta_max of the steel
        layer (Pa), from f_CS_fatigue_allowable. inf (default): static
        sizing only.
    
    Returns
    -------
    tuple of float
        (d, σ_z, σ_theta, σ_r, Steel_fraction, B_CS, J_max_CS,
         σ_theta_min, σ_theta_max)
        σ_theta_min and σ_theta_max are the signed hoop stresses of the
        steel layer at I = 0 and at I = ±I_max, inputs of the crack-growth
        check (f_CS_crack_life).
        
        Returns nine NaN (_CS_NAN) if no physically valid solution exists.

    References
    ----------
    Auclair T., Boudes B., Duchateau J.-L., Nardon E., Pittaluga L.,
    Sarazin Y., Sutcliffe F. & Torre A. (2026), "Impact of mechanical
    constraints on tokamak design and implications for high field power
    plants", submitted to Nuclear Fusion, arXiv:2606.07201.
    https://arxiv.org/abs/2606.07201
        CS models: Section 3; Psi_CS determination: Appendix E.

    config : GlobalConfig
        Global design configuration. Used to access: Gap, I_cond, V_max,
        f_He_pipe, f_void, f_In_cable, T_hotspot, RRR, Marge_T_He, Marge_T_Nb3Sn,
        Marge_T_NbTi, Marge_T_REBCO, Eps, Tet, n_shape_CS, SF_CS, f_swing_usable.
    """
    
    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    _c = _unpack_CS_config(config)
    Gap, I_cond, V_max   = _c['Gap'], _c['I_cond'], _c['V_max']
    f_He_pipe, f_void, f_In_cable, f_In_WP = _c['f_He_pipe'], _c['f_void'], _c['f_In_cable'], _c['f_In_WP']
    T_hotspot, RRR       = _c['T_hotspot'], _c['RRR']
    Marge_T_He, Marge_T_Nb3Sn = _c['Marge_T_He'], _c['Marge_T_Nb3Sn']
    Marge_T_NbTi, Marge_T_REBCO = _c['Marge_T_NbTi'], _c['Marge_T_REBCO']
    Eps, Tet, n_shape_CS       = _c['Eps'], _c['Tet'], _c['n_shape_CS']
    SF_CS          = _c['SF_CS']
    # Apply safety factor on the steel mechanical allowable. The downstream
    # stress residual compares the smeared Tresca equivalent against this
    # reduced allowable, so the solver sizes the CS jacket to saturate
    # σ_CS / SF_CS. Fatigue adds a cap sigma_fat on the peak hoop stress.
    σ_CS = σ_CS / SF_CS
    debug = False
    Tol_CS = 1e-3

    # Common geometry (shared with f_CS_refined via _CS_geometry_init)
    RCS_ext, ΨCS, H_CS = _CS_geometry_init(
        ΨPI, ΨRampUp, Ψplateau, ΨPF, a, b, c, R0, κ, Choice_Buck_Wedg, Gap,
        config=config)
    if RCS_ext is None:
        return _CS_NAN

    # Total flux for CS
    
    # ------------------------------------------------------------------
    # STEP 1: Determine B_CS, J_max_CS, and d_SU with self-consistent
    #         iteration on RCS_int.
    #
    #   Flux integral with full bipolar swing (uniform-J_smear thick solenoid).
    #   ΨCS here is the CS hardware capacity demand, already obtained from
    #   the plasma demand by _CS_geometry_init via division by
    #   f_swing_usable. The geometric mapping at peak J is
    #     ΨCS = (2/3) π μ₀ J (R_e³ − R_i³)         [-I_max → +I_max]
    #   (factor 2 = full bipolar, fixed convention).
    #
    #   Inversion:
    #     R_i³ = R_e³ − 3 ΨCS / (2 · π · μ₀ · J)
    #
    #   Peak field (Ampere's law, exact, unaffected by the swing factor):
    #     B_CS = μ₀ J (R_e − R_i) = μ₀ J d
    #
    #   The iteration is on J_wost(B_CS, E_mag) since both B_CS and E_mag
    #   depend on R_int, which depends on J_wost.
    # ------------------------------------------------------------------
    
    # First field estimate for the Jc evaluation, B = Psi / (pi R_e^2). The
    # loop below replaces it with the field of the winding found, B = mu0 J d,
    # until the field, Jc(B) and the inner radius agree.
    B_CS_est = ΨCS / (np.pi * RCS_ext**2)
    
    if debug:
        print(f"[STEP 1] Conservative B_CS estimate for Jc: {B_CS_est:.2f} T")
    
    # --- Analytical initial estimate for RCS_int ---
    d_est = ΨCS / (2 * np.pi * RCS_ext * B_CS_est)
    RCS_int = max(0.1 * RCS_ext, RCS_ext - d_est)
    
    # --- Iterative convergence loop ---
    max_iter_CS = 50
    converged = False
    
    for i_iter in range(max_iter_CS):
        # Magnetic energy with current R_int estimate
        E_mag_CS = calculate_E_mag_CS(B_CS_est, RCS_int, RCS_ext, H_CS)
        
        # Cable current density (cached → cheap on repeated calls)
        result_J = calculate_cable_current_density(
            sc_type=Supra_choice_CS, B_peak=B_CS_est, T_op=T_Helium,
            E_mag=E_mag_CS, I_cond=I_cond, V_max=V_max, N_sub=N_sub_CS,
            tau_h=tau_h, f_He_pipe=f_He_pipe, f_void=f_void, f_In_cable=f_In_cable, f_In_WP=f_In_WP,
            T_hotspot=T_hotspot, RRR=RRR, Marge_T_He=Marge_T_He,
            Marge_T_Nb3Sn=Marge_T_Nb3Sn, Marge_T_NbTi=Marge_T_NbTi,
            Marge_T_REBCO=Marge_T_REBCO, Eps=Eps, Tet=Tet,
            J_wost_Manual=Jc_manual if Supra_choice_CS == 'Manual' else None)
        J_max_CS = result_J['J_wost']
        
        if J_max_CS < Tol_CS:
            if debug:
                print(f"[STEP 1] iter {i_iter}: Non-positive J_max_CS: {J_max_CS:.2e} A/m²")
            return _CS_NAN
        
        # Thick solenoid flux inversion → new R_int
        # ΨCS = (2/3) π μ₀ J (R_e³ − R_i³)  [full bipolar swing, hardware capacity]
        RCS_sep_cubed = RCS_ext**3 - (3 * ΨCS) / (2 * np.pi * μ0 * J_max_CS)
        
        if RCS_sep_cubed <= 0:
            if debug:
                print(f"[STEP 1] iter {i_iter}: Invalid RCS_sep³: {RCS_sep_cubed:.2e}")
            return _CS_NAN
        
        RCS_int_new = RCS_sep_cubed**(1/3)
        
        if debug:
            print(f"[STEP 1] iter {i_iter}: RCS_int = {RCS_int:.4f} → {RCS_int_new:.4f} m  "
                  f"(ΔR = {abs(RCS_int_new - RCS_int)*1e3:.2f} mm, "
                  f"J_wost = {J_max_CS/1e6:.1f} MA/m²)")
        
        # Peak field of the winding just found (Ampere, uniform J)
        B_CS_new = μ0 * J_max_CS * (RCS_ext - RCS_int_new)

        # Convergence check on the radius and on the field used for Jc
        if (abs(RCS_int_new - RCS_int) < Tol_CS
                and abs(B_CS_new - B_CS_est) < 1e-3 * B_CS_new):
            converged = True
            RCS_int = RCS_int_new
            break

        # Damped update of the field used for Jc
        B_CS_est = 0.5 * (B_CS_est + B_CS_new)
        
        RCS_int = RCS_int_new
    
    if not converged and debug:
        print(f"[STEP 1] WARNING: R_int loop did not converge after {max_iter_CS} iterations "
              f"(last ΔR = {abs(RCS_int_new - RCS_int)*1e3:.2f} mm)")
    
    # --- Final values from converged R_int ---
    RCS_sep = RCS_int
    d_SU = RCS_ext - RCS_sep
    
    # A winding thinner than Tol_CS is valid at low flux: the steel floor of
    # step 2 keeps the total thickness above Tol_CS, as in f_CS_refined.
    if d_SU <= 0.0 or d_SU >= RCS_ext - Tol_CS:
        if debug:
            print(f"[STEP 1] Invalid d_SU: {d_SU:.4f} m")
        return _CS_NAN
    
    # Peak field from Ampere's law: B = μ₀ J_smear d  (exact for uniform-J_smear thick solenoid)
    B_CS = μ0 * J_max_CS * d_SU
    
    if B_CS > B_max_CS:
        if debug:
            print(f"[STEP 1] B_CS = {B_CS:.2f} T exceeds limit {B_max_CS:.2f} T")
        return _CS_NAN
    
    # ------------------------------------------------------------------
    # STEP 2: Find steel thickness d_SS using brentq
    # ------------------------------------------------------------------
    
    P_CS = B_CS**2 / (2.0 * μ0)
    P_TF = B_max_TF**2 / (2.0 * μ0)
    
    # Special case: Plug with TF dominant (thickness kept at or above Tol_CS,
    # the thinnest admissible CS, as in f_CS_refined). No steel layer: all
    # stresses, hoop cycle included, are zero.
    if Choice_Buck_Wedg == 'Plug' and abs(P_CS - P_TF) <= abs(P_TF):
        d = max(d_SU, Tol_CS)
        return d, 0, 0, 0, 0, B_CS, J_max_CS, 0.0, 0.0
    
    def stress_residual(d_SS):
        if d_SS <= Tol_CS:
            return np.nan
        d_total = d_SS + d_SU
        if d_total >= RCS_ext - Tol_CS:
            return np.nan
        
        if Choice_Buck_Wedg == 'Bucking':
            Sigma_CS = abs(np.nanmax([P_TF, abs(P_CS - P_TF)])) * RCS_sep / d_SS
        elif Choice_Buck_Wedg == 'Wedging':
            Sigma_CS = abs(P_CS * RCS_sep / d_SS)
        elif Choice_Buck_Wedg == 'Plug':
            if abs(P_CS - P_TF) > abs(P_TF):
                Sigma_CS = abs(abs(P_CS - P_TF) * RCS_sep / d_SS)
            else:
                return np.nan
        else:
            return np.nan
        
        if Sigma_CS < Tol_CS:
            return np.nan
        # Peak hoop stress of the steel layer at I = ±I_max (thin shell), TF
        # back-pressure included in bucking and plug. Capped by the fatigue
        # allowable sigma_fat (inf: static sizing only).
        sigma_theta_max = ((P_CS if Choice_Buck_Wedg == 'Wedging' else P_CS - P_TF)
                           * RCS_sep / d_SS)
        return max(Sigma_CS - σ_CS, sigma_theta_max - sigma_fat)
    
    # ------------------------------------------------------------------
    # STEP 2 — Direct two-point brentq (no linear scan required)
    # ------------------------------------------------------------------
    # For all three mechanical configurations (Wedging, Bucking, Plug),
    # stress_residual(d_SS) = K / d_SS - σ_CS, where K is a positive
    # constant (K = P_CS * RCS_sep or similar). The fatigue term
    # K' / d_SS - sigma_fat decreases too when K' = (P_CS - P_TF) RCS_sep > 0.
    # With K' < 0 (strong bucking) it increases, but then the static root
    # already fails fatigue and no thicker layer can pass it: NaN is correct.
    # The residual is therefore strictly monotone decreasing on the valid
    # domain (Tol_CS, d_SS_max) whenever a solution exists, so:
    #   • At most one root exists.
    #   • Evaluating at both endpoints is sufficient to determine whether
    #     a root is present; no scan is needed.
    #   • If residual(d_SS_min) > 0 and residual(d_SS_max) < 0 → root
    #     exists; direct brentq.
    #   • Otherwise → design is geometrically infeasible (steel thickness
    #     required to meet stress limit exceeds available radial space).
    # Total cost: ~2 (bound checks) + ~15 (brentq) = ~17 evaluations,
    # compared to 200 for the previous linear scan.
    # ------------------------------------------------------------------

    d_SS_min = Tol_CS
    d_SS_max = RCS_ext - d_SU - Tol_CS

    if d_SS_max <= d_SS_min:
        if debug:
            print("[STEP 2] No space left for steel: d_SS_max <= d_SS_min.")
        return _CS_NAN

    # stress_residual returns nan when d_SS <= Tol_CS (guard) or when
    # d_SS + d_SU >= RCS_ext - Tol_CS (guard). Evaluating at the exact
    # bound values would therefore return nan on both sides, incorrectly
    # indicating an infeasible design. A small inward offset eps_SS avoids
    # both guards while keeping the bracket physically valid.
    eps_SS   = Tol_CS * 1e-3   # 1 μm for Tol_CS = 1 mm; negligible vs solution
    d_lo_ss  = d_SS_min + eps_SS
    d_hi_ss  = d_SS_max - eps_SS

    if d_lo_ss >= d_hi_ss:
        if debug:
            print("[STEP 2] Effective bracket collapsed after eps offset.")
        return _CS_NAN

    y_lo = stress_residual(d_lo_ss)
    y_hi = stress_residual(d_hi_ss)

    if debug:
        print(f"[STEP 2] stress_residual: "
              f"f({d_lo_ss:.6f}) = {y_lo:.3e},  "
              f"f({d_hi_ss:.4f}) = {y_hi:.3e}")

    if np.isfinite(y_lo) and y_lo <= 0.0:
        # The stress limit is already met with the thinnest steel layer: the
        # CS is not stress-limited and keeps that layer. Without this check
        # the residual has no sign change and a low-flux CS was reported
        # infeasible (below about 25 Wb on the MADE case, wedging).
        d_SS = d_lo_ss
    elif not (np.isfinite(y_lo) and np.isfinite(y_hi) and y_lo * y_hi < 0):
        # No sign change: stress constraint cannot be met in available space.
        if debug:
            print("[STEP 2] No root in valid domain — design infeasible.")
        return _CS_NAN
    else:
        try:
            d_SS = brentq(stress_residual, d_lo_ss, d_hi_ss, xtol=1e-9)
        except ValueError:
            if debug:
                print("[STEP 2] brentq failed on [d_lo_ss, d_hi_ss].")
            return _CS_NAN
    
    # ------------------------------------------------------------------
    # STEP 3: Compute final outputs
    # ------------------------------------------------------------------
    
    d_total = d_SS + d_SU
    alpha = d_SU / d_total
    
    if Choice_Buck_Wedg == 'Bucking':
        σ_theta = abs(np.nanmax([P_TF, abs(P_CS - P_TF)])) * RCS_sep / d_SS
        σ_r = 0
    elif Choice_Buck_Wedg == 'Wedging':
        σ_theta = abs(P_CS * RCS_sep / d_SS)
        σ_r = 0
    elif Choice_Buck_Wedg == 'Plug':
        if abs(P_CS - P_TF) > abs(P_TF):
            σ_r = abs(abs(P_CS - P_TF) * RCS_sep / d_SS)
            σ_theta = 0
    
    if alpha < Tol_CS or alpha > 1.0 - Tol_CS:
        return _CS_NAN
    
    d = d_total
    Steel_fraction = 1 - alpha
    σ_z = 0

    # Signed hoop stress of the steel layer at I = 0 and at I = ±I_max (thin
    # shell), inputs of the crack-growth check. The TF pressure acts at both
    # instants in bucking and plug. A wedged CS rests at I = 0.
    if Choice_Buck_Wedg == 'Wedging':
        σ_theta_min = 0.0
        σ_theta_max = P_CS * RCS_sep / d_SS
    else:
        σ_theta_min = -P_TF * RCS_sep / d_SS
        σ_theta_max = (P_CS - P_TF) * RCS_sep / d_SS
    
    return d, σ_z, σ_theta, σ_r, Steel_fraction, B_CS, J_max_CS, σ_theta_min, σ_theta_max

#%% ===========================================================================
# CS REFINED MODEL
# =============================================================================


def f_sigma_z_CS_axial(J_smear, R_i, R_e, h):
    """
    Analytical axial (compressive) smeared stress at the CS midplane,
    induced by fringe-field Lorentz forces.

    Derivation: integrate the axial Lorentz body force J_smear x B_r from
    the free end (z=h, sigma_z=0) to the midplane (z=0).
    B_r is approximated from div.B=0 in the bore: B_r ~ -(r/2)*dBz/dz.

    Formula (Auclair 2026):
        sigma_z = -(mu0 * J_smear^2 * h * R_i / 2) * [L(h) - L(2h)]
        L(zeta) = ln((R_e + sqrt(R_e^2+zeta^2)) / (R_i + sqrt(R_i^2+zeta^2)))

    To convert smeared stress to steel stress:
        sigma_z_steel = sigma_z_smear / gamma
    where gamma = gamma_func(alpha, n_shape_CS), n_shape_CS being the conductor shape
    factor (1 = square jacket, 0 = optimal).

    Parameters
    ----------
    J_smear : float
        Smeared (homogenised) current density over the full CS cross-section
        [A/m^2]. Pass J_wost * alpha, where:
          alpha  = B_CS / (mu0 * J_wost * (R_e - R_i))  [-]
          J_wost = engineering current density without steel jacket [A/m^2]
        J_smear is the macroscopic J entering Maxwell: curl(B) = mu0 * J_smear.
    R_i : float
        CS inner winding radius [m]
    R_e : float
        CS outer winding radius [m]
    h : float
        CS half-height [m]  (h = H_CS / 2)

    Returns
    -------
    sigma_z : float
        Smeared axial stress at the midplane [Pa]. Negative = compressive.

    References
    ----------
    Auclair T., Boudes B., Duchateau J.-L., Nardon E., Pittaluga L.,
    Sarazin Y., Sutcliffe F. & Torre A. (2026), "Impact of mechanical
    constraints on tokamak design and implications for high field power
    plants", submitted to Nuclear Fusion, arXiv:2606.07201.
    https://arxiv.org/abs/2606.07201
        Appendix G: "Axial stress at the CS midplane".
    """
    def calL(zeta):
        # Logarithmic geometry factor for the on-axis field of a thick solenoid
        return np.log((R_e + np.sqrt(R_e**2 + zeta**2)) /
                      (R_i + np.sqrt(R_i**2 + zeta**2)))

    delta_L = calL(h) - calL(2.0 * h)   # > 0 since calL decreases with zeta

    sigma_z = -(μ0 * J_smear**2 * h * R_i / 2.0) * delta_L
    return float(sigma_z)


def f_sigma_theta_CS_bore(J_smear, B_CS, R_i, R_e, nu):
    """
    Smeared hoop stress at the bore of a thick solenoid under its own
    Lorentz body force J_smear x B(r).

    Isotropic elastic winding, plane stress, free inner and outer surfaces,
    field falling linearly from B_CS at R_i to 0 at R_e (long solenoid,
    B_CS = mu0 J_smear (R_e - R_i), as in the CS flux model):
    M. N. Wilson, Superconducting Magnets, Oxford University Press (1983),
    Eq. 4.10 with B_outer = 0, at r = R_i (also used by PROCESS for its CS).
    Equal to the single-layer CIRCE solution (F_CIRCE0D, body-force profile
    0). The internal-pressure Lame model, P_CS (R_e^2 + R_i^2)/(R_e^2 - R_i^2)
    with P_CS = B_CS^2/(2 mu0), gives 12 to 18 % less at the bore for
    R_e/R_i = 1.3 to 1.6, because it puts the whole load at the bore.

    Parameters
    ----------
    J_smear : float  Smeared current density J_wost * alpha [A/m^2].
    B_CS    : float  Peak field at the bore [T].
    R_i     : float  CS inner winding radius [m].
    R_e     : float  CS outer winding radius [m].
    nu      : float  Poisson's ratio of the winding [-].

    Returns
    -------
    sigma_theta : float
        Smeared hoop stress at R_i [Pa], tensile > 0. Divide by the steel
        fraction (1 - alpha) for the steel stress.
    """
    rho = R_e / R_i
    K = rho * B_CS * J_smear * R_i / (rho - 1.0)
    M = B_CS * J_smear * R_i / (rho - 1.0)
    return float(K * (2.0 + nu) / (3.0 * (rho + 1.0))
                 * (2.0 * rho**2 + rho + 1.0 - (1.0 + 2.0 * nu) * (rho + 1.0) / (2.0 + nu))
                 - M * (3.0 + nu) / 8.0
                 * (2.0 * rho**2 + 1.0 - (1.0 + 3.0 * nu) / (3.0 + nu)))


def f_CS_refined(ΨPI, ΨRampUp, Ψplateau, ΨPF, a, b, c, R0, B_max_TF, B_max_CS, σ_CS,
              Supra_choice_CS, Jc_manual, T_Helium, Choice_Buck_Wedg, κ, N_sub_CS, tau_h,
              config: GlobalConfig, *, sigma_fat=np.inf):
    """
    Parameters
    ----------
    ΨPI : float
        Plasma initiation flux (Wb)
    ΨRampUp : float
        Current ramp-up flux swing (Wb)
    Ψplateau : float
        Flat-top operational flux (Wb)
    ΨPF : float
        Poloidal field coil contribution (Wb)
    a : float
        Plasma minor radius (m)
    b : float
        Cumulative radial build (m)
    c : float
        TF coil radial thickness (m)
    R0 : float
        Major radius (m)
    B_max_TF : float
        Maximum TF coil magnetic field (T)
    B_max_CS : float
        Maximum CS magnetic field (T)
    σ_CS : float
        Yield strength of CS structural steel (Pa)
    Supra_choice_CS : str
        Superconductor type identifier
    Jc_manual : float
        Manual current density if needed
    T_Helium : float
        Helium coolant temperature (K)
    Choice_Buck_Wedg : str
        Mechanical configuration: 'Bucking', 'Wedging', or 'Plug'
    κ : float
        Plasma elongation
    sigma_fat : float, keyword-only
        Fatigue allowable on the peak steel hoop stress at the bore,
        σ_theta_max (Pa), from f_CS_fatigue_allowable. inf (default):
        static sizing only.
        
    Returns
    -------
    tuple of float
        (d, σ_z, σ_theta, σ_r, Steel_fraction, B_CS, J_max_CS,
         σ_theta_min, σ_theta_max)
        σ_theta_min and σ_theta_max are the signed steel hoop stresses at
        the bore at I = 0 and at I = ±I_max, inputs of the crack-growth
        check (f_CS_crack_life).
        
        Returns nine NaN (_CS_NAN) if no solution exists.

    References
    ----------
    Auclair T., Boudes B., Duchateau J.-L., Nardon E., Pittaluga L.,
    Sarazin Y., Sutcliffe F. & Torre A. (2026), "Impact of mechanical
    constraints on tokamak design and implications for high field power
    plants", submitted to Nuclear Fusion, arXiv:2606.07201.
    https://arxiv.org/abs/2606.07201
        CS models: Section 3; Psi_CS determination: Appendix E.
    Wilson M. N. (1983), Superconducting Magnets, Oxford University Press,
        Eq. 4.10: hoop stress of the CS under its own body force
        (f_sigma_theta_CS_bore).

    config : GlobalConfig
        Global design configuration. Used to access: Gap, I_cond, V_max,
        f_He_pipe, f_void, f_In_cable, T_hotspot, RRR, Marge_T_He, Marge_T_Nb3Sn,
        Marge_T_NbTi, Marge_T_REBCO, Eps, Tet, n_shape_CS, SF_CS, f_swing_usable,
        nu_Steel.
    """
    
    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    _c = _unpack_CS_config(config)
    Gap, I_cond, V_max   = _c['Gap'], _c['I_cond'], _c['V_max']
    f_He_pipe, f_void, f_In_cable, f_In_WP = _c['f_He_pipe'], _c['f_void'], _c['f_In_cable'], _c['f_In_WP']
    T_hotspot, RRR       = _c['T_hotspot'], _c['RRR']
    Marge_T_He, Marge_T_Nb3Sn = _c['Marge_T_He'], _c['Marge_T_Nb3Sn']
    Marge_T_NbTi, Marge_T_REBCO = _c['Marge_T_NbTi'], _c['Marge_T_REBCO']
    Eps, Tet, n_shape_CS       = _c['Eps'], _c['Tet'], _c['n_shape_CS']
    SF_CS          = _c['SF_CS']
    nu_Steel       = config.nu_Steel   # Poisson's ratio of the winding (bore stress)
    # Apply safety factor on the steel mechanical allowable. The downstream
    # stress residual compares the smeared Tresca equivalent against this
    # reduced allowable, so the solver sizes the CS jacket to saturate
    # σ_CS / SF_CS. Fatigue adds a cap sigma_fat on the peak hoop stress.
    σ_CS = σ_CS / SF_CS
    debug = False
    Tol_CS = 1e-3

    # Common geometry (shared with f_CS_ACAD via _CS_geometry_init)
    RCS_ext, ΨCS, H_CS = _CS_geometry_init(
        ΨPI, ΨRampUp, Ψplateau, ΨPF, a, b, c, R0, κ, Choice_Buck_Wedg, Gap,
        config=config)
    if RCS_ext is None:
        return _CS_NAN

    # ------------------------------------------------------------------
    # Main solving function (uses CACHED cable current density)
    #
    # Peak field as a function of CS hardware capacity demand and geometry,
    # under the full bipolar swing convention (uniform J_smear = J_max * alpha thick solenoid):
    #   ΨCS = (2/3) π B_CS (R_e² + R_e R_i + R_i²)
    #   ⇒ B_CS = 3 ΨCS / [2 π (R_e² + R_e R_i + R_i²)]
    # ΨCS here is the hardware capacity demand returned by _CS_geometry_init
    # (already includes the 1/f_swing_usable correction for the control reserve).
    # ------------------------------------------------------------------

    def d_to_solve(d):
        if d < Tol_CS or d > RCS_ext - Tol_CS:
            return _CS_NAN
        
        RCS_int = RCS_ext - d
        # Peak field at the bore (full bipolar swing).
        B_CS = 3 * ΨCS / (2 * np.pi * (RCS_ext**2 + RCS_ext * RCS_int + RCS_int**2))
        E_mag_CS = calculate_E_mag_CS(B_CS, RCS_int, RCS_ext, H_CS)
        
        # STRATEGY C: Use cached cable current density
        result_J = calculate_cable_current_density(
            sc_type=Supra_choice_CS, B_peak=B_CS, T_op=T_Helium, E_mag=E_mag_CS,
            I_cond=I_cond, V_max=V_max, N_sub=N_sub_CS, tau_h=tau_h, f_He_pipe=f_He_pipe, f_void=f_void, f_In_cable=f_In_cable, f_In_WP=f_In_WP,
            T_hotspot=T_hotspot, RRR=RRR, Marge_T_He=Marge_T_He, Marge_T_Nb3Sn=Marge_T_Nb3Sn,
            Marge_T_NbTi=Marge_T_NbTi, Marge_T_REBCO=Marge_T_REBCO, Eps=Eps, Tet=Tet,
            J_wost_Manual=Jc_manual if Supra_choice_CS == 'Manual' else None)
        J_max_CS = result_J['J_wost']
        
        if J_max_CS < Tol_CS:
            return _CS_NAN
            
        alpha = B_CS / (μ0 * J_max_CS * d)
        
        if alpha < Tol_CS or alpha > 1.0 - Tol_CS:
            return _CS_NAN
        if B_CS < Tol_CS or B_CS > B_max_CS:
            return _CS_NAN
        
        # Compute principal stresses and apply 3D Tresca criterion.
        # Hoop and radial stresses in the structural steel are scaled by 1/(1-alpha).
        P_CS = B_CS**2 / (2.0 * μ0)
        P_TF = B_max_TF**2 / (2.0 * μ0) * (R0 - a - b) / RCS_ext
        denom_stress = RCS_ext**2 - RCS_int**2

        if abs(denom_stress) < 1e-30:
            return _CS_NAN

        gamma_val = gamma_func(alpha, n_shape_CS)
        if np.isnan(gamma_val):
            return _CS_NAN

        # Axial smeared stress at the midplane (compressive, < 0).
        # Always enabled — fringe-field axial stress is part of the physical model.
        J_smear   = J_max_CS * alpha
        σ_z_smear = f_sigma_z_CS_axial(J_smear, RCS_int, RCS_ext, H_CS / 2.0)
        σ_z_steel = σ_z_smear / gamma_val                       # Peak steel axial stress [Pa]

        # Smeared hoop stress at the bore under the CS own body force J x B,
        # thick isotropic solenoid (Wilson 1983, Eq. 4.10). The TF
        # back-pressure acts on the outer radius (Lame, below).
        σ_theta_own = f_sigma_theta_CS_bore(J_smear, B_CS, RCS_int, RCS_ext, nu_Steel)

        def tresca(s_t, s_r, s_z):
            """Tresca equivalent stress: max principal stress difference [Pa]."""
            return max(abs(s_t - s_r), abs(s_r - s_z), abs(s_t - s_z))

        if Choice_Buck_Wedg == 'Bucking':
            # Light case (CS energized): own hoop stress − TF back-pressure, non-zero σ_z.
            # Strong case (J = 0, TF only): compressive hoop, σ_z = 0.
            sigma_theta_light  = (σ_theta_own -
                                  (2.0 * P_TF * RCS_ext**2 / denom_stress)) / (1.0 - alpha)
            sigma_theta_strong = -(2.0 * P_TF * RCS_ext**2 / denom_stress) / (1.0 - alpha)

            tresca_light  = tresca(sigma_theta_light,  0.0, σ_z_steel)
            tresca_strong = tresca(sigma_theta_strong, 0.0, 0.0)

            Sigma_CS = max(tresca_light, tresca_strong)
            σ_theta  = sigma_theta_light
            σ_r      = 0.0
            σ_z      = σ_z_steel
            σ_theta_min, σ_theta_max = sigma_theta_strong, sigma_theta_light

        elif Choice_Buck_Wedg == 'Wedging':
            sigma_theta = σ_theta_own / (1.0 - alpha)
            Sigma_CS = tresca(sigma_theta, 0.0, σ_z_steel)
            σ_theta  = sigma_theta
            σ_r      = 0.0
            σ_z      = σ_z_steel
            σ_theta_min, σ_theta_max = 0.0, sigma_theta   # CS at rest at I = 0

        elif Choice_Buck_Wedg == 'Plug':
            if abs(P_CS - P_TF) > abs(P_TF):
                # Bucking-dominated: two-case Tresca as above.
                sigma_theta_light  = (σ_theta_own -
                                      (2.0 * P_TF * RCS_ext**2 / denom_stress)) / (1.0 - alpha)
                sigma_theta_strong = -(2.0 * P_TF * RCS_ext**2 / denom_stress) / (1.0 - alpha)
                tresca_light  = tresca(sigma_theta_light,  0.0, σ_z_steel)
                tresca_strong = tresca(sigma_theta_strong, 0.0, 0.0)
                Sigma_CS = max(tresca_light, tresca_strong)
                σ_theta  = sigma_theta_light
                σ_r      = 0.0
                σ_z      = σ_z_steel
                σ_theta_min, σ_theta_max = sigma_theta_strong, sigma_theta_light
            elif abs(P_CS - P_TF) <= abs(P_TF):
                # Plug-dominated: J → 0, dominant stress is radial, σ_z = 0.
                sigma_r_signed = -(abs(P_TF) / gamma_val)
                Sigma_CS = tresca(0.0, sigma_r_signed, 0.0)
                σ_r      = sigma_r_signed
                σ_theta  = 0.0
                σ_z      = 0.0
                # Hoop cycle of the bore for the crack-growth check only:
                # free bore as in bucking, the plug carrying no hoop load
                σ_theta_min = -(2.0 * P_TF * RCS_ext**2 / denom_stress) / (1.0 - alpha)
                σ_theta_max = (σ_theta_own -
                               (2.0 * P_TF * RCS_ext**2 / denom_stress)) / (1.0 - alpha)
            else:
                return _CS_NAN
        else:
            return _CS_NAN

        if Sigma_CS < Tol_CS:
            return _CS_NAN

        Steel_fraction = 1 - alpha

        return (float(Sigma_CS), float(σ_z), float(σ_theta), float(σ_r),
                float(Steel_fraction), float(B_CS), float(J_max_CS),
                float(σ_theta_min), float(σ_theta_max))
    
    # ------------------------------------------------------------------
    # Root function
    # ------------------------------------------------------------------
    
    def f_sigma_diff(d):
        res = d_to_solve(d)
        Sigma_CS, σ_theta_max = res[0], res[8]
        if not np.isfinite(Sigma_CS):
            return np.nan
        # Static Tresca limit, and the fatigue cap on the peak hoop stress
        # (sigma_fat = inf: static sizing only)
        return max(Sigma_CS - σ_CS, σ_theta_max - sigma_fat)
    
    # ------------------------------------------------------------------
    # Root-finding — adaptive multi-bracket solver
    # ------------------------------------------------------------------
    # Uses _adaptive_root_search: hybrid log+linear probing with exhaustive
    # bracket collection.  Handles non-monotone residuals (CIRCE) and narrow
    # valid islands at high field that the previous single-bracket approach
    # could miss.  Typical call budget: ~35 (Pass 1 success) to ~85 (worst).
    # ------------------------------------------------------------------

    d_lo = Tol_CS + 1e-6
    d_hi = RCS_ext - Tol_CS

    if d_lo >= d_hi:
        return _CS_NAN

    # A CS that already meets the Tresca limit at the thinnest admissible
    # winding is not stress-limited: that thickness is the smallest feasible
    # one. Without this check the residual has no sign change, and the search
    # returns the edge of the valid domain (spurious thick CS below ~4 Wb).
    r_lo = f_sigma_diff(d_lo)
    if np.isfinite(r_lo) and r_lo <= 0.0:
        d_sol = d_lo
    else:
        d_sol = _adaptive_root_search(
            f_sigma_diff, d_lo, d_hi,
            n_probe_1=20, n_probe_2=25,
            select='smallest')

    if np.isnan(d_sol):
        return _CS_NAN

    # Recover full output at solution
    (Sigma_CS, σ_z, σ_theta, σ_r, Steel_fraction, B_CS, J_max_CS,
     σ_theta_min, σ_theta_max) = d_to_solve(d_sol)

    if not np.isfinite(Sigma_CS):
        return _CS_NAN

    d = d_sol

    return d, σ_z, σ_theta, σ_r, Steel_fraction, B_CS, J_max_CS, σ_theta_min, σ_theta_max

#%% ===========================================================================
# CS CIRCE MODEL
# =============================================================================

def f_CS_CIRCE(ΨPI, ΨRampUp, Ψplateau, ΨPF, a, b, c, R0, B_max_TF, B_max_CS, σ_CS,
              Supra_choice_CS, Jc_manual, T_Helium, Choice_Buck_Wedg, κ, N_sub_CS, tau_h,
              config: GlobalConfig, *, sigma_fat=np.inf):
    """
    Calculate the Central Solenoid (CS) thickness using CIRCE.
    
    Parameters
    ----------
    ΨPI : float
        Plasma initiation flux (Wb)
    ΨRampUp : float
        Current ramp-up flux swing (Wb)
    Ψplateau : float
        Flat-top operational flux (Wb)
    ΨPF : float
        Poloidal field coil contribution (Wb)
    a : float
        Plasma minor radius (m)
    b : float
        Cumulative radial build (m)
    c : float
        TF coil radial thickness (m)
    R0 : float
        Major radius (m)
    B_max_TF : float
        Maximum TF coil magnetic field (T)
    B_max_CS : float
        Maximum CS magnetic field (T)
    σ_CS : float
        Yield strength of CS structural steel (Pa)
    Supra_choice_CS : str
        Superconductor type identifier
    Jc_manual : float
        Manual current density if needed
    T_Helium : float
        Helium coolant temperature (K)
    Choice_Buck_Wedg : str
        Mechanical configuration: 'Bucking', 'Wedging', or 'Plug'
    κ : float
        Plasma elongation
    sigma_fat : float, keyword-only
        Fatigue allowable on the peak steel hoop stress at the bore,
        σ_theta_max (Pa), from f_CS_fatigue_allowable. inf (default):
        static sizing only.
        
    Returns
    -------
    tuple of float
        (d, σ_z, σ_theta, σ_r, Steel_fraction, B_CS, J_max_CS,
         σ_theta_min, σ_theta_max)
        σ_theta_min and σ_theta_max are the signed steel hoop stresses at
        the bore at I = 0 and at I = ±I_max, inputs of the crack-growth
        check (f_CS_crack_life).
        
        Returns nine NaN (_CS_NAN) if no solution exists.

    References
    ----------
    Auclair T., Boudes B., Duchateau J.-L., Nardon E., Pittaluga L.,
    Sarazin Y., Sutcliffe F. & Torre A. (2026), "Impact of mechanical
    constraints on tokamak design and implications for high field power
    plants", submitted to Nuclear Fusion, arXiv:2606.07201.
    https://arxiv.org/abs/2606.07201
        CS models: Section 3; Psi_CS determination: Appendix E.

    config : GlobalConfig
        Global design configuration. Used to access: Gap, I_cond, V_max,
        f_He_pipe, f_void, f_In_cable, T_hotspot, RRR, Marge_T_He, Marge_T_Nb3Sn,
        Marge_T_NbTi, Marge_T_REBCO, Eps, Tet, n_shape_CS, SF_CS, f_swing_usable.
    """
    
    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    _c = _unpack_CS_config(config)
    Gap, I_cond, V_max   = _c['Gap'], _c['I_cond'], _c['V_max']
    f_He_pipe, f_void, f_In_cable, f_In_WP = _c['f_He_pipe'], _c['f_void'], _c['f_In_cable'], _c['f_In_WP']
    T_hotspot, RRR       = _c['T_hotspot'], _c['RRR']
    Marge_T_He, Marge_T_Nb3Sn = _c['Marge_T_He'], _c['Marge_T_Nb3Sn']
    Marge_T_NbTi, Marge_T_REBCO = _c['Marge_T_NbTi'], _c['Marge_T_REBCO']
    Eps, Tet, n_shape_CS       = _c['Eps'], _c['Tet'], _c['n_shape_CS']
    SF_CS          = _c['SF_CS']
    Young_modul_Steel = config.Young_modul_Steel
    nu_Steel          = config.nu_Steel
    # Apply safety factor on the steel mechanical allowable. The CIRCE radial
    # equilibrium uses σ_CS / SF_CS as the Tresca cap inside f_sigma_diff.
    # Fatigue adds a cap sigma_fat on the peak hoop stress.
    σ_CS = σ_CS / SF_CS
    debug = False
    Tol_CS = 1e-3

    # Common geometry (shared with f_CS_ACAD, f_CS_refined via _CS_geometry_init)
    RCS_ext, ΨCS, H_CS = _CS_geometry_init(
        ΨPI, ΨRampUp, Ψplateau, ΨPF, a, b, c, R0, κ, Choice_Buck_Wedg, Gap,
        config=config)
    if RCS_ext is None:
        return _CS_NAN
    
    # ------------------------------------------------------------------
    # Main solving function (uses CACHED cable current density)
    #
    # Peak field as a function of plasma flux demand and CS geometry, with
    # Peak field as a function of CS hardware capacity demand and geometry,
    # under the full bipolar swing convention (uniform J_smear = J_max * alpha thick solenoid):
    #   ΨCS = (2/3) π B_CS (R_e² + R_e R_i + R_i²)
    #   ⇒ B_CS = 3 ΨCS / [2 π (R_e² + R_e R_i + R_i²)]
    # ΨCS here is the hardware capacity demand returned by _CS_geometry_init
    # (already includes the 1/f_swing_usable correction for the control reserve).
    # ------------------------------------------------------------------

    def d_to_solve(d, cycle=True):
        
        if d < Tol_CS or d > RCS_ext - Tol_CS:
            return _CS_NAN
        
        RCS_int = RCS_ext - d
        # Peak field at the bore (full bipolar swing).
        B_CS = 3 * ΨCS / (2 * np.pi * (RCS_ext**2 + RCS_ext * RCS_int + RCS_int**2))
        E_mag_CS = calculate_E_mag_CS(B_CS, RCS_int, RCS_ext, H_CS)
        
        # STRATEGY C: Use cached cable current density
        result_J = calculate_cable_current_density(
            sc_type=Supra_choice_CS, B_peak=B_CS, T_op=T_Helium, E_mag=E_mag_CS,
            I_cond=I_cond, V_max=V_max, N_sub=N_sub_CS, tau_h=tau_h, f_He_pipe=f_He_pipe, f_void=f_void, f_In_cable=f_In_cable, f_In_WP=f_In_WP,
            T_hotspot=T_hotspot, RRR=RRR, Marge_T_He=Marge_T_He, Marge_T_Nb3Sn=Marge_T_Nb3Sn,
            Marge_T_NbTi=Marge_T_NbTi, Marge_T_REBCO=Marge_T_REBCO, Eps=Eps, Tet=Tet,
            J_wost_Manual=Jc_manual if Supra_choice_CS == 'Manual' else None)
        J_max_CS = result_J['J_wost']
        
        if J_max_CS < Tol_CS:
            return _CS_NAN
            
        alpha = B_CS / (μ0 * J_max_CS * d)
        
        if alpha < Tol_CS or alpha > 1.0 - Tol_CS:
            return _CS_NAN
        if B_CS < Tol_CS or B_CS > B_max_CS:
            return _CS_NAN
        
        # Compute principal stresses with CIRCE and apply 3D Tresca criterion.
        # Hoop and radial smeared stresses are converted to steel via 1/(1-alpha).
        P_CS = B_CS**2 / (2.0 * μ0)
        P_TF = B_max_TF**2 / (2.0 * μ0) * (R0 - a - b) / RCS_ext

        disR       = 20
        R_arr      = np.array([RCS_int, RCS_ext])
        E_arr      = np.array([Young_modul_Steel])
        config_arr = np.array([0])

        gamma_val = gamma_func(alpha, n_shape_CS)
        if np.isnan(gamma_val):
            return _CS_NAN

        # Axial smeared stress at the midplane (compressive, < 0).
        # Always enabled — fringe-field axial stress is part of the physical model.
        J_smear   = J_max_CS * alpha
        σ_z_smear = f_sigma_z_CS_axial(J_smear, RCS_int, RCS_ext, H_CS / 2.0)
        σ_z_steel = σ_z_smear / gamma_val                       # Peak steel axial stress [Pa]

        scale_tr = 1.0 / (1.0 - alpha)   # Hoop/radial smeared → steel (volume average)
        scale_z  = 1.0 / gamma_val        # Axial smeared → steel (minimum ligament)

        def tresca_radial(SigT, SigR, sz_smear, s_tr, s_z):
            """
            Point-wise Tresca criterion on the CIRCE radial stress profile.

            Parameters
            ----------
            SigT, SigR : ndarray
                Smeared hoop and radial stress profiles from F_CIRCE0D [Pa].
            sz_smear : float
                Smeared axial stress (scalar, uniform over profile) [Pa].
            s_tr : float
                Scale factor smeared → steel for hoop/radial: 1/(1-alpha)
                (volume-average section, body force in steel).
            s_z : float
                Scale factor smeared → steel for axial: 1/gamma_val
                (minimum ligament — cable→jacket wall transfer).

            Returns
            -------
            float
                Maximum Tresca equivalent stress in the steel [Pa].
            """
            T = SigT * s_tr
            R = SigR * s_tr
            Z = sz_smear * s_z
            return float(np.max(np.maximum(np.maximum(np.abs(T - R),
                                                      np.abs(R - Z)),
                                           np.abs(T - Z))))

        # --- CIRCE computation ---
        if Choice_Buck_Wedg == 'Bucking':

            # Light case: CS energized — non-zero σ_z.
            J_light = np.array([J_max_CS * alpha])
            B_light = np.array([B_CS])
            SigR_L, SigT_L, _, _, _ = F_CIRCE0D(
                disR, R_arr, J_light, B_light, 0, P_TF, E_arr, nu_Steel, config_arr)
            tresca_light = tresca_radial(SigT_L, SigR_L, σ_z_smear, scale_tr, scale_z)

            # Strong case: J = 0, σ_z = 0.
            J_strong = np.array([0.0])
            B_strong = np.array([0.0])
            SigR_S, SigT_S, _, _, _ = F_CIRCE0D(
                disR, R_arr, J_strong, B_strong, 0, P_TF, E_arr, nu_Steel, config_arr)
            tresca_strong = tresca_radial(SigT_S, SigR_S, 0.0, scale_tr, scale_z)

            Sigma_CS = max(tresca_light, tresca_strong)
            # Hoop stress at the inner radius at peak current, with its sign
            # (σ_r = 0 there)
            σ_theta  = float(SigT_L[0]) * scale_tr
            σ_r      = float(np.max(np.abs(SigR_L))) * scale_tr
            σ_z      = σ_z_steel
            # Hoop cycle at the bore, input of the crack-growth check
            σ_theta_min = float(SigT_S[0]) * scale_tr
            σ_theta_max = σ_theta

        elif Choice_Buck_Wedg == 'Wedging':

            J_w = np.array([J_max_CS * alpha])
            B_w = np.array([B_CS])
            SigR_W, SigT_W, _, _, _ = F_CIRCE0D(
                disR, R_arr, J_w, B_w, 0, 0, E_arr, nu_Steel, config_arr)
            Sigma_CS = tresca_radial(SigT_W, SigR_W, σ_z_smear, scale_tr, scale_z)
            # Hoop stress at the inner radius, with its sign
            σ_theta  = float(SigT_W[0]) * scale_tr
            σ_r      = float(np.max(np.abs(SigR_W))) * scale_tr
            σ_z      = σ_z_steel
            σ_theta_min, σ_theta_max = 0.0, σ_theta   # CS at rest at I = 0

        elif Choice_Buck_Wedg == 'Plug':

            if abs(P_CS - P_TF) > abs(P_TF):
                # Bucking-dominated: two-case Tresca as Bucking.
                J_light  = np.array([J_max_CS * alpha])
                B_light  = np.array([B_CS])
                SigR_L, SigT_L, _, _, _ = F_CIRCE0D(
                    disR, R_arr, J_light, B_light, 0, P_TF, E_arr, nu_Steel, config_arr)
                tresca_light = tresca_radial(SigT_L, SigR_L, σ_z_smear, scale_tr, scale_z)

                J_strong = np.array([0.0])
                B_strong = np.array([0.0])
                SigR_S, SigT_S, _, _, _ = F_CIRCE0D(
                    disR, R_arr, J_strong, B_strong, 0, P_TF, E_arr, nu_Steel, config_arr)
                tresca_strong = tresca_radial(SigT_S, SigR_S, 0.0, scale_tr, scale_z)

                Sigma_CS = max(tresca_light, tresca_strong)
                # Hoop stress at the inner radius, with its sign
                σ_theta  = float(SigT_L[0]) * scale_tr
                σ_r      = float(np.max(np.abs(SigR_L))) * scale_tr
                σ_z      = σ_z_steel
                σ_theta_min = float(SigT_S[0]) * scale_tr
                σ_theta_max = σ_theta

            elif abs(P_CS - P_TF) <= abs(P_TF):
                # Plug-dominated: J → 0, dominant stress is radial, σ_z = 0.
                # Hoop/radial scaled by 1/gamma_val (TF plug geometry).
                gamma_val_plug = gamma_func(alpha, n_shape_CS)
                J_plug = np.array([0.0])
                B_plug = np.array([0.0])
                SigR_P, SigT_P, _, _, _ = F_CIRCE0D(
                    disR, R_arr, J_plug, B_plug, P_TF, P_TF, E_arr, nu_Steel, config_arr)
                scale_plug = 1.0 / gamma_val_plug
                Sigma_CS = tresca_radial(SigT_P, SigR_P, 0.0, scale_plug, scale_plug)
                σ_theta  = float(np.max(np.abs(SigT_P))) * scale_plug
                σ_r      = float(np.max(np.abs(SigR_P))) * scale_plug
                σ_z      = 0.0
                # Hoop cycle of the bore for the crack-growth check only:
                # free bore as in bucking, the plug carrying no hoop load.
                # Two more CIRCE solves, skipped by the static root search.
                if cycle:
                    _, SigT_L, _, _, _ = F_CIRCE0D(
                        disR, R_arr, np.array([J_max_CS * alpha]), np.array([B_CS]),
                        0, P_TF, E_arr, nu_Steel, config_arr)
                    _, SigT_S, _, _, _ = F_CIRCE0D(
                        disR, R_arr, np.array([0.0]), np.array([0.0]),
                        0, P_TF, E_arr, nu_Steel, config_arr)
                    σ_theta_min = float(SigT_S[0]) * scale_tr
                    σ_theta_max = float(SigT_L[0]) * scale_tr
                else:
                    σ_theta_min = σ_theta_max = np.nan
            else:
                return _CS_NAN
        else:
            return _CS_NAN

        if Sigma_CS < Tol_CS:
            return _CS_NAN

        Steel_fraction = 1 - alpha

        return (float(Sigma_CS), float(σ_z), float(σ_theta), float(σ_r),
                float(Steel_fraction), float(B_CS), float(J_max_CS),
                float(σ_theta_min), float(σ_theta_max))
    
    # ------------------------------------------------------------------
    # Root function
    # ------------------------------------------------------------------
    
    def f_sigma_diff(d):
        res = d_to_solve(d, cycle=np.isfinite(sigma_fat))
        Sigma_CS, σ_theta_max = res[0], res[8]
        if not np.isfinite(Sigma_CS):
            return np.nan
        if not np.isfinite(sigma_fat):
            return Sigma_CS - σ_CS        # static sizing only
        # Static Tresca limit, and the fatigue cap on the peak hoop stress
        return max(Sigma_CS - σ_CS, σ_theta_max - sigma_fat)
    
    # ------------------------------------------------------------------
    # Root-finding — adaptive multi-bracket solver
    # ------------------------------------------------------------------
    # Uses _adaptive_root_search: hybrid log+linear probing with exhaustive
    # bracket collection.  Critical for CIRCE where the Tresca maximum can
    # jump between bore and outer radius, making the residual potentially
    # non-monotone and creating multiple roots.  The solver returns the
    # smallest valid d (thinnest feasible CS winding pack).
    # ------------------------------------------------------------------

    d_lo = Tol_CS + 1e-6
    d_hi = RCS_ext - Tol_CS

    if d_lo >= d_hi:
        return _CS_NAN

    # A CS that already meets the Tresca limit at the thinnest admissible
    # winding is not stress-limited: that thickness is the smallest feasible
    # one. Without this check the residual has no sign change, and the search
    # returns the edge of the valid domain (spurious thick CS below ~4 Wb).
    r_lo = f_sigma_diff(d_lo)
    if np.isfinite(r_lo) and r_lo <= 0.0:
        d_sol = d_lo
    else:
        d_sol = _adaptive_root_search(
            f_sigma_diff, d_lo, d_hi,
            n_probe_1=20, n_probe_2=25,
            select='smallest')

    if np.isnan(d_sol):
        return _CS_NAN

    # Recover full output at solution
    (Sigma_CS, σ_z, σ_theta, σ_r, Steel_fraction, B_CS, J_max_CS,
     σ_theta_min, σ_theta_max) = d_to_solve(d_sol)

    if not np.isfinite(Sigma_CS):
        return _CS_NAN

    d = d_sol

    return d, σ_z, σ_theta, σ_r, Steel_fraction, B_CS, J_max_CS, σ_theta_min, σ_theta_max


#%% TF and CS Coil Geometry, Volumes, and Cable Inventory
# ──────────────────────────────────────────────────────────────────────────────


# Gauss-Legendre rule (nodes and weights on [-1, 1]) of the Princeton-D height
# integral, applied on each segment of the contour.
_PD_GL_T, _PD_GL_W = np.polynomial.legendre.leggauss(8)


def _princeton_D_contour(r1: float, r2: float, n_leg: int = 50,
                         n_arc: int = 256) -> tuple:
    """
    Princeton-D constant-tension coil contour in the (R, Z) plane.

    Arc-length equations:  dR/ds = cos(α),  dZ/ds = sin(α),  dα/ds = 1/(k·R),
    with k = ½ ln(r₂/r₁), from (r₂, 0) at α = π/2 to the inboard leg at
    α = 3π/2 [File, Mills & Sheffield 1971].  With the tangent angle α as
    parameter, dR/dα = k R cos(α) integrates in closed form:
        R(α) = r₂ exp(k (sin(α) − 1)),   R(3π/2) = r₁,
        Z(α) = k ∫_{π/2}^{α} R(a) sin(a) da.
    The nodes are equally spaced in α (n_arc segments with the same turning
    angle, a node at the top α = π).  Z is integrated on each segment with an
    8-point Gauss-Legendre rule, exact to round-off for this smooth integrand.
    With n_arc = 256, the layer volumes of f_radial_build_layers (offsets of
    this contour) are within 1e-4 of their converged values on the reference
    decks.
    Closed contour assembled as: top arc + straight inboard leg + mirrored arc.

    Parameters
    ----------
    r1    : float  Inboard-leg radius (inner bore) [m].
    r2    : float  Outboard midplane radius (outer face) [m].
    n_leg : int    Points on the straight inboard leg.
    n_arc : int    Segments on each arc.

    Returns
    -------
    R, Z : ndarray  Closed contour (clockwise winding).
    """
    k = 0.5 * np.log(r2 / r1)
    alpha = np.linspace(0.5 * np.pi, 1.5 * np.pi, n_arc + 1)
    r_top = r2 * np.exp(k * (np.sin(alpha) - 1.0))

    # Z at the nodes: Gauss-Legendre on each segment, then cumulative sum
    h = 0.5 * np.diff(alpha)
    a_gl = (alpha[:-1] + h)[:, None] + h[:, None] * _PD_GL_T
    f_gl = k * r2 * np.exp(k * (np.sin(a_gl) - 1.0)) * np.sin(a_gl)
    z_top = np.concatenate(([0.0], np.cumsum(h * (f_gl @ _PD_GL_W))))

    z_leg = z_top[-1]; r_leg = r_top[-1]

    z_leg_pts = np.linspace(z_leg, -z_leg, n_leg)
    r_leg_pts = np.full_like(z_leg_pts, r_leg)
    r_bot = r_top[::-1];  z_bot = -z_top[::-1]

    R = np.concatenate([r_top, r_leg_pts[1:-1], r_bot])
    Z = np.concatenate([z_top, z_leg_pts[1:-1], z_bot])
    return R, Z


def _princeton_D_r2_from_height(r1: float, Z_target: float) -> float:
    """
    Find the outboard midplane radius r2 of a Princeton-D curve whose
    half-height equals Z_target, given inboard leg radius r1.

    Height is monotonically increasing with r2 (for fixed r1), so a
    simple brentq root-find on the Princeton-D contour is used.

    Parameters
    ----------
    r1       : float  Inboard leg radius [m].
    Z_target : float  Desired half-height (Z_max) [m].

    Returns
    -------
    r2 : float  Outboard midplane radius [m].
    """
    def _residual(r2):
        _, Z = _princeton_D_contour(r1, r2)
        return Z.max() - Z_target

    r2_lo = r1 * 1.01
    r2_hi = r1 * 30.0
    if _residual(r2_hi) < 0:
        return r2_hi
    return brentq(_residual, r2_lo, r2_hi, xtol=1e-4)


def _offset_contour(R: np.ndarray, Z: np.ndarray, d: float) -> tuple:
    """
    Parallel-curve offset of a clockwise Princeton-D contour.

    Split at the straight inboard leg to avoid corner artefacts; each
    segment is offset independently and stitched back together.

    Parameters
    ----------
    R, Z : ndarray  Original contour (clockwise winding).
    d    : float    Offset distance [m] (positive = inward).

    Returns
    -------
    R_off, Z_off : ndarray  Offset contour.
    """
    R_min   = R.min()
    tol     = 0.01 * (R.max() - R_min)
    leg_idx = np.where(np.abs(R - R_min) < tol)[0]

    if len(leg_idx) < 2:
        dR = np.gradient(R);  dZ = np.gradient(Z)
        ds = np.hypot(dR, dZ);  ds[ds < 1e-15] = 1e-15
        return R - d * dZ / ds, Z + d * dR / ds

    i_s = leg_idx[0];  i_e = leg_idx[-1]

    def _offset_arc(r_seg, z_seg):
        dr = np.gradient(r_seg);  dz = np.gradient(z_seg)
        ds = np.hypot(dr, dz);    ds[ds < 1e-15] = 1e-15
        return r_seg - d * dz / ds, z_seg + d * dr / ds

    ro_top, zo_top = _offset_arc(R[:i_s + 1], Z[:i_s + 1])
    r_leg_off = R[i_s:i_e + 1] + d
    z_leg_off = Z[i_s:i_e + 1]
    ro_bot, zo_bot = _offset_arc(R[i_e:], Z[i_e:])

    R_off = np.concatenate([ro_top[:-1], r_leg_off, ro_bot[1:]])
    Z_off = np.concatenate([zo_top[:-1], z_leg_off, zo_bot[1:]])
    return R_off, Z_off


def f_TF_cross_section(a: float, b: float, R0: float,
                       c: float, Delta_TF: float) -> tuple:
    """
    Princeton-D cross-section geometry of a TF coil.

    Computes the outer and inner contours of the winding pack using the
    Princeton-D shape and a constant-thickness inward offset.  Also returns
    the annular cross-section area and the outer-contour arc length (= one
    coil turn length, used for cable inventory).

    Called by D0FUS_figures.plot_TF_side_view and by f_V_TF.

    Parameters
    ----------
    a, b     : float  Plasma minor radius and blanket+shield thickness [m].
    R0       : float  Major radius [m].
    c        : float  Total TF inboard radial thickness c_TF [m].
    Delta_TF : float  Outboard port-access radial clearance [m].

    Returns
    -------
    R_bore   : float   Inner bore radius R0 − a − b − c [m].
    R_TF_out : float   Outer face radius R0 + a + b + Delta_TF + c [m].
    H_TF     : float   Total coil height 2 × Z_max [m].
    A_cross  : float   Annular cross-section area [m²].
    L_turn   : float   Outer-contour arc length (one full turn) [m].
    R_out, Z_out : ndarray  Outer Princeton-D contour.
    R_in,  Z_in  : ndarray  Inner (offset) contour.

    Notes
    -----
    The constant-tension shape is built on the conductor centreline and offset
    by +-c/2, as in PROCESS (mid-plane winding-pack radii); L_turn is the
    centreline length, the conductor path. Building the shape on the outer
    envelope instead, as before v2.9, maximises k = 0.5 ln(r2/r1) and gives a
    coil 8 % (EU-DEMO 2017) to 13 % (SF Plant V2) taller, with L_turn taken on
    the outer face, a further 7 % of conductor.

    Accuracy. The contour is the closed form of the constant-tension curve
    (_princeton_D_contour), and A_cross equals L_turn * c to 0.06 %.
    Against the built ITER coil (~14 m) the two
    conventions bracket: centreline 13.1 m, outer envelope 14.5 m. Neither is
    exact because ITER's D is not constant-tension; the centreline is kept as
    the one with a physical basis. A coil still coming out too tall points at
    the inboard build of the deck, not at the shape.
    """
    R_bore   = R0 - a - b - c
    R_TF_out = R0 + a + b + Delta_TF + c

    # Degenerate/non-viable geometry (e.g. R_bore <= 0): the Princeton-D
    # parameter k = 0.5*ln(R_TF_out/R_bore) is undefined or non-positive.
    # Short-circuit to NaN, consistent with how other non-viable design
    # points are flagged.
    if not (np.isfinite(R_bore) and np.isfinite(R_TF_out)) or R_bore <= 0:
        _nan_pts = np.full(2, np.nan)
        return (R_bore, R_TF_out, np.nan, np.nan, np.nan,
                _nan_pts, _nan_pts, _nan_pts, _nan_pts)

    # Shape on the conductor centreline, faces at +-c/2 (see Notes).
    r1_cl = R_bore + 0.5 * c
    r2_cl = R_TF_out - 0.5 * c
    if not (r2_cl > r1_cl > 0.0):
        _nan_pts = np.full(2, np.nan)
        return (R_bore, R_TF_out, np.nan, np.nan, np.nan,
                _nan_pts, _nan_pts, _nan_pts, _nan_pts)

    R_cl,  Z_cl  = _princeton_D_contour(r1_cl, r2_cl)
    R_out, Z_out = _offset_contour(R_cl, Z_cl, -0.5 * c)
    R_in,  Z_in  = _offset_contour(R_cl, Z_cl,  0.5 * c)

    H_TF = 2.0 * float(Z_out.max())

    def _area(R, Z):
        return abs(0.5 * np.sum(R * np.roll(Z, -1) - np.roll(R, -1) * Z))

    A_cross = _area(R_out, Z_out) - _area(R_in, Z_in)
    # Turn length on the centreline: this is the conductor path.
    L_turn  = float(np.sum(np.hypot(np.diff(R_cl), np.diff(Z_cl))))

    return R_bore, R_TF_out, H_TF, A_cross, L_turn, R_out, Z_out, R_in, Z_in


def f_V_TF(a: float, b: float, R0: float,
           c: float, N_TF: int, Delta_TF: float) -> float:
    """
    Volume of a single TF coil.

    TF coils are flat D-shaped panels with constant toroidal depth.  
    The depth of one coil is set by fitting N_TF coils around the inner 
    bore circumference:

        depth  = 2π × R_bore / N_TF
        V_TF_one = A_cross × depth

    where R_bore = R0 − a − b − c is the inner bore radius (most constrained
    location) and A_cross is the annular Princeton-D cross-section area.

    Parameters
    ----------
    a, b     : float  Plasma minor radius and blanket+shield thickness [m].
    R0       : float  Major radius [m].
    c        : float  Total TF inboard radial thickness c_TF [m].
    N_TF     : int    Number of TF coils.
    Delta_TF : float  Outboard port-access radial clearance [m].

    Returns
    -------
    V_TF_one : float  Volume of one TF coil [m³].
    """
    R_bore, _, _, A_cross, _, _, _, _, _ = f_TF_cross_section(
        a, b, R0, c, Delta_TF)
    return A_cross * 2.0 * np.pi * R_bore / float(N_TF)


#%% E_mag and t_dump test
# (after f_TF_cross_section, which calculate_E_mag_TF uses)
    

if __name__ == "__main__":
    """
    Verification of magnetic energy and quench discharge time calculations.
    
    References
    ----------
    [1] Mitchell, N. et al., "The ITER Magnet System", IEEE Trans. Appl. Supercond. 18(2), 2008.
    [2] Fink, S. et al., "Transient electrical behaviour of the ITER TF coils during fast discharge", 
        Fusion Eng. Des. 75-79, 2005.
    [3] Takahashi, Y. et al., "Quench Detection Using Pick-Up Coils for the ITER Central Solenoid",
        IEEE Trans. Appl. Supercond. 15(2), 2005.
    [4] Duchateau, J.-L. et al., "Detailed design of the ITER central solenoid", 
        Fusion Eng. Des. 84(2-6), 2009.
    """
    
    print("\n" + "="*65)
    print("MAGNETIC ENERGY & DISCHARGE TIME VERIFICATION")
    print("="*65)
    
    # =========================================================================
    # ITER TF SYSTEM
    # =========================================================================
    # The TF system consists of 18 coils with 9 Fast Discharge Units (FDU).
    # Reference values [1,2]: E_mag = 41 GJ, tau_dis = 11 s, I = 68 kA
    print("\n--- ITER TF ---")
    # Geometry: r_bore_in/out are the inner/outer radii of the toroidal volume
    # where B_tor exists, i.e., the TF inner and outer leg positions.
    # ITER coil with the published B0 R0 = 5.3 x 6.2 T m: c = 0.90 m (DDD),
    # winding pack 0.633 m [Sborchia 2008, Fig. 2] behind a 0.07 m cover
    # (DDD), i.e. B_max = 10.85 T at R0 - a - b - c_BP = 3.03 m.
    E_TF = calculate_E_mag_TF(5.3 * 6.2 / 3.03, 2.0, 1.1, 6.2, 0.9, 1.59,
                              0.633, 0.07)
    E_TF_ref = 41e9
    # Discharge parameters [2]: 9 FDU, V_max ~ 6 kV, tau_dis ~ 11 s
    I_TF = 68e3
    V_max_TF = 10e3
    N_FDU_TF = 9
    tau_h_TF = 2.0
    t_dump_TF = calculate_t_dump(E_TF, I_TF, V_max_TF, N_FDU_TF, tau_h_TF)
    tau_dis_TF = 2 * E_TF / (I_TF * V_max_TF * N_FDU_TF)
    print(f"  E_mag   = {E_TF/1e9:.1f} GJ   (ref: 41 GJ)")
    print(f"  tau_dis = {tau_dis_TF:.1f} s    (ref: ~11 s)")
    
    # =========================================================================
    # ITER CS SYSTEM
    # =========================================================================
    # The CS consists of 6 independent modules, each with its own FDU.
    # Reference values [3,4]: E_mag = 6.4 GJ, tau_dis = 7.5 s, I = 45 kA
    print("\n--- ITER CS ---")
    # Geometry: thick solenoid with nearly uniform axial field
    B_max_CS = 13.0       # Peak field [T]
    r_in_CS = 1.3         # Inner winding pack radius [m]
    r_out_CS = 2.1        # Outer winding pack radius [m]
    H_CS = 12.0           # Total height [m]
    E_CS = calculate_E_mag_CS(B_max_CS, r_in_CS, r_out_CS, H_CS)
    E_CS_ref = 6.4e9
    # Discharge parameters [3]: 6 modules, tau_dis = 7.5 s
    # V_max derived from: V = 2*E / (I * tau_dis * N) ≈ 6.3 kV
    I_CS = 45e3
    V_max_CS = 6.3e3
    N_FDU_CS = 6
    tau_h_CS = 2.0
    t_dump_CS = calculate_t_dump(E_CS, I_CS, V_max_CS, N_FDU_CS, tau_h_CS)
    tau_dis_CS = 2 * E_CS / (I_CS * V_max_CS * N_FDU_CS)
    print(f"  E_mag   = {E_CS/1e9:.1f} GJ   (ref: 6.4 GJ)")
    print(f"  tau_dis = {tau_dis_CS:.1f} s    (ref: 7.5 s)")
    
def _contour_distance(R_pts: np.ndarray, Z_pts: np.ndarray,
                      R_poly: np.ndarray, Z_poly: np.ndarray) -> np.ndarray:
    """
    Distance from each point (R_pts, Z_pts) to the closed polyline
    (R_poly, Z_poly) [m]: minimum over the segments of the distance to the
    orthogonal projection, clipped to the segment ends. The points are
    processed by blocks of 64, so that the (points x segments) temporaries
    stay in cache.
    """
    dR = np.roll(R_poly, -1) - R_poly
    dZ = np.roll(Z_poly, -1) - Z_poly
    L2 = dR**2 + dZ**2
    L2 = np.where(L2 > 0.0, L2, 1.0)
    dist = np.empty(len(R_pts))
    for i in range(0, len(R_pts), 64):
        pR = R_pts[i:i + 64, None] - R_poly[None, :]
        pZ = Z_pts[i:i + 64, None] - Z_poly[None, :]
        t  = np.clip((pR * dR + pZ * dZ) / L2, 0.0, 1.0)
        dist[i:i + 64] = np.min(np.hypot(pR - t * dR, pZ - t * dZ), axis=1)
    return dist


def _moment_area(R: np.ndarray, Z: np.ndarray) -> float:
    """
    Compute ∫∫_enclosed R dA for a closed contour via Green's theorem.

    Exact for piecewise-linear polygons (same accuracy class as the
    shoelace _area formula).  Orientation-independent (abs value taken).

    Uses:  ∫∫ R dA = (1/6) Σ_i (Z_{i+1}−Z_i)(R_i² + R_i R_{i+1} + R_{i+1}²)
    """
    Rp = np.roll(R, -1)
    Zp = np.roll(Z, -1)
    return abs(np.sum((Zp - Z) * (R**2 + R * Rp + Rp**2))) / 6.0


def f_V_blanket(a: float, b: float, R0: float,
                κ: float, δ: float, Delta_TF: float,
                N_theta: int = 500,
                R_outer: np.ndarray | None = None,
                Z_outer: np.ndarray | None = None) -> float:
    """
    Volume of the blanket (continuous torus between plasma LCFS and TF inner face).

    Outer boundary: actual inner face of the TF coil (R_in/Z_in from
                    f_TF_cross_section), passed via R_outer/Z_outer.  This is
                    the physically correct boundary — the blanket fills exactly
                    the cavity inside the TF winding pack.  When R_outer/Z_outer
                    are omitted a fresh Princeton-D at r1=R0−a−b, r2=R0+a+b+Delta_TF
                    is used instead (slightly shorter, ~23% smaller volume).
    Inner boundary: Miller LCFS with elongation κ and triangularity δ
                    R(θ) = R0 + a·cos(θ + arcsin(δ)·sin(θ))
                    Z(θ) = κ·a·sin(θ)

    Volume formula (exact for a body of revolution):
        V = 2π ∫∫_cross-section R dA
          = 2π × [_moment_area(outer) − _moment_area(inner)]

    Parameters
    ----------
    a, b     : float          Plasma minor radius and blanket+shield thickness [m].
    R0       : float          Major radius [m].
    κ        : float          Plasma elongation (LCFS).
    δ        : float          Plasma triangularity (LCFS).
    Delta_TF : float          Outboard port-access radial clearance [m].
    N_theta  : int            Points on the Miller LCFS contour.
    R_outer, Z_outer : ndarray or None
                              Pre-computed outer boundary contour (TF inner face).
                              When provided, the Princeton-D is not recomputed.

    Returns
    -------
    V_blanket : float  Total blanket volume [m³].
    """
    if R_outer is None:
        R_outer, Z_outer = _princeton_D_contour(R0 - a - b, R0 + a + b + Delta_TF)

    theta = np.linspace(0.0, 2.0 * np.pi, N_theta, endpoint=False)
    R_in  = R0 + a * np.cos(theta + np.arcsin(δ) * np.sin(theta))
    Z_in  = κ * a * np.sin(theta)

    return 2.0 * np.pi * (_moment_area(R_outer, Z_outer) - _moment_area(R_in, Z_in))


# ── Radial build layer volumes ────────────────────────────────────────────

def f_radial_build_layers(
    a: float, b: float, κ: float, δ: float, R0: float,
    Delta_TF: float,
    f_kappa_SOL: float,
    f_div_area_fraction: float,
    R_tf_in: np.ndarray,
    Z_tf_in: np.ndarray,
    Blanket_choice: str,
    N_theta: int = 500,
    delta_BB_IB: float = 0.50,
    delta_BB_OB: float = 0.50,
    delta_shield_IB: float = 0.30,
    delta_shield_OB: float = 0.30,
) -> dict:
    """
    Exact volumes/masses of every layer in the concept-specific radial build,
    from the plasma LCFS to the TF inner face.

    The layer stack (BLANKET_CONCEPTS[Blanket_choice]['radial_layers'], ordered
    plasma -> TF) is split around its single 'breeder' layer:

      - Layers between the LCFS and the breeder (SOL, FW, and any concept-
        specific layers in between, e.g. F-LIB's multiplier+VV) are bounded by
        cumulative Miller ellipses (κ·(1+f_kappa_SOL), same δ, expanding minor
        radius by each layer's width in turn).
      - Layers between the breeder and the TF inner face (shields, VV, gaps,
        structure) are bounded by cumulative _offset_contour() shells of the
        TF inner face, built up TF-side first.
      - The breeder thickness is explicitly allocated rather than absorbing
        the residual space; the final gap receives any unused clearance.

    Every layer boundary is an actual 3D contour; volumes are computed via the
    exact body-of-revolution formula V = 2π ∫∫ R dA (_moment_area).  No Pappus
    approximation, no post-hoc scaling: sum(V) equals f_V_blanket to within
    numerical integration error, for any concept-specific layer count/order.

    Parameters
    ----------
    R_tf_in, Z_tf_in : ndarray  TF inner-face Princeton-D contour (from f_TF_cross_section).

    Returns
    -------
    dict with keys:
        layers       — list of per-layer dicts (name, role, width, rho,
                        composition, component_masses, delta_ib, delta_ob, V,
                        V_eff, M, R_inner/Z_inner, R_outer/Z_outer), in
                        plasma -> TF order.  'rho' is derived from
                        'composition' (volume fractions) and
                        BLANKET_MATERIAL_DENSITIES; 'component_masses' gives
                        the mass [kg] of each constituent material.
        V_total      — sum of all layer volumes [m³]
        V_divertor   — divertor volume (fraction of FW+breeder+structure+multiplier) [m³]
        delta_BB_ib, delta_BB_ob — breeder-layer IB/OB thicknesses [m]
        delta_BB_local, w_BB_local — local breeder thickness at each point
                        of its inner surface [m] and the area weights of
                        these points (sum 1). The TBR and the energy
                        multiplication are averaged with them (f_TBR,
                        f_blanket_multiplication)
        delta_BB_eff — area-weighted mean of delta_BB_local [m]
        stack_scale  — scale of the fixed layers, below 1 when b is smaller
                        than the fixed stack (radial_layers_effective)
    """
    # Infeasible mandatory build: only the cavity geometry is meaningful.
    def _unavailable(reason):
        # No usable TF inner contour (failed coil build) or no cavity between
        # the LCFS and the TF: layers, volumes and masses are not available
        import warnings
        warnings.warn(f'Radial build layers unavailable: {reason}', RuntimeWarning,
                      stacklevel=3)
        return dict(layers=[], V_total=np.nan, V_available=np.nan, V_divertor=np.nan,
                    delta_BB_ib=np.nan, delta_BB_ob=np.nan,
                    delta_BB_local=np.array([]), w_BB_local=np.array([]),
                    delta_BB_eff=np.nan, stack_scale=np.nan, feasible=False,
                    available_ib=b, available_ob=b + Delta_TF,
                    mandatory_ib=np.nan, mandatory_ob=np.nan)

    R_tf_in, Z_tf_in = np.asarray(R_tf_in, float), np.asarray(Z_tf_in, float)
    if (R_tf_in.ndim != 1 or R_tf_in.shape != Z_tf_in.shape or len(R_tf_in) < 8
            or not np.all(np.isfinite(R_tf_in)) or not np.all(np.isfinite(Z_tf_in))):
        return _unavailable('no valid TF inner contour')
    feasibility = radial_build_feasibility(Blanket_choice, b, Delta_TF)
    if not feasibility['feasible']:
        import warnings
        warnings.warn('Mandatory radial build cannot fit; skipping all layer '
                      'widths, volumes and masses.', RuntimeWarning, stacklevel=2)
        V_available = f_V_blanket(a, b, R0, κ, δ, Delta_TF,
                                  R_outer=R_tf_in, Z_outer=Z_tf_in,
                                  N_theta=N_theta)
        return dict(layers=[], V_total=float(V_available),
                    V_available=float(V_available), V_divertor=np.nan,
                    delta_BB_ib=np.nan, delta_BB_ob=np.nan,
                    delta_BB_local=np.array([]), w_BB_local=np.array([]),
                    delta_BB_eff=np.nan, stack_scale=np.nan, **feasibility)
    layers    = radial_layers_effective(Blanket_choice, b, Delta_TF,
                                         delta_BB_IB, delta_BB_OB,
                                         delta_shield_IB, delta_shield_OB)
    if layers and layers[0]['stack_scale'] < 1.0:
        import warnings
        warnings.warn(f'Radial build compressed: b is below the mandatory layers, '
                      f'scaled by {layers[0]["stack_scale"]:.2f} (no shield, no breeder).',
                      RuntimeWarning, stacklevel=2)
    i_breeder = next(i for i, L in enumerate(layers) if L['role'] == 'breeder')
    before    = layers[:i_breeder]
    breeder   = layers[i_breeder]
    after     = layers[i_breeder + 1:]

    theta     = np.linspace(0.0, 2.0 * np.pi, N_theta, endpoint=False)
    kappa_sol = κ * (1.0 + f_kappa_SOL)
    cos_t     = np.cos(theta + np.arcsin(δ) * np.sin(theta))
    sin_t     = np.sin(theta)

    # The old implementation made the breeder the residual between two
    # independently offset contours. That violates the requested blanket
    # thickness, especially when a breeder is absent. Instead use a common
    # angular parametrisation of the physical LCFS and TF inner face, and
    # partition *each ray* according to the allocated inboard/outboard stack.
    # Every interface is a nested, star-shaped contour. This is a radial-ray
    # engineering approximation, not a constant surface-normal thickness.
    # It exactly partitions the actual enclosed cavity (modulo quadrature).
    angles = np.linspace(-np.pi, np.pi, N_theta, endpoint=False)
    def _ray_radius(R, Z):
        R, Z = np.asarray(R, float), np.asarray(Z, float)
        if R.shape != Z.shape or R.ndim != 1 or len(R) < 8:
            raise ValueError('Invalid TF boundary contour.')
        x = R - R0
        phi = np.mod(np.arctan2(Z, x) + np.pi, 2*np.pi)
        rad = np.hypot(x, Z)
        order = np.argsort(phi)
        phi, rad = phi[order], rad[order]
        # Duplicate polar angles indicate a non-star-shaped TF boundary.
        if np.min(np.diff(phi)) < 1e-12:
            distinct = np.r_[True, np.diff(phi) > 1e-12]
            phi, rad = phi[distinct], rad[distinct]
        if np.max(np.diff(np.r_[phi, phi[0]+2*np.pi])) > 0.25:
            raise ValueError('TF inner contour does not cover every polar ray.')
        q = np.mod(angles + np.pi, 2*np.pi)
        return np.interp(q, np.r_[phi[-1]-2*np.pi, phi, phi[0]+2*np.pi],
                         np.r_[rad[-1], rad, rad[0]])

    # Use the LCFS as the exact first interface; do not spuriously change its
    # elongation on the initial SOL boundary.
    phi0 = angles
    r_lcfs = a * np.ones_like(phi0)
    # The Miller surface cannot be expressed as a single radial distance in
    # the Miller parameter itself; convert its sampled coordinates to rays.
    theta_l = np.linspace(0, 2*np.pi, max(4*N_theta, 1000), endpoint=False)
    R_l = R0 + a*np.cos(theta_l + np.arcsin(δ)*np.sin(theta_l))
    Z_l = κ*a*np.sin(theta_l)
    try:
        r_lcfs = _ray_radius(R_l, Z_l)
        r_tf = _ray_radius(R_tf_in, Z_tf_in)
    except ValueError as exc:
        return _unavailable(str(exc))
    clearance = r_tf - r_lcfs
    if np.any(~np.isfinite(clearance)) or np.min(clearance) <= 1e-9:
        return _unavailable('TF boundary intersects the LCFS')

    # The two input widths are midplane specifications. Between midplanes,
    # smooth interpolation gives a continuous layer with no sharp corners.
    # Allocation fractions are normalized by the corresponding budgets, so
    # all layers sum to the actual cavity thickness even when it differs
    # from the nominal midplane b due to the TF contour shape.
    weight_ob = (1.0 + np.cos(angles))*0.5
    budget_ib, budget_ob = b, b + Delta_TF
    if budget_ib <= 0 or budget_ob <= 0:
        raise ValueError('Radial clearance must be strictly positive.')
    def _boundary(r):
        return R0 + r*np.cos(angles), r*np.sin(angles)
    R_prev, Z_prev = _boundary(r_lcfs)
    M_prev = _moment_area(R_prev, Z_prev)
    fraction_sum = np.zeros_like(angles)
    for i, L in enumerate(layers):
        frac_ib = L['delta_ib']/budget_ib
        frac_ob = L['delta_ob']/budget_ob
        fraction = (1.0-weight_ob)*frac_ib + weight_ob*frac_ob
        fraction_sum += fraction
        if i == len(layers)-1:
            # Force exact closure of the outermost surface (TF inner face).
            fraction_sum[:] = 1.0
        r_next = r_lcfs + clearance*fraction_sum
        R_next, Z_next = _boundary(r_next)
        M_next = _moment_area(R_next, Z_next)
        V = 2*np.pi*(M_next-M_prev)
        if V < -1e-7:
            raise ValueError(f'Negative layer volume in {L["name"]}: {V}')
        L['V'] = max(0.0, V)
        L['R_inner'], L['Z_inner'] = R_prev, Z_prev
        L['R_outer'], L['Z_outer'] = R_next, Z_next
        R_prev, Z_prev, M_prev = R_next, Z_next, M_next

    V_total = sum(L['V'] for L in layers)
    V_cavity = 2*np.pi*(_moment_area(*_boundary(r_tf)) -
                         _moment_area(*_boundary(r_lcfs)))
    if not np.isclose(V_total, V_cavity, rtol=1e-9, atol=1e-6):
        raise ArithmeticError('Radial build does not conserve cavity volume.')
    # Directly use the *achieved local thickness*, not the distance between
    # unrelated offset curves. For zero breeder this is identically zero.
    frac_bb = ((1.0-weight_ob)*breeder['delta_ib']/budget_ib +
               weight_ob*breeder['delta_ob']/budget_ob)
    delta_BB_local = clearance*frac_bb
    R_breeder_in, Z_breeder_in = breeder['R_inner'], breeder['Z_inner']
    R_next, Z_next = np.roll(R_breeder_in, -1), np.roll(Z_breeder_in, -1)
    seg = 0.5*(R_breeder_in+R_next)*np.hypot(R_next-R_breeder_in,
                                             Z_next-Z_breeder_in)
    w_BB_local = 0.5*(seg+np.roll(seg, 1))
    if w_BB_local.sum() <= 0:
        raise ValueError('Invalid breeder surface area.')
    w_BB_local /= w_BB_local.sum()

    # ── Divertor: fraction of FW + breeder/structure/multiplier volume ──────
    _DIV_ROLES = ('FW', 'breeder', 'structure', 'multiplier')
    V_FW_BB    = sum(L['V'] for L in layers if L['role'] in _DIV_ROLES)
    V_divertor = f_div_area_fraction * V_FW_BB
    for L in layers:
        L['V_eff'] = (L['V'] * (1.0 - f_div_area_fraction)
                       if L['role'] in _DIV_ROLES else L['V'])

    # ── Densities and masses from per-layer material composition ────────────
    for L in layers:
        comp = L['composition']
        L['rho'] = sum(frac * BLANKET_MATERIAL_DENSITIES[mat] for mat, frac in comp.items())
        L['component_masses'] = {mat: L['V_eff'] * frac * BLANKET_MATERIAL_DENSITIES[mat]
                                  for mat, frac in comp.items()}
        L['M'] = sum(L['component_masses'].values())

    return {
        'feasible':    True,
        'layers':      layers,
        'V_total':     V_total,
        'V_divertor':  V_divertor,
        'delta_BB_ib': breeder['delta_ib'],
        'delta_BB_ob': breeder['delta_ob'],
        'delta_BB_local': delta_BB_local,
        'w_BB_local':  w_BB_local,
        'delta_BB_eff': float(np.sum(w_BB_local * delta_BB_local)),
        'stack_scale': breeder['stack_scale'],
    }


def f_V_CS(a: float, b: float, c: float, d: float, R0: float,
           Gap: float, Choice_Buck_Wedg: str, H_CS: float) -> float:
    """
    Volume of the full CS solenoid (annular right cylinder, all modules).

        V_CS_geom = π × H_CS × (R_CS_ext² − R_CS_int²)

    Parameters
    ----------
    a, b : float  Plasma minor radius and blanket+shield thickness [m].
    c    : float  TF inboard radial thickness c_TF [m].
    d    : float  CS winding-pack radial thickness [m].
    R0   : float  Major radius [m].
    Gap  : float  Radial TF bore → CS gap (Wedging only) [m].
    Choice_Buck_Wedg : str  'Wedging', 'Bucking', or 'Plug'.
    H_CS : float  CS total height [m], as resolved by f_H_CS, so that the
                  volume and the ampere-turns describe the same coil.

    Returns
    -------
    V_CS_geom : float  Total CS solenoid volume [m³].
    """
    _gap_eff = Gap if Choice_Buck_Wedg == 'Wedging' else 0.0
    R_CS_ext = R0 - a - b - c - _gap_eff
    R_CS_int = R_CS_ext - d
    return np.pi * H_CS * (R_CS_ext ** 2 - R_CS_int ** 2)


def f_coil_material_volumes(
    V_TF_one: float, N_TF: int,
    Steel_fraction_TF: float,
    f_sc_TF: float, f_cu_TF: float, f_He_TF: float, f_In_TF: float,
    V_CS_geom: float,
    Steel_fraction_CS: float,
    f_sc_CS: float, f_cu_CS: float, f_He_CS: float, f_In_CS: float,
    f_In_WP: float,
) -> tuple:
    """
    Material volumes for the TF system (total = V_TF_one × N_TF) and the CS.

    Decomposition:
        V_total = V_steel + V_cable
        V_cable = V_sc + V_cu + V_He + V_In            (wost fractions)
        V_In    = V_cable × (f_In_cable + f_In_WP)     (turn + winding-pack
                                                         insulation)

    Parameters
    ----------
    V_TF_one          : float  Volume of one TF coil [m³].
    N_TF              : int    Number of TF coils.
    Steel_fraction_TF : float  Steel fraction of the whole TF coil
                               (winding pack, nose and backplate) [-].
    f_sc_TF … f_In_TF : float  Wost material fractions for TF, f_In_TF being
                               the turn insulation f_In_cable.
    V_CS_geom         : float  Total CS solenoid volume [m³].
    Steel_fraction_CS : float  Steel fraction of CS winding pack [-].
    f_sc_CS … f_In_CS : float  Wost material fractions for CS.
    f_In_WP           : float  Winding-pack insulation and clearance fraction
                               of the wost, common to TF and CS [-].

    Returns
    -------
    (V_steel_TF, V_sc_TF, V_cu_TF, V_He_TF, V_In_TF,
     V_steel_CS, V_sc_CS, V_cu_CS, V_He_CS, V_In_CS)  all in [m³].
    """
    V_TF_total = V_TF_one * float(N_TF)
    cable_TF   = V_TF_total * (1.0 - Steel_fraction_TF)
    V_steel_TF = V_TF_total * Steel_fraction_TF
    V_sc_TF    = cable_TF * f_sc_TF
    V_cu_TF    = cable_TF * f_cu_TF
    V_He_TF    = cable_TF * f_He_TF
    V_In_TF    = cable_TF * (f_In_TF + f_In_WP)

    cable_CS   = V_CS_geom * (1.0 - Steel_fraction_CS)
    V_steel_CS = V_CS_geom * Steel_fraction_CS
    V_sc_CS    = cable_CS * f_sc_CS
    V_cu_CS    = cable_CS * f_cu_CS
    V_He_CS    = cable_CS * f_He_CS
    V_In_CS    = cable_CS * (f_In_CS + f_In_WP)

    return (V_steel_TF, V_sc_TF, V_cu_TF, V_He_TF, V_In_TF,
            V_steel_CS, V_sc_CS, V_cu_CS, V_He_CS, V_In_CS)


def f_coil_masses(
    V_steel_TF: float, V_sc_TF: float, V_cu_TF: float, V_In_TF: float,
    V_steel_CS: float, V_sc_CS: float, V_cu_CS: float, V_In_CS: float,
    Chosen_Steel_TF: str, Supra_choice: str,
    f_TF_steel_mass: float = 1.0,
    Chosen_Steel_CS: str = None,
    Supra_choice_CS: str = None,
) -> tuple:
    """
    Compute the mass of each material component for the TF and CS coil systems.

    Uses volumetric mass densities from COIL_MATERIAL_DENSITIES in
    D0FUS_parameterization.py.  Helium (void + pipe) is excluded from the
    mass budget as it is a coolant, not a structural material.

    Parameters
    ----------
    V_steel_TF, V_sc_TF, V_cu_TF, V_In_TF : float
        Total material volumes for the full TF system (all N_TF coils) [m³].
    V_steel_CS, V_sc_CS, V_cu_CS, V_In_CS : float
        Material volumes for the full CS solenoid [m³].
    Chosen_Steel_TF : str   TF steel grade ('316L', 'N50H', 'Manual').
    Supra_choice : str   SC type ('Nb3Sn', 'NbTi', 'REBCO', 'Manual').
    f_TF_steel_mass : float
        Multiplicative factor on M_steel_TF to account for geometry
        approximations, gravitational supports, and inter-coil structures [-].
    Chosen_Steel_CS : str or None
        Steel grade of the CS jacket. None: Chosen_Steel_TF.
    Supra_choice_CS : str or None
        SC type of the CS. None: Supra_choice.

    Returns
    -------
    (M_steel_TF, M_sc_TF, M_cu_TF, M_In_TF, M_total_TF,
     M_steel_CS, M_sc_CS, M_cu_CS, M_In_CS, M_total_CS)  all in [kg].
    """
    rho = material_rho(Chosen_Steel_TF, Supra_choice)
    rho_st  = rho['steel']
    rho_sc  = rho['SC']
    rho_cu  = rho['Cu']
    rho_ins = rho['insulation']

    M_steel_TF = V_steel_TF * rho_st * f_TF_steel_mass
    M_sc_TF    = V_sc_TF    * rho_sc
    M_cu_TF    = V_cu_TF    * rho_cu
    M_In_TF    = V_In_TF    * rho_ins
    M_total_TF = M_steel_TF + M_sc_TF + M_cu_TF + M_In_TF

    rho_st_CS  = (rho_st if Chosen_Steel_CS is None
                  else material_rho(Chosen_Steel_CS, Supra_choice)['steel'])
    rho_sc_CS  = (rho_sc if Supra_choice_CS is None
                  else material_rho(Chosen_Steel_TF, Supra_choice_CS)['SC'])
    M_steel_CS = V_steel_CS * rho_st_CS
    M_sc_CS    = V_sc_CS    * rho_sc_CS
    M_cu_CS    = V_cu_CS    * rho_cu
    M_In_CS    = V_In_CS    * rho_ins
    M_total_CS = M_steel_CS + M_sc_CS + M_cu_CS + M_In_CS

    return (M_steel_TF, M_sc_TF, M_cu_TF, M_In_TF, M_total_TF,
            M_steel_CS, M_sc_CS, M_cu_CS, M_In_CS, M_total_CS)


def f_TBR(delta_BZ, Blanket_choice: str, weights=None) -> float:
    """
    Tritium breeding ratio from a saturation-curve fit to the breeder-zone
    thickness.

        TBR(delta_BZ) = TBR_max * (1 - exp(-delta_BZ / delta_e))
        delta_e       = delta_BB_sat / ln(20)

    delta_e is set so that TBR reaches 95% of TBR_max at delta_BZ = delta_BB_sat.
    TBR_max and delta_BB_sat are taken from BLANKET_CONCEPTS[Blanket_choice].
    With the local thicknesses and area weights of f_radial_build_layers
    (delta_BB_local, w_BB_local), the TBR is the area-weighted mean of the
    local values. A thin inboard breeder then lowers the TBR even when the
    outboard breeder is thick.

    Parameters
    ----------
    delta_BZ       : float or ndarray  Breeder thickness [m].
    Blanket_choice : str               Concept key (see BLANKET_CONCEPTS).
    weights        : ndarray or None   Area weights of delta_BZ (sum 1).

    Returns
    -------
    TBR : float  Achieved tritium breeding ratio [-].
    """
    concept = material_blanket(Blanket_choice)
    delta_e = concept['delta_BB_sat'] / np.log(20.0)
    tbr = concept['TBR_max'] * (1.0 - np.exp(-np.maximum(delta_BZ, 0.0) / delta_e))
    return float(tbr) if weights is None else float(np.sum(weights * tbr))


def f_blanket_multiplication(M_blanket: float, delta_BZ, Blanket_choice: str,
                             weights=None) -> float:
    """
    Energy multiplication of a breeder of thickness delta_BZ.

        M(delta_BZ) = 1 + (M_blanket - 1) (1 - exp(-delta_BZ / delta_e))

    The exothermic reactions behind M (6Li(n,t), multiplier) occur in the
    breeder, so M follows the saturation curve of the TBR (same delta_e,
    f_TBR) and falls to 1 where the breeder vanishes. With local
    thicknesses and area weights, M is their area-weighted mean.

    Parameters
    ----------
    M_blanket      : float             Multiplication of a thick breeder [-].
    delta_BZ       : float or ndarray  Breeder thickness [m].
    Blanket_choice : str               Concept key (see BLANKET_CONCEPTS).
    weights        : ndarray or None   Area weights of delta_BZ (sum 1).

    Returns
    -------
    float : energy multiplication of the neutron power [-].
    """
    concept = material_blanket(Blanket_choice)
    delta_e = concept['delta_BB_sat'] / np.log(20.0)
    M = 1.0 + (M_blanket - 1.0) * (1.0 - np.exp(-np.maximum(delta_BZ, 0.0) / delta_e))
    return float(M) if weights is None else float(np.sum(weights * M))


def f_cable_length(
    N_TF: int, L_turn_TF: float, Bmax_TF: float, R_TF_in: float,
    I_cond_TF: float,
    N_sub_CS: int, L_turn_CS: float, B_CS: float, H_CS_NI: float,
    I_cond_CS: float,
) -> tuple:
    """
    Total cable conductor length for the TF and CS systems.

    TF — Ampere's law on toroidal path at the plasma face of the winding
    pack (R_TF_in = R0 − a − b − c_cover, f_TF_cover), consistent with the
    NI convention used throughout D0FUS (save_run_output, calculate_E_mag_TF):
        NI_total = Bmax_TF × 2π × R_TF_in / μ₀
        N_turns  = NI_total / (N_TF × I_cond_TF)
        L_cable  = N_TF × N_turns × L_turn_TF

    CS — solenoid law:
        NI_total = B_CS × H_CS / μ₀
        N_turns  = NI_total / (N_sub_CS × I_cond_CS)
        L_cable  = N_sub_CS × N_turns × L_turn_CS

    Parameters
    ----------
    N_TF       : int    Number of TF coils.
    L_turn_TF  : float  Princeton-D outer contour arc length [m].
    Bmax_TF    : float  Peak field on TF conductor [T].
    R_TF_in    : float  Winding-pack plasma face, where Bmax_TF sits,
                        R0 − a − b − c_cover [m].
                        This is the radius used for Ampere's law throughout
                        D0FUS (consistent with N_turns displayed in output).
    I_cond_TF  : float  Operating current per TF conductor [A].
    N_sub_CS   : int    Number of CS modules.
    L_turn_CS  : float  Mean CS turn perimeter = π × (R_ext + R_int) [m].
    B_CS       : float  CS peak field [T].
    H_CS_NI    : float  CS total height used for the solenoid Ampere law [m].
                        Pass the H_CS resolved by f_H_CS, the same value that
                        feeds the stored energy, the volume and the stresses.
    I_cond_CS  : float  Operating current per CS conductor [A].

    Returns
    -------
    (L_cable_TF, L_cable_CS, Nturns_TF, Nturns_CS)
        Lengths in [m], turns in turns/coil or turns/module.
    """
    if I_cond_TF > 0 and N_TF > 0:
        NI_TF      = Bmax_TF * 2.0 * np.pi * R_TF_in / μ0
        Nturns_TF  = NI_TF / (float(N_TF) * I_cond_TF)
        L_cable_TF = float(N_TF) * Nturns_TF * L_turn_TF
    else:
        Nturns_TF  = np.nan
        L_cable_TF = np.nan

    _N_sub = max(int(N_sub_CS), 1)
    if (np.isfinite(B_CS) and B_CS > 0 and I_cond_CS > 0
            and np.isfinite(H_CS_NI) and H_CS_NI > 0):
        NI_CS      = B_CS * H_CS_NI / μ0
        Nturns_CS  = NI_CS / (_N_sub * I_cond_CS)
        L_cable_CS = _N_sub * Nturns_CS * L_turn_CS
    else:
        Nturns_CS  = np.nan
        L_cable_CS = np.nan

    return L_cable_TF, L_cable_CS, Nturns_TF, Nturns_CS


def f_cable_strands(
    V_sc_TF: float, L_cable_TF: float,
    V_sc_CS: float, L_cable_CS: float,
    Supra_choice: str,
    Supra_choice_CS: str = None,
) -> tuple:
    """
    SC and Cu strand (or tape) counts per cable, and total strand lengths.

    Uses the same convention as D0FUS's CICC cross-section plot
    (build_conductor_from_run / plot_CICC_cross_section, Cu_nonCu = 0):
    each strand is counted as either pure SC or pure Cu based on the
    volume fraction it carries.  This gives n_sc ≠ n_cu because
    V_sc ≠ V_cu (f_sc ≠ f_cu).

        n_sc = (V_sc / L_cable) / A_strand_full
        n_cu = (V_cu / L_cable) / A_strand_full

    where A_strand_full is the full cross-section of one strand/tape.

    Reference cross-sections (from D0FUS Jc functions):
        REBCO : full tape  12 mm × 100 µm = 1.2×10⁻⁶ m².
        Nb3Sn : strand diameter 0.82 mm  (Mitchell 2012) → 5.28×10⁻⁷ m².
        NbTi  : strand diameter 0.81 mm  (Sborchia 2011) → 5.15×10⁻⁷ m².

    Parameters
    ----------
    V_sc_TF    : float  SC material volume for all TF coils [m³].
    L_cable_TF : float  Total TF cable conductor length [m].
    V_sc_CS    : float  SC material volume for full CS solenoid [m³].
    L_cable_CS : float  Total CS cable conductor length [m].
    Supra_choice : str  SC type ('Nb3Sn', 'NbTi', 'REBCO', 'Manual').
    Supra_choice_CS : str or None  SC type of the CS. None: Supra_choice.

    Returns
    -------
    (n_sc_TF, n_sc_CS, L_sc_strand_TF, L_sc_strand_CS)
        n in SC strands/tapes per cable cross-section [-].
        L in total SC strand length [m].
    """
    def _strand_area(sc):
        if 'REBCO' in sc:
            return 12e-3 * 100e-6              # full tape 12 mm × 100 µm [m²]
        if sc == 'NbTi':
            return np.pi * (0.81e-3 / 2.0) ** 2   # 0.81 mm strand [m²]
        return np.pi * (0.82e-3 / 2.0) ** 2       # 0.82 mm strand (Nb3Sn/Manual)

    def _compute(V_sc, L_cable, A_strand):
        if not (np.isfinite(V_sc) and np.isfinite(L_cable)
                and L_cable > 0 and A_strand > 0):
            return np.nan, np.nan
        n_sc = (V_sc / L_cable) / A_strand
        return n_sc, L_cable * n_sc

    n_sc_TF, L_sc_TF = _compute(V_sc_TF, L_cable_TF, _strand_area(Supra_choice))
    n_sc_CS, L_sc_CS = _compute(V_sc_CS, L_cable_CS,
                                _strand_area(Supra_choice_CS or Supra_choice))

    return n_sc_TF, n_sc_CS, L_sc_TF, L_sc_CS


#%% CS Benchmark

if __name__ == "__main__":
    # CS coil benchmark table: D0FUS vs published references
    import D0FUS_BIB.D0FUS_figures as figs
    figs.plot_CS_benchmark_table(cfg=cfg)

#%% CS plot

if __name__ == "__main__":
    # CS winding-pack thickness and B_CS vs volt-second — Academic/refined/CIRCE
    # No explicit parameters: uses plot_CS_thickness_vs_flux defaults
    # (Sarasola 2020: a=3, b=1.2, c=2, R0=9, σ_CS=600 MPa, J=85 MA/m²)
    import D0FUS_BIB.D0FUS_figures as figs
    figs.plot_CS_thickness_vs_flux(cfg=cfg)

#%% Note:
# CIRCE TF double cylindre en wedging ? multi cylindre for grading ?
# Nécessite la résolution de R_int et R_sep en même temps
# Permettrait aussi de mettre la répartition en tension en rapport de surface
#%% Print

# print("D0FUS_radial_build_functions loaded")
