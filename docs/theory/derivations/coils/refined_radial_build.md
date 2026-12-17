(app:refined_model)=

# Refined radial build model

:::{admonition} Source
:class: thesis-source

Adapted from T. Auclair, PhD thesis, Aix-Marseille Université (2026), Appendix C.17. The thesis describes D0FUS v2.7.0. Where the code has changed since, the {doc}`API reference </api/index>`, generated from the current sources, is authoritative.
:::


This section gives the complete Refined radial build model summarised in Section {ref}`Refined model <ssec:chap1_refined>`. The notation is that of Section {ref}`Radial build definition and geometry <ssec:chap1_radial_build>`, and the sizing criteria are those of {ref}`Models <chap:d0fus>`.

The Refined model provides more realistic thickness predictions at the cost of moderately increased complexity. It draws on classical analytical treatments of stress distributions in fusion magnets {footcite:p}`thome1982mhd,wilson1983superconducting,burkhard1975magnetic,gray1977electromechanical,johnson1977stress,swanson2022validation,boudes2025circe` and on their integration into system codes {footcite:p}`morris2015implications,morris2021preparing,reux2018demo,duchateau2014conceptual,giannini2023magnet`. Two key changes are introduced with respect to the Academic model of Section {ref}`Academic model <ssec:chap1_academic>`: thin-cylinder stress theory is replaced by thick-cylinder (Lamé-Clapeyron {footcite:p}`LameClapeyron1833`) theory, and the idealised pure-conductor layer is replaced by a composite winding pack in which the steel jacket of the conductor coexists with the cable in every cross-section. Both the TF and CS coils are modelled as cable-in-conduit conductors (CICC). In reality the TF coil can also be composed of radial plates in which the cables are embedded, but the sizing of the different thicknesses would not change. The notation is that of Section {ref}`Radial build definition and geometry <ssec:chap1_radial_build>`.

## TF winding pack

Three dimensionless fractions characterise the composite winding pack. They are summarised in {numref}`Table %s <tab:fractions_TF>`.

:::{table} Geometric and load-distribution fractions used throughout the Refined model.
:name: tab:fractions_TF
:align: center

| **Symbol**          | **Definition**                                                             |
|:--------------------|:---------------------------------------------------------------------------|
| $f_c$               | Cable (non-steel) fraction of the WP cross-section: $S_C / (S_C + S_S)$    |
| $f_u$               | Useful steel fraction for the radial stress: $S_U / S_R$                   |
| $f_{z,\mathrm{WP}}$ | Share of the vertical tension carried by the WP: $F_{z,\mathrm{WP}} / F_z$ |
:::

The cable fraction $f_c = S_C/(S_C + S_S)$ compares the non-steel conductor surface $S_C$ (superconductor, copper, helium, insulation, the surface on which $J^\mathrm{wost}$ is defined) to the steel jacket surface $S_S$ in a given CICC ({numref}`Fig. %s <fig:wpmodelcicc_eclate>`). When the whole cross-section is filled with identical CICC, $f_c$ does not depend on the radial position and is sized to handle the worst loading case. The radially varying case (grading) is treated in {ref}`Radially graded conductor fraction <appendix_grading>`.

:::{figure} /figures/thesis/WP_model_CICC_eclate.png
:name: fig:wpmodelcicc_eclate
:width: 65%
:align: center

CICC illustration and surface definition: in red the non-steel cross-section on which $J^\mathrm{wost}$ is defined ($S_C$), and in blue the steel jacket sized for mechanical purposes ($S_S$).
:::

The tension-sharing fraction $f_{z,\mathrm{WP}} = F_{z,\mathrm{WP}}/F_z$ ranges from 1 (all the tension held by the winding pack) to 0 (all the tension held by the nose). It affects the distribution of steel between the winding pack and the nose but has little impact on the total inboard leg thickness, as shown in {ref}`Sensitivity to the WP/nose tension partition <app:omega_sensitivity>`. It would have been possible to determine it self-consistently by comparing the steel surfaces of the two components and iterating until convergence, but the weak sensitivity of the final result does not justify such an additional convergence loop. In wedging the code sets $f_{z,\mathrm{WP}} = 1/2$, consistent with the ITER design {footcite:p}`federici2026iter`. In bucking it is logically set to $f_{z,\mathrm{WP}} = 1$ since there is no nose.

The useful steel fraction $f_u = S_U/S_R$ compares the steel surface $S_U$ that actually withstands the loads in the $r$ direction to the total cylindrical surface $S_R$ formed by the coils ({numref}`Fig. %s <fig:surfacedilution>`). Considering that the cable in the CICC cannot support any load (which is true for low-temperature superconductors, namely Nb$_3$Sn and NbTi, but more debatable for high-temperature superconductors, namely REBCO {footcite:p}`Godeke2006_Nb3Sn_review,Zhou2023_REBCO_mech,scanlan1980mechanical,barth2015electro`), the cables are mechanically equivalent to holes in the winding pack, leading to a radial stress concentration factor.

:::{figure} /figures/thesis/fig_surfacedilution_composite.png
:name: fig:surfacedilution
:width: 95%
:align: center

Cylinder with drilled hole approximation of the coil (a and b) and definition of the surfaces $S_R$ and $S_U$ used in the stress calculations (c and d). (a) Vault created by the coils; (b) Cylindrical approximation of the coils; (c) Complete cylindrical surface $S_R$; (d) Useful cylindrical surface $S_U$.
:::

Following the field generation criterion of Eq. {eq}`eq:B_thin_acad` but without the thin-cylinder approximation ({ref}`Thick-cylinder field and smeared radial stress in the TF winding pack <app:B_thick>`), Ampère’s law on a thick cylinder gives $B_\mathrm{max} = (\mu_0 f_c J^\mathrm{wost}/2)\,[R_\mathrm{TF}^\mathrm{ext} - (R_\mathrm{TF}^\mathrm{sep})^2/R_\mathrm{TF}^\mathrm{ext}]$, hence

$$
f_c = \frac{2\, B_\mathrm{max}}{\mu_0\, J^\mathrm{wost}}\,\frac{R_\mathrm{TF}^\mathrm{ext}}{(R_\mathrm{TF}^\mathrm{ext})^2 - (R_\mathrm{TF}^\mathrm{sep})^2}
$$ (eq:fc)

For a uniform $f_c$ this fixes the relation between $f_c$ and $R_\mathrm{TF}^\mathrm{sep}$.

Parametrising the CICC steel jacket by an asymmetry parameter $n = \delta_{S_1}/\delta_{S_2}$ (ratio of radial to toroidal jacket thicknesses, {ref}`Determination of f_(u)(f_(c);n) <app:gamma>`, {numref}`Fig. %s <fig:surfacedilutionconductor>`), one obtains

$$
f_u(f_c,\,n) = \frac{2\pi + 4\,f_c\,(n-1) - \sqrt{\bigl[2\pi + 4\,f_c\,(n-1)\bigr]^2 - 4\pi(\pi - 4\,f_c)}}{2\pi}
$$ (eq:fu)

The asymmetry parameter ranges from $n = 1$ (a square jacket with equal thickness in both directions, the standard round-in-square CICC geometry and the D0FUS default) down to $n = 0$ (no steel in the radial direction, maximising $f_u$ for a given $f_c$ but geometrically unrealistic). The default $n = 1$ yields the lowest $f_u$ for a given $f_c$, hence the most conservative (thickest) coil predictions. Intermediate values, achievable by elongating the jacket toroidally, are an optimisation lever exploited in Chapter 3 of the thesis. The resulting $f_u(f_c)$ relation is plotted in {numref}`Fig. %s <fig:fu_vs_fc>` for several values of $n$.

The asymmetry parameter is set for each coil by `n_shape_TF` and `n_shape_CS` (default 1). It enters the useful steel fraction through `gamma_func` of `D0FUS_radial_build_functions.py`, in the Refined and CIRCE sizings of the TF winding pack and of the CS. The Academic model does not use it. The code does not bound the input, and the expressions hold for $0 \leq n \leq 1$. The convention adopted is $n \geq 1/2$ for cable-in-conduit or round conductors, in the TF and in the CS. The limit $n = 0$ is accepted for plate windings, such as the SPARC TF coil {footcite:p}`hartwig2023sparc`, which is not a cable-in-conduit conductor.

:::{figure} /figures/thesis/Surface_dilution_conductor.png
:name: fig:surfacedilutionconductor
:width: 75%
:align: center

Conductor with parametrisation of its characteristic lengths in a generic, $n = 0$ and finally $n = 1$ cases.
:::

:::{figure} /figures/thesis/fu_vs_fc.png
:name: fig:fu_vs_fc
:width: 65%
:align: center

Useful steel fraction $f_u(f_c)$ for different values of the asymmetry parameter $n$, from Eq. {eq}`eq:fu`.
:::

The radial stress in the steel at the WP bore is the smeared magnetic load concentrated on the useful steel surface fraction $f_u$. Departing from the thin-cylinder limit, the distributed Lorentz body force is integrated through the thick cylinder from the outer surface inward (with $B(R)$ from {ref}`Thick-cylinder field and smeared radial stress in the TF winding pack <app:B_thick>`), which gives

$$
\begin{aligned}
\sigma_r &= -\frac{f_\mathrm{L}(R_\mathrm{TF}^\mathrm{ext}, R_\mathrm{TF}^\mathrm{sep})}{f_u}\,P_\mathrm{TF}, \qquad f_\mathrm{L} = \frac{4\,(R_\mathrm{TF}^\mathrm{ext})^2\,(R_\mathrm{TF}^\mathrm{ext} + 2 R_\mathrm{TF}^\mathrm{sep})}{3\,R_\mathrm{TF}^\mathrm{sep}\,(R_\mathrm{TF}^\mathrm{ext} + R_\mathrm{TF}^\mathrm{sep})^2} \\[6pt]
	\sigma_z &= \frac{f_{z,\mathrm{WP}}}{(1 - f_c)}\,\frac{B_\mathrm{max}^2\,(R_\mathrm{TF}^\mathrm{ext})^2}{\bigl[(R_\mathrm{TF}^\mathrm{ext})^2 - (R_\mathrm{TF}^\mathrm{sep})^2\bigr]\,2\mu_0}\,\ln\frac{R_0 + a + \Delta_B + \Delta_\mathrm{ext}}{R_0 - a - \Delta_B}
\end{aligned}
$$ (eq:sigma_r_refined)

with $P_\mathrm{TF}$ the magnetic pressure of Eq. {eq}`eq:P_TF`. The geometric factor $f_\mathrm{L}$ accounts for the thick-cylinder accumulation of the distributed Lorentz body force: it tends to unity in the thin-shell limit, where the magnetic pressure $P_\mathrm{TF}$ is recovered (the Academic surface-pressure result), and grows monotonically as the winding pack thickens, reaching $\approx 1.3$ for a moderate inner leg and $\approx 2$ for the thickest high-field coils. The vertical stress $\sigma_z$ distributes the tension over the steel area $(1 - f_c)\, S_\mathrm{tot}$ in the plane perpendicular to $z$.

The $2\mu_0$ denominator carries the default inboard share of one half of the total vertical force. A different share set in the deck (`coef_inboard_tension`) replaces this one half in the winding pack and in the nose alike, and a clamping force (`F_CClamp`) is first subtracted from the total vertical force.

For completeness, departing from the thin-cylinder limit, Lamé-Clapeyron theory gives the winding-pack hoop stress ({ref}`Determination of f_(u)′(f_(u);n) <Appendix_little_demo>`)

$$
\sigma_\theta = \frac{2\, P_\mathrm{TF}\, (R_\mathrm{TF}^\mathrm{ext})^2}{(R_\mathrm{TF}^\mathrm{ext})^2 - (R_\mathrm{TF}^\mathrm{sep})^2}\,\frac{1 - f_u + n\, f_u}{n\, f_u}
$$ (eq:sigma_theta_WP_refined)

the factor $(1 - f_u + n\, f_u)/(n\, f_u)$ accounting for the useful steel surface in the $\theta$ direction. This expression is reported for completeness. As detailed below, $\sigma_\theta$ is not retained in the winding pack sizing.

In both configurations (wedging and bucking), the hoop stress $\sigma_\theta$ in the winding pack is neglected: it is assumed to be predominantly recovered by the nose. In reality $\sigma_\theta$ does contribute to the winding pack stress (in ITER about 30 % of the vault effect is estimated to be taken by the WP {footcite:p}`wilson1983superconducting`), but as quantified in {ref}`Non-wedged winding-pack hypothesis <app:wedg_approx>` with the multi-layer thick-cylinder solver CIRCE {footcite:p}`boudes2025circe`, this mainly affects the steel distribution between the nose and the winding pack, not the total coil thickness. With $\sigma_\theta \approx 0$ in the winding pack, and noting that $\sigma_r < 0$ (compression) while $\sigma_z > 0$ (tension), the Tresca criterion (Eq. {eq}`eq:Tresca`) reduces to

$$
|\sigma_r| + \sigma_z \;\leq\; \sigma_\mathrm{lim}
$$ (eq:Tresca_WP_simplified)

which holds for both mechanical architectures. Setting this to its limit and solving for $R_\mathrm{TF}^\mathrm{sep}$ yields an implicit equation, since $f_c$ depends on $R_\mathrm{TF}^\mathrm{sep}$ (Eq. {eq}`eq:fc`), $f_u$ on $f_c$ (Eq. {eq}`eq:fu`), and $f_\mathrm{L}$ on $R_\mathrm{TF}^\mathrm{sep}$ (Eq. {eq}`eq:sigma_r_refined`). The solution is found numerically by iterating inward from $R_\mathrm{TF}^\mathrm{ext}$. The conductor fraction $f_c$ has so far been taken uniform across the winding pack. A radially graded variant, which redistributes the steel to saturate the Tresca criterion at every radius and reduce the total thickness, is derived in {ref}`Radially graded conductor fraction <appendix_grading>` and its impact on the radial build assessed in Chapter 3 of the thesis.

A backplate cover of thickness $c_\mathrm{BP} = 7$ cm sits on the plasma side of the winding pack, for reinforcement and high-voltage impregnation (see {numref}`Fig. %s <fig:ITER>`), following the ITER design {footcite:p}`sborchia2008design`. This thickness is relatively consistent across the designs studied, ranging from 5 to 10 cm. The cover is present in the three mechanical configurations, and $B_\mathrm{max}$ is taken on the winding-pack face behind it, at $R_0 - a - \Delta_B - c_\mathrm{BP}$. The winding-pack and nose expressions of this page therefore apply with $\Delta_B + c_\mathrm{BP}$ in place of $\Delta_B$, and the inboard leg thickness is $\Delta_\mathrm{TF} = c_\mathrm{BP} + \Delta_\mathrm{WP} + \Delta_\mathrm{nose}$ in wedging and $\Delta_\mathrm{TF} = c_\mathrm{BP} + \Delta_\mathrm{WP}$ in bucking and plug.

:::{figure} /figures/thesis/ITER_TF.png
:name: fig:ITER
:width: 60%
:align: center

ITER TF coil cross-section, showing the winding pack, the steel case and the outer cover, taken from {footcite:p}`sborchia2008design`.
:::

## TF coil nose (wedging only)

In the wedging configuration (the only one where a steel nose is considered), the centering force is conserved but applied on a smaller radius, so that the effective pressure at $R_\mathrm{TF}^\mathrm{sep}$ is

$$
P'_\mathrm{TF} = P_\mathrm{TF}\,\frac{R_\mathrm{TF}^\mathrm{ext}}{R_\mathrm{TF}^\mathrm{sep}} = \frac{B_\mathrm{max}^2}{2\mu_0}\,\frac{R_0 - a - \Delta_B}{R_\mathrm{TF}^\mathrm{sep}}
$$

The nose is in azimuthal compression ($\sigma_\theta < 0$) and vertical tension ($\sigma_z > 0$), carrying the share $1 - f_{z,\mathrm{WP}}$ of the vertical force of Eq. {eq}`eq:sigma_r_refined`, so the Tresca criterion reads $\sigma_\mathrm{Tresca} = \sigma_z - \sigma_\theta \leq \sigma_\mathrm{lim}$, with

$$
\sigma_\theta = -\frac{2\, P'_\mathrm{TF}\,(R_\mathrm{TF}^\mathrm{sep})^2}{(R_\mathrm{TF}^\mathrm{sep})^2 - (R_\mathrm{TF}^\mathrm{int})^2}, \qquad
	\sigma_z = (1 - f_{z,\mathrm{WP}})\,\frac{B_\mathrm{max}^2\,(R_\mathrm{TF}^\mathrm{ext})^2}{\bigl[(R_\mathrm{TF}^\mathrm{sep})^2 - (R_\mathrm{TF}^\mathrm{int})^2\bigr]\,2\mu_0}\,\ln\frac{R_0 + a + \Delta_B + \Delta_\mathrm{ext}}{R_0 - a - \Delta_B}
$$

Setting $\sigma_\mathrm{Tresca} = \sigma_\mathrm{lim}$ leads to the nose inner radius

$$
R_\mathrm{TF}^\mathrm{int} = \sqrt{(R_\mathrm{TF}^\mathrm{sep})^2 - \frac{1}{\sigma_\mathrm{lim}}\left[2\,P'_\mathrm{TF}\,(R_\mathrm{TF}^\mathrm{sep})^2 + (1 - f_{z,\mathrm{WP}})\,\frac{B_\mathrm{max}^2\,(R_\mathrm{TF}^\mathrm{ext})^2}{2\mu_0}\,\ln\frac{R_0 + a + \Delta_B + \Delta_\mathrm{ext}}{R_0 - a - \Delta_B}\right]}
$$ (eq:nose)

The vertical force is evaluated at the winding-pack face, where $B_\mathrm{max} R_\mathrm{TF}^\mathrm{ext} = B_0 R_0$, as in `Nose_refined` since release 3.0.0. The thesis, which describes release 2.7.0, evaluated it at $R_\mathrm{TF}^\mathrm{sep}$, which gives a thinner nose.

## CS winding pack

The CS winding pack is modelled analogously to the TF coil winding pack, using the same fractions $f_c$ and $f_u$ introduced above ({numref}`Table %s <tab:fractions_TF>`). Since no CS nose is considered in this model, the parameter $f_{z,\mathrm{WP}}$ is not used.

The CS must deliver to the plasma the flux $\Psi_\mathrm{CS} = \Psi_\mathrm{Init} + \Psi_\mathrm{Ramp\text{-}Up} + \Psi_\mathrm{plateau} - \Psi_\mathrm{PF}$ from the balance of Eq. {eq}`eq:CS_flux_balance`, and the hardware capacity it is sized for is $\Psi_\mathrm{CS}^\mathrm{cap} = \Psi_\mathrm{CS}/f_\mathrm{swing}^\mathrm{usable}$, with the usable-swing fraction $f_\mathrm{swing}^\mathrm{usable} = 0.75$ of Section {ref}`Academic model <ssec:chap1_academic>`. Combining this capacity with the full-swing flux expression and Ampère’s theorem for the composite solenoid gives

$$
\Psi_\mathrm{CS}^\mathrm{cap} = \frac{2\pi B_\mathrm{CS}}{3}\,\Bigl[(R_\mathrm{CS}^\mathrm{ext})^2 + R_\mathrm{CS}^\mathrm{ext}\, R_\mathrm{CS}^\mathrm{int} + (R_\mathrm{CS}^\mathrm{int})^2\Bigr], \qquad B_\mathrm{CS} = \mu_0\, f_c\, J^\mathrm{wost,CS}\, (R_\mathrm{CS}^\mathrm{ext} - R_\mathrm{CS}^\mathrm{int})
$$ (eq:Psi_CS)

the second relation being Ampère’s law for the composite solenoid. The only unknown is $R_\mathrm{CS}^\mathrm{int}$, but a thicker winding pack delivers more flux while the field $B_\mathrm{CS}$ that the conductor can sustain decreases with the operating field through $J^\mathrm{wost,CS}(B_\mathrm{CS})$, so a self-consistent iteration on $B_\mathrm{CS}$ is required, initialised by $B_\mathrm{CS} \approx \Psi_\mathrm{CS}^\mathrm{cap}/(\pi (R_\mathrm{CS}^\mathrm{ext})^2)$.

Unlike the Academic model, the Refined model accounts for the axial compressive stress induced by the radial component of the fringe field at the CS ends. In a finite-length solenoid, $\nabla \cdot \vec{B} = 0$ implies a non-zero $B_r$ near the coil extremities, and the resulting $J_\theta\, B_r$ force pushes the winding pack toward the midplane. Integrating from the free end ($z = h$, $\sigma_z = 0$) to the midplane ($z = 0$) yields (derivation in {ref}`Axial stress at the CS midplane <app:sigma_z_CS>`)

$$
\sigma_z^\mathrm{smear} = -\frac{\mu_0\, J_\mathrm{smear}^2\, h\, R_\mathrm{CS}^\mathrm{int}}{2}\,\bigl[\mathcal{L}(h) - \mathcal{L}(2h)\bigr]
$$ (eq:sigma_z_CS_smear)

with $J_\mathrm{smear} = f_c\, J^\mathrm{wost,CS}$ the homogenised current density, $h = H_\mathrm{CS}/2$ the CS half-height ($H_\mathrm{CS}$ is by default the inside height of the TF winding pack, as in PROCESS and in Duchateau et al. {footcite:p}`duchateau2014conceptual`), and

$$
\mathcal{L}(\zeta) = \ln\!\frac{R_\mathrm{CS}^\mathrm{ext} + \sqrt{(R_\mathrm{CS}^\mathrm{ext})^2 + \zeta^2}}{R_\mathrm{CS}^\mathrm{int} + \sqrt{(R_\mathrm{CS}^\mathrm{int})^2 + \zeta^2}}
$$ (eq:L_function)

a decreasing function of $\zeta$, so the bracketed term is positive and the stress compressive. The peak steel stress is $\sigma_z^\mathrm{steel} = \sigma_z^\mathrm{smear}/f_u$. This stress is compressive and typically one order of magnitude smaller than the hoop stress. It is computed using the CS current at the most critical instant identified in Section {ref}`Academic model <ssec:chap1_academic>`: in the wedging configuration and in light bucking this corresponds to $I_\mathrm{CS} = I_\mathrm{CS,max}$, while in strong bucking ($I_\mathrm{CS} = 0$) it vanishes. A real modular CS, whose modules carry different and sometimes reversed currents, gives a more complex distribution. The monolithic-solenoid approximation nonetheless provides a reasonable first estimate of the relevant magnitudes.

In the wedging configuration, the most critical hoop stress occurs at the bore $R_\mathrm{CS}^\mathrm{int}$ (where $\sigma_r = 0$). The CICC is oriented in the $\theta$ direction, so the useful steel surface factor is $f_c$ (rather than $f_u$). The Lorentz body force $J_\mathrm{smear} B(r)$ loads the whole winding, the field falling linearly from $B_\mathrm{CS}$ at the bore to zero at $R_\mathrm{CS}^\mathrm{ext}$ (Eq. {eq}`eq:Psi_CS`). For an isotropic elastic winding in plane stress with free surfaces, the hoop stress at the bore follows Eq. 4.10 of Wilson {footcite:p}`wilson1983superconducting`,

$$
\sigma_\theta^\mathrm{max} = \frac{1}{(1 - f_c)}\,\frac{J_\mathrm{smear} B_\mathrm{CS} R_\mathrm{CS}^\mathrm{int}}{\varrho - 1}\left[\frac{(2+\nu)\,\varrho}{3(\varrho+1)}\left(2\varrho^2 + \varrho + 1 - \frac{(1+2\nu)(\varrho+1)}{2+\nu}\right) - \frac{3+\nu}{8}\left(2\varrho^2 + 1 - \frac{1+3\nu}{3+\nu}\right)\right]
$$ (eq:sigma_theta_CS_wedg_refined)

with $\varrho = R_\mathrm{CS}^\mathrm{ext}/R_\mathrm{CS}^\mathrm{int}$ and $\nu$ the Poisson's ratio (`nu_Steel`). It equals the single-layer solution of CIRCE and tends to $P_\mathrm{CS} R_\mathrm{CS}^\mathrm{int}/\Delta_\mathrm{CS}$ in the thin-shell limit, with $P_\mathrm{CS} = B_\mathrm{CS}^2/(2\mu_0)$. Applying $P_\mathrm{CS}$ instead as an internal pressure on a Lamé cylinder, as releases up to 3.3.4 did, puts the whole load at the bore and gives a stress 12 to 18 % lower for $\varrho = 1.3$ to $1.6$. For the ITER solenoid at initial magnetisation (40 kA, 13.1 T), Eq. {eq}`eq:sigma_theta_CS_wedg_refined` gives a smeared bore stress of about 200 MPa, as the ITER finite-element analysis (200 to 210 MPa), where the internal pressure gives 163 MPa {footcite:p}`reiersen2013ddd`.

Since $|\sigma_z^\mathrm{steel}| \ll |\sigma_\theta^\mathrm{max}|$, the Tresca criterion is dominated by the hoop stress. Setting $|\sigma_\theta^\mathrm{max} - \sigma_z^\mathrm{steel}| = \sigma_\mathrm{lim}$ gives an implicit equation in $R_\mathrm{CS}^\mathrm{int}$, solved numerically.

**Fatigue.** In pulsed operation the hoop stress of the CS cycles at every pulse, between its value at $I_\mathrm{CS} = \pm I_\mathrm{CS,max}$ and its value at $I_\mathrm{CS} = 0$. The CS is therefore also checked against fatigue crack growth in the steel jacket of its conductor, and thickened when the jacket would not survive the stress cycles of the plant life. The check is common to the three CS models and is described in Section {ref}`CS fatigue <sec:CS_fatigue>` below.

In the bucking configuration, as established in Section {ref}`Academic model <ssec:chap1_academic>`, the regime expected for tokamak designs is strong bucking, where the critical instant is $I_\mathrm{CS} = 0$ and only the TF pressure acts on the CS, transported by cylindrical force balance to its outer surface,

$$
P''_\mathrm{TF} = \frac{B_\mathrm{max}^2}{2\mu_0}\,\frac{R_0 - a - \Delta_B}{R_\mathrm{CS}^\mathrm{ext}}
$$ (eq:Ppp_TF)

The hoop stress is then

$$
|\sigma_\theta^\mathrm{max}| = \frac{1}{(1 - f_c)}\,\frac{2\, P''_\mathrm{TF}\,(R_\mathrm{CS}^\mathrm{ext})^2}{(R_\mathrm{CS}^\mathrm{ext})^2 - (R_\mathrm{CS}^\mathrm{int})^2}
$$ (eq:sigma_theta_CS_buck)

Since the CS current vanishes at the dimensioning instant, the axial stress is zero and the Tresca criterion reduces to $|\sigma_\theta^\mathrm{max}| \leq \sigma_\mathrm{lim}$, solved numerically for $R_\mathrm{CS}^\mathrm{int}$. The light bucking branch (where the axial stress is retained, giving $|\sigma_\theta^\mathrm{max} - \sigma_z^\mathrm{steel}| \leq \sigma_\mathrm{lim}$) is implemented for completeness through a $\max(\cdot)$ comparison but is almost never selected in tokamak designs.

In the plug configuration, when the TF pressure dominates over the CS own pressure (the usual case, Section {ref}`Academic model <ssec:chap1_academic>`), the critical instant is $I_\mathrm{CS} = 0$ and the CS simply transmits the radial pressure to the plug. The dominant stress is the radial compression $\sigma_r = P''_\mathrm{TF}/f_u$, and the sizing equation is solved numerically as in the previous configurations. In the rare opposite case, the bucking model applies. To first order the plug relaxes the CS mechanical constraint to $P''_\mathrm{TF} < \sigma_\mathrm{lim}$, easily satisfied at all realistic field levels, so the CS sizing is then governed essentially by the flux requirement. This is the key structural advantage of the plug at high field, confirmed by the COMSOL study of Section {ref}`Academic model <ssec:chap1_academic>` ({numref}`Fig. %s <fig:comsolplug>`).

The thickness $\Delta_\mathrm{CS} = R_\mathrm{CS}^\mathrm{ext} - R_\mathrm{CS}^\mathrm{int}$ is obtained by the same inward root-finding on the winding-pack thickness as for the TF coil, and converges in a handful of iterations for all realistic design points.

(sec:CS_fatigue)=

## CS fatigue

In pulsed operation the CS current rises to $+I_\mathrm{CS,max}$, swings through zero to $-I_\mathrm{CS,max}$ and returns to zero at every pulse. The hoop stress, quadratic in the current, thus goes through two cycles per pulse, as identified for the ITER CS conduit {footcite:p}`reiersen2013ddd`. These cycles grow the flaws left in the conductor jacket, mostly at its welds. Following the ITER magnet structural design criteria {footcite:p}`jong2007iter`, as applied to the EU-DEMO CS {footcite:p}`sarasola2020progress`, D0FUS checks that the jacket survives the stress cycles of the plant life with a safety factor, and thickens the CS when it does not. The check is the same in the Academic, Refined and CIRCE models, and the static Tresca criterion with the allowable $\sigma_\mathrm{lim}/SF_\mathrm{CS}$ is kept unchanged. Release 2.7.0, described in the thesis, and the releases that followed up to 3.3.4 divided the steel allowable by a fixed fatigue knockdown factor of 2 in wedging and light bucking instead.

**Stress cycle.** The crack plane is normal to the hoop direction and lies at the CS bore, where the hoop stress peaks. Let $\sigma_\theta^\mathrm{max}$ and $\sigma_\theta^\mathrm{min}$ be the signed hoop stresses of the steel at the bore at $I_\mathrm{CS} = \pm I_\mathrm{CS,max}$ and at $I_\mathrm{CS} = 0$, the TF back-pressure included, as given by the CS model in use. The local stress at the crack adds the weld residual stress $\sigma_\mathrm{res}$, and only the tensile part of the cycle opens the crack {footcite:p}`elber1971significance`,

$$
\sigma_\mathrm{hi} = \sigma_\mathrm{res} + \sigma_\theta^\mathrm{max}, \qquad \sigma_\mathrm{lo} = \max\left(\sigma_\mathrm{res} + \sigma_\theta^\mathrm{min},\, 0\right), \qquad \Delta\sigma = \sigma_\mathrm{hi} - \sigma_\mathrm{lo}, \qquad R = \frac{\sigma_\mathrm{lo}}{\sigma_\mathrm{hi}}
$$ (eq:CS_fatigue_cycle)

A crack closed over the whole cycle ($\sigma_\mathrm{hi} \leq 0$) does not grow, and its life is infinite. In wedging, $\sigma_\theta^\mathrm{min} = 0$ and $\sigma_\theta^\mathrm{max}$ is the hoop stress of Eq. {eq}`eq:sigma_theta_CS_wedg_refined`. In bucking, $\sigma_\theta^\mathrm{min}$ is the compression of Eq. {eq}`eq:sigma_theta_CS_buck` and $\sigma_\theta^\mathrm{max}$ the light-bucking stress, where the TF back-pressure is subtracted from the CS own stress of Eq. {eq}`eq:sigma_theta_CS_wedg_refined`, so a strongly bucked CS usually keeps its cracks closed. In the plug configuration the plug stiffness is not modelled: when the TF pressure dominates, the Refined and CIRCE models take the bore stresses of the same CS without plug, and the Academic model, whose steel layer then carries radial compression only, sees no hoop cycle. Both conventions likely overestimate the life of a plugged CS.

**Crack-growth law.** The growth rate follows the Paris law {footcite:p}`paris1963critical` with the Walker correction for the load ratio {footcite:p}`walker1970effect`, written at the load ratio $R_\mathrm{ref} = 0.1$ of the measured constants,

$$
\frac{\mathrm{d}a}{\mathrm{d}N} = C_\mathrm{ref}\left(\frac{1 - R_\mathrm{ref}}{1 - R}\right)^{m(1 - \gamma_W)} \Delta K^m
$$ (eq:CS_paris_walker)

with $a$ in m and $\Delta K$ in MPa m$^{1/2}$. The range $\Delta K$ follows from $\Delta\sigma$ and the maximum $K_\mathrm{max}$ from $\sigma_\mathrm{hi}$.

**Stress-intensity factors.** The jacket wall of thickness $t$ is idealised as a plate of half-width $b$ in tension under the local stress. Two flaws grow in it {footcite:p}`sarasola2020progress`: a semi-elliptical surface crack of depth $a$ and half-length $c$, and an elliptical crack embedded at mid-wall, of semi-axes $a$ through the wall and $c$ along it. Their stress-intensity factors are those of Newman and Raju {footcite:p}`newman1984stress`,

$$
K = \sigma \sqrt{\frac{\pi a}{Q}}\; F\!\left(\frac{a}{c}, \frac{a}{t'}, \frac{c}{b}, \varphi\right), \qquad Q = 1 + 1.464\left(\frac{a}{c}\right)^{1.65} \quad (a \leq c)
$$ (eq:CS_newman_raju)

with $t' = t$ for the surface crack and $t' = t/2$ for the embedded one, the Newman-Raju convention for a crack centred in a plate of thickness $2t'$ ($c/a$ replaces $a/c$ in $Q$ when $a > c$). The boundary-correction factor $F$ includes the finite-width correction $f_w = [\sec(\pi c \sqrt{a/t'}/2b)]^{1/2}$. It is evaluated at the deepest point ($\varphi = \pi/2$), which drives $a$, and at the surface or end point ($\varphi = 0$), which drives $c$. The two semi-axes grow independently under Eq. {eq}`eq:CS_paris_walker` (two-point growth), as for the ITER CS conduit {footcite:p}`reiersen2013ddd`, so the aspect ratio of the crack evolves from its initial value.

**Initial flaws and failure.** The initial flaw areas are the non-destructive examination limits of the ITER CS conduits, $A_\mathrm{surf} = 2$ mm$^2$ for the surface flaw and $A_\mathrm{emb} = 5$ mm$^2$ for the embedded one {footcite:p}`reiersen2013ddd,sarasola2020progress`, multiplied by the safety factor $SF_\mathrm{flaw} = 2$ {footcite:p}`jong2007iter`, with the aspect ratio $c_0/a_0 = 3$: $\pi a_0 c_0/2 = SF_\mathrm{flaw} A_\mathrm{surf}$ and $\pi a_0 c_0 = SF_\mathrm{flaw} A_\mathrm{emb}$. A crack fails at the first of three events: it breaches the wall ($a = t'$), its half-length reaches the plate half-width ($c = b$), or $K_\mathrm{max}$ reaches $K_\mathrm{IC}/SF_{K_\mathrm{IC}}$ at either tip, with $SF_{K_\mathrm{IC}} = 1.5$ {footcite:p}`jong2007iter`. The life $N_\mathrm{life}$ is the shorter of the two flaws, and the CS meets the criterion when

$$
N_\mathrm{life} \geq SF_\mathrm{cycles}\, N_\mathrm{cycle}, \qquad N_\mathrm{cycle} = 2\, N_\mathrm{pulse}, \qquad N_\mathrm{pulse} = \frac{T_\mathrm{life}\, A_v\, f_\mathrm{util}\, f_\mathrm{dwell}}{t_\mathrm{plateau}}
$$ (eq:CS_fatigue_criterion)

with $SF_\mathrm{cycles} = 2$ {footcite:p}`jong2007iter`, $T_\mathrm{life}$ the plant lifetime (8760 h per year), $A_v$ the availability, $f_\mathrm{util}$ and $f_\mathrm{dwell}$ the utilisation and dwell factors, and $t_\mathrm{plateau}$ the flat-top duration. The input `N_pulse_CS` replaces $N_\mathrm{pulse}$ to benchmark a machine with a published design basis, such as the 30 000 pulses of ITER {footcite:p}`reiersen2013ddd`. In steady-state operation the CS does not cycle and the check is skipped.

**Jacket geometry.** The wall thickness and the plate half-width follow from the conductor cell model behind the shape factor $n$ (`n_shape_CS`) of the useful steel fraction: a round non-steel core of radius $r = [I_\mathrm{cond}/(\pi J^\mathrm{wost,CS})]^{1/2}$ in a rectangular steel cell of sides $2r + 2\delta$ along $R$ and $2r + 2n\delta$ along $z$, where the steel fraction of the winding pack sets $\delta$. The thinner wall, $t = \min(1, n)\,\delta$, carries the crack, and the plate half-width is half the cell side along that wall, $b = r + \max(1, n)\,\delta$. The turn insulation is counted inside the cell, which slightly underestimates the wall. The Academic model uses the steel fraction of its two-layer CS in the same way.

**Integration.** Both tips scale with the same stress, so the crack path $c(a)$ does not depend on the stress level. The growth is integrated once per geometry in reduced cycles $\tilde{n} = N\, C_\mathrm{ref} (1 - R_\mathrm{ref})^{m(1-\gamma_W)}\, \sigma_\mathrm{hi}^{m(1-\gamma_W)}\, \Delta\sigma^{m\gamma_W}$, with $\ln a$ as variable and 32 fourth-order Runge-Kutta steps from the initial flaw to the wall, without any cycle cap. The end of the path at $c = b$ and the $K_\mathrm{IC}$ limit are located inside their step, which keeps the life smooth in the stresses and in the wall thickness. The life at a new stress is then a division. The allowable peak stress for a target life follows from a scalar equation, solved by Newton iterations, when the crack ends on a geometric limit, and from a bracketed root search when the $K_\mathrm{IC}$ limit ends it first.

**Sizing.** The CS is first sized by the static criterion. If its life meets Eq. {eq}`eq:CS_fatigue_criterion`, it is kept. Otherwise the peak hoop stress is capped at $\sigma_\mathrm{fat}$ and the CS is solved again with the residual $\max(\sigma_\mathrm{Tresca} - \sigma_\mathrm{lim}/SF_\mathrm{CS},\; \sigma_\theta^\mathrm{max} - \sigma_\mathrm{fat})$. The first cap is the allowable for the required life at the jacket wall and $\sigma_\theta^\mathrm{min}$ of the static CS. The resized CS has a thicker wall and, in bucking, a different $\sigma_\theta^\mathrm{min}$, so the cap is then corrected by a bracketed secant iteration on $\ln[N_\mathrm{life}/(SF_\mathrm{cycles} N_\mathrm{cycle})]$, each step being a CS solve, until the life of the resized CS meets the requirement within 1 %. When no cap gives a CS that meets the life, the CS has no solution. The ratio $SF_\mathrm{cycles} N_\mathrm{cycle}/N_\mathrm{life}$ enters the feasibility check as `CS_fatigue`.

:::{table} Inputs of the CS fatigue check. Stresses in MPa in the input decks.
:name: tab:CS_fatigue_inputs
:align: center

| **Input**                                  | **Sym.**                                   | **Default**                         | **Source**                                              |
|:-------------------------------------------|:-------------------------------------------|:------------------------------------|:--------------------------------------------------------|
| `sigma_res_CS`                             | $\sigma_\mathrm{res}$                      | Steel value, {numref}`Table %s <tab:CS_fatigue_steels>` | See below                    |
| `A_flaw_surf_CS`, `A_flaw_emb_CS`          | $A_\mathrm{surf}$, $A_\mathrm{emb}$        | 2, 5 mm$^2$                         | {footcite:p}`reiersen2013ddd,sarasola2020progress`      |
| `c_a_flaw_CS`                              | $c_0/a_0$                                  | 3                                   | {footcite:p}`reiersen2013ddd`                           |
| `SF_flaw_CS`, `SF_KIC_CS`, `SF_cycles_CS`  | $SF_\mathrm{flaw}$, $SF_{K_\mathrm{IC}}$, $SF_\mathrm{cycles}$ | 2, 1.5, 2       | {footcite:p}`jong2007iter`                              |
| `N_pulse_CS`                               | $N_\mathrm{pulse}$                         | Eq. {eq}`eq:CS_fatigue_criterion`   | ITER: 30 000 {footcite:p}`reiersen2013ddd`              |
:::

:::{table} Crack-growth constants of the CS jacket steel at 4.2 K, selected by `Chosen_Steel_CS`. $C_\mathrm{ref}$ in m/cycle with $\Delta K$ in MPa m$^{1/2}$, at $R_\mathrm{ref} = 0.1$. The manual steel takes the inputs `C_Paris_manual_CS`, `m_Paris_manual_CS`, `gamma_W_manual_CS` and `K_IC_manual_CS`, set to the N50H values by default.
:name: tab:CS_fatigue_steels
:align: center

| **Steel** | $C_\mathrm{ref}$       | $m$  | $\gamma_W$ | $K_\mathrm{IC}$ (MPa m$^{1/2}$) | $\sigma_\mathrm{res}$ (MPa) |
|:----------|:-----------------------|:-----|:-----------|:-------------------------------|:---------------------------|
| 316L      | $6.5\times10^{-13}$    | 3.5  | 0.5        | 150                            | 240                        |
| N50H      | $8.79\times10^{-15}$   | 4.19 | 0.5        | 150                            | 465                        |
| Manual    | Input                  | Input | Input     | Input                          | 465                        |
:::

The 316L constants are the 316LN values used for the EU-DEMO CS {footcite:p}`sarasola2020progress`, also the PROCESS default, with $\gamma_W = 0.5$ and $K_\mathrm{IC} = 150$ MPa m$^{1/2}$ as in {footcite:p}`coleman2025definition`, and the residual stress of 240 MPa of {footcite:p}`sarasola2020progress`. The N50H constants are the mean fit at 4.2 K and $R = 0.1$ of the CHSN01 jacket data, with the Walker exponent calibrated by the same authors {footcite:p}`wu2025development`. Its $K_\mathrm{IC}$ is a design value, above the 130 MPa m$^{1/2}$ required for the CHSN01 jackets {footcite:p}`wang2026mass` and below the 163 to 181 MPa m$^{1/2}$ measured {footcite:p}`wu2025development`. Its residual stress follows the rule of the ITER criteria, the room-temperature yield of the weld, 463 to 465 MPa for the N50 tie-plate weld of the ITER CS {footcite:p}`reiersen2013ddd`.

**Outputs and limits.** The run reports the stress cycles $N_\mathrm{cycle}$, the life $N_\mathrm{life}$ before the safety factor on cycles, $\sigma_\theta^\mathrm{max}$, $\sigma_\theta^\mathrm{min}$, the jacket wall $t$ and the cap $\sigma_\mathrm{fat}$ (infinite when fatigue does not size the CS). The model takes the mean hoop stress of the steel at the bore, without stress concentration at the jacket corners, welds or joggles, which the detailed analyses of the ITER and EU-DEMO solenoids include. It is therefore less conservative than a detailed design at the same hoop stress, and suited to comparing designs rather than to qualifying one.

```{rubric} References
```

```{footbibliography}
```
