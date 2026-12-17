(chap:run_outputs)=

# Run mode outputs

:::{admonition} Source
:class: thesis-source

Adapted from T. Auclair, PhD thesis, Aix-Marseille Université (2026), Appendix D.11. The thesis describes D0FUS v2.7.0. Where the code has changed since, the {doc}`API reference </api/index>`, generated from the current sources, is authoritative.
:::


This page lists the 208 scalar outputs of the Run mode, organised in 14 families. The list is generated automatically from a converged run of the ITER reference deck.

| p9.2cmp4.4cm@                                      | Unit             |     |
|:---------------------------------------------------|:-----------------|:----|
| **Plasma geometry & shape**                        |                  |     |
| Major radius R0                                    | m                |     |
| Minor radius a                                     | m                |     |
| Aspect ratio A = R0/a                              | \-               |     |
| Elongation kappa_edge (LCFS)                       | \-               |     |
| Elongation kappa_95                                | \-               |     |
| Triangularity delta_edge (LCFS)                    | \-               |     |
| Triangularity delta_95                             | \-               |     |
| Plasma volume                                      | m^3              |     |
| Plasma surface                                     | m^2              |     |
| Inboard LCFS radius r_minor = R0 - a               | m                |     |
| TF leg plasma-side radius r_sep = R0-a-b           | m                |     |
| CS outer radius r_c                                | m                |     |
| CS bore radius r_d                                 | m                |     |
| **Magnetic field & current**                       |                  |     |
| Toroidal field on axis B0                          | T                |     |
| Peak field B_max                                   | T                |     |
| CS field B_CS                                      | T                |     |
| Poloidal field B_pol                               | T                |     |
| Plasma current Ip                                  | MA               |     |
| Bootstrap current Ib                               | MA               |     |
| Current-drive current I_CD                         | MA               |     |
| Ohmic current I_Ohm                                | MA               |     |
| Edge safety factor q95                             | \-               |     |
| Cylindrical safety factor q\*                      | \-               |     |
| Loop voltage Vloop                                 | V                |     |
| Internal inductance li                             | \-               |     |
| **Density, temperature, pressure, beta**           |                  |     |
| Volume-avg density nbar                            | 1e20 m^-3        |     |
| Line-avg density nbar_line                         | 1e20 m^-3        |     |
| Density limit used nG (model x margin)             | 1e20 m^-3        |     |
| Volume-avg temperature Tbar                        | keV              |     |
| Volume-avg pressure pbar                           | MPa              |     |
| Effective charge Z_eff                             | \-               |     |
| Helium ash fraction f_He = n_He/n_e                | \-               |     |
| Normalised beta betaN (thermal)                    | % m T/MA         |     |
| Toroidal beta betaT                                | \-               |     |
| Poloidal beta betaP                                | \-               |     |
| Total normalised beta betaN_total                  | % m T/MA         |     |
| Fast-alpha beta beta_fast_alpha                    | \-               |     |
| Density profile exponent nu_n                      | \-               |     |
| Temperature profile exponent nu_T                  | \-               |     |
| Pedestal radius rho_ped, volume label rho_V        | \-               |     |
| Pedestal density fraction n_ped_frac               | \-               |     |
| Pedestal temperature fraction T_ped_frac           | \-               |     |
| **Confinement & fusion**                           |                  |     |
| Energy confinement time tauE                       | s                |     |
| Thermal stored energy W_th                         | J                |     |
| Fusion power P_fus                                 | MW               |     |
| Fusion gain Q                                      | \-               |     |
| He ash confinement tau\*_He = C_Alpha tauE         | s                |     |
| Fast-alpha slowing time tau_sd_alpha               | s                |     |
| Fast-alpha stored energy W_fast_alpha              | MJ               |     |
| **Power balance**                                  |                  |     |
| Auxiliary power input P_aux_input                  | MW               |     |
| Heating + CD power P_CD (incl. ICRH)               | MW               |     |
| Power across separatrix P_sep                      | MW               |     |
| L-H threshold power P_Thresh                       | MW               |     |
| Net electric power P_elec                          | MWe              |     |
| Wall-plug power P_wallplug                         | MW               |     |
| CD figure of merit gamma_CD                        | 1e20 A W^-1 m^-2 |     |
| Bremsstrahlung P_Brem                              | MW               |     |
| Synchrotron P_syn                                  | MW               |     |
| Impurity radiation P_line (Mavrin Lz)              | MW               |     |
| Impurity radiation, rho < rho_rad_core             | MW               |     |
| **Current-drive breakdown**                        |                  |     |
| LH figure of merit gamma_LH                        | 1e20 A W^-1 m^-2 |     |
| EC figure of merit gamma_EC                        | 1e20 A W^-1 m^-2 |     |
| NBI figure of merit gamma_NBI                      | 1e20 A W^-1 m^-2 |     |
| LH power P_LH                                      | MW               |     |
| EC power P_EC                                      | MW               |     |
| NBI power P_NBI                                    | MW               |     |
| ICRH power P_ICR                                   | MW               |     |
| LH-driven current I_LH                             | MA               |     |
| EC-driven current I_EC                             | MA               |     |
| NBI-driven current I_NBI                           | MA               |     |
| **Poloidal flux budget**                           |                  |     |
| Plasma initiation flux psi_PI                      | Wb               |     |
| Ramp-up flux psi_RampUp                            | Wb               |     |
| Plateau flux psi_plateau                           | Wb               |     |
| PF flux psi_PF                                     | Wb               |     |
| CS flux psi_CS                                     | Wb               |     |
| **Divertor & exhaust**                             |                  |     |
| SOL elongation factor f_kappa_SOL                  | \-               |     |
| Divertor heat scaling P_sep/R0                     | MW/m             |     |
| Parallel heat flux proxy P_sep B0/R0               | MW T/m           |     |
| Poloidal proxy P_sep B0/(q95 R0 A)                 | MW T/m           |     |
| SOL power width lambda_q (Eich #15)                | m                |     |
| Attached unmitigated target flux q_target          | MW/m^2           |     |
| Radiative wall load P_rad,tot/S                    | MW/m^2           |     |
| Mean SOL exhaust flux P_sep/S                      | MW/m^2           |     |
| Neutron wall load Gamma_n                          | MW/m^2           |     |
| **TF coil (winding pack, composition, structure)** |                  |     |
| TF lift factor LF_TF                               | \-               |     |
| TF current density J_wost_TF (no steel)            | A/m^2            |     |
| TF current density J_coil_TF (full TF leg)         | A/m^2            |     |
| TF radial thickness c_TF                           | m                |     |
| TF winding-pack thickness c_WP                     | m                |     |
| TF nose thickness c_nose                           | m                |     |
| TF conductor shape factor n_shape_TF               | \-               |     |
| Number of TF coils N_TF                            | \-               |     |
| TF steel fraction Steel_fraction_TF                | \-               |     |
| TF axial stress sz_TF                              | Pa               |     |
| TF hoop stress st_TF                               | Pa               |     |
| TF radial stress sr_TF                             | Pa               |     |
| TF SC fraction f_sc_TF                             | \-               |     |
| TF Cu fraction f_cu_TF                             | \-               |     |
| TF He-pipe fraction f_He_pipe_TF                   | \-               |     |
| TF void fraction f_void_TF                         | \-               |     |
| TF He fraction f_He_TF                             | \-               |     |
| TF insulator fraction f_In_TF                      | \-               |     |
| TF steel volume V_steel_TF                         | m^3              |     |
| TF SC volume V_sc_TF                               | m^3              |     |
| TF Cu volume V_cu_TF                               | m^3              |     |
| TF He volume V_He_TF                               | m^3              |     |
| TF insulator volume V_In_TF                        | m^3              |     |
| Single-TF volume V_TF_one                          | m^3              |     |
| TF cable length L_cable_TF                         | m                |     |
| TF equivalent SC strands per cable n_sc_TF         | \-               |     |
| TF strand length L_sc_strand_TF                    | m                |     |
| TF steel mass M_steel_TF                           | kg               |     |
| TF SC mass M_sc_TF                                 | kg               |     |
| TF Cu mass M_cu_TF                                 | kg               |     |
| TF insulator mass M_In_TF                          | kg               |     |
| TF total mass M_total_TF                           | kg               |     |
| **CS coil (winding pack, composition, structure)** |                  |     |
| CS lift factor LF_CS                               | \-               |     |
| CS current density J_wost_CS (no steel)            | A/m^2            |     |
| CS current density J_coil_CS (steel incl.)         | A/m^2            |     |
| CS radial thickness c_CS                           | m                |     |
| CS total height H_CS                               | m                |     |
| CS module height H_CS_module                       | m                |     |
| CS module count N_sub_CS                           | \-               |     |
| CS conductor shape factor n_shape_CS               | \-               |     |
| CS steel fraction Steel_fraction_CS                | \-               |     |
| CS axial stress sz_CS                              | Pa               |     |
| CS hoop stress st_CS                               | Pa               |     |
| CS radial stress sr_CS                             | Pa               |     |
| CS SC fraction f_sc_CS                             | \-               |     |
| CS Cu fraction f_cu_CS                             | \-               |     |
| CS He-pipe fraction f_He_pipe_CS                   | \-               |     |
| CS void fraction f_void_CS                         | \-               |     |
| CS He fraction f_He_CS                             | \-               |     |
| CS insulator fraction f_In_CS                      | \-               |     |
| CS steel volume V_steel_CS                         | m^3              |     |
| CS SC volume V_sc_CS                               | m^3              |     |
| CS Cu volume V_cu_CS                               | m^3              |     |
| CS He volume V_He_CS                               | m^3              |     |
| CS insulator volume V_In_CS                        | m^3              |     |
| CS solenoid volume V_CS_geom                       | m^3              |     |
| CS cable length L_cable_CS                         | m                |     |
| CS equivalent SC strands per cable n_sc_CS         | \-               |     |
| CS strand length L_sc_strand_CS                    | m                |     |
| CS steel mass M_steel_CS                           | kg               |     |
| CS SC mass M_sc_CS                                 | kg               |     |
| CS Cu mass M_cu_CS                                 | kg               |     |
| CS insulator mass M_In_CS                          | kg               |     |
| CS total mass M_total_CS                           | kg               |     |
| **Radial build volumes & masses**                  |                  |     |
| Blanket+shield radial thickness b                  | m                |     |
| Outboard clearance Delta_TF                        | m                |     |
| Assembly gap Gap                                   | m                |     |
| LCFS-to-TF shell volume V_blanket                  | m^3              |     |
| Scrape-off layer volume V_rb_SOL                   | m^3              |     |
| First-wall volume V_rb_FW                          | m^3              |     |
| Breeding-blanket volume V_rb_BB                    | m^3              |     |
| Shield volume V_rb_shield                          | m^3              |     |
| Vacuum-vessel volume V_rb_VV                       | m^3              |     |
| Gaps and voids volume V_rb_gap_TF                  | m^3              |     |
| Divertor volume V_rb_divertor                      | m^3              |     |
| First-wall mass M_rb_FW                            | kg               |     |
| Breeding-blanket mass M_rb_BB                      | kg               |     |
| Shield mass M_rb_shield                            | kg               |     |
| Vacuum-vessel mass M_rb_VV                         | kg               |     |
| Divertor mass M_rb_divertor                        | kg               |     |
| Radial-build total mass M_rb_total                 | kg               |     |
| **Component lifetime & availability**              |                  |     |
| Blanket lifetime t_life_bl_fpy                     | fpy              |     |
| Divertor lifetime t_life_div_fpy                   | fpy              |     |
| Blanket calendar lifetime t_life_bl_yr             | yr               |     |
| Divertor calendar lifetime t_life_div_yr           | yr               |     |
| Operation time per cycle T_op_limit                | yr               |     |
| Effective replacement downtime dt_rep_eff          | yr               |     |
| Plant availability Av                              | \-               |     |
| Operating fraction CF (Av x Util)                  | \-               |     |
| **Plant electrical balance & pulsed operation**    |                  |     |
| Instantaneous thermal power P_th                   | MWth             |     |
| Turbine thermal design power P_th_turbine          | MWth             |     |
| Stored thermal energy E_store_th                   | MWhth            |     |
| Electrical smoothing split x                       | \-               |     |
| Nominal reactor thermal output during pulse        | MWth             |     |
| Reactor to storage during pulse                    | MWth             |     |
| Reactor to turbine during pulse                    | MWth             |     |
| Storage to turbine during dwell                    | MWth             |     |
| Total turbine thermal input during dwell           | MWth             |     |
| Turbine gross electrical output during pulse       | MWe              |     |
| Turbine gross electrical output during dwell       | MWe              |     |
| Net electrical output during pulse                 | MWe              |     |
| Net electrical output during dwell                 | MWe              |     |
| Net smoothed electrical output (if feasible)       | MWe              |     |
| Cycle-averaged net electrical output               | MWe              |     |
| Gross electrical power (burn) P_e_gross            | MWe              |     |
| CS recharge power (dwell) P_coil_CS                | MWe              |     |
| Total TF + CS feeder current I_feeders             | MA               |     |
| Refrigeration load at 4.5 K P_cryo_cool            | kW               |     |
| Cryogenic electrical consumption P_cryo_electric   | MWe              |     |
| Cryogenic LHe volume V_cryo_LHe                    | L                |     |
| Cryogenic LN volume V_cryo_LN                      | L                |     |
| House load P_house_load (PROCESS model)            | MWe              |     |
| Coolant pumping power (burn) P_BoP                 | MWe              |     |
| Variable recirculating power (burn) P_recirc_var   | MWe              |     |
| Fixed recirculating power P_recirc_fix             | MWe              |     |
| Total recirculated power (burn) P_recirculated     | MWe              |     |
| Annual recirculated electricity E_recirculated     | MWh/year         |     |
| Tritium burn per full-power year m_tritium_fpy     | kg/fpy           |     |
| Annual tritium burn m_tritium                      | kg/year          |     |
| **Techno-economics (cost_model)**                  |                  |     |
| Geometric cost proxy (V_build / P_fus)             | m^3/MW           |     |
| Annual net electricity E_net                       | MWh/year         |     |
| Cost of electricity COE                            | EUR/MWh          |     |
| Total constructed capital C_invest                 | M EUR (2025)     |     |
| Waste disposal cost (included in COE)              | EUR/MWh          |     |
