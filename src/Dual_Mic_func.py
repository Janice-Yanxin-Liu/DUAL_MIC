import numpy as np
from numba import njit
# ---- Inputs ---- #
# (1) Soil layers info: 
#     dzsoil: numpy array, shape (z,)
#     z_center: numpy array, shape (z,)
# (2) WFPS
#     Dist_to_WTD: numpy array, shape(t,z)
#     SWC_sat: numpy array, shape (z,)
#     WFPS: numpy array, shape(t,z)
# (3) SoilT: numpy array, shape(t,z)
# (4) LAI --> f_grow
#     f_grow: numpy array, shape (t,)
# (5) Litter input
#     z_root_prop: numpy array, shape (z,)
#     Lit_input: numpy array, shape (t,z)

# -------------------------- ##
#          Constants         ##
# -------------------------- ##
D_CH4_0 = 1.952
D_CO2_0 = 1.381
R = 0.008314                                  # kJ/mol/K
P_atm = 101325                                # Pa
rho_water = 1000                              # kg/m^3
g = 9.8                                       # m/s^2
Henry_CH4_cp_298K = 1.4e-5                    # mol/m^3/Pa
M_C = 1.2e4                                   # mg/mol

def precompute(inputs, fixed_params, params_SA):

    # ---------------------------------------------------------------- ##
    #                               Inputs                             ##
    # ---------------------------------------------------------------- ##
    dzsoil = inputs['dzsoil']
    z_center = inputs['z_center']
    Dist_to_WTD = inputs['Dist_to_WTD']
    SWC_sat = inputs['SWC_sat']
    WFPS = inputs['WFPS']        
    SoilT = inputs['SoilT']
    z_root_prop = inputs['z_root_prop']

    # Fixed parameters batch1
    k_oxy = fixed_params['k_oxy'] 
    W_crit_ana = fixed_params['W_crit_ana'] 
    k_water = fixed_params['k_water']
    W_crit_water = fixed_params['W_crit_water']
    Ea_decomp_SOC_F = fixed_params['Ea_decomp_SOC_F']   
    Ea_decomp_SOC_S = fixed_params['Ea_decomp_SOC_S']
    Ea_uptake_aero = fixed_params['Ea_uptake_aero']
    Ea_uptake_ana = fixed_params['Ea_uptake_ana']            
    Ea_oxid = fixed_params['Ea_oxid']

    # Fixed parameters batch2 
    V_max_decomp_SOC_F = fixed_params['V_max_decomp_SOC_F']
    V_max_decomp_SOC_S = fixed_params['V_max_decomp_SOC_S'] 
    V_max_uptake_aero = fixed_params['V_max_uptake_aero']
    V_max_uptake_ana = fixed_params['V_max_uptake_ana'] 
    V_max_oxid = fixed_params['V_max_oxid'] 

    # SA Parameters
    root_oxy = params_SA['root_oxy']
    r_CH4 = params_SA['r_CH4']

    w_g = WFPS * SWC_sat       # volumeteric water content (m^3 water/m^3 soil)  shape(t,z)
    v_a = (1 - WFPS) * SWC_sat        # air-filled pore space (m^3 air/m^3 soil)   shape(t,z)     

    # -------------------------------------------------------------------------------------------- ##
    #                   Pre-calculated Modifier Terms       shape(t, z)                            ##
    # -------------------------------------------------------------------------------------------- ##
    # (1) SWC modifier
    g_WFPS = 1/(1 + np.exp(- k_water * (WFPS - W_crit_water)))       

    # (2) Oxygen proxy
    f_ana_WFPS = 1/(1 + np.exp(- k_oxy * (WFPS - W_crit_ana)))       
    Chi_oxy_bulk = 1 - f_ana_WFPS                                          

    oxy_eff = Chi_oxy_bulk + root_oxy * z_root_prop/dzsoil * f_ana_WFPS  
    oxy_eff = np.clip(oxy_eff, 0, 1)          

    # (3) Diffusivity coefficient
    diff_g_WFPS = 1e-4 + (1 - 1e-4) * np.exp(-12 * WFPS**0.4)    
    # (3.1) CH4
    D_a_T_CH4 = D_CH4_0 * ((SoilT + 273.15)/273.15)**1.81
    tilde_D_CH4 = D_a_T_CH4 * diff_g_WFPS
    Eff_D_CH4 = (np.cumsum(dzsoil)/np.cumsum(dzsoil/tilde_D_CH4, axis=1))
    # (3.2) CO2
    D_a_T_CO2 = D_CO2_0 * ((SoilT + 273.15)/273.15)**1.81
    tilde_D_CO2 = D_a_T_CO2 * diff_g_WFPS
    Eff_D_CO2 = (np.cumsum(dzsoil).reshape(1,-1)/np.cumsum(dzsoil.reshape(1,-1)/tilde_D_CO2, axis=1))

    # -------------------------------------------------------------------------------------------- ##
    #                                    Other prescribed terms                                    ##
    # -------------------------------------------------------------------------------------------- ##
    Henry_CH4_cp = Henry_CH4_cp_298K * np.exp(1600 * (1/(SoilT + 273.15) - 1/298.15))     # shape(t, z)     
    Henry_CH4_cc = Henry_CH4_cp * R * 1000 * (SoilT + 273.15)                             # shape(t, z)

    # Distribution of 'Q_diff_CH4_PMT_oxid' in layers above
    Q_diff_PMT_Oxid_distri_matrix_ti = []

    for zi in range(len(z_center)): 
        if zi == 0:
            Q_diff_PMT_Oxid_distri = np.zeros(len(z_center))
        else:
            Q_diff_PMT_Oxid_distri = np.concatenate((z_root_prop[:zi]/np.sum(z_root_prop[:zi]), np.zeros(len(z_center) - zi)))

        Q_diff_PMT_Oxid_distri_matrix_ti.append(Q_diff_PMT_Oxid_distri)      

    Q_diff_PMT_Oxid_distri_matrix_ti = np.stack(Q_diff_PMT_Oxid_distri_matrix_ti, axis = 0) 

    # ---------------------------------------------------------------------------------------------- ##
    #              Tempaerature-dependant Kinetic Rates       shape(t, z)                            ##
    # ---------------------------------------------------------------------------------------------- ##
    V_decomp_SOC_F = V_max_decomp_SOC_F * np.exp(- Ea_decomp_SOC_F/(R * (SoilT + 273.15)))
    V_decomp_SOC_S = V_max_decomp_SOC_S * np.exp(- Ea_decomp_SOC_S/(R * (SoilT + 273.15)))

    V_uptake_aero = V_max_uptake_aero * np.exp(- Ea_uptake_aero/(R * (SoilT + 273.15)))
    V_uptake_ana = V_max_uptake_ana * np.exp(- Ea_uptake_ana/(R * (SoilT + 273.15)))

    V_oxid = V_max_oxid * np.exp(- Ea_oxid/(R * (SoilT + 273.15)))

    # ---------------------------------------------------------------------------------------------- ##
    #                              Ebullition threshold       shape(t, z)                            ##
    # ---------------------------------------------------------------------------------------------- ##
    water_column_above = np.where(Dist_to_WTD < 0, - Dist_to_WTD, 0)                        # shape(t,z), m
    P_thresh = (P_atm + rho_water * g * water_column_above) * r_CH4                         # shape(t,z), Pa

    CH4_thresh = P_thresh * Henry_CH4_cp                                                          # unit: mol CH4/m^3 water
    C_thresh = CH4_thresh * M_C                                                                   # unit: mg C/m^3 water

    return (w_g, v_a, g_WFPS, oxy_eff, Eff_D_CH4, Eff_D_CO2, Henry_CH4_cc, Q_diff_PMT_Oxid_distri_matrix_ti, \
            V_decomp_SOC_F, V_decomp_SOC_S, V_uptake_aero, V_uptake_ana, V_oxid, C_thresh)


# ---------------------------------------------------------------------------------------------- ##
#        Scalar parameters still needed inside DUAL_MIC_SA (packed by NAME, not by position)     ##
# ---------------------------------------------------------------------------------------------- ##
# The order here must match the unpack line at the top of DUAL_MIC_SA.
SCALAR_NAMES_FIXED = ('K_decomp_SOC_S', 'K_uptake_aero', 'r_EnzProd_ana', 'r_EnzLoss', \
                      'r_death_ana', 'K_CH4', 'P_ox','lambda_PMT', 'resp', 'CUE_aero', 'CUE_ana')

SCALAR_NAMES_SA = ('K_decomp_SOC_F', 'K_uptake_ana', 'r_EnzProd_aero', 'r_death_aero', \
                   'Eta', 'V_diff', 'lambda_ox', 'z_u', 'V_ebull', 'V_PMT')

def pack_scalars(fixed_params, params_SA):
    # Not compiled, so dict labels are fine here. Returns a tuple of plain floats.
    return tuple(float(fixed_params[n]) for n in SCALAR_NAMES_FIXED) + \
           tuple(float(params_SA[n]) for n in SCALAR_NAMES_SA)

@njit(cache = True)
def DUAL_MIC_SA(timesteps, dt, dzsoil, z_center, WFPS, f_grow, z_root_prop, Lit_input, \
             SOC_F0, SOC_S0, DOC0, MIC_aero0, MIC_ana0, Enz0, CH40, CO20, \
                pre_terms, scalars):

    (w_g, v_a, g_WFPS, oxy_eff, Eff_D_CH4, Eff_D_CO2, Henry_CH4_cc, Q_diff_PMT_Oxid_distri_matrix_ti, \
            V_decomp_SOC_F, V_decomp_SOC_S, V_uptake_aero, V_uptake_ana, V_oxid, C_thresh) = pre_terms

    (K_decomp_SOC_S, K_uptake_aero, r_EnzProd_ana, r_EnzLoss, \
     r_death_ana, K_CH4, P_ox, lambda_PMT, resp, CUE_aero, CUE_ana, \
        K_decomp_SOC_F, K_uptake_ana, r_EnzProd_aero, r_death_aero, \
            Eta, V_diff, lambda_ox, z_u, V_ebull, V_PMT) = scalars
    
    # ---------------------------------------------------------------------------------------------- ##
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ ##
    #                                    Interate over timesteps                                     ##
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ ##
    # ---------------------------------------------------------------------------------------------- ##
    
    # State Variable Initial Values
    SOC_F = np.zeros((timesteps+1, len(z_center)))
    SOC_S = np.zeros((timesteps+1, len(z_center)))
    DOC = np.zeros((timesteps+1, len(z_center)))
    MIC_aero = np.zeros((timesteps+1, len(z_center)))
    MIC_ana = np.zeros((timesteps+1, len(z_center)))
    Enz = np.zeros((timesteps+1, len(z_center)))
    CH4 = np.zeros((timesteps+1, len(z_center)))
    CO2 = np.zeros((timesteps+1, len(z_center)))

    SOC_F[0] = SOC_F0
    SOC_S[0] = SOC_S0
    DOC[0] = DOC0
    MIC_aero[0] = MIC_aero0
    MIC_ana[0] = MIC_ana0
    Enz[0] = Enz0
    CH4[0] = CH40
    CO2[0] = CO20

    # Fluxes empty array
    F_soil_CH4 = np.zeros(timesteps)
    F_plant_CH4 = np.zeros(timesteps)
    F_soil_CO2 = np.zeros(timesteps)
    F_plant_CO2 = np.zeros(timesteps)

    # Preallocated per-timestep rate buffers, fully overwritten in the zi-loop every timestep
    Decomp_SOC_F_ti = np.zeros(len(z_center))
    Decomp_SOC_S_ti = np.zeros(len(z_center))
    Uptake_aero_ti = np.zeros(len(z_center))
    Uptake_ana_ti = np.zeros(len(z_center))
    EnzProd_aero_ti = np.zeros(len(z_center))
    EnzProd_ana_ti = np.zeros(len(z_center))
    EnzLoss_ti = np.zeros(len(z_center))
    Death_aero_ti = np.zeros(len(z_center))
    Death_ana_ti = np.zeros(len(z_center))

    Prod_CH4_ti = np.zeros(len(z_center))
    Oxid_CH4_ti = np.zeros(len(z_center))
    Q_diff_CH4_oxid_ti = np.zeros(len(z_center))
    Q_diff_CH4_PMT_oxid_ti = np.zeros(len(z_center))
    Q_diff_CH4_PMT_emit_ti = np.zeros(len(z_center))
    Q_diff_CH4_emit_ti = np.zeros(len(z_center))
    Q_ebull_CH4_ti = np.zeros(len(z_center))
    Q_PMT_CH4_oxid_ti = np.zeros(len(z_center))
    Q_PMT_CH4_emit_ti = np.zeros(len(z_center))

    Prod_CO2_aero_ti = np.zeros(len(z_center))
    Prod_CO2_ana_ti = np.zeros(len(z_center))
    Q_diff_CO2_ti = np.zeros(len(z_center))
    Q_PMT_CO2_ti = np.zeros(len(z_center))

    # A matrix for distributing oxidised CH4 diffusion flux in layers above
    Q_diff_Oxid_distri_matrix_ti = np.zeros((len(z_center), len(z_center)))

    for ti in range(timesteps):

        CH4_w = CH4[ti]/(w_g[ti] + v_a[ti]/Henry_CH4_cc[ti])       #shape(z,)    mgC/m^3 water

        # ----------------------------------- ##
        #       Bulk Oxidation in Layers      ##
        # ----------------------------------- ##
        Bulk_oxid_in_layers_ti = (Eta * MIC_aero[ti]) * oxy_eff[ti] * dzsoil             # numpy array, shape(z,)

        # Distribution of oxidised CH4 diffusion flux in layers above
        for zi in range(1, len(z_center)):
            Q_diff_Oxid_distri_matrix_ti[zi, :zi] = Bulk_oxid_in_layers_ti[:zi] / np.sum(Bulk_oxid_in_layers_ti[:zi])

        # ----------------------------------- ##
        #            PMT in Layers            ##
        # ----------------------------------- ##
        S_sPMT_ti = np.ones(len(z_center))
        S_sPMT_ti[1:] = np.exp(- lambda_PMT * np.cumsum(z_root_prop * f_grow[ti]))[:-1]    # shape(z,)

        # ---------------------------- ##
        #     Iterate over layers      ##
        # ---------------------------- ##
        for zi in range(len(z_center)):     

            # -------------------------- ##
            #            Rates           ##
            # -------------------------- ##
            
            # ---------------------------------- CH4 and CO2 productions --------------------------------------- #
            # Decomposition
            Decomp_SOC_F_zi = V_decomp_SOC_F[ti, zi] * Enz[ti, zi] * SOC_F[ti, zi]/(K_decomp_SOC_F + SOC_F[ti, zi]) * g_WFPS[ti, zi]
            
            Decomp_SOC_S_zi = V_decomp_SOC_S[ti, zi] * Enz[ti, zi] * SOC_S[ti, zi]/(K_decomp_SOC_S + SOC_S[ti, zi]) * g_WFPS[ti, zi]

            # Uptake
            Uptake_aero_zi = V_uptake_aero[ti, zi] * MIC_aero[ti, zi] * DOC[ti, zi]/(K_uptake_aero + DOC[ti, zi]) * oxy_eff[ti, zi] * g_WFPS[ti, zi]
            
            Uptake_ana_zi = V_uptake_ana[ti, zi] * MIC_ana[ti, zi] * DOC[ti, zi]/(K_uptake_ana + DOC[ti, zi]) * (1 - oxy_eff[ti, zi]) * g_WFPS[ti, zi]

            # Production of CH4 and CO2
            Prod_CO2_aero_zi = Uptake_aero_zi * (1 - CUE_aero)
            Prod_CO2_ana_zi = Uptake_ana_zi * (1 - CUE_ana) * 1/2
            
            Prod_CH4_zi = Uptake_ana_zi * (1 - CUE_ana) * 1/2

            # Enzyme production
            EnzProd_aero_zi = r_EnzProd_aero * MIC_aero[ti, zi]

            EnzProd_ana_zi = r_EnzProd_ana * MIC_ana[ti, zi]

            # Enzyme turnover
            EnzLoss_zi = r_EnzLoss * Enz[ti, zi]

            # Microbial Death
            Death_aero_zi = r_death_aero * MIC_aero[ti, zi]
            Death_ana_zi = r_death_ana * MIC_ana[ti, zi]

            # ----------------------- CH4  Utilisation and Transport Processes -------------------------- #
            # Methanotrophy
            MIC_meth_zi = Eta * MIC_aero[ti, zi]

            Oxid_CH4_zi = V_oxid[ti, zi] * MIC_meth_zi * CH4_w[zi]/(K_CH4 + CH4_w[zi]) * oxy_eff[ti, zi]

            # Diffusion
            Q_diff_CH4_zi = V_diff * Eff_D_CH4[ti, zi]/((z_center[zi] + z_u)/(z_center[0] + z_u))**2 * CH4[ti, zi]

            if zi == 0:
                S_sOX_zi = 1.0
            else:
                S_sOX_zi = np.exp(- lambda_ox * np.sum(Bulk_oxid_in_layers_ti[:zi]))

            Q_diff_CH4_oxid_zi = Q_diff_CH4_zi * (1 - S_sOX_zi)

            Q_diff_CH4_PMT_zi = Q_diff_CH4_zi * S_sOX_zi * (1 - S_sPMT_ti[zi])
            Q_diff_CH4_PMT_oxid_zi = Q_diff_CH4_PMT_zi * P_ox
            Q_diff_CH4_PMT_emit_zi = Q_diff_CH4_PMT_zi * (1 - P_ox)

            Q_diff_CH4_emit_zi = Q_diff_CH4_zi * S_sOX_zi * S_sPMT_ti[zi]

            # Ebullition
            if WFPS[ti, zi] >= 0.9 and CH4_w[zi] >= C_thresh[ti, zi]:                                                                                                                                     
                
                Q_ebull_CH4_zi = V_ebull * (CH4_w[zi] - C_thresh[ti, zi]) * w_g[ti, zi]               # unit: mg C/m^3 soil/h 
            
            else:
                
                Q_ebull_CH4_zi = 0.0

            # PMT (CH4)
            Q_PMT_CH4_zi = V_PMT * CH4[ti, zi] * z_root_prop[zi] * f_grow[ti]

            Q_PMT_CH4_oxid_zi = Q_PMT_CH4_zi * P_ox
            Q_PMT_CH4_emit_zi = Q_PMT_CH4_zi * (1 - P_ox)

            # ----------------------- CO2  Utilisation and Transport Processes -------------------------- #
            # Diffusion
            Q_diff_CO2_zi = V_diff * Eff_D_CO2[ti, zi]/((z_center[zi] + z_u)/(z_center[0] + z_u))**2 * CO2[ti, zi]

            # PMT (CO2)
            Q_PMT_CO2_zi = V_PMT * CO2[ti, zi] * z_root_prop[zi] * f_grow[ti]

            # ---------------------------- ##
            #     Store Rates in layers    ##
            # ---------------------------- ##
            Decomp_SOC_F_ti[zi] = Decomp_SOC_F_zi
            Decomp_SOC_S_ti[zi] = Decomp_SOC_S_zi
            Uptake_aero_ti[zi] = Uptake_aero_zi
            Uptake_ana_ti[zi] = Uptake_ana_zi
            EnzProd_aero_ti[zi] = EnzProd_aero_zi
            EnzProd_ana_ti[zi] = EnzProd_ana_zi
            EnzLoss_ti[zi] = EnzLoss_zi
            Death_aero_ti[zi] = Death_aero_zi
            Death_ana_ti[zi] = Death_ana_zi

            Prod_CH4_ti[zi] = Prod_CH4_zi
            Oxid_CH4_ti[zi] = Oxid_CH4_zi
            Q_diff_CH4_oxid_ti[zi] = Q_diff_CH4_oxid_zi
            Q_diff_CH4_PMT_oxid_ti[zi] = Q_diff_CH4_PMT_oxid_zi
            Q_diff_CH4_PMT_emit_ti[zi] = Q_diff_CH4_PMT_emit_zi
            Q_diff_CH4_emit_ti[zi] = Q_diff_CH4_emit_zi
            Q_ebull_CH4_ti[zi] = Q_ebull_CH4_zi
            Q_PMT_CH4_oxid_ti[zi] = Q_PMT_CH4_oxid_zi
            Q_PMT_CH4_emit_ti[zi] = Q_PMT_CH4_emit_zi

            Prod_CO2_aero_ti[zi] = Prod_CO2_aero_zi
            Prod_CO2_ana_ti[zi] = Prod_CO2_ana_zi
            Q_diff_CO2_ti[zi] = Q_diff_CO2_zi
            Q_PMT_CO2_ti[zi] = Q_PMT_CO2_zi

        # --------------------------------------------------------------- #
        #      Fluxes at timestep ti   single value, unit: mgC/m^2/h      #
        # --------------------------------------------------------------- #
        # CH4       
        F_diff_CH4_emit_ti = np.sum(Q_diff_CH4_emit_ti * dzsoil)
        F_ebull_CH4_ti = np.sum(Q_ebull_CH4_ti * dzsoil)
        
        if WFPS[ti, 0] >= 0.9:     # if 0th layer WFPS >= 0.9
            F_soil_CH4_ti = F_diff_CH4_emit_ti + F_ebull_CH4_ti
        else:
            F_soil_CH4_ti = F_diff_CH4_emit_ti

        F_plant_CH4_ti =  np.sum(Q_PMT_CH4_emit_ti * dzsoil + Q_diff_CH4_PMT_emit_ti * dzsoil)   

        # CO2
        F_soil_CO2_ti = np.sum(Q_diff_CO2_ti * dzsoil)
        F_plant_CO2_ti = np.sum(Q_PMT_CO2_ti * dzsoil)

        # ------------------------------------------------------------------------- ##
        #                                   ODE                                     ##
        # ------------------------------------------------------------------------- ##
        dSOC_F_dt = Lit_input[ti] - Decomp_SOC_F_ti                 # numpy array, shape(z,)
        dSOC_S_dt = (1 - resp) * Decomp_SOC_F_ti - Decomp_SOC_S_ti + Death_aero_ti + Death_ana_ti          

        dDOC_dt = resp * Decomp_SOC_F_ti + Decomp_SOC_S_ti - Uptake_aero_ti - Uptake_ana_ti + EnzLoss_ti

        dMIC_aero_dt = Uptake_aero_ti * CUE_aero - Death_aero_ti - EnzProd_aero_ti
        dMIC_ana_dt = Uptake_ana_ti * CUE_ana - Death_ana_ti - EnzProd_ana_ti
        
        dEnz_dt = EnzProd_aero_ti + EnzProd_ana_ti - EnzLoss_ti

        # CH4
        dCH4_dt = Prod_CH4_ti - Oxid_CH4_ti \
                    - (Q_diff_CH4_oxid_ti + (Q_diff_CH4_PMT_oxid_ti + Q_diff_CH4_PMT_emit_ti) + Q_diff_CH4_emit_ti) \
                        - Q_ebull_CH4_ti \
                            - (Q_PMT_CH4_oxid_ti + Q_PMT_CH4_emit_ti)

        # CO2
        Q_diff_CH4_oxid_to_CO2 = np.dot(Q_diff_CH4_oxid_ti, Q_diff_Oxid_distri_matrix_ti)               # numpy array, shape(z,)
        Q_diff_CH4_PMT_oxid_to_CO2 = np.dot(Q_diff_CH4_PMT_oxid_ti, Q_diff_PMT_Oxid_distri_matrix_ti)
        
        dCO2_dt = Prod_CO2_aero_ti + Prod_CO2_ana_ti + Oxid_CH4_ti \
                    + Q_diff_CH4_oxid_to_CO2 \
                        + Q_diff_CH4_PMT_oxid_to_CO2 \
                            + Q_PMT_CH4_oxid_ti \
                                - Q_diff_CO2_ti \
                                    - Q_PMT_CO2_ti                 # numpy array, shape(1,z)


        # ------------------------------------------------------------------------ ##
        #                         State Variable Update                            ##
        # ------------------------------------------------------------------------ ##
        SOC_F_ti1 = SOC_F[ti] + dt * dSOC_F_dt      # numpy array, shape(z,)
        SOC_S_ti1 = SOC_S[ti] + dt * dSOC_S_dt      
        DOC_ti1 = DOC[ti] + dt * dDOC_dt
        MIC_aero_ti1 = MIC_aero[ti] + dt * dMIC_aero_dt
        MIC_ana_ti1 = MIC_ana[ti] + dt * dMIC_ana_dt
        Enz_ti1 = Enz[ti] + dt * dEnz_dt

        CH4_ti1 = CH4[ti] + dt * dCH4_dt

        if WFPS[ti, 0] < 0.9:     # 0th layer is not saturated layer
            Ebull_receive_index = len(z_center) - (np.sum(WFPS[ti] >= 0.9) + 1)
            CH4_ti1[Ebull_receive_index] = CH4_ti1[Ebull_receive_index] + F_ebull_CH4_ti/dzsoil[Ebull_receive_index]

        CO2_ti1 = CO2[ti] + dt * dCO2_dt            # numpy array, shape(z,)
        
        # Constrain the minimum and maximum values of S.V.s
        SOC_F_ti1 = np.clip(SOC_F_ti1, 1e-6, 1e11)   # numpy array, shape(z,)
        SOC_S_ti1 = np.clip(SOC_S_ti1, 1e-6, 1e12)    
        DOC_ti1 = np.clip(DOC_ti1, 1e-6, 1e9)
        MIC_aero_ti1 = np.clip(MIC_aero_ti1, 1e-6, 1e9)
        MIC_ana_ti1 = np.clip(MIC_ana_ti1, 1e-6, 1e9)
        Enz_ti1 = np.clip(Enz_ti1, 1e-6, 1e9)
        CH4_ti1 = np.clip(CH4_ti1, 1e-6, 1e9)
        CO2_ti1 = np.clip(CO2_ti1, 1e-6, 1e9)

        # -------------------------------------------------------- #
        #         Append State Variable values at t_i+1            #
        # -------------------------------------------------------- #
        SOC_F[ti + 1] = SOC_F_ti1
        SOC_S[ti + 1] = SOC_S_ti1
        DOC[ti + 1] = DOC_ti1
        MIC_aero[ti + 1] = MIC_aero_ti1
        MIC_ana[ti + 1] = MIC_ana_ti1
        Enz[ti + 1] = Enz_ti1
        CH4[ti + 1] = CH4_ti1
        CO2[ti + 1] = CO2_ti1

        # -------------------------------------------------------- #
        #                  Append Fluxes from ti                   #
        # -------------------------------------------------------- #
        F_soil_CH4[ti] = F_soil_CH4_ti
        F_plant_CH4[ti] = F_plant_CH4_ti
        F_soil_CO2[ti] = F_soil_CO2_ti
        F_plant_CO2[ti] = F_plant_CO2_ti        

    return (SOC_F, SOC_S, DOC, MIC_aero, MIC_ana, Enz, CH4, CO2), (F_soil_CH4, F_plant_CH4, F_soil_CO2, F_plant_CO2) 
