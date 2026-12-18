import numpy as np
import pandas as pd
import scipy.integrate as integrate
import matplotlib.pyplot as plt

from Dual_Mic_func import precompute, pack_scalars, DUAL_MIC_SA

# # ----------------------------------------------------------------------------------------------------------- #
# #                                        Observations for Calibration                                         #
# # ----------------------------------------------------------------------------------------------------------- #
# # Soil CH4 Flux
# Soil_CH4 = pd.read_csv('/Users/janice/Documents/TropMethane/Data/Nottingham_data/Fluxes/Hardwood/'
#                        'Hardwood_Soil_CH4_outliers_removed.csv', header = 0, index_col = 0, usecols = [0,3])

# Soil_CH4.index = pd.to_datetime(Soil_CH4.index)

# # Tree CH4 Flux
# Tree_CH4 = pd.read_excel('/Users/janice/Documents/TropMethane/Data/Nottingham_data/Fluxes/Hardwood/'
#                        'Tree_CH4/Tree_emission_months_over_plots.xlsx', header = 0, index_col = 0)

# Tree_CH4 = Tree_CH4.loc['Mean (mg C/m^2 soil/h)']

# # Soil CO2 Flux
# Soil_CO2 = pd.read_csv('/Users/janice/Documents/TropMethane/Data/Nottingham_data/Fluxes/Hardwood/'
#                        'Hardwood_Soil_CO2_outliers_removed.csv', header = 0, index_col = 0, usecols = [0,3])

# Soil_CO2.index = pd.to_datetime(Soil_CO2.index)

# Soil_CO2 = Soil_CO2 * 0.9154

## -------------------------------------------------------------------------------------------------------- ##
##                   Model Inputs & Driving (2024-01-10 12:00:00 - 2025-04-09 21:00:00)                     ##
## -------------------------------------------------------------------------------------------------------- ##
# 1, Soil layers information
dzsoil = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2])            # Unit: m

z_cum = np.cumsum(dzsoil)

z_lower = np.concatenate((np.array([0.0]), z_cum[:-1]))
z_upper = z_cum

z_center = []

for i in range(len(dzsoil)-1):
    center_i = 1/2 * dzsoil[i+1] + z_cum[i]
    z_center.append(center_i)

z_center = np.concatenate((np.array([0.1]), np.array(z_center)))         # shape(z,)

# 2, Construct WFPS (ti, zi)  np.array     Unit: unitless           2024-01-10 - 2025-04-09
WTD = pd.read_csv('/Users/janice/Documents/TropMethane/Data/Nottingham_data/WTD/Hardwood/Hardwood_WTD_3h.csv',\
                  parse_dates = [0], index_col = [0], header = 0, dayfirst = True)          # Unit: m, >0 when below water table

WTD.index = pd.to_datetime(WTD.index, format='%Y-%m-%d %H:%M:%S')

Soil_props = pd.read_csv('/Users/janice/Documents/TropMethane/Data/Panama/Ancillaries/Changuinola_BrooksCorey_truncated.csv',\
                         header = 0, index_col = 0)

SWC_sat = Soil_props['theta_s (m^3/m^3)'].values                          # shape (z,)

def Brooks(x, params):       # x: the distance of layer center depth to water table location (m); params: SWRC parameters of this layer
    theta_s, theta_r, sai_b, lambda_ = params
    return np.piecewise(x, [(x <= sai_b), (x > sai_b)], [lambda x: theta_s, lambda x: theta_r + (theta_s - theta_r)*(sai_b/x)**lambda_])

def WTD_to_WFPS(wtd):

    Dist_to_WTD = []             # > 0, WT below a layer (unsaturated layer); <= 0, WT above a layer (saturated layer).  DataFrame,shape(ti, zi)

    for i in range(len(z_center)):
        Dist_to_WTD_Li = wtd - z_center[i]
        Dist_to_WTD_Li = Dist_to_WTD_Li.rename(columns = {'Average (m)': f'L{i}'})    # DataFrame, shape(t,1)
        Dist_to_WTD.append(Dist_to_WTD_Li)

    Dist_to_WTD = pd.concat(Dist_to_WTD, axis = 1)  
    Dist_to_WTD = Dist_to_WTD.to_numpy()            

    SWC_inferred = []
    for i in range(len(z_center)):
        Dist_i = Dist_to_WTD[:, i]           # shape(t,)
        params_i = Soil_props.iloc[i, :].values        # shape(z,)
        SWC_Li = np.where(Dist_i > 0, Brooks(Dist_i, params_i), params_i[0])                        # shape(t,)
        SWC_inferred.append(SWC_Li)

    SWC_inferred = np.stack(SWC_inferred, axis = 1)                           # shape (t, z)

    WFPS = SWC_inferred/SWC_sat                                     # shape(t, z)

    return Dist_to_WTD, WFPS

WTD_spin = WTD.loc[:'2025-01-10 06:00:00']
Dist_to_WTD_spin, WFPS_spin = WTD_to_WFPS(WTD_spin)

Dist_to_WTD_all, WFPS_all = WTD_to_WFPS(WTD)

# 3, SoilT (t, z)  np.array   Unit: °C        2024-01-10 - 2025-04-09 
SoilT_obs = pd.read_csv('/Users/janice/Documents/TropMethane/Data/Nottingham_data/tomst/Hardwood/Hardwood_soilT_3h.csv',\
                    usecols = [0, 1], parse_dates = [0], index_col = 0)

SoilT_obs_spin = SoilT_obs.loc[:'2025-01-10 06:00:00']

SoilT_spin = np.tile(SoilT_obs_spin.values, (1, 6))            # numpy array
SoilT_all = np.tile(SoilT_obs.values, (1, 6))

# 4, LAI (ti,) --> f_grow(ti,) np.array  2024-01-10 - 2025-04-09        (Cheating)
f_grow_spin = np.ones(SoilT_obs_spin.shape[0])
f_grow_all = np.ones(SoilT_obs.shape[0])

# 5, Lit_input (ti, zi)   np.array  2024-01-10 - 2025-04-09
z_root = 1.1
C_root = 1.818

def f_root(z, z_root, C_root):
    return C_root * max((z_root - z) / z_root, 0)

z_root_prop = []

for low, up in zip(z_lower, z_upper):

    z_root_prop_i = max(integrate.quad(f_root, low, up, args=(z_root, C_root))[0], 0)

    z_root_prop.append(z_root_prop_i)

z_root_prop = np.asarray(z_root_prop)    

Lit_flux = pd.read_csv('/Users/janice/Documents/TropMethane/Results/Nottingham/JULES/'
                       'sim5/2000_peatsp_litter/Litter_3h_avg_df.csv', parse_dates = [0], index_col = [0])                          # Unit: mg/m^2/h, shape(t,1)

def Lit_input(Lit_flux):

    Lit_input = []

    for i in range(len(dzsoil)):
        Lit_input.append(Lit_flux.values.flatten() * z_root_prop[i]/dzsoil[i])

    Lit_input = np.stack(Lit_input, axis = 1)              # Unit: mg/m^3/h, shape(t,z)  

    return Lit_input

Lit_flux_spin = Lit_flux.loc[:'2025-01-10 06:00:00']
Lit_input_spin = Lit_input(Lit_flux_spin)

Lit_input_all = Lit_input(Lit_flux)

# Organise all the inputs
inputs_spin = {

    # (1) Soil layers info: 
        'dzsoil': dzsoil,
        'z_center': z_center,
    # (2) WFPS
        'Dist_to_WTD': Dist_to_WTD_spin,
        'SWC_sat': SWC_sat,
        'WFPS': WFPS_spin,
    # (3) SoilT: numpy array, shape(t,z)
        'SoilT': SoilT_spin,
    # (4) LAI --> f_grow
        'f_grow': f_grow_spin,
    # (5) Litter input
        'z_root': z_root,
        'z_root_prop': z_root_prop,
        'Lit_input': Lit_input_spin
}       

inputs_all = {

    # (1) Soil layers info: 
        'dzsoil': dzsoil,
        'z_center': z_center,
    # (2) WFPS
        'Dist_to_WTD': Dist_to_WTD_all,
        'SWC_sat': SWC_sat,
        'WFPS': WFPS_all,
    # (3) SoilT: numpy array, shape(t,z)
        'SoilT': SoilT_all,
    # (4) LAI --> f_grow
        'f_grow': f_grow_all,
    # (5) Litter input
        'z_root': z_root,
        'z_root_prop': z_root_prop,
        'Lit_input': Lit_input_all
}   

## -------------------------------------------------------------------------------------------------------- ##
##                                              Fixed Parameters                                                    ##
## -------------------------------------------------------------------------------------------------------- ##
fixed_params = {

    # --- Batch 1 --- #
    # Oxygen proxy
    'k_oxy': 35,
    'W_crit_ana': 0.82,

    # Water modifier
    'k_water': 20,
    'W_crit_water': 0.45,

    # SOC_F and SOC_S Decomposition
    'Ea_decomp_SOC_F': 47,                       # kJ/mol
    'Ea_decomp_SOC_S': 47,

    # Uptake
    'Ea_uptake_aero': 47,
    'Ea_uptake_ana': 55,

    # Production of CH4 and CO2
    'CUE_aero': 0.27,                               # unitless
    'CUE_ana': 0.15,                                # unitless

    # Methanotrophy
    'Ea_oxid': 49,                              # unitless

    # --- Batch2 --- #
    # Partition of SOC_F
    'resp': 0.68,

    # SOC_F and SOC_S Decomposition
    'V_max_decomp_SOC_F': 3.98e12,
    'V_max_decomp_SOC_S': 1.28e12,
    'K_decomp_SOC_S': 3.13e11,

    # Uptake
    'V_max_uptake_aero': 2.41e10,
    'K_uptake_aero': 4.11e8,
    'V_max_uptake_ana': 2.78e11,

    # Enzyme and microbial turnover
    'r_EnzProd_ana': 6.65e-4,
    'r_EnzLoss': 0.052,
    'r_death_ana': 4.69e-4,

    # Methanotrophy
    'V_max_oxid': 1.33e9,
    'K_CH4': 4688, 

    # Diffusion
    'lambda_PMT': 0.099,

    # PMT
    'P_ox': 0.836

}

## -------------------------------------------------------------------------------------------------------- ##
##                                Valid Parameters extracted from SA results                                ##
## -------------------------------------------------------------------------------------------------------- ##
params_SA = pd.read_csv('/Users/janice/Documents/TropMethane/HPC/DUAL_MIC/Data/V8/LHS_samples_V8.csv', header = 0, index_col = 0)

params_SA = np.array(params_SA.loc[409])

params_SA = {
    'root_oxy': params_SA[0],
    'K_decomp_SOC_F': params_SA[1],
    'K_uptake_ana': params_SA[2],
    'r_EnzProd_aero': params_SA[3],
    'r_death_aero': params_SA[4],  
    'Eta': params_SA[5],
    'V_diff': params_SA[6],
    'lambda_ox': params_SA[7],
    'z_u': params_SA[8],
    'r_CH4': params_SA[9],
    'V_ebull': params_SA[10],
    'V_PMT': params_SA[11],
}

## -------------------------------------------------------------------------------------------------------- ##
##                                 Function Call & Spin & Forward run                                       ##
## -------------------------------------------------------------------------------------------------------- ##
dt = 3
nspin = 50
spin_tol = 0.01
min_spin = 30
check_interval = 5

# Define spin-up check function
def stable_rel_change(new, old, tol=0.01):
    new = np.asarray(new)
    old = np.asarray(old)
    mask = (new > 10) & (old > 10)
    if not np.any(mask):
        return True
    rel_change = np.abs(new[mask] - old[mask]) / old[mask]
    return np.all(rel_change < tol)

def run_forward(params_i):

    # Initial values
    SOC_F0 = np.array([3e5, 3e5, 3e5, 3e5, 3e5, 2e5], dtype = float)
    SOC_S0 = np.array([2e7, 2e7, 2e7, 2e7, 2e7, 2e7], dtype = float)                                           # mg/m^3
    DOC0 = np.array([5000, 7000, 9000, 1e4, 2e4, 1e4], dtype = float)
    MIC_aero0 = np.array([1e5, 8e4, 6e4, 4e4, 1e2, 1e2], dtype = float)
    MIC_ana0 = np.array([1e2, 1e2, 1e2, 1e2, 5e3, 2e3], dtype = float)
    Enz0 = np.array([500, 300, 200, 200, 100, 50], dtype = float)
    CH40 = np.array([100, 100, 100, 200, 1000, 500], dtype = float)
    CO20 = np.array([1e4, 1e4, 5e3, 5e3, 1e3, 500], dtype = float)

    # Spin-up
    timesteps_spin = SoilT_spin.shape[0]

    SOC_F0_spin = [SOC_F0]
    SOC_S0_spin = [SOC_S0]
    DOC0_spin = [DOC0]
    MIC_aero0_spin = [MIC_aero0]
    MIC_ana0_spin = [MIC_ana0]
    Enz0_spin = [Enz0]
    CH40_spin = [CH40]
    CO20_spin = [CO20]

    # Computed ONCE per parameter set, reused for every spin cycle
    pre_terms_spin = precompute(inputs_spin, fixed_params, params_i)
    scalars = pack_scalars(fixed_params, params_i)

    for i in range(nspin):

        SVs, Fluxes = DUAL_MIC_SA(timesteps_spin, dt, \
                                inputs_spin['dzsoil'], inputs_spin['z_center'], inputs_spin['WFPS'], \
                                inputs_spin['f_grow'], inputs_spin['z_root_prop'], inputs_spin['Lit_input'], \
                                SOC_F0_spin[-1], SOC_S0_spin[-1], DOC0_spin[-1], MIC_aero0_spin[-1], MIC_ana0_spin[-1], Enz0_spin[-1], CH40_spin[-1], CO20_spin[-1], \
                                pre_terms_spin, scalars)

        SOC_F0_spin.append(SVs[0][-1, :])
        SOC_S0_spin.append(SVs[1][-1, :])
        DOC0_spin.append(SVs[2][-1, :])
        MIC_aero0_spin.append(SVs[3][-1, :])
        MIC_ana0_spin.append(SVs[4][-1, :])
        Enz0_spin.append(SVs[5][-1, :])
        CH40_spin.append(SVs[6][-1, :])
        CO20_spin.append(SVs[7][-1, :])

        nspin_used = i + 1

        if (i + 1 >= min_spin) and (i + 1 < nspin) and ((i + 1 - min_spin) % check_interval == 0):

            stable = (
                stable_rel_change(SOC_F0_spin[-1], SOC_F0_spin[-2], spin_tol) and
                stable_rel_change(SOC_S0_spin[-1], SOC_S0_spin[-2], spin_tol) and
                stable_rel_change(DOC0_spin[-1], DOC0_spin[-2], spin_tol) and
                stable_rel_change(MIC_aero0_spin[-1], MIC_aero0_spin[-2], spin_tol) and
                stable_rel_change(MIC_ana0_spin[-1], MIC_ana0_spin[-2], spin_tol) and
                stable_rel_change(Enz0_spin[-1], Enz0_spin[-2], spin_tol) and
                stable_rel_change(CH40_spin[-1], CH40_spin[-2], spin_tol) and
                stable_rel_change(CO20_spin[-1], CO20_spin[-2], spin_tol)
            )

            if stable:
                break
        
    # Forward Run
    timesteps_all = SoilT_all.shape[0]

    pre_terms_all = precompute(inputs_all, fixed_params, params_i)
    
    SVs, Fluxes = DUAL_MIC_SA(timesteps_all, dt, \
                            inputs_all['dzsoil'], inputs_all['z_center'], inputs_all['WFPS'], \
                            inputs_all['f_grow'], inputs_all['z_root_prop'], inputs_all['Lit_input'], \
                            SOC_F0_spin[-1], SOC_S0_spin[-1], DOC0_spin[-1], MIC_aero0_spin[-1], MIC_ana0_spin[-1], Enz0_spin[-1], CH40_spin[-1], CO20_spin[-1], \
                            pre_terms_all, scalars)

    return (SOC_F0_spin, SOC_S0_spin, DOC0_spin, MIC_aero0_spin, MIC_ana0_spin, Enz0_spin, CH40_spin, CO20_spin), (SVs, Fluxes), nspin_used

Simu_results = run_forward(params_SA)

## ---------------------------------------------------------------------------------------- ##
##                                              Plots                                       ##
## ---------------------------------------------------------------------------------------- ##
nspin_used = Simu_results[2]

SOC_F0_spin = np.stack(Simu_results[0][0], axis = 0)
SOC_S0_spin = np.stack(Simu_results[0][1], axis = 0)
DOC0_spin = np.stack(Simu_results[0][2], axis = 0)
MIC_aero0_spin = np.stack(Simu_results[0][3], axis = 0)
MIC_ana0_spin = np.stack(Simu_results[0][4], axis = 0)
Enz0_spin = np.stack(Simu_results[0][5], axis = 0)
CH40_spin = np.stack(Simu_results[0][6], axis = 0)
CO20_spin = np.stack(Simu_results[0][7], axis = 0)

# SOC_F
fig1, ax1 = plt.subplots()

for i in range(len(z_center)):
    ax1.plot(
        np.arange(nspin_used + 1),
        SOC_F0_spin[:, i],
        'o-',
        markersize=2,
        label=f'Layer {i}'
    )

ax1.set_xlabel('number of spins')
ax1.set_ylabel('mg/m^3')
ax1.legend()
ax1.set_title('SOC_F spin-up')

plt.show()

# SOC_S
fig2, ax2 = plt.subplots()

for i in range(len(z_center)):
    ax2.plot(
        np.arange(nspin_used + 1),
        SOC_S0_spin[:, i],
        'o-',
        markersize=2,
        label=f'Layer {i}'
    )

ax2.set_xlabel('number of spins')
ax2.set_ylabel('mg/m^3')
ax2.legend()
ax2.set_title('SOC_S spin-up')

plt.show()

# DOC
fig3, ax3 = plt.subplots()

for i in range(len(z_center)):
    ax3.plot(
        np.arange(nspin_used + 1),
        DOC0_spin[:, i],
        'o-',
        markersize=2,
        label=f'Layer {i}'
    )

ax3.set_xlabel('number of spins')
ax3.set_ylabel('mg/m^3')
ax3.legend()
ax3.set_title('DOC spin-up')

plt.show()

# MIC_aero
fig4, ax4 = plt.subplots()

for i in range(len(z_center)):
    ax4.plot(
        np.arange(nspin_used + 1),
        MIC_aero0_spin[:, i],
        'o-',
        markersize=2,
        label=f'Layer {i}'
    )

ax4.set_xlabel('number of spins')
ax4.set_ylabel('mg/m^3')
ax4.legend()
ax4.set_title('MIC_aero spin-up')

plt.show()

# MIC_ana
fig5, ax5 = plt.subplots()

for i in range(len(z_center)):
    ax5.plot(
        np.arange(nspin_used + 1),
        MIC_ana0_spin[:, i],
        'o-',
        markersize=2,
        label=f'Layer {i}'
    )

ax5.set_xlabel('number of spins')
ax5.set_ylabel('mg/m^3')
ax5.legend()
ax5.set_title('MIC_ana spin-up')

plt.show()

# Enz
fig6, ax6 = plt.subplots()

for i in range(len(z_center)):
    ax6.plot(
        np.arange(nspin_used + 1),
        Enz0_spin[:, i],
        'o-',
        markersize=2,
        label=f'Layer {i}'
    )

ax6.set_xlabel('number of spins')
ax6.set_ylabel('mg/m^3')
ax6.legend()
ax6.set_title('Enz spin-up')

plt.show()

# CH4
fig7, ax7 = plt.subplots()

for i in range(len(z_center)):
    ax7.plot(
        np.arange(nspin_used + 1),
        CH40_spin[:, i],
        'o-',
        markersize=2,
        label=f'Layer {i}'
    )

ax7.set_xlabel('number of spins')
ax7.set_ylabel('mg/m^3')
ax7.legend()
ax7.set_title('CH4 spin-up')

plt.show()

# CO2
fig8, ax8 = plt.subplots()

for i in range(len(z_center)):
    ax8.plot(
        np.arange(nspin_used + 1),
        CO20_spin[:, i],
        'o-',
        markersize=2,
        label=f'Layer {i}'
    )

ax8.set_xlabel('number of spins')
ax8.set_ylabel('mg/m^3')
ax8.legend()
ax8.set_title('CO2 spin-up')

plt.show()

# # ------ Plot fluxes ------ #
# --- Simulation --- #
# CH4
F_soil_CH4 = Simu_results[1][1][0]
F_soil_CO2 = Simu_results[1][1][2]

plt.figure(9)
plt.plot(SoilT_obs.index.values, F_soil_CH4)
plt.xlabel('time')
plt.ylabel('mg/m^2/h')
plt.title('CH4 flux')
plt.show()

# CO2
plt.figure(10)
plt.plot(SoilT_obs.index.values, F_soil_CO2)
plt.xlabel('time')
plt.ylabel('mg/m^2/h')
plt.title('CO2 flux')
plt.show()

F_plant_CH4 = Simu_results[1][1][1]
F_plant_CO2 = Simu_results[1][1][3]

plt.figure(11)
plt.plot(SoilT_obs.index.values, F_plant_CH4)
plt.xlabel('time')
plt.ylabel('mg/m^2/h')
plt.title('CH4 flux tree')
plt.show()

# CO2
plt.figure(12)
plt.plot(SoilT_obs.index.values, F_plant_CO2)
plt.xlabel('time')
plt.ylabel('mg/m^2/h')
plt.title('CO2 flux tree')
plt.show()
