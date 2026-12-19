# inferred_v_actual.py
# This script compares a donor's actual neuronal density and electrode distance
# with the inferred values from the forward model

import numpy
from scipy import stats
from subject_data_xlsx import subj_thr_data_xlsx
from common_params import *
import electrode_arrays as ea
import pandas as pd
import matplotlib.pyplot as plt

subject = 'A031'
fit_mode='combined'
n_core = 11
retval = subj_thr_data_xlsx(subject)
thr_data = {'thrmp_db': retval[0], 'thrmp': [], 'thrtp_db': retval[1], 'thrtp': [], 'thrtp_sigma': TP_SIGMA}
sig_vals = retval[2]
espace = ea.get_array(retval[3]).spacing  # retval[3] is the electrode array name



# inferred from model output
data_filename = INVOUTPUTDIR + subject + '_fitResults_' + fit_mode + '.npy'
results = np.load(data_filename, allow_pickle=True)
[sig_vals, rposvals, survvals, thrsim, thrtargs, initvec, [fitrposvals, fitsurvvals],
 _, rpos_err_metric, _, ct_vals] = results[:n_core]

df_orig = pd.read_excel('Maps_SGNs_Distances_7Dec2026_mod.xlsx', sheet_name='2641-A031', usecols='B,D,F,H,G,I,M,N',
                        header=0)
df = df_orig[::-1].reset_index(drop=True)  # reverse the order of rows to be apex to base
elec_pos = df.iloc[:, 0].to_numpy(dtype=float)

st_idx = np.argwhere(elec_pos == 1)[0][0]
# for idx, val in enumerate(elec_pos[st_idx:]):
#     elec_pos[idx + st_idx] = np.int64(elec_pos[idx + st_idx] -1)

sgn_profile = df.iloc[:, 1].to_numpy(dtype=float)
# sgn_profile = df.iloc[:, 0].to_numpy(dtype=float)  # left over from when we were using a windowed avg
neur_per_mm = sim_params['neurons']['neur_per_clust']
norm_neur_per_elec = 1000*espace
sgn_density = sgn_profile / norm_neur_per_elec
dist = df.iloc[2:-2, 2].to_numpy(dtype=float)

fig0, axs0 = plt.subplots(2, 1, sharex=False, figsize=(4, 8))

fig0.suptitle('A031 fit v. actual')
axs0[0].plot(dist, 1-fitrposvals, 'o')
axs0[0].set_xlim([0.2, 1.5])
axs0[0].set_ylim([0.2, 1.5])
axs0[0].set_xlabel('Actual electrode distance')
axs0[0].set_ylabel('Fit electrode distance')

res = stats.linregress(dist, 1-fitrposvals)
axs0[0].plot((0.2, 1.5), ((res.intercept + (0.2*res.slope), (res.intercept + (1.5*res.slope)))), '.--', color='black')
print(f"Slope: {res.slope:.4f} ± {res.stderr:.4f}")
print(f"Intercept: {res.intercept:.4f} ± {res.intercept_stderr:.4f}")
print(f"R-squared: {res.rvalue**2:.4f}")
print(f"p-value: {res.pvalue:.4e}")
axs0[0].text(0.25, 1.45, f"Slope: {res.slope:.2f} ± {res.stderr:.1f}")
axs0[0].text(0.25, 1.35, f"R-squared: {res.rvalue**2:.2f}")
axs0[0].text(0.25, 1.25, f"p-value: {res.pvalue:.3f}" )

axs0[1].plot(sgn_density[2:-2], fitsurvvals, 'o')
axs0[1].set_xlim([-0.1, 1.1])
axs0[1].set_ylim([-0.1, 1.1])
axs0[1].set_xlabel('Actual fractional neuronal survival')
axs0[1].set_ylabel('Fit fractional neuronal survival')

res = stats.linregress(sgn_density[2:-2], fitsurvvals)
axs0[1].plot((0, 1), ((res.intercept + (0*res.slope), (res.intercept + (1*res.slope)))), '.--', color='black')
print(f"Slope: {res.slope:.4f} ± {res.stderr:.4f}")
print(f"Intercept: {res.intercept:.4f} ± {res.intercept_stderr:.4f}")
print(f"R-squared: {res.rvalue**2:.4f}")
print(f"p-value: {res.pvalue:.4e}")
axs0[1].text(0, 1, f"Slope: {res.slope:.2f} ± {res.stderr:.1f}")
axs0[1].text(0, 0.9, f"R-squared: {res.rvalue**2:.2f}")
axs0[1].text(0, 0.8, f"p-value: {res.pvalue:.3f}" )
plt.show()
