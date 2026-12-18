# Forward Model Neuron Activation. 8 October 2026 David J. Perkel
# Calculate # of neurons activated and activation profile for a scenario or subject's electrode distance
# and survival data for a given set of stimuli.


import pickle
import datetime
import os
import csv
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

#  These are local to this project
import set_scenario as s_scen
import surv_full
import thr_function as thr_f
import cylinder3d_makeprofile as c3dm
import calc_ecap as c_ecap
from common_params import *
from subject_data_xlsx import subj_thr_data_xlsx

# plot configurations
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

fit_mode = 'combined'

def fwd_model_neuron_act():

    # We depend on voltage and activation tables calculated using
    # voltage_calc.py and saved as a .dat file. the file is specified in common_params.py
    with open(FIELDTABLE, 'rb') as combined_data:
        data = pickle.load(combined_data)
        combined_data.close()

    fp = data[0]
    fp['zEval'] = np.array(fp['zEval'])
    #  v_vals = data[1] #  voltage values not used
    act_vals = data[2]
    GRID['table'] = act_vals

    COCHLEA['res1'] = fp['resInt'] * np.ones(NELEC)  # Note these values do not match those of Goldwyn et al., 2010
    COCHLEA['res2'] = fp['resExt'] * np.ones(NELEC)  # resistivities are in Ohm*cm (conversion to Ohm*mm occurs later)
    GRID['r'] = fp['rspace']  # only 1 of the 3 cylindrical dimensions can be a vector (for CYLINDER3D_MAKEPROFILE)
    # Example of neural activation at threshold (variants of Goldwyn paper) ; using choices for channel, etc.
    # made above.
    # Activation sensitivity is FIXED, as will the number of neurons required for threshold.
    # Therefore, the final current to achieve threshold will vary according to the simple minimization routine.
    avec = np.arange(0, 1.01, .01)  # create the neuron count to neuron spikes transformation
    rlvec = NEURONS['coef'] * (avec ** 2) + (1 - NEURONS['coef']) * avec
    rlvec = NEURONS['neur_per_clust'] * (rlvec ** NEURONS['power'])
    rlvltable = np.stack((avec, rlvec))  # start with the e-field(s) created above, but remove the current scaling
    NEURONS['rlvl'] = rlvltable


    # Construct the simParams structure
    sim_params['electrodes'] = electrodes
    sim_params['channel'] = CHANNEL
    sim_params['grid'] = GRID


    if_plot = True  # Whether to plot the results
    # For A031 data
    sigma_vals = [0.5, 0.9]
    n_sig = len(sigma_vals)
    use_fwd_model = False
    # n_sig = len(all_sigs)

    for scenario in scenarios:
        # Additional setup
        RUN_INFO['scenario'] = scenario
        RUN_INFO['run_time'] = datetime.datetime.now()
        sim_params['run_info'] = RUN_INFO
        COCHLEA['radius'] = np.ones(NELEC) * fp['cylRadius']  # note that '.rpos' is in mm, must fit inside the radius
        sim_params['cochlea'] = COCHLEA

        # if this scenario is a subject, set use_forward_model to be false
        first_let = scenario[0]  # first letter of the scenario
        # TODO note that subsequent code is for A031 only.
        if (first_let == 'A' or first_let == 'S') and scenario[1:3].isnumeric():
            use_fwd_model = False
            print('This scenario, ', scenario, ' appears to be for a subject.')

            # Load electrode distance and neuronal density profile

            # Columns N ('Windowed SGN count) and Q ('dist') of A031_SGN_Data_v2.xlsx; empty cells become NaN
            # custom code for A031
            espace = 0.975
            # df = pd.read_excel('A031_SGN_Data_v2.xlsx', usecols='O,Q,R,S', header=1)
            df_orig = pd.read_excel('Maps_SGNs_Distances_7Dec2026_mod.xlsx', sheet_name='2641-A031', usecols='B,D,F,H,G,I,M,N', header=0)
            df = df_orig[::-1].reset_index(drop=True)  # reverse the order of rows to be apex to base
            elec_pos = df.iloc[:, 0].to_numpy(dtype=float)

            # # compensate for spreadsheet with donor data using 1-based electrode numbering
            st_idx = np.argwhere(elec_pos == 1)[0][0]
            # for idx, val in enumerate(elec_pos[st_idx:]):
            #     elec_pos[idx + st_idx] = np.int64(elec_pos[idx + st_idx] -1)

            sgn_profile = df.iloc[:, 1].to_numpy(dtype=float)
            # sgn_profile = df.iloc[:, 0].to_numpy(dtype=float)  # left over from when we were using a windowed avg

            dist = df.iloc[2:-2, 2].to_numpy(dtype=float)
            A031_thr_mp = df.iloc[:, 7].to_numpy(dtype=float)
            A031_thr_tp = df.iloc[:, 3].to_numpy(dtype=float)
            A031_mcl = df.iloc[:, 6].to_numpy(dtype=float)
            data_filename = INVOUTPUTDIR + scenario + '_fitResults_' + fit_mode + '.npy'
            results = np.load(data_filename, allow_pickle=True)
            n_core = 10 if use_fwd_model else 11
            # overall_offset_db = results[n_core] if len(results) > n_core else np.nan
            # sig_vals is the [monopolar, tripolar] sigma pair this run was actually fit with. Use it for the
            # title -- common_params.sigma_vals is only the global default and doesn't reflect the sigmas
            # chosen per subject (e.g. from subject_data_xlsx.py).

            [sig_vals, rposvals, survvals, thrsim, thrtargs, initvec, [fitrposvals, fitsurvvals],
                 _, rpos_err_metric, _, ct_vals] = results[:n_core]

            # Load stimulus levels for threshold (MP or TP) and/or mcl. Since this is from a subject,
            # get this from the Excel sheet
            # retval = subj_thr_data_xlsx(scenario)
            thr_data = {'thrmp_db': A031_thr_mp, 'thrmp': np.power(10, (A031_thr_mp/20.0)),
                        'thrtp_db': A031_thr_tp, 'thrtp': np.power(10, (A031_thr_tp/20.0)), 'thrtp_sigma': TP_SIGMA,
                        'mcl_db': A031_mcl, 'mcl': np.power(10, (A031_mcl/20.0))}
            # sig_vals = retval[2]
            # espace = retval[3]
            elec_midpoint = GRID['z'][-1]/2.0  # electrode array midpoint
            array_base = -(np.arange(NELEC - 1, -1, -1) * espace)
            array_mid = (array_base[0] + array_base[-1])/2.0
            electrodes['zpos'] = (elec_midpoint - array_mid) + array_base
            # Get survival values for all 330 clusters from the 16 values at electrode positions.
            # Note that surv_full makes the assumption that neuronal density continues past each end electrode
            # at the end electrode value, but in this case, we have real densities beyond the end electrodes
            # So we need to override the values returned by surv_full

            # first normalize to go from # of neurons per "bin" to fractional survival per bin
            prof_tot = np.sum(sgn_profile)
            # norm_tot = len(sim_params['grid']['z'])
            norm_neur_per_elec = 1000 * espace
            sgn_density = sgn_profile / norm_neur_per_elec
            NEURONS['nsurvival'] = surv_full.surv_full(sim_params['electrodes']['zpos'], sgn_density,
                                                       sim_params['grid']['z'], start_bin = st_idx)
            sim_params['neurons'] = NEURONS

            # Calculate neuronal activation profile and total

        else:  # set up for an artificial scenario
            use_fwd_model = True

        # First plot neuronal density
        fig0, axs0 = plt.subplots(1, 1)
        plt.plot(elec_pos, sgn_density, 'bo-', label='SGN')
        axs0.set_xticks(elec_pos[2:-2])
        fig0.suptitle('Fractional neuronal density')
        axs0.set_xlabel('Electrode number')
        axs0.set_ylabel('Fractional neuronal density')

        plt.plot((1, 16), (-0.02, -0.02), 'b-', linewidth=5)
        axs0_5 = axs0.twinx()
        axs0.spines.right.set_visible(True)
        axs0_5.plot(np.arange(NELEC)+1, dist, 'ko')
        axs0_5.set_ylabel('Distance (mm)')
        axs0_5.set_ylim(0, 2.0)
        plt.show()

        # next plot the threshold data at sigma = 0.5
        fig_th, axs_th = plt.subplots(1, 1)
        axs_th.plot(elec_pos, thr_data['thrmp_db'], 'go-', label='Threshold: Sigma = ' + f"{sig_vals[0]:0.1f}")
        axs_th.plot(elec_pos, thr_data['thrtp_db'], 'ro-', label='Threshold: Sigma = ' + f"{sig_vals[1]:0.1f}")
        axs_th.plot(elec_pos, thr_data['mcl_db'], 'bo-', label='MCL')
        axs_th.set_xticks(elec_pos)
        axs_th.set_xlabel('Electrode')
        axs_th.set_ylabel('Stimulus intensity (dB)')
        axs_th.legend()
        plt.plot()
    # Now do the main calculation of neuronal activation for each electrode for the stim levels
        # Additional setup
        RUN_INFO['scenario'] = scenario
        RUN_INFO['run_time'] = datetime.datetime.now()
        COCHLEA['radius'] = np.ones(NELEC) * fp['cylRadius']  # note that '.rpos' is in mm, must fit inside the radius

        # Construct the simParams structure
        sim_params['cochlea'] = COCHLEA
        sim_params['electrodes'] = electrodes
        sim_params['electrodes']['rpos'] = 1-dist
        sim_params['channel'] = CHANNEL
        sim_params['grid'] = GRID
        sim_params['run_info'] = RUN_INFO

        ncounts = np.zeros((n_sig+1, NELEC))
        neural_profile = np.zeros((n_sig+1, NELEC, n_z))
        active_profile = np.zeros((n_sig+1, NELEC, n_z))

        for i in range(NELEC):
            for idx, this_sig in enumerate(sigma_vals):
                sim_params['channel']['sigma'] = this_sig
                if this_sig > 0.0:
                    if i == 0 or i == NELEC - 1:
                        pass
                    else:
                        # get neuron count and neuronal activation for this electrode
                        sim_params['channel']['number'] = i
                        aprofile = c3dm.cylinder3d_makeprofile(act_vals, fp, sim_params)
                        e_field = abs(aprofile)  # uV^2/mm^2
                        ncounts[idx, i], neural_profile[idx, i, :], active_profile[idx, i, :] =(
                            thr_f.thr_function(thr_data['thrmp'][i+st_idx], e_field, sim_params))
                    # print('i = ', i, ' called thr_func with current: ', thr_data['thrtp_db'][i + st_idx])
                else:  # monopolar
                    # get neuron count and neuronal activation for this electrode
                    sim_params['channel']['number'] = i
                    aprofile = c3dm.cylinder3d_makeprofile(act_vals, fp, sim_params)
                    # This is the biophysically correct behavior, to include sidelobes
                    e_field = abs(aprofile)  # uV^2/mm^2
                    ncounts[idx, i], neural_profile[idx, i, :], active_profile[idx, i, :] =(
                        thr_f.thr_function(thr_data['thrmp'][i+st_idx], e_field, sim_params))
                    # print('i = ', i, ' called thr_func with current: ', thr_data['thrmp_db'][i+st_idx], ' ncounts: ',
                    #       ncounts[idx, i])

        # MCL. This is clumsy and repeats code from above.
        this_sig = 0.5
        for i in range(NELEC):
            sim_params['channel']['sigma'] = this_sig
            if this_sig > 0.0 and (i == 0 or i == NELEC - 1):
                pass
            else:
                # get neuron count and neuronal activation for this electrode
                sim_params['channel']['number'] = i
                aprofile = c3dm.cylinder3d_makeprofile(act_vals, fp, sim_params)
                e_field = abs(aprofile)  # uV^2/mm^2
                ncounts[n_sig, i], neural_profile[n_sig, i, :], active_profile[n_sig, i, :] = (
                    thr_f.thr_function(thr_data['mcl'][i + st_idx], e_field, sim_params))
        # prepare the plot
        fig1, axs1 = plt.subplots(1, 1)
        mean_cnt_mp = np.mean(ncounts[0, :])
        mean_cnt_tp = np.mean(ncounts[1, :])
        mean_cnt_mcl = np.mean(ncounts[2, :])
        text = (' Avg # neurons activated\n Thresholds: sigma = ' + str(sigma_vals[0]) + ': ' + f"{mean_cnt_mp:.0f}" +
                '; and sigma = ' + str(sigma_vals[1]) + ': ' + f"{mean_cnt_tp:.0f}" + '. MCL: ' + f"{mean_cnt_mcl:.0f}")
        # text = (' Sigma vals: ' + str(sigma_vals[0]) + ' and ' + str(sigma_vals[1]) + '\nAvg # neurons activated: '
        #     + f"{mean_cnt_mp:.0f}" + '; ' + f"{mean_cnt_tp:.0f}" + ' MCL: ' + f"{mean_cnt_mcl:.0f}")
        fig1.suptitle(scenario + text)
        axs1.set_ylabel('Neurons activated')

        if sigma_vals[0] == 0:
            axs1.plot(np.arange(NELEC)+0.9, ncounts[0, :], 'o', color='green', label="Monopolar")
            axs1.plot(np.arange(NELEC) + 1, ncounts[n_sig, :], 'o', color='blue', label="MCL")
        else:
            axs1.plot(np.arange(NELEC-2) + 1.9, ncounts[0, 1:-1], 'o', color='green', label=("Sigma: " + f"{sigma_vals[0]:.1f}"))
            axs1.plot(np.arange(NELEC-2) + 2, ncounts[n_sig, 1:-1], 'o', color='blue', label="MCL")

        axs1.plot(np.arange(NELEC-2)+2.1, ncounts[1, 1:-1], 'o', color='red', label="Tripolar")

        # Lines indicating means
        axs1.plot([1, 16], [mean_cnt_mp, mean_cnt_mp], '--', color='green')
        axs1.plot([1, 16], [mean_cnt_tp, mean_cnt_tp], '--', color='red')
        axs1.plot([1, 16], [mean_cnt_mcl, mean_cnt_mcl], '--', color='blue')
        axs1.set_xlabel('Electrode')
        axs1.legend()

        plt.show()

        # second plot for neural activation
        fig2, axs2 = plt.subplots(1, 1)
        text = ' Active neurons/cluster'
        fig2.suptitle(scenario + text)
        axs2.set_ylabel('Active neurons')
        axs2.set_xlabel('Cochlear position (mm)')
        # axs2.plot(sim_params['grid']['z'], neural_profile[0, 1, :], color='blue')
        axs2.plot(sim_params['grid']['z'], sim_params['neurons']['nsurvival'], color='red')

        # add dots to indicate each bin
        # don't show ends with values of zero
        # Relabel x axis to say Rosenthal's canal
        plt.show()

        # fourth plot: ridgeline of the activation profiles for all electrodes, each offset vertically.
        # One panel per sigma value (MP, TP). Electrode 1 is at the bottom; lower ridges are drawn in
        # front of higher ones. TP end electrodes are not calculated, so they show as flat lines.
        ridge_overlap = 0.6  # 0 = no overlap between neighboring ridges; larger = more overlap
        z = sim_params['grid']['z']
        peak = np.nanmax(neural_profile)
        offset = peak * (1.0 - ridge_overlap) if peak > 0 else 1.0
        active_z = z[np.any(neural_profile > 0.01 * peak, axis=(0, 1))] if peak > 0 else z
        x_lo, x_hi = active_z[0] - 1.0, active_z[-1] + 1.0  # zoom to where anything is activated

        fig3, axs3 = plt.subplots(1, n_sig, sharey=True, figsize=(4.5 * n_sig, 8), squeeze=False)
        fig3.suptitle(scenario + ' activation profiles, all electrodes')
        cmap = plt.get_cmap('viridis')
        for idx, this_sig in enumerate(sigma_vals):
            ax = axs3[0, idx]
            for i in range(NELEC - 1, -1, -1):  # top ridge first so lower ridges overlap it
            # for i in [1]:  # top ridge first so lower ridges overlap it
                if this_sig >= 0 and (i == 0 or i == (NELEC - 1)):
                    pass
                else:  # non end electrodes
                    base = i * offset
                    color = cmap(i / (NELEC - 1))
                    zord = 2 * (NELEC - i)
                    ax.fill_between(z, base, base + neural_profile[idx, i, :], color='white', zorder=zord)
                    ax.plot(z, base + neural_profile[idx, i, :], color=color, lw=1.2, zorder=zord + 1)
                    ax.plot([x_lo, x_hi], [base, base], color='lightgray', lw=0.5, zorder=zord - 1)
                    ax.plot(electrodes['zpos'][i], base, '|', color=color, ms=6, zorder=zord + 1)  # electrode site
                    count_text = f"{ncounts[idx, i]:.0f}"
                    ax.text(25, base, count_text, ha='center', va='bottom', fontsize=12, color='black')
            ax.set_title(('MP' if this_sig == 0 else 'TP') + ' (sigma = %.1f)' % this_sig)
            ax.set_xlabel('Cochlear position (mm)')
            ax.set_xlim(x_lo, x_hi)
            ax.spines[['top', 'right', 'left']].set_visible(False)
        axs3[0, 0].set_yticks(np.arange(NELEC) * offset)
        axs3[0, 0].set_yticklabels(np.arange(NELEC) + 1)
        axs3[0, 0].tick_params(axis='y', length=0)
        axs3[0, 0].set_ylabel('Electrode (ridge height = neurons activated/bin)')
        # vertical scale bar so the ridge heights can be read
        # bar length: the largest 1, 2 or 5 x 10^n that fits in one offset step
        mag = 10.0 ** np.floor(np.log10(offset))
        bar_len = max(m * mag for m in (1, 2, 5) if m * mag <= offset)
        axs3[0, -1].plot([x_hi - 0.3, x_hi - 0.3], [NELEC * offset, NELEC * offset + bar_len], color='black', lw=2,
                         clip_on=False)
        axs3[0, -1].text(x_hi - 0.6, NELEC * offset + bar_len / 2, '%g neurons/bin' % bar_len, ha='right',
                         va='center', fontsize=8)
        axs3[0, 0].set_ylim(-0.3 * offset, (NELEC + 1.2) * offset)
        fig3.tight_layout()
        os.makedirs(FWDOUTPUTDIR, exist_ok=True)
        fig3.savefig(FWDOUTPUTDIR + scenario + '_activation_ridgeline.png', dpi=200)
        axs3[0, 0].text(21, 21, '# neurons', fontsize=12)
        axs3[0, -1].text(21, 21, '# neurons', fontsize=12)
        plt.show()

        # Another plot: neurons activated v. density
        fig_scat, axs_scat = plt.subplots(1, 1)
        axs_scat.plot(sgn_density[3:-3], ncounts[0, 1:-1], 'og', label=r'Thr. $\sigma=0.5$')
        axs_scat.plot(sgn_density[3:-3], ncounts[1, 1:-1], 'or', label=r'Thr. $\sigma=0.9$')
        axs_scat.set_xlabel('Fractional neuronal density')
        axs_scat.set_ylabel('Neurons activated')
        axs_scat.legend()
        plt.show()

        # Another plot: neurons activated v. distance
        fig_scat, axs_scat = plt.subplots(1, 1)
        axs_scat.plot(dist[1:-1], ncounts[0, 1:-1], 'og', label=r'Thr. $\sigma=0.5$')
        axs_scat.plot(dist[1:-1], ncounts[1, 1:-1], 'or', label=r'Thr. $\sigma=0.9$')
        axs_scat.set_xlabel('Electrode distance (mm)')
        axs_scat.set_ylabel('Neurons activated')
        axs_scat.legend()
        plt.show()

        # Another plot: neurons activated v. tripolar threshold
        fig_scat, axs_scat = plt.subplots(1, 1)
        axs_scat.plot(A031_thr_tp[3:-3], ncounts[1, 1:-1], 'or', label=r'Thr. $\sigma=0.9$')
        axs_scat.set_xlabel('Threshold (dB)')
        axs_scat.set_ylabel('Neurons activated')
        axs_scat.legend()


        res = stats.linregress(A031_thr_tp[3:-3], ncounts[1, 1:-1])
        axs_scat.plot((40, 58), ((res.intercept + (40 * res.slope), (res.intercept + (58 * res.slope)))), '.--',
                     color='black')
        plt.show()
        print(f"Slope: {res.slope:.4f} ± {res.stderr:.4f}")
        print(f"Intercept: {res.intercept:.4f} ± {res.intercept_stderr:.4f}")
        print(f"R-squared: {res.rvalue ** 2:.4f}")
        print(f"p-value: {res.pvalue:.4e}")

        # Another plot: neurons activated v. mp-TP difference
        fig_scat, axs_scat = plt.subplots(1, 1)
        axs_scat.plot(A031_thr_tp[3:-3]-A031_thr_mp[3:-3], ncounts[0, 1:-1], 'og', label='MP')
        axs_scat.plot(A031_thr_tp[3:-3]-A031_thr_mp[3:-3], ncounts[1, 1:-1], 'or', label='TP')
        axs_scat.set_xlabel('TP-MP difference (dB)')
        axs_scat.set_ylabel('Neurons activated')
        axs_scat.legend()
        plt.show()

        # Write a csv file
        # outfile = FWDOUTPUTDIR + 'FwdModelOutput_thresh_' + scenario + '.csv'
        # with open(outfile, mode='w') as data_file:
        #     data_writer = csv.writer(data_file, delimiter=',', quotechar='"')
        #     for row in range(0, NELEC):
        #         # TODO Need to have all values of sigma saved on this line. can do brute-force for
        #         # 0, 1 or 2 or 3 values of sigma. Or there must be a pythonic way
        #         if n_sig == 1:
        #             data_writer.writerow([row, surv_vals[row], electrodes['rpos'][row], thr_sim_db[row, 0]])
        #         elif n_sig == 2:
        #             data_writer.writerow([row, surv_vals[row], electrodes['rpos'][row], thr_sim_db[row, 0],
        #                               thr_sim_db[row, 1]])
        #         elif n_sig == 3:
        #             data_writer.writerow([row, surv_vals[row], electrodes['rpos'][row], thr_sim_db[row, 0],
        #                                   thr_sim_db[row, 1], thr_sim_db[row, 2]])
        #         elif n_sig == 4:
        #             data_writer.writerow([row, surv_vals[row], electrodes['rpos'][row], thr_sim_db[row, 0],
        #                                   thr_sim_db[row, 1], thr_sim_db[row, 2], thr_sim_db[row, 3]])
        #         else:
        #             data_writer.writerow([row, surv_vals[row], electrodes['rpos'][row]])
        #
        # data_file.close()



            # save the data



        # Save simParams
        spname = FWDOUTPUTDIR + 'simParams' + scenario
        with open(spname + '.pickle', 'wb') as f:
            pickle.dump(sim_params, f, pickle.HIGHEST_PROTOCOL)
        print('saved: ', spname + '.pickle')
        # Note that this is saving only the last simParams structure from the loops on sigma and in get_thresholds.

        # Plot the results, if desired
        ## TODO -- generalize -- make plots for all types of measures
        # if if_plot:
        #     fig1, ax1 = plt.subplots()
        #     ax1.plot(np.arange(0, NELEC) + 1, thr_sim_db, marker='o')
        #     title_text = 'Threshold ' + scenario
        #     ax1.set(xlabel='Electrode number', ylabel='Threshold (dB)', title=title_text)
        #     plt.show()



if __name__ == '__main__':
    fwd_model_neuron_act()
