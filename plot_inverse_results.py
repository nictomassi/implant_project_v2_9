#  plot_inverse_results.py
#  This script takes the latest (from common_params.py) run and plots the results

import csv
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import scipy.stats as stats
from itertools import combinations
from common_params import *  # import common values across all models
import subject_data

def select_electrode_conditions(distance, survival, n_deactivate=4, n_focus=7, max_adjacent=2,
                                    no_focus=None, deact_thr=0.1, focus_thr=1.0, no_deactivate=None):
    """Electrode selections for three stimulation conditions, from per-electrode fitted distance and
    neuronal survival (one value per contact, electrode order).

      A: focus up to n_focus electrodes with the greatest distance; nothing deactivated. If focus_thr
         is given, only electrodes with distance strictly greater than focus_thr can be focused (so
         fewer than n_focus, possibly none, may be chosen).
      B: deactivate up to n_deactivate electrodes with the lowest total survival, with no more than
         max_adjacent of the deactivated electrodes consecutive; no focusing. If deact_thr is given,
         only electrodes with survival strictly below deact_thr can be deactivated (so fewer than
         n_deactivate, possibly none, may be chosen).
      C: deactivate the same electrodes as B, and focus up to n_focus remaining (active) electrodes
         with the greatest distance (same focus_thr rule as A).

    Electrodes listed in no_deactivate (0-based indices) are never deactivated. By default: the end
    electrodes (indices 0 and n-1), whose survival is not measured, and the electrodes next to them
    (indices 1 and n-2), which are never deactivated (see objectivefunc_lmfit_all in inverse_model_multi3.py).
    NaN survival -> never deactivated; NaN distance -> never focused. 'Up to': if no valid set of
    n_deactivate exists (NaNs / strict adjacency limit), the largest valid set is used.
    Returns {'A': {'deactivate': idx, 'focus': idx}, 'B': {...}, 'C': {...}} with sorted 0-based
    index arrays (add 1 for electrode numbers)."""
    distance = np.asarray(distance, dtype=float)
    survival = np.asarray(survival, dtype=float)
    last = len(distance) - 1  # index of the last contact
    if no_focus is None:
        no_focus = (0, last)
    if no_deactivate is None:
        no_deactivate = (0, 1, last - 1, last)  # never the end contacts or the ones next to them

    def longest_run(idx):
        run = best = 1
        for a, b in zip(idx[:-1], idx[1:]):
            run = run + 1 if b == a + 1 else 1
            best = max(best, run)
        return best


    def top_distance(eligible):
        # never focus on NaN-distance electrodes or on the end electrodes in no_focus
        excluded = np.union1d(np.flatnonzero(np.isnan(distance)), no_focus)
        if focus_thr is not None:  # only electrodes farther than focus_thr are focus candidates
            with np.errstate(invalid='ignore'):
                excluded = np.union1d(excluded, np.flatnonzero(~(distance > focus_thr)))
        eligible = np.setdiff1d(eligible, excluded)
        return np.sort(eligible[np.argsort(distance[eligible])[::-1][:n_focus]])

    # B: lowest-survival set under the adjacency limit (exhaustive search -> true optimum)
    with np.errstate(invalid='ignore'):  # NaN < deact_thr is False, so NaN is never a candidate
        can_deactivate = ~np.isnan(survival) if deact_thr is None else survival < deact_thr
    candidates = np.setdiff1d(np.flatnonzero(can_deactivate), no_deactivate)  # never electrodes in no_deactivate
    deactivate = np.array([], dtype=int)
    for k in range(min(n_deactivate, len(candidates)), 0, -1):
        valid = [c for c in combinations(candidates, k) if longest_run(c) <= max_adjacent]
        if valid:
            deactivate = np.array(sorted(min(valid, key=lambda c: survival[list(c)].sum())))
            break

    none = np.array([], dtype=int)
    all_el = np.arange(len(distance))
    return {'A': {'deactivate': none, 'focus': top_distance(all_el)},
            'B': {'deactivate': deactivate, 'focus': none},
            'C': {'deactivate': deactivate, 'focus': top_distance(np.setdiff1d(all_el, deactivate))}}



def plot_inverse_results(use_fwd_model, this_case, unsupervised, fit_mode, array=None):
    # array: the run's electrode array name. For arrays whose clinical contact numbers are not 1..n from
    # the apex (Cochlear: 22..1), the plots and the electrode-selection CSV use the clinical numbers.

    # unsupervised: if True, don't show plots
    # Key constants to set
    save_fig = True
    plot_guess = False
    remove_offset = True
    # if True, removes offset value applied to subject data to put values in the range of the 2D map
    plot_ct_uncertainty = False
    ct_vals = []  # to get rid of a warning
    plot_scatter = False
    # fit_end_electrodes comes from common_params.py
    if_plot_program_recs = True
    deact_thr = 0.4  # only electrodes with fitted survival < deact_thr can be deactivated; None = no limit
    focus_thr = 1.0  # only electrodes with fitted distance (1 - rpos, mm) > focus_thr can be focused; None = no limit

    # Open file and load data
    # The npy file holds a list of results; overall_offset_db (dB subtracted from measured subject
    # thresholds before fitting; nan for scenarios) is the last element. Files written before it was
    # added are one element shorter, so fall back to nan for those.
    if not use_fwd_model:
        ct_vals = subject_data.subj_ct_data(this_case)
    data_filename = INVOUTPUTDIR + this_case + '_fitResults_' + fit_mode+'.npy'
    results = np.load(data_filename, allow_pickle=True)
    n_core = 10 if use_fwd_model else 11
    overall_offset_db = results[n_core] if len(results) > n_core else np.nan
    # sig_vals is the [monopolar, tripolar] sigma pair this run was actually fit with. Use it for the
    # title -- common_params.sigma_vals is only the global default and doesn't reflect the sigmas
    # chosen per subject (e.g. from subject_data_xlsx.py).
    if use_fwd_model:
        [sig_vals, rposvals, survvals, thrsim, thrtargs, initvec, [fitrposvals, fitsurvvals],
         _, rpos_err_metric, survivalerrs] = results[:n_core]
    else:
        [sig_vals, rposvals, survvals, thrsim, thrtargs, initvec, [fitrposvals, fitsurvvals],
         _, rpos_err_metric, _, ct_vals] = results[:n_core]

    # Make plots
    nel = len(fitrposvals)  # number of contacts in this run's electrode array
    xvals = np.arange(0, nel) + 1
    l_e = nel - 1  # last electrode to plot
    contact_labels = list(range(1, nel + 1))  # electrode numbers shown, by model index (apical first)
    if array is not None:
        import electrode_arrays as ea
        if ea.get_array(array).n_contacts == nel:
            contact_labels = [int(lab) for lab in ea.get_array(array).labels]
    clinical_numbers = contact_labels != list(range(1, nel + 1))

    # All on one plot
    figrows = 3
    figcols = 1
    fig_consol, axs = plt.subplots(figrows, figcols)
    fig_consol.set_figheight(9)
    fig_consol.set_figwidth(7.5)

    if remove_offset:
        offset = overall_offset_db
    else:
        offset = 0.0

    # Electrodes 2-15 are the ones the fit is scored on. Electrodes 1 and 16 are drawn as open markers:
    # they have no tripolar value, subjects have no measured MP value there, and their fitted position
    # and survival are either copies of their neighbours (fit_end_electrodes False) or set only through their
    # effect on electrodes 2 and 15 (fit_end_electrodes True).
    inner = slice(1, l_e)
    ends = [0, l_e]
    end_style = dict(linestyle='none', marker='o', markerfacecolor='none')
    if not np.isfinite(offset):
        offset = 0.0  # scenarios have no offset (nan)
    mp_fit, mp_meas = np.asarray(thrsim[0][0]) + offset, np.asarray(thrtargs[0][0]) + offset
    tp_fit, tp_meas = np.asarray(thrsim[1][0]) + offset, np.asarray(thrtargs[1][0]) + offset
    axs[0].plot(xvals[inner] + 0.1, mp_fit[inner], marker='o', color='lightblue', label='fit MP')
    axs[0].plot(xvals[inner] - 0.1, mp_meas[inner], marker='o', color='blue', label='measured MP')
    axs[0].plot(xvals[inner] + 0.1, tp_fit[inner], marker='o', color='pink', label='fit TP')
    axs[0].plot(xvals[inner] - 0.1, tp_meas[inner], marker='o', color='red', label='measured TP')
    axs[0].plot(xvals[ends] + 0.1, mp_fit[ends], color='lightblue', label='fit MP, end electrodes (not fitted)', **end_style)

    # mean error over electrodes 2-15 (the offset cancels in the differences)
    mean_thr_err = (np.nanmean(np.abs(mp_fit[inner] - mp_meas[inner])) +
                    np.nanmean(np.abs(tp_fit[inner] - tp_meas[inner]))) / 2.0

    yl = 'Threshold (dB)'
    if flank_elect_vary == True:
        fl_text = '; Flanks vary'
    else:
        fl_text = '; Flanks same'

    if use_fwd_model:
        title_text = ('Known scenario thresholds: ' + this_case + '; mean thr error (dB): ' +
                        '%.2f' % mean_thr_err + fl_text)
    else:
        title_text = ('Subject thresholds: ' + this_case + ' ' + RE_TEXT + ' ' + RI_TEXT + ' ' + TARG_TEXT +
                      '; mean thr error (dB): ' + '%.2f' % mean_thr_err + '\nMP: sigma = %.1f' % sig_vals[0] +
                      ' TP: sigma = %.1f' % sig_vals[1] + fl_text)
    axs[0].set(xlabel='Electrode number', ylabel=yl, title=title_text)
    axs[0].set_xlim(0, nel + 1)
    if clinical_numbers:
        for ax in axs:
            ax.set_xticks(xvals, contact_labels, fontsize=7)
    axs[0].legend(loc='upper right', ncol=2)

    title_text = f'Fit and actual positions; mean position error, e2-{nel - 1} (mm): ' + '%.2f' % rpos_err_metric
    axs[1].plot(xvals[inner] + 0.1, 1 - fitrposvals[inner], marker='o', color='gray', label='fit')
    axs[1].plot(xvals[ends] + 0.1, 1 - fitrposvals[ends], color='gray', label='fit, end electrodes (not measured)',
                **end_style)
    if use_fwd_model:
        axs[1].plot(xvals - 0.1, 1 - rposvals, marker='o', color='black', label='actual')
    elif np.any(ct_vals):
        axs[1].plot(xvals - 0.1, 1 - ct_vals, marker='o', color='black', label='CT estimate')
        if plot_ct_uncertainty:
            axs[1].fill_between(xvals - 0.1, (1 - ct_vals) - ct_uncertainty, (1 - ct_vals) + ct_uncertainty,
                                color='black', alpha=0.1)

    # initvec holds positions then survival: 16 + 16 values with fit_end_electrodes, 14 + 14 (electrodes 2-15) without
    n_side = nel if fit_end_electrodes else nel - 2
    guess_x = xvals if fit_end_electrodes else xvals[inner]
    if plot_guess:
        axs[1].plot(guess_x, 1 - np.asarray(initvec[:n_side]), marker='o', color='purple', label='initial guess')

    axs[1].set(xlabel='Electrode number', ylabel='Electrode distance (mm)', title=title_text)
    axs[1].set_xlim(0, nel + 1)
    axs[1].set_ylim(-0.5, 2)
    axs[1].legend()

    # Survival as the model uses it (surv_full.py): linear between electrode positions, flat beyond the
    # end electrodes.
    title_text = 'Fit survival values'
    prof_x = np.concatenate(([xvals[0] - 0.5], xvals, [xvals[-1] + 0.5]))
    profile = lambda v: np.concatenate(([v[0]], v, [v[-1]]))
    if use_fwd_model:
        axs[2].plot(prof_x, profile(np.asarray(survvals, dtype=float)), color='green', linestyle='--')
        axs[2].plot(xvals, survvals, marker='o', linestyle='none', color='green', label='actual')
    axs[2].plot(prof_x, profile(fitsurvvals), color='black')
    axs[2].plot(xvals[inner], fitsurvvals[inner], marker='o', linestyle='none', color='black', label='fit')
    axs[2].plot(xvals[ends], fitsurvvals[ends], color='black', label='fit, end electrodes (not measured)', **end_style)
    if plot_guess:
        axs[2].plot(guess_x, initvec[n_side:], marker='o', color='purple', label='initial guess')

    axs[2].set(xlabel='Electrode number', ylabel='Fractional neuronal density', title=title_text)
    axs[2].set_xlim(0, nel + 1)
    axs[2].set_ylim(-0.02, 1.02)
    axs[2].legend()
    fig_consol.tight_layout()

    # -- could add plots of error (difference between desired/measured and fitted values)


    if not use_fwd_model:
        if if_plot_program_recs:
            # find and indicate electrodes selected for deactivation
            # deact_recs = select_low_survival(fitsurvvals) + 1  # + 1 because the first 1 available is #1
            # deactivate, focus_comb, focus_only = select_electrodes(fitsurvvals[1:nel-1], 1-fitrposvals[1:nel-1])

            conditions = select_electrode_conditions(1-fitrposvals, fitsurvvals, deact_thr=deact_thr,
                                                     focus_thr=focus_thr)
            if focus_thr is not None:  # show the focus threshold on the distance panel
                axs[1].axhline(focus_thr, color='blue', linestyle='--', linewidth=1, alpha=0.5,
                               label='focus threshold')
                axs[1].legend()

            deactivate = conditions['B']['deactivate']  # deactivate only
            focus_only = conditions['A']['focus']  # focus only
            focus_comb = conditions['C']['focus']  # combined focusing and eactivation
            print('deactivate recs: ', deactivate[:])
            print('focus recs: ', focus_comb[:])
            print('focus only: ', focus_only[:])
            for idx, elec in enumerate(deactivate):
                # Define the ellipse parameters
                # (center_x, center_y), width, height, rotation_angle (in degrees)
                ellipse = Ellipse(xy=(xvals[elec], fitsurvvals[elec]), width=1.2, height=0.1, linewidth=3, angle=0,
                                  edgecolor='red', facecolor='None', alpha=0.5)

                # 3. Add the patch to the axes
                axs[2].add_patch(ellipse)
            # focus_comb
            for idx, elec in enumerate(focus_comb):
                # axs[1].arrow(elec+1, 0, 0, 0.15, width=0.2, head_width=0.1, facecolor='blue')
                axs[1].annotate('', xy=(xvals[elec], 0.3), xytext=(xvals[elec], 0),
                                arrowprops=dict(arrowstyle="->", color="blue", lw=3))

            # focus only the top 7
            # myf_only = np.argsort(1-fitrposvals[1:nel-1], descending=True)[:7] + 1
            for idx, elec in enumerate(focus_only):
                axs[1].plot(xvals[elec]+0.1, 1-fitrposvals[elec], marker='o', color='blue')


            # Save CSV file
            rows = [
                ['Subject:' + this_case],  # a text label line
                ['Electrodes suggested for deactivation'],
                [contact_labels[i] for i in deactivate],  # numeric row (any length)
                ['Focus threshold distance (mm): ' + str(focus_thr)],
                ['Electrodes selected for focusing (with no deactivation'],
                [contact_labels[i] for i in focus_only],
                ['Electrodes selected for focusing (with others deactivated'],
                [contact_labels[i] for i in focus_comb]
            ]
            if clinical_numbers:
                rows.insert(1, [f'Contact numbers are clinical numbers for array {array} (apical contact = {contact_labels[0]})'])


            # if needed, make electrode_selection directory
            if not os.path.isdir(elect_select_dir):
                os.makedirs(elect_select_dir)
            # save selection choices
            elect_sel_file = elect_select_dir + '/electrode_selection_' + this_case + '.csv'
            with open(elect_sel_file, 'w', newline='') as f:
                csv.writer(f).writerows(rows)

    if save_fig:
        save_file_name = INVOUTPUTDIR + this_case + '_fitResultsFig_' + fit_mode + '.png'
        fig_consol.savefig(save_file_name)

    # test correlation figure
    # if not use_fwd_model:
    #     if np.any(ct_vals):
    #         fig2, ax2 = plt.subplots()
    #         ct_dist = 1 - ct_vals[1:l_e]
    #         fit_dist = 1 - fitrposvals[1:l_e]
    #         fig2 = plt.plot(ct_dist, fit_dist, 'o')
    #         ax2.set(xlabel='CT distance (mm)', ylabel='fit distance (mm)')
    #         ax2.set_xlim([0, 2])
    #         ax2.set_ylim([0, 2])
    #         fit_corr = np.corrcoef(ct_dist, fit_dist)
    if not unsupervised:
        plt.show()

    if plot_scatter:
        # second plot, scatter of electrode position and neuronal survival
        fig3, axs3 = plt.subplots(1, 1)
        axs3.plot(1 - fitrposvals, fitsurvvals, 'o', color='green')
        axs3.set_xlabel('fit distance (mm)')
        axs3.set_ylabel('fit density')
        axs3.set_xlim([0, 2])
        axs3.set_ylim([0, 1])
        # now plot initial guesses
        if not fit_end_electrodes:
            axs3.plot(1 - initvec[0:nel-2], initvec[nel-2:], 'o', color='red')
            for i in range(nel-2):
                axs3.plot([1 - fitrposvals[i], 1 - initvec[i]], [fitsurvvals[i], initvec[nel-2 + i]], color='black')

        else:
            axs3.plot(1 - initvec[0:nel], initvec[nel:], 'o', color='red')
            for i in range(nel):
                axs3.plot([1 - fitrposvals[i], 1 - initvec[i]], [fitsurvvals[i], initvec[nel + i]], color='black')

        title_text = this_case + '  Mean position error (mm): ' + '%.2f' % rpos_err_metric
        fig3.suptitle(title_text, fontsize=14)
        axs3.text(1.75, 0.95, 'guess', color='red')
        axs3.text(1.75, 0.9, 'fit', color='green')
        save_file_name = INVOUTPUTDIR + this_case + '_fitResults_scatter.png'
        fig3.savefig(save_file_name, format='png')
        if not unsupervised:
            plt.show()

if __name__ == '__main__':
    use_fwd_model = False
    # case = scenarios[0]
    case = 'A039L'
    # espace = 0.85
    # case = 'RampRposSGradual80'
    # case = 'Gradual80R00'

    unsupervised = False
    fit_mode='combined'
    plot_inverse_results(use_fwd_model, case, unsupervised,fit_mode)
