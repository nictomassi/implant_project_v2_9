#  plot_nsurvival.py
#  Standalone script: takes the scenario from common_params.py (the first one if `scenarios` is a list),
#  builds sim_params['neurons']['nsurvival'] the same way fwd_model_5.py does, and plots the neuronal
#  density specified at each electrode against the full nsurvival profile along the cochlea.
#
#  Usage:  python plot_nsurvival.py              (uses common_params.scenarios)
#          python plot_nsurvival.py Gradual80R00 (overrides the scenario)

import sys
import numpy as np
import matplotlib.pyplot as plt
import common_params as cp
import set_scenario as s_scen
import surv_full


def get_scenario():
    """Scenario from the command line if given, otherwise from common_params.scenarios
    (a single string, or the first entry of a list/tuple/array)."""
    if len(sys.argv) > 1:
        return sys.argv[1]
    scen = getattr(cp, 'scenarios', None)
    if scen is None:
        raise SystemExit('No scenario: common_params.scenarios is not set (all the "scenarios = " lines are '
                         'commented out). Uncomment one, or pass a scenario name: python plot_nsurvival.py <name>')
    if isinstance(scen, str):
        return scen
    scen = list(np.atleast_1d(scen))
    if not scen:
        raise SystemExit('common_params.scenarios is empty.')
    return str(scen[0])


def build_sim_params(scenario):
    """Electrode positions and nsurvival, computed exactly as in fwd_model_5.py."""
    first_let = scenario[0]
    if first_let in ('A', 'S') and scenario[1:3].isnumeric():
        raise SystemExit(scenario + ' looks like a subject. Subjects have no preset survival values in '
                         'set_scenario.py; choose a synthetic (forward-model) scenario.')

    sim_params = cp.sim_params
    grid = sim_params['grid']
    [surv_vals, rpos_vals, espace] = s_scen.set_scenario(scenario, cp.NELEC)
    surv_vals = np.asarray(surv_vals, dtype=float)

    elec_midpoint = grid['z'][-1] / 2.0  # electrode array midpoint
    array_base = -(np.arange(cp.NELEC - 1, -1, -1) * espace)
    array_mid = (array_base[0] + array_base[-1]) / 2.0
    zpos = (elec_midpoint - array_mid) + array_base

    sim_params['electrodes']['zpos'] = zpos
    sim_params['electrodes']['rpos'] = rpos_vals
    sim_params['neurons']['nsurvival'] = surv_full.surv_full(zpos, surv_vals, grid['z'], 0)
    sim_params['run_info']['scenario'] = scenario
    return sim_params, surv_vals, espace


def plot_nsurvival(scenario, save_fig=True, show=True):
    sim_params, surv_vals, espace = build_sim_params(scenario)
    z = sim_params['grid']['z']
    zpos = sim_params['electrodes']['zpos']
    nsurv = sim_params['neurons']['nsurvival']

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(z, nsurv, color='gray', lw=1.5, label="sim_params['neurons']['nsurvival']")
    ax.plot(zpos, surv_vals, 'o', color='black', ms=6, label='scenario density at electrodes')
    for i, (zp, sv) in enumerate(zip(zpos, surv_vals)):
        ax.annotate(str(i + 1), (zp, sv), textcoords='offset points', xytext=(0, 7),
                    ha='center', fontsize=7, color='dimgray')

    ax.set_xlabel('Position along cochlea, z (mm)')
    ax.set_ylabel('Fractional neuronal density')
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlim(z[0], z[-1])
    ax.set_title('Neuronal density vs. nsurvival: ' + scenario + '  (electrode spacing %.2f mm)' % espace)
    ax.legend(loc='lower right', frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()

    # sanity check: nsurvival at the grid point nearest each electrode should match the scenario value
    idx = [np.argmin(np.abs(z - zp)) for zp in zpos]
    max_diff = np.nanmax(np.abs(nsurv[idx] - surv_vals))
    print('Scenario: %s  | %d grid points | max |nsurvival - density| at electrodes: %.4f'
          % (scenario, len(z), max_diff))

    if save_fig:
        fname = 'nsurvival_' + scenario + '.png'
        fig.savefig(fname, dpi=150)
        print('Saved ' + fname)
    if show:
        plt.show()
    return fig


if __name__ == '__main__':
    plot_nsurvival(get_scenario())
