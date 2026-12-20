"""Regression check for the implant model (Stage 0 of the variable-electrode-array work).

Runs the real pipeline on a fixed set of cases in a temporary folder (the project's FWD_OUTPUT and
INV_OUTPUT are never touched), then compares the results with saved reference outputs.

    python tests/regression_check.py --make-reference   # save reference outputs (run once, before changing code)
    python tests/regression_check.py                    # rerun and compare with the reference

What it runs:
  1. fwd_model_5 for the synthetic scenarios below -> their threshold and M-level CSVs
  2. fwd_model5_2d on a coarse grid (3 survival x 5 rpos values, both electrode spacings) -> 2D maps
  3. inverse_model_multi3 for the scenarios (using the forward output from step 1) and the subjects
     below (using the project's real 2D maps) -> fitted positions, survival, thresholds, the summary
     CSV and the electrode-selection recommendations
Takes a few minutes. Make the reference on the computer you will compare on: other machines and
package versions can differ in the last digits.
"""
import os
os.environ['MPLBACKEND'] = 'Agg'  # no plot windows; inherited by worker processes
import sys, csv, json, glob, shutil, argparse, tempfile, subprocess, datetime
import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFDIR = os.path.join(PROJECT, 'tests', 'reference')
sys.path.insert(0, PROJECT)

SCENARIOS = ['Gradual80R00', 'RampRposS80', 'RampRposSGradual80', 'subject_2596']  # synthetic, incl. irregular
SCENARIOS += ['RampRposSGradual80_CI24M']  # 22 contacts, 0.75 mm (Cochlear CI24M); needs the project's 0.75 mm 2D maps
SUBJECTS = ['S22', 'S40', 'A039L']  # 0.85 mm with CT, 1.1 mm with CT, workbook (A) subject
COARSE_SURV = np.array([0.1, 0.5, 0.9])
COARSE_RPOS = np.array([-0.8, -0.4, 0.0, 0.4, 0.8])

# Allowed differences (absolute). Rerunning unchanged code on the same machine gives far smaller ones.
TOL = {'threshold_db': 1e-3, 'fit_threshold_db': 1e-2, 'fit_rpos': 1e-3, 'fit_survival': 1e-3, 'summary': 1e-3}


def settings_fingerprint():
    """Model settings that change results. Recorded with the reference so a later mismatch can be
    told apart from a code change."""
    import common_params as cp, inverse_model_multi3 as im
    keys = ['NELEC', 'R_EXT', 'R_INT', 'THRTARG', 'M_level_target', 'ACTR', 'ACT_STDREL', 'sigma_vals', 'all_sigs',
            'TP_SIGMA', 'fit_end_electrodes', 'flank_elect_vary', 'fit_measures', 'all_measures', 'FIELDTABLE']
    s = {k: getattr(cp, k, None) for k in keys}
    s['NEURONS'] = {k: v for k, v in cp.NEURONS.items() if k not in ('nsurvival', 'rlvl')}
    s['CHANNEL'] = {k: v for k, v in cp.CHANNEL.items() if k not in ('number', 'sigma', 'behavior', 'timestamp')}
    s.update({'fit_mode': im.fit_mode, 'fit_tol': im.fit_tol, 'use_minimizer': im.use_minimizer})
    return json.loads(json.dumps(s, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def git_state():
    try:
        rev = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=PROJECT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=PROJECT,
                               capture_output=True, text=True).stdout.strip()
        return rev + (' (with uncommitted changes)' if dirty else '')
    except Exception:
        return 'unknown'


def run_pipeline(work):
    """Run the three steps in folder 'work'; return {relative path: file} of everything to compare."""
    import common_params as cp
    os.chdir(work)
    os.symlink(os.path.join(PROJECT, 'v_tables'), 'v_tables')
    if os.path.exists(os.path.join(PROJECT, 'matplotlibrc')):
        shutil.copy(os.path.join(PROJECT, 'matplotlibrc'), '.')
    os.makedirs(cp.FWDOUTPUTDIR); os.makedirs(cp.INVOUTPUTDIR)
    # the project's real 2D maps are inputs to the inverse model (initial guesses and subject offsets)
    for f in glob.glob(os.path.join(PROJECT, cp.FWDOUTPUTDIR, '*2D_*.csv')):
        shutil.copy(f, cp.FWDOUTPUTDIR)

    print('\n=== 1. forward model (fwd_model_5) ===', flush=True)
    import fwd_model_5
    fwd_model_5.scenarios = SCENARIOS
    fwd_model_5.fwd_model_5('main')
    fwd_files = sorted(glob.glob(cp.FWDOUTPUTDIR + 'FwdModelOutput_*.csv'))

    print('\n=== 2. 2D forward model, coarse grid (fwd_model5_2d) ===', flush=True)
    d2 = os.path.join(work, 'run2d'); os.makedirs(d2); os.chdir(d2)
    os.symlink(os.path.join(PROJECT, 'v_tables'), 'v_tables')
    import fwd_model5_2d as f2d
    f2d.surv_grid_vals, f2d.rpos_grid_vals = COARSE_SURV, COARSE_RPOS
    f2d.n_surv, f2d.n_rpos = len(COARSE_SURV), len(COARSE_RPOS)
    os.makedirs(cp.FWDOUTPUTDIR)
    f2d.fwd_model_2d('main')
    map_files = sorted(glob.glob(os.path.join(d2, cp.FWDOUTPUTDIR, '*2D_*.csv')))
    os.chdir(work)

    print('\n=== 3. inverse model (inverse_model_multi3) ===', flush=True)
    import inverse_model_multi3 as im
    im.scenarios = SCENARIOS + SUBJECTS
    im.unsupervised = True
    real_cpu_count = os.cpu_count
    os.cpu_count = lambda: 2  # one worker: fits run in a fixed order, so results are reproducible
    try:
        im.inverse_model_multi('main')
    finally:
        os.cpu_count = real_cpu_count
    inv_files = sorted(glob.glob(cp.INVOUTPUTDIR + '*_fitResults_*.npy')) + [cp.INVOUTPUTDIR + 'summary_inverse_fit_results.csv']
    sel_files = sorted(glob.glob('elect_select/*.csv'))

    out = {}
    for f in fwd_files: out['fwd/' + os.path.basename(f)] = os.path.abspath(f)
    for f in map_files: out['maps2d/' + os.path.basename(f)] = f
    for f in inv_files: out['inv/' + os.path.basename(f)] = os.path.abspath(f)
    for f in sel_files: out['elect_select/' + os.path.basename(f)] = os.path.abspath(f)
    return out


def numbers_from_csv(path):
    vals = []
    for row in csv.reader(open(path)):
        for x in row:
            x = x.strip().strip('[]')
            for tok in x.split():
                try: vals.append(float(tok))
                except ValueError: pass
    return np.array(vals)


def compare_file(key, ref, new):
    """Return (ok, message) for one output file."""
    if key.startswith('elect_select/'):
        same = open(ref).read() == open(new).read()
        return same, 'identical' if same else 'recommendations differ'
    if key.endswith('.npy'):
        a, b = np.load(ref, allow_pickle=True), np.load(new, allow_pickle=True)
        msgs, ok = [], True
        for name, x, y, tol in (('rpos', a[6][0], b[6][0], TOL['fit_rpos']), ('survival', a[6][1], b[6][1], TOL['fit_survival']),
                                ('MP thr', a[3][0][0], b[3][0][0], TOL['fit_threshold_db']),
                                ('TP thr', a[3][1][0], b[3][1][0], TOL['fit_threshold_db'])):
            x, y = np.asarray(x, float), np.asarray(y, float)
            if x.shape != y.shape:
                return False, f'{name}: shape {x.shape} -> {y.shape}'
            d = np.nanmax(np.abs(x - y)) if np.any(~np.isnan(x)) else 0.0
            if not np.array_equal(np.isnan(x), np.isnan(y)): ok = False; msgs.append(f'{name}: NaN pattern differs')
            ok &= bool(d <= tol); msgs.append(f'{name} {d:.1e}')
        return ok, 'max diff ' + ', '.join(msgs)
    x, y = numbers_from_csv(ref), numbers_from_csv(new)
    if x.shape != y.shape:
        return False, f'{x.size} numbers -> {y.size}'
    tol = TOL['summary'] if 'summary' in key else TOL['threshold_db']
    d = float(np.nanmax(np.abs(x - y))) if x.size and np.any(~np.isnan(x)) else 0.0
    nan_ok = np.array_equal(np.isnan(x), np.isnan(y))
    return (d <= tol and nan_ok), f'max diff {d:.1e}' + ('' if nan_ok else ', NaN pattern differs')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--make-reference', action='store_true', help='save the reference outputs (overwrites any existing)')
    ap.add_argument('--keep', action='store_true', help='keep the temporary run folder')
    args = ap.parse_args()
    if not args.make_reference and not os.path.exists(os.path.join(REFDIR, 'reference_info.json')):
        sys.exit('No reference outputs yet. Run: python tests/regression_check.py --make-reference')

    work = tempfile.mkdtemp(prefix='implant_regression_')
    start = datetime.datetime.now()
    outputs = run_pipeline(work)
    os.chdir(PROJECT)
    settings = settings_fingerprint()
    minutes = (datetime.datetime.now() - start).total_seconds() / 60

    if args.make_reference:
        if os.path.isdir(REFDIR): shutil.rmtree(REFDIR)
        for key, path in outputs.items():
            os.makedirs(os.path.join(REFDIR, os.path.dirname(key)), exist_ok=True)
            shutil.copy(path, os.path.join(REFDIR, key))
        info = {'made': start.isoformat(timespec='seconds'), 'git': git_state(), 'python': sys.version.split()[0],
                'numpy': np.__version__, 'files': sorted(outputs), 'settings': settings}
        json.dump(info, open(os.path.join(REFDIR, 'reference_info.json'), 'w'), indent=1)
        print(f'\nReference saved: {len(outputs)} files in {REFDIR} ({minutes:.1f} min).')
        if not args.keep: shutil.rmtree(work)
        return

    info = json.load(open(os.path.join(REFDIR, 'reference_info.json')))
    print(f'\n=== Comparison with reference made {info["made"]} at {info["git"]} ===')
    n_fail = 0
    for key in sorted(set(info['files']) | set(outputs)):
        if key not in outputs: print(f'  FAIL  {key}: not produced'); n_fail += 1; continue
        if key not in info['files']: print(f'  NEW   {key}: not in reference'); continue
        ok, msg = compare_file(key, os.path.join(REFDIR, key), outputs[key])
        n_fail += not ok
        print(f'  {"ok  " if ok else "FAIL"}  {key}: {msg}')
    changed = {k: (info['settings'].get(k), v) for k, v in settings.items() if info['settings'].get(k) != v}
    if changed:
        print('\n  Note: model settings differ from when the reference was made, so differences may be expected:')
        for k, (a, b) in changed.items(): print(f'    {k}: {a} -> {b}')
    print(f'\n{"PASSED" if n_fail == 0 else f"FAILED: {n_fail} file(s) differ"} ({minutes:.1f} min).')
    if n_fail or args.keep: print('Run folder kept for inspection:', work)
    else: shutil.rmtree(work)
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
