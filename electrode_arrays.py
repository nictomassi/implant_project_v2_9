# electrode_arrays.py
# Electrode array geometry for the implant model, read from Electrode_array_list.xlsx.
#
# Workbook layout (one sheet per manufacturer or array):
#   'AB'        one row per Advanced Bionics array: Array, Espacing (mm), Length. All AB arrays are
#               taken to have AB_N_CONTACTS (16) equally spaced contacts; the sheet does not list a count.
#   'CI24', 'CI24M', 'CI22', 'CI22M' (Cochlear): one row per contact, ordered apex to base, with the
#               clinical contact number (22 = most apical) and the spacing (mm) to the next contact
#               toward the base. The basal contact (1) has no spacing. Length (mm) on the first row.
#   'Caselist'  Donor -> array name ('CI24', 'AB 1J', ...).
# Any other sheet with the Cochlear layout is read as an array named after the sheet.
#
# Conventions used by the model:
#   positions  contact positions in mm along the array, apex to base, first contact at 0
#   model electrode index 0 = most apical contact. AB contact 1 and Cochlear contact 22 are apical, so
#   'labels' holds each array's clinical contact numbers in model order.
#   z positions on the model grid: the array is centred on the grid's midpoint (place_array), as the
#   model has always done.

from functools import lru_cache
from pathlib import Path
import numpy as np

ARRAY_FILE = Path(__file__).parent / 'Electrode_array_list.xlsx'
AB_N_CONTACTS = 16


class ElectrodeArray:
    def __init__(self, name, positions, labels, length=None, source='', spacing=None):
        self.name = name
        self.spacing = spacing  # the listed spacing (mm) if all gaps are equal, else None
        self.positions = np.asarray(positions, dtype=float)  # mm from the apical contact, apex -> base
        self.labels = list(labels)                           # clinical contact numbers, model order
        self.length = length                                 # array length (mm) as listed, if any
        self.source = source

    @property
    def n_contacts(self):
        return len(self.positions)

    @property
    def gaps(self):
        return np.diff(self.positions)

    def uniform_spacing(self, tol=1e-9):
        """The spacing (mm) if all gaps are equal, else None."""
        g = self.gaps
        return float(g[0]) if len(g) and np.all(np.abs(g - g[0]) < tol) else None

    def __repr__(self):
        sp = self.uniform_spacing()
        geom = f'uniform {sp} mm' if sp is not None else f'gaps {self.gaps.min():.2f}-{self.gaps.max():.2f} mm'
        return f'<ElectrodeArray {self.name}: {self.n_contacts} contacts, {geom}, span {self.positions[-1]:.2f} mm>'


def _rows(ws):
    return [r for r in ws.iter_rows(values_only=True) if any(v is not None for v in r)]


@lru_cache(maxsize=None)
def _load(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    arrays, cases = {}, {}
    for ws in wb.worksheets:
        rows = _rows(ws)
        title = ws.title.strip()
        if not rows:
            continue
        if title == 'Caselist':
            for donor, arr in rows[1:]:
                cases[donor] = str(arr).strip() if arr is not None else None
        elif title == 'AB':
            for name, spacing, length in (r[:3] for r in rows[1:]):
                if name is None or spacing is None:
                    continue
                full = 'AB ' + str(name).strip()
                arrays[full] = ElectrodeArray(full, uniform_positions(AB_N_CONTACTS, spacing),
                                              range(1, AB_N_CONTACTS + 1), length, f'{path.name}:AB', float(spacing))
        else:  # one row per contact, apex to base: contact number, spacing to next contact toward base
            body = [r for r in rows[1:] if r[0] is not None]
            numbers = [int(r[0]) for r in body]
            gaps = [r[1] for r in body[:-1]]
            if any(g is None for g in gaps) or body[-1][1] is not None:
                raise ValueError(f'{path.name}, sheet {title}: every contact but the last (basal) one needs '
                                 f'a spacing, and the last must have none')
            positions = np.concatenate(([0.0], np.cumsum(np.asarray(gaps, dtype=float))))
            uniform = float(gaps[0]) if all(g == gaps[0] for g in gaps) else None
            arrays[title] = ElectrodeArray(title, positions, numbers, body[0][2], f'{path.name}:{title}', uniform)
    return arrays, cases


def all_arrays(path=ARRAY_FILE):
    """{name: ElectrodeArray} for every array in the workbook."""
    return dict(_load(Path(path))[0])


def get_array(name, path=ARRAY_FILE):
    arrays = _load(Path(path))[0]
    if name not in arrays:
        raise KeyError(f'No electrode array named {name!r} in {Path(path).name}. Available: {sorted(arrays)}')
    return arrays[name]


def array_for_donor(donor, path=ARRAY_FILE):
    """Array name listed for a donor on the Caselist sheet (None if blank or not listed)."""
    return _load(Path(path))[1].get(donor)


def array_for_espace(espace, n_contacts, path=ARRAY_FILE, tol=1e-9):
    """An array in the workbook with n_contacts equally spaced contacts at espace (mm), or None."""
    for arr in _load(Path(path))[0].values():
        sp = arr.uniform_spacing()
        if arr.n_contacts == n_contacts and sp is not None and abs(sp - espace) < tol:
            return arr
    return None


def uniform_positions(n_contacts, espace):
    return np.arange(n_contacts) * float(espace)


def place_array(positions, grid_z, spacing=None):
    """z position (mm) of each contact on the model grid, with the array centred on the grid's midpoint.

    For a uniformly spaced array, pass its spacing: the positions are then computed with exactly the
    arithmetic the model used before electrode arrays were read from the workbook. That matters: a
    1.1 mm 16-contact array ends exactly halfway between two 0.01 mm grid points, so a rounding
    difference of ~1e-15 mm moves where surv_full.py starts its flat survival extension by one grid step.
    """
    p = np.asarray(positions, dtype=float)
    if spacing is not None:
        base = -(np.arange(len(p) - 1, -1, -1) * spacing)  # as in the original model code
    else:
        base = p - p[-1]
    return (grid_z[-1] / 2.0 - (base[0] + base[-1]) / 2.0) + base


def zpos_for_espace(espace, n_contacts, grid_z, path=ARRAY_FILE):
    """z positions for a uniformly spaced array, given its spacing as the model specifies it now
    (scenarios and subjects give an espace). Uses the workbook's array with that spacing and contact
    count where there is one, otherwise a uniform array of n_contacts at espace."""
    arr = array_for_espace(espace, n_contacts, path)
    positions = arr.positions if arr is not None else uniform_positions(n_contacts, espace)
    return place_array(positions, grid_z, spacing=arr.spacing if arr is not None else espace)


def zpos_for_array(name, grid_z, n_expected=None, path=ARRAY_FILE):
    """z positions (mm) on the model grid of the named array's contacts, centred on the grid.
    n_expected: if given, raise unless the array has that many contacts."""
    arr = get_array(name, path)
    if n_expected is not None and arr.n_contacts != n_expected:
        raise ValueError(f'Array {name!r} has {arr.n_contacts} contacts, not {n_expected}.')
    return place_array(arr.positions, grid_z, spacing=arr.spacing)


def map_spacing(name, path=ARRAY_FILE):
    """The spacing (mm) of a uniformly spaced array. Raises for a non-uniform array (CI22, CI24): use
    contact_gaps / contact_map_labels, which give each contact its own 2D map."""
    sp = get_array(name, path).spacing
    if sp is None:
        raise ValueError(f'Array {name!r} is not uniformly spaced; use contact_map_labels() for its 2D maps.')
    return sp


# --- Per-contact 2D maps ---------------------------------------------------------------------------
# A 2D map (threshold over uniform survival x rpos) depends only on the stimulated contact and its two
# neighbours (the tripolar flankers), i.e. on the pair of gaps (apical gap, basal gap) around the
# contact. Each contact therefore gets the map for its own gap pair. Contacts with the same pair share a
# map file: a uniform array needs a single map (the '_espace_XXX' maps the model has always used); CI22
# needs three, CI24 about twenty. The end contacts have one neighbour only; they get the map for their
# single gap on both sides (only their monopolar threshold is used, and they are not fitted).
GAP_DECIMALS = 4  # gaps from the workbook are given to 0.01 mm; rounding removes floating-point noise


def contact_gaps(name, path=ARRAY_FILE):
    """[(apical gap, basal gap)] in mm for each contact of the array, in model order."""
    arr = get_array(name, path)
    if arr.spacing is not None:  # uniform: the listed spacing exactly, as the maps have always used
        return [(arr.spacing, arr.spacing)] * arr.n_contacts
    g = [round(float(x), GAP_DECIMALS) for x in arr.gaps]
    return [(g[0], g[0])] + [(g[i - 1], g[i]) for i in range(1, len(g))] + [(g[-1], g[-1])]


def gap_pair_label(apical_gap, basal_gap):
    """File-name suffix of the 2D maps for a contact with these gaps: spacing_label() when the two gaps
    are equal ('_espace_085'), otherwise '_gaps_085_095' (apical gap first)."""
    if abs(apical_gap - basal_gap) < 1e-9:
        return spacing_label(apical_gap)
    return '_gaps_' + spacing_label(apical_gap)[len('_espace_'):] + '_' + spacing_label(basal_gap)[len('_espace_'):]


def contact_map_labels(name, path=ARRAY_FILE):
    """The 2D-map file suffix for each contact of the array, in model order."""
    return [gap_pair_label(a, b) for a, b in contact_gaps(name, path)]


def gap_pairs_for_arrays(names, path=ARRAY_FILE):
    """The distinct (apical gap, basal gap) pairs needed for the maps of the named arrays, in order of
    first appearance."""
    pairs = []
    for name in names:
        for pr in contact_gaps(name, path):
            if not any(gap_pair_label(*pr) == gap_pair_label(*q) for q in pairs):
                pairs.append(pr)
    return pairs


def zpos_for_gap_pair(apical_gap, basal_gap, n_contacts, grid_z, path=ARRAY_FILE):
    """z positions of an n_contacts array, centred on the grid, whose middle contact (index
    n_contacts // 2 - 1, the one the 2D forward model stimulates) has these gaps on its apical and basal
    sides. Equal gaps give exactly the uniform array zpos_for_espace() gives."""
    if abs(apical_gap - basal_gap) < 1e-9:
        return zpos_for_espace(apical_gap, n_contacts, grid_z, path)
    mid = n_contacts // 2 - 1
    gaps = [apical_gap] * mid + [basal_gap] * (n_contacts - 1 - mid)
    return place_array(np.concatenate(([0.0], np.cumsum(gaps))), grid_z)


def spacing_label(espace):
    """File-name suffix for an electrode spacing: 0.85 -> '_espace_085', 1.1 -> '_espace_110',
    0.975 -> '_espace_0975', 2.2 -> '_espace_220' (the labels the model has always used)."""
    digits = f'{float(espace):.3f}'.replace('.', '').rstrip('0').ljust(3, '0')
    return '_espace_' + digits


if __name__ == '__main__':
    for a in all_arrays().values():
        print(a, '| listed length', a.length, '| labels', a.labels[0], '...', a.labels[-1])
    print('Caselist:', {d: array_for_donor(d) for d in _load(ARRAY_FILE)[1]})
