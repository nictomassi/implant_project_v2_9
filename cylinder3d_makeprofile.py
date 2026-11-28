# cylinder3d_makeprofile.py
# function vprofile = cylinder3d_makeprofile(fieldTable,fieldParams,simParams)

# Note that fieldTable is already embedded in simParams.grid.table, so this should be cleaned up.
# David Perkel Jan 2021


# Create the final voltage or activating profile from a standard 0-origin
# monopolar half profile defined along the z-axis, as created by CYLINDER3D and
# CREATE_VOLTAGETABLE. The process involves mirroring and translating the input
# profiles, contained in the cell array 'fieldTable' according to the instructions
# in 'simParams'.
# Like the voltage tables, the output corresponds to a current of 1 A (making the
# profile in units of Ohms), so it will still need to be scaled by the desired current.
# The radius of the model (usually 1.0) can be adapted to the desired radius by
# dividing the voltage amplitude by K and multiplying the z coordinates by K, where K
# is the ratio of desired radius to table/model radius. The 'simParams.grid.r'
# evaluation point is implemented WITHOUT this scaling; that is, it is intepreted as a
# RELATIVE radial position. Radial electrode position, on the other hand, is in
# absolute millimeter coordinates with 0 being the center of the cylinder.
# (#### This is an important distinction!! ####)
# It's up to the calling function to make sure that the simulation parameters given
# in 'simParams' match with, or can be interpolated within, the model parameters
# contained in 'fieldParams'. Note that the first two table dimensions,
# 'simParams.grid.r' and '.th', are used to narrow the dimensionality down from
# 3 to 1 based on interpolation to 'fieldParams.rspace' and the closest point to '.thspace'
# (i.e. the latter is NOT by interpolation). The z-axis uses the vector 'simParams.grid.z'
#  to linearly interpolate onto the table's z-axis specified in 'fieldParams.zspace'.


import numpy as np


def cylinder3d_makeprofile(field_table, field_params, sim_params):
    # Some preliminaries
    eidx = sim_params['channel']['number']  # channel index into vector fields of 'sim_params'; must be an integer
    # Test for fatal errors    
    if sim_params['cochlea']['radius'][eidx] != field_params['cylRadius']:
        raise Exception('simulation is calling for different radius from the value in the field table')
    if field_table.size == 0:  # on-the-fly table creation; borrowed from CREATE_VOLTAGETABLE
        raise Exception('Field_table is empty')
      
    zspace = field_params['zEval']

    # Set up scaling and translation instructions for stimulation, which depends on electrode configuration #
    if sim_params['channel']['config'] == 'pTP':
        sigma = sim_params['channel']['sigma']
        alpha = sim_params['channel']['alpha']
            
        v_interp = []
        if sigma > 0.0:  # tripolar
            # sim_params['channel']['flank_elect_vary'] (set in common_params.py as flank_elect_vary):
            #   True:  each contact's field is taken at that contact's own radial position (flanker,
            #          centre, flanker), matching vloci below. Tripolar is never computed for the end
            #          electrodes, so eidx - 1 and eidx + 1 always exist.
            #   False: both flankers use the centre electrode's radial position (the model before
            #          30 Oct 2026).
            # Missing from sim_params (e.g. one saved before this option existed) -> True.
            # In the 2D forward model rpos is a single value, and cylinder_interpolate then uses it for
            # all three contacts, so the 2D maps are the same either way.
            if sim_params['channel'].get('flank_elect_vary', True):
                v_interp = [cylinder_interpolate(field_table, field_params, sim_params, eidx + k)
                            for k in (-1, 0, 1)]
            else:
                v_center = cylinder_interpolate(field_table, field_params, sim_params, eidx)
                v_interp = [v_center, v_center, v_center]
            vloci = sim_params['electrodes']['zpos'][eidx + np.array([-1, 0, 1])]
        else:  # skip some processing steps for monopolar condition
            v_interp.append(np.zeros(field_table.shape[1]))
            v_interp.append(cylinder_interpolate(field_table, field_params, sim_params, eidx))
            v_interp.append(np.zeros(field_table.shape[1]))
            vloci = sim_params['electrodes']['zpos'][eidx + np.zeros(3, dtype=int)]

        vscaling = [-sigma*(1-alpha), 1.0, -sigma*alpha]

    else:
        raise ('Configuration ', sim_params['channel']['config'], ' is not recognized.')
    
    zgrid = sim_params['grid']['z']
    zextra = zspace + zspace[-1]
    zextra = zextra[:]
    n_extra = len(zextra)
    zxspace = np.concatenate([-np.flip(zextra), -np.flip(zspace), zspace, zextra])
    vprofile = np.zeros(len(zgrid))
    
    for i in range(0, len(v_interp)):  # scale, flip, and concatenate to make full profile ('zspace[0]' MUST be 0)
        if vscaling[i] != 0.0:
            vtemp = v_interp[i]
            vexpand = np.concatenate([np.zeros(n_extra), np.flip(vtemp), vtemp, np.zeros(n_extra)])
            zshifted = zxspace + vloci[i]
            vadd = np.interp(zgrid, zshifted, vexpand)
            vprofile += vadd * vscaling[i]
    
    return vprofile


def cylinder_interpolate(field_table, field_params, sim_params, reseidx):
    # Returns the voltage or activation value, interpolated to the nearest entry for 'relec'
    if isinstance(sim_params['electrodes']['rpos'], np.ndarray):  # special case for 2D version of fwd model
        relec = sim_params['electrodes']['rpos'][reseidx]
    else:
        # TODO. Possible difference between regular inverted model & param survey
        relec = sim_params['electrodes']['rpos']
    
    # First, sanity check. Is the desired electrode position in the range?
    if (relec < np.min(field_params['relec'])) or (relec > np.max(field_params['relec'])):
        print('relec is ', relec)
        raise Exception('relec value is out of range available in voltage or activation table')

    # Linear interpolation between the two table rows (radial positions) that bracket relec, done for
    # all z columns at once. Same result as calling np.interp on each column separately, ~10x faster.
    relec_grid = np.asarray(field_params['relec'], dtype=float)
    j = np.searchsorted(relec_grid, relec, side='right') - 1
    j = min(max(j, 0), len(relec_grid) - 2)
    w = (relec - relec_grid[j]) / (relec_grid[j + 1] - relec_grid[j])
    # This is the array of activation or voltage values along the Z axis, for the interpolated relec value
    return field_table[j, :] * (1.0 - w) + field_table[j + 1, :] * w
