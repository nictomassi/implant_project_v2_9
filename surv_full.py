# A commonly called function to get full grid of survival values from
# vector of nElec survival values
import numpy as np


def surv_full(e_pos, surv_vec, grid_pos, start_bin):
    """

    :rtype: object
    """
    # e_pos is an array of electrode positions, in mm
    # surv_vec is an array of neuron survival values at those electrode
    # positions
    # grid_pos is the entire array of grid positions, typically 0:0.1:32.9

    # This function returns values interpolated within the range of the
    # electrode positions and extrapolated beyond the first and last positions
    # in a horizontal manner.
    # if start_bin is 0, then treat as normal model. surv_vec should have 16 elements
    # if start_bin is not 0, this indicates a temporal donor case, and we may have neurons beyond the electrode zones
    # start_bin should be a positive integer such that the first (most apical) electrode density will fall correctly

    nz = len(grid_pos)
    n_elec = len(e_pos)
    e_space = e_pos[1]-e_pos[0]

    idxa = np.argmin(np.abs(grid_pos - e_pos[0]))
    idxb = np.argmin(np.abs(grid_pos - e_pos[-1]))

    surv_vals = np.empty(nz)
    surv_vals[:] = np.nan
    main_surv = surv_vec[start_bin:(start_bin+n_elec)]
    nsurvtemp = np.interp(grid_pos[idxa:idxb], e_pos, main_surv)


    if start_bin == 0:  # normal case
        # Linear interpolation between the electrodes at every grid point, flat beyond the end electrodes.
        # (Before Stage 4b the end electrodes were first snapped to their nearest grid points with argmin,
        # which for an end electrode exactly halfway between two grid points -- e.g. AB 1J, 8.245 mm --
        # depended on ~1e-15 rounding; and the flat basal part started one grid point early.)
        main_surv = surv_vec[start_bin:(start_bin + n_elec)]
        surv_vals = np.interp(grid_pos, e_pos, main_surv)

    else:  # need special treatment for donor cases
        print('donor case')
        # main_surv = surv_vec[start_bin:(start_bin + n_elec)]
        n_bins = len(surv_vec) + 2  # one additional bin at each end with density zero
        surv_vec2 = np.concatenate((np.zeros(1), surv_vec, np.zeros(1)), axis=0)
        nbins_apex = start_bin + 1
        nbins_base = len(surv_vec) - start_bin - n_elec + 1
        aaa = np.arange(0, e_space*nbins_apex, e_space)
        bbb = aaa - np.max(aaa)  + e_pos[0] - e_space
        ccc = np.arange(0, e_space*nbins_base, e_space) + e_pos[-1] + e_space
        e_pos2 = np.concatenate((bbb, e_pos, ccc), axis=0)
        idxa2 = np.argmin(np.abs(grid_pos - e_pos2[0]))
        idxb2 = np.argmin(np.abs(grid_pos - e_pos2[-1]))
        nsurvtemp = np.interp(grid_pos[idxa2:idxb2], e_pos2, surv_vec2)
        bin_size = int((idxb-idxa)/n_elec)
        # adjust at the apical end. Put values in each bin manually at first
        # should be able to make a loop here
        surv_vals[0:idxa2] = nsurvtemp[0]
        surv_vals[idxa2:idxb2] = nsurvtemp
        surv_vals[idxb2:] = nsurvtemp[-1]

        # surv_vals[0:idxa] = nsurvtemp[0]

        # unchanged from normal case except bins
        # surv_vals[idxa:idxb] = nsurvtemp
        #
        # # adjust at the basal end
        # surv_vals[idxb:(idxb+bin_size)] = nsurvtemp[start_bin + n_elec]
        # surv_vals[idxb:(idxb+(2*bin_size))] = nsurvtemp[start_bin + n_elec + 1]
        # surv_vals[(idxb+(2*bin_size)):] = 0

        ## need to automate this and allow for interpolation at ends

    return surv_vals
