# Copyright (C) 2026
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of Solar_neutrinos_in_DUNE_and_JUNO.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the LICENSE file for details.
#
# Authors:
#   - Pilar Coloma (pilar.coloma@ift.csic.es)
#   - Alberto Sánchez-Vargas (alberto.sanchez-vargas@uv.es)

import numpy as np
from itertools import product
import density_matrix as dm
import events as evs
import solar_fluxes as fluxes
from parameters import *
from tqdm import tqdm

from datetime import datetime
import time
import os


# SAVE AND LOAD DATA ------------------------------------------------------------------------------------------------------
def save_run(data, prefix="N_evs", directory="output/N_evs"):
    """
    Saves the number of events to a .npy file with a timestamp in the specified directory. The filename is constructed using the provided prefix and the current timestamp.
    """
    os.makedirs(directory, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}_{timestamp}.npy"
    path = os.path.join(directory, filename)

    np.save(path, np.array(data, dtype=object))
    return path

def load_latest(prefix="N_evs", directory="output/N_evs"):
    """
    Loads the latest saved number of events from a .npy file.
    """
    files = [
        f for f in os.listdir(directory)
        if f.startswith(prefix) and f.endswith(".npy")
    ]

    if not files:
        raise FileNotFoundError("No matching files found")

    latest_file = sorted(files)[-1]
    path = os.path.join(directory, latest_file)

    return np.load(path, allow_pickle=True)
# -------------------------------------------------------------------------------------------------------------------------
# -------------------------------------------------------------------------------------------------------------------------

# CHI2 FOR DUNE -----------------------------------------------------------------------------------------------------------
def minimize_over_xi_DUNE(N_test, N_obs, bgs,
                          both_flux_prior=True):
    """
    Minimize the chi2 with respect to the nuisance parameters (solar neutrino fluxes, backgrounds and CC signal events systematics).
    
    Parameters
    ----------
    N_obs : array of shape (IN/OUT, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
        Observed number of events (N_true + bgs).
    N_test : array of shape (IN/OUT, ES/CC, N_FLUXES, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
        Expected number of events (assuming test oscillation parameters).
    bgs : array of shape (IN/OUT, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
        Background events.
    both_flux_prior : bool, optional
        If True, returns nuisance parameters with and without flux priors. Default is True.
            
    Returns
    -------
    xi_opt : array of shape (FLUX_PRIORS_ON/OFF, N_FLUXES+2 (XI_BG and XI_CC))
        Nuisance parameters that minimize the chi2.
    pull : array of shape (2,)
        Pull term to sum to the chi2 due to deviations from the prior.
        pull = pull_B8 + pull_HEP + pull_bg
    """
    
    # Initialization of nuisance parameters
    xi_opt = np.zeros((2, N_FLUXES+2)) # F_PRIORS_ON/OFF, N_FLUXES + 2 (XI_BG and XI_CC)
    pull = np.zeros(2)
    # The first dimension indicates if we are using priors on fluxes (0) or not (1) and the second dimension indicates the nuisance parameter
    # F_PRIORS_ON = 0
    # F_PRIORS_OFF = 1
    
    # -----------------------------------------------------------------------------
    # INTRODUCING PRIORS ON THE SOLAR NEUTRINO FLUXES
    # -----------------------------------------------------------------------------
    # Quantity of interest: the relative error on the fluxes
    rel_err_flux = np.zeros(N_FLUXES)
    rel_err_flux[B8], rel_err_flux[HEP] = REL_ERR_B8_FLUX, REL_ERR_HEP_FLUX
    # -----------------------------------------------------------------------------
    # -----------------------------------------------------------------------------

    # Find the nuisance parameters that minimize the chi2. 
    # We first define the system of eqs that give the minimum of the chi2,
    # that is, find xi_r = {a,b,c,d} such that d(chi2)/dxi |_{xi_r} = 0.
    # where a,b are the nuisance parameters for the B8 and hep fluxes respectively, 
    # and c and d introduce the systematics for the background and the CC events.
    # The system of equations is given by:
    #       A1*a + B12*b + B13*c + B14*d + C1 = 0 (eq. B8 flux)
    #       B12*a + A2*b + B23*c + B24*d + C2 = 0 (eq. HEP flux)
    #       B13*a + B23*b + A3*c + B34*d + C3 = 0 (eq. backgrounds)
    #       B14*a + B24*b + B34*c + A4*d + C4 = 0 (eq. CC events)
    # where the coefficients Ax, Bxy and Cx are defined by the equations below. 
    # We solve this system of equations to find the values of a,b,c,d that minimize the chi2.
    # Some definitions to simplify the notation:
    # chi_ijk == (N_test_ijk - N_obs_ijk)/N_obs_ijk, where i,j,k indicate the indices for i=energy bin j=eta bin and k=IN/OUT contributions, respectively. 
    # Then, we can decompose chi_ijk = chi_ijk_0 + a * chi_ijk_B8 + b * chi_ijk_HEP + c * chi_ijk_BG + d * chi_ijk_CC.
    
    N_test_ES_B8 = N_test[:, ES, B8]
    N_test_ES_HEP = N_test[:, ES, HEP]
    N_test_CC_B8 = N_test[:, CC, B8]
    N_test_CC_HEP = N_test[:, CC, HEP]

    # The error in each eta/Te bin is defined as sigma_ij^2 = N_obs_ij
    # However if N_obs_ij == 0, 1/sigma_ij^2 -> infty. We avoid this by setting the
    # value of  N_obs_ij -> infty for these entries, so 1/sigma_ij^2 = 0 and they don't contribute
    N_obs_ijk = np.where(N_obs < TOL, INFTY, N_obs)

    chi_ijk_0 = (N_test_ES_B8 + N_test_ES_HEP + N_test_CC_B8 + N_test_CC_HEP + bgs - N_obs_ijk) / (N_obs_ijk)
    chi_ijk_B8 = (N_test_ES_B8 + N_test_CC_B8) / (N_obs_ijk)
    chi_ijk_HEP = (N_test_ES_HEP + N_test_CC_HEP) / (N_obs_ijk)
    chi_ijk_BG = bgs / (N_obs_ijk)
    chi_ijk_CC = (N_test_CC_B8 + N_test_CC_HEP) / (N_obs_ijk)

    A1 = + 1 / rel_err_flux[B8]**2
    A2 = + 1 / rel_err_flux[HEP]**2 
    A3 = + 1 / SIGMA_BG**2
    A4 = + 1 / SIGMA_CC**2

    A1_sum = np.sum(chi_ijk_B8 * chi_ijk_B8 * N_obs_ijk)
    A2_sum = np.sum(chi_ijk_HEP * chi_ijk_HEP * N_obs_ijk)
    A3_sum = np.sum(chi_ijk_BG * chi_ijk_BG * N_obs_ijk)
    A4_sum = np.sum(chi_ijk_CC * chi_ijk_CC * N_obs_ijk)

    B12 = np.sum(chi_ijk_B8 * chi_ijk_HEP * N_obs_ijk)
    B13 = np.sum(chi_ijk_B8 * chi_ijk_BG * N_obs_ijk)
    B14 = np.sum(chi_ijk_B8 * chi_ijk_CC * N_obs_ijk)
    B23 = np.sum(chi_ijk_HEP * chi_ijk_BG * N_obs_ijk)
    B24 = np.sum(chi_ijk_HEP * chi_ijk_CC * N_obs_ijk)
    B34 = np.sum(chi_ijk_BG * chi_ijk_CC * N_obs_ijk)

    C1 = np.sum(chi_ijk_B8 * chi_ijk_0 * N_obs_ijk)
    C2 = np.sum(chi_ijk_HEP * chi_ijk_0 * N_obs_ijk)
    C3 = np.sum(chi_ijk_BG * chi_ijk_0 * N_obs_ijk)
    C4 = np.sum(chi_ijk_CC * chi_ijk_0 * N_obs_ijk)

    A1 += A1_sum
    A2 += A2_sum
    A3 += A3_sum
    A4 += A4_sum

    # Solve the linear system of equations defined by Mx + C = 0, where x = (a,b,c,d) and M is the matrix defined by the coefficients Ax and Bxy.
    M = np.array([
    [A1,  B12, B13, B14],
    [B12, A2,  B23, B24],
    [B13, B23, A3,  B34],
    [B14, B24, B34, A4 ]
    ])

    C = np.array([C1, C2, C3, C4])

    a, b, c, d = np.linalg.solve(M, -C)

    xi_opt[F_PRIORS_ON, B8] = a
    xi_opt[F_PRIORS_ON, HEP] = b
    xi_opt[F_PRIORS_ON, XI_BG] = c
    xi_opt[F_PRIORS_ON, XI_CC] = d

    if both_flux_prior == True:
        # We now solve the system again, assuming no priors on the solar fluxes but still including the systematics on the background and CC events
        A1 = 0
        A2 = 0
        A3 = + 1 / SIGMA_BG**2
        A4 = + 1 / SIGMA_CC**2

        A1 += A1_sum
        A2 += A2_sum
        A3 += A3_sum
        A4 += A4_sum

        # Solve the linear system of equations defined by Mx + C = 0, where x = (a,b,c,d) and M is the matrix defined by the coefficients Ax and Bxy.
        M = np.array([
        [A1,  B12, B13, B14],
        [B12, A2,  B23, B24],
        [B13, B23, A3,  B34],
        [B14, B24, B34, A4 ]
        ])

        C = np.array([C1, C2, C3, C4])

        a, b, c, d = np.linalg.solve(M, -C)

        xi_opt[F_PRIORS_OFF, B8] = a
        xi_opt[F_PRIORS_OFF, HEP] = b
        xi_opt[F_PRIORS_OFF, XI_BG] = c
        xi_opt[F_PRIORS_OFF, XI_CC] = d

    pull_B8 = ( xi_opt[F_PRIORS_ON, B8] / rel_err_flux[B8] )**2
    pull_HEP = ( xi_opt[F_PRIORS_ON, HEP] / rel_err_flux[HEP] )**2
    pull_bg = ( xi_opt[F_PRIORS_ON, XI_BG] / SIGMA_BG )**2
    pull_cc = ( xi_opt[F_PRIORS_ON, XI_CC] / SIGMA_CC )**2

    pull[F_PRIORS_ON] = pull_B8 + pull_HEP + pull_bg + pull_cc

    # In the case without priors on the solar fluxes, we only have the pull term for the background and the CC systematics
    pull_nofluxprior = ( xi_opt[F_PRIORS_OFF, XI_BG] / SIGMA_BG )**2 + ( xi_opt[F_PRIORS_OFF, XI_CC] / SIGMA_CC )**2
    pull[F_PRIORS_OFF] = pull_nofluxprior
    
    return xi_opt, pull

def chi2_DUNE(N_pred, N_obs):
    """
    Chi2 computation between predicted and observed events.

    Parameters
    ----------
    N_pred : array of shape (IN/OUT, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
        Predicted number of events (assuming test oscillation parameters), including signal and backgrounds.
    N_obs : array of shape (IN/OUT, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
        Observed number of events. N_true (assuming true oscillation parameters) + background events.

    Returns
    -------
    chi2 : array of shape (IN/OUT)
        Chi2 values.
    """

    sigma = np.sqrt(N_obs)
    # Sum over energy AND eta bins, but NOT over IN/OUT contributions
    chi2 = np.sum(((N_pred - N_obs) / sigma)**2, axis=(1,2)) 

    return chi2

def chi2_loop_DUNE(true_osc_params, 
                   test_osc_params, 
                   test_eps_e_matrix, test_eps_u_matrix, test_eps_d_matrix,  
                   yrs,
                   fW_detector,
                   Ne_Sun, fluxes, flux_norm,
                   true_eps_e_matrix=ZERO_NSI_MATRIX, true_eps_u_matrix=ZERO_NSI_MATRIX, true_eps_d_matrix=ZERO_NSI_MATRIX, 
                   bin_edges=BIN_EDGES_DUNE, 
                   N_Enu_array=300, N_Te_array=300,
                   both_flux_prior=True,
                   load_N_evs=False, store_N_evs=True,
                   hide_progress=True):
    """
    Computes the chi2 between the number of events computed for the true and test oscillation parameters, marginalizing over the nuisance parameters for the solar neutrino flux and background and CC signal events normalization.
    The chi2 is computed for the samples inside and outside the selection cone separately, then summed.

    Parameters
    ----------
    true_osc_params : array-like  
        True oscillation parameters, (th12, th13, th23, dcp, dm21, dm31).
    test_osc_params : array of shape (num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31)
        Test oscillation parameters to scan over.
    test_eps_X_matrix : array-like of shape (# NSI matrices, 3, 3, 2)
        Array of test NSI matrices for electron/up/down-quark NSI to scan over.
    yrs : float
        Number of years of operation.
    fW_detector : function
        Exposure as a function of the neutrino trajectory, for a given detector.
    Ne_Sun : array-like
        Electron density [number of e-/cm^3] in the Sun.
    fluxes : array-like of functions
        Solar neutrino fluxes for each component, as a function of the neutrino energy.
    flux_norm : array-like
        Solar fluxes normalization for each component.
    true_eps_X_matrix : array, optional
        True NSI matrix for electron/up/down-quark NSI (default: ZERO_NSI_MATRIX).
    bin_edges : array-like, optional
        Bin edges for integration (default: BIN_EDGES_DUNE).
    N_Enu_array, N_Te_array : int, optional
        Number of points to use for the neutrino energy and electron recoil energy grids (default: 300 each).
    both_flux_prior : bool, optional
        If True, returns chi2 with and without priors in the flux normalization (default: True).
    load/store_N_evs : bool, optional
        Whether to load/store the number of events for each set of parameters (default: False for load, True for store).
    hide_progress : bool, optional
        Whether to hide the progress bar during computation (default: True).
        
    Returns
    -------
    chi2_tot_fluxprior : array of shape (num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        Chi2 values with flux priors for test parameters.
    chi2_in_out : array of shape (IN/OUT, FLUX_PRIORS_ON/OFF, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        Chi2 values inside and outside the cone.
    chi2_without_fluxprior : array, optional
        Chi2 values without flux priors (only if both_flux_prior == True).
    xi_opt_mat : array of shape (FLUX_PRIORS_ON/OFF, N_FLUXES+2, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        Nuisance parameters that minimize the chi2 for test parameters. 

    If both_flux_prior == True, the output is chi2_tot_fluxprior, chi2_without_fluxprior, chi2_in_out, xi_opt_mat.
    If both_flux_prior == False, the output is chi2_tot_fluxprior, chi2_in_out, xi_opt_mat.
    """

    th12_scan, th13_scan, th23_scan, dcp_scan, dm21_scan, dm31_scan = test_osc_params
    
    num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31 = len(th12_scan), len(th13_scan), len(th23_scan), len(dcp_scan), len(dm21_scan), len(dm31_scan)
    # First dimension of test_eps_X_matrix must indicate the number of NSI matrices to scan over (different for each type of NSI)
    num_eps_e, num_eps_u, num_eps_d = test_eps_e_matrix.shape[0], test_eps_u_matrix.shape[0], test_eps_d_matrix.shape[0]

    # Initialization of nuisance parameters. First index: FLUX_PRIORS_ON/OFF, second index: N_FLUXES+XI_BG+XI_CC, rest: oscillation parameters
    xi_opt_mat = np.zeros((2, N_FLUXES+2, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)) 

    # Initialize chi2 variables. First index: IN/OUT, second index: FLUX_PRIORS_ON/OFF, rest: oscillation parameters
    chi2_in_out = np.zeros((2, 2, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)) 
    chi2_tot = np.zeros((2, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d))
    
    # Store the number of events for each set of test parameters (optional)
    if (store_N_evs):
        evs_test_all = np.zeros((num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, 
                                 num_eps_e, num_eps_u, num_eps_d, 
                                 2, 2,                      # IN/OUT, ES/CC
                                 N_FLUXES, 
                                 N_ETA_BINS_DUNE + 1,
                                 N_TE_BINS_DUNE)) 

    # Load number of events and check that they correspond to the current parameters (optional)
    if (load_N_evs): 
        # ATTENTION!! : It loads the latest saved file
        evs_test_all, load_true_params, load_test_params, load_test_eps_e, load_test_eps_u, load_test_eps_d  = load_latest(prefix="N_evs", directory="Files/N_evs")
        if (not ( np.array_equal(true_osc_params, load_true_params) and 
                  np.array_equal(test_osc_params, load_test_params) and 
                  np.array_equal(test_eps_e_matrix, load_test_eps_e) and 
                  np.array_equal(test_eps_u_matrix, load_test_eps_u) and 
                  np.array_equal(test_eps_d_matrix, load_test_eps_d) )):
            print("ERROR: Loaded N_evs do not correspond to the current parameters. Recompute N_evs")

    # Compute true events. evs_true shape: (IN/OUT, ES/CC, N_FLUXES, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
    evs_true, Te_rec = evs.Nev_in_out_DUNE(osc_params=true_osc_params, 
                                           eps_matrix_e=true_eps_e_matrix, 
                                           eps_matrix_u=true_eps_u_matrix, 
                                           eps_matrix_d=true_eps_d_matrix,
                                           yrs=yrs,
                                           fW_detector=fW_detector,
                                           Ne_Sun=Ne_Sun, fluxes=fluxes, flux_norm=flux_norm,
                                           bin_edges=bin_edges,
                                           N_Enu_array=N_Enu_array, N_Te_array=N_Te_array)

    # Sum over flux components and over interaction type (ES/CC)
    N_true = (evs_true[:, :, B8] + evs_true[:, :, HEP]).sum(axis=1)

    # Read background events for DUNE, shape: (IN/OUT, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
    bg_per_bin, _ = evs.background_events_DUNE(Te_rec=Te_rec, yrs=yrs, bin_edges=bin_edges)

    # Total observed events, including backgrounds. N_obs shape: (IN/OUT, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
    N_obs = N_true + bg_per_bin 

    indices_for_loop = product(range(num_th12), range(num_th13), range(num_th23), 
                               range(num_dcp), range(num_dm21), range(num_dm31), 
                               range(num_eps_e), range(num_eps_u), range(num_eps_d))
    N_indices = num_th12 * num_th13 * num_th23 * num_dcp * num_dm21 * num_dm31 * num_eps_u * num_eps_d * num_eps_e

    # Iterate over test oscillation parameters and NSI parameters, compute the predicted events, minimize over nuisance parameters and compute chi2 for each set of parameters
    for g, h, i, j, k, l, m, n, p in tqdm(iterable=indices_for_loop, total=N_indices, disable=hide_progress):

        test_osc_params_loop = th12_scan[g], th13_scan[h], th23_scan[i], dcp_scan[j], dm21_scan[k], dm31_scan[l]
        
        # Load or compute predicted events. evs_test shape: (IN/OUT, N_FLUXES, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
        if (load_N_evs): 
            evs_test = evs_test_all[g, h, i, j, k, l, m, n, p, :]

        else:
            evs_test, _ = evs.Nev_in_out_DUNE(osc_params=test_osc_params_loop,
                                              eps_matrix_e=test_eps_e_matrix[m],
                                              eps_matrix_u=test_eps_u_matrix[n],
                                              eps_matrix_d=test_eps_d_matrix[p],
                                              yrs=yrs,
                                              fW_detector=fW_detector,
                                              Ne_Sun=Ne_Sun, fluxes=fluxes, flux_norm=flux_norm,
                                              bin_edges=bin_edges,
                                              N_Enu_array=N_Enu_array, N_Te_array=N_Te_array)
        
        # Store events if desired
        if (store_N_evs): 
            evs_test_all[g, h, i, j, k, l, m, n, p, :] = evs_test

        # Compute nuisance parameters that minimize chi2 and store them
        xi_opt, pulls = minimize_over_xi_DUNE(N_test=evs_test, 
                                              N_obs=N_obs, 
                                              bgs=bg_per_bin, 
                                              both_flux_prior=both_flux_prior)
        
        xi_opt_mat[F_PRIORS_ON, :, g, h, i, j, k, l, m, n, p] = xi_opt[F_PRIORS_ON, :]    # with priors in the solar fluxes
        xi_opt_mat[F_PRIORS_OFF, :, g, h, i, j, k, l, m, n, p] = xi_opt[F_PRIORS_OFF, :]  # without priors in the solar fluxes
        
        # Predicted events that minimize the chi2, with nuisance parameters on solar fluxes, backgrounds and CC events
        N_pred = (evs_test[:, ES, B8] * ( 1 + xi_opt[F_PRIORS_ON, B8] ) + 
                  evs_test[:, ES, HEP] * ( 1 + xi_opt[F_PRIORS_ON, HEP] ) +
                  evs_test[:, CC, B8] * ( 1 + xi_opt[F_PRIORS_ON, B8] + xi_opt[F_PRIORS_ON, XI_CC] ) +
                  evs_test[:, CC, HEP] * ( 1 + xi_opt[F_PRIORS_ON, HEP] + xi_opt[F_PRIORS_ON, XI_CC] ) +
                  bg_per_bin * ( 1 + xi_opt[F_PRIORS_ON, XI_BG] ) )
        # N_pred shape: (IN/OUT, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
        
        # Compute the chi2 value for IN/OUT contributions
        chi2_value = chi2_DUNE(N_obs=N_obs, N_pred=N_pred) 

        # The chi2_in_out dimensions are (IN/OUT, F_PRIORS_ON/OFF, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        chi2_in_out[IN, F_PRIORS_ON, g, h, i, j, k, l, m, n, p] = chi2_value[IN] 
        chi2_in_out[OUT, F_PRIORS_ON, g, h, i, j, k, l, m, n, p] = chi2_value[OUT]
        
        # We add the IN/OUT contributions and the pull terms to the total chi2
        # The chi2_tot dimensions are (IN/OUT, F_PRIORS_ON/OFF, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        chi2_tot[F_PRIORS_ON, g, h, i, j, k, l, m, n, p] = chi2_in_out[IN, F_PRIORS_ON, g, h, i, j, k, l, m, n, p] + chi2_in_out[OUT, F_PRIORS_ON, g, h, i, j, k, l, m, n, p] + pulls[F_PRIORS_ON]

        # If we also want to compute the chi2 without priors on the fluxes, we repeat the procedure using the nuisance parameters obtained without priors on the fluxes
        if both_flux_prior == True:
            N_pred = (evs_test[:, ES, B8] * ( 1 + xi_opt[F_PRIORS_OFF, B8] ) + 
                      evs_test[:, ES, HEP] * ( 1 + xi_opt[F_PRIORS_OFF, HEP] ) +
                      evs_test[:, CC, B8] * ( 1 + xi_opt[F_PRIORS_OFF, B8] + xi_opt[F_PRIORS_OFF, XI_CC] ) +
                      evs_test[:, CC, HEP] * ( 1 + xi_opt[F_PRIORS_OFF, HEP] + xi_opt[F_PRIORS_OFF, XI_CC] ) +
                      bg_per_bin * ( 1 + xi_opt[F_PRIORS_OFF, XI_BG] ) )
            
            chi2_value = chi2_DUNE(N_obs=N_obs, N_pred=N_pred) 

            chi2_in_out[IN, F_PRIORS_OFF, g, h, i, j, k, l, m, n, p] = chi2_value[IN]
            chi2_in_out[OUT, F_PRIORS_OFF, g, h, i, j, k, l, m, n, p] = chi2_value[OUT]
            # In this case, we only add the pull term for the background and CC events systematics, since we are not including priors on the fluxes
            chi2_tot[F_PRIORS_OFF, g, h, i, j, k, l, m, n, p] = chi2_in_out[IN, F_PRIORS_OFF, g, h, i, j, k, l, m, n, p] + chi2_in_out[OUT, F_PRIORS_OFF, g, h, i, j, k, l, m, n, p] + pulls[F_PRIORS_OFF]
    
    # Store the number of events if desired, along with its corresponding parameters
    if (store_N_evs):
        N_evs_stored = [evs_test_all, true_osc_params, test_osc_params, test_eps_e_matrix, test_eps_u_matrix, test_eps_d_matrix]
        save_run(N_evs_stored)

    # Also returns the chi2 without priors on the fluxes
    if both_flux_prior == True: 
        return chi2_tot[F_PRIORS_ON, :], chi2_tot[F_PRIORS_OFF, :] , chi2_in_out, xi_opt_mat
    
    else: return chi2_tot[F_PRIORS_ON, :], chi2_in_out, xi_opt_mat 

# FOR AXIAL NSI ONLY --------------------------------------------------------------------------------------------------------------------------
def chi2_loop_axial_NSI_DUNE(true_osc_params, 
                             test_osc_params, 
                             test_eps_e_matrix, test_eps_u_matrix, test_eps_d_matrix,  
                             dens_matrix_eta_Enu,
                             yrs,
                             fW_detector,
                             Ne_Sun, fluxes, flux_norm, 
                             true_eps_e_matrix=ZERO_NSI_MATRIX, true_eps_u_matrix=ZERO_NSI_MATRIX, true_eps_d_matrix=ZERO_NSI_MATRIX,
                             bin_edges=BIN_EDGES_DUNE, 
                             N_Enu_array=300, N_Te_array=300,
                             both_flux_prior=True,
                             load_N_evs=False, store_N_evs=True,
                             hide_progress=True):
    """
    Computes the chi2 between the number of events computed for the true and test oscillation parameters, marginalizing over the nuisance parameters for the solar neutrino flux and background and CC signal events normalization.
    The chi2 is computed for the samples inside and outside the selection cone separately, then summed.
    This function is specifically designed for the case of axial NSI, where the density matrix is not modified by the NSI parameters.

    Parameters
    ----------
    true_osc_params : array-like  
        True oscillation parameters, (th12, th13, th23, dcp, dm21, dm31).
    test_osc_params : array of shape (num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31)
        Test oscillation parameters to scan over.
    test_eps_X_matrix : array-like of shape (# NSI matrices, 3, 3, 2)
        Array of test NSI matrices for electron/up/down-quark NSI to scan over.
        The NSI must leave the density matrix unchanged.
    dens_matrix_eta_Enu : array of shape (N_ETA_BINS_DUNE + 1, N_Enu_array, 3, 3)
        Precomputed density matrix for the SM (since axial NSI do not modify it) as a function of eta and Enu.
    yrs : float
        Number of years of operation.
    fW_detector : function
        Exposure as a function of the neutrino trajectory, for a given detector.
    Ne_Sun : array-like
        Electron density [number of e-/cm^3] in the Sun.
    fluxes : array-like of functions
        Solar neutrino fluxes for each component, as a function of the neutrino energy.
    flux_norm : array-like
        Solar fluxes normalization for each component.
    true_eps_X_matrix : array, optional
        True NSI matrix for electron/up/down-quark NSI (default: ZERO_NSI_MATRIX).
    bin_edges : array-like, optional
        Bin edges for integration (default: BIN_EDGES_DUNE).
    N_Enu_array, N_Te_array : int, optional
        Number of points to use for the neutrino energy and electron recoil energy grids (default: 300 each).
    both_flux_prior : bool, optional
        If True, returns chi2 with and without priors in the flux normalization (default: True).
    load/store_N_evs : bool, optional
        Whether to load/store the number of events for each set of parameters (default: False for load, True for store).
    hide_progress : bool, optional
        Whether to hide the progress bar during computation (default: True).
    
    Returns
    -------
    chi2_tot_fluxprior : array of shape (num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        Chi2 values with flux priors for test parameters.
    chi2_in_out : array of shape (IN/OUT, FLUX_PRIORS_ON/OFF, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        Chi2 values inside and outside the cone.
    chi2_without_fluxprior : array, optional
        Chi2 values without flux priors (only if both_flux_prior == True).
    xi_opt_mat : array of shape (FLUX_PRIORS_ON/OFF, N_FLUXES+2, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        Nuisance parameters that minimize the chi2 for test parameters. 

    If both_flux_prior == True, the output is chi2_tot_fluxprior, chi2_without_fluxprior, chi2_in_out, xi_opt_mat.
    If both_flux_prior == False, the output is chi2_tot_fluxprior, chi2_in_out, xi_opt_mat.
    """

    th12_scan, th13_scan, th23_scan, dcp_scan, dm21_scan, dm31_scan = test_osc_params
    
    num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31 = len(th12_scan), len(th13_scan), len(th23_scan), len(dcp_scan), len(dm21_scan), len(dm31_scan)
    # First dimension of test_eps_X_matrix must indicate the number of NSI matrices to scan over (different for each type of NSI)
    num_eps_e, num_eps_u, num_eps_d = test_eps_e_matrix.shape[0], test_eps_u_matrix.shape[0], test_eps_d_matrix.shape[0] # first dimension of the array must indicate different several test matrix

    # Initialization of nuisance parameters. First index: FLUX_PRIORS_ON/OFF, second index: N_FLUXES+XI_BG+XI_CC, rest: oscillation parameters
    xi_opt_mat = np.zeros((2, N_FLUXES+2, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)) 

    # Initialize chi2 variables. First index: IN/OUT, second index: FLUX_PRIORS_ON/OFF, rest: oscillation parameters
    chi2_in_out = np.zeros((2, 2, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)) 
    chi2_tot = np.zeros((2, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d))
    
    # Store the number of events for each set of test parameters (optional)
    if (store_N_evs):
        evs_test_all = np.zeros((num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, 
                                 num_eps_e, num_eps_u, num_eps_d, 
                                 2, 2,                    # IN/OUT, ES/CC
                                 N_FLUXES, 
                                 N_ETA_BINS_DUNE + 1,
                                 N_TE_BINS_DUNE))

    # Load number of events and check that they correspond to the current parameters (optional)
    if (load_N_evs):
        # ATTENTION!! : It loads the latest saved file
        evs_test_all, load_true_params, load_test_params, load_test_eps_e, load_test_eps_u, load_test_eps_d  = load_latest(prefix="N_evs", directory="Files/N_evs")
        if (not ( np.array_equal(true_osc_params, load_true_params) and 
                  np.array_equal(test_osc_params, load_test_params) and 
                  np.array_equal(test_eps_e_matrix, load_test_eps_e) and 
                  np.array_equal(test_eps_u_matrix, load_test_eps_u) and 
                  np.array_equal(test_eps_d_matrix, load_test_eps_d) )):
            print("ERROR: Loaded N_evs do not correspond to the current parameters. Recompute N_evs")

    # Compute true events. evs_true shape: (IN/OUT, ES/CC, N_FLUXES, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
    evs_true, Te_rec = evs.Nev_in_out_DUNE_axial_NSI(osc_params=true_osc_params, 
                                                     eps_matrix_e=true_eps_e_matrix, 
                                                     eps_matrix_u=true_eps_u_matrix, 
                                                     eps_matrix_d=true_eps_d_matrix,
                                                     dens_matrix_eta_Enu=dens_matrix_eta_Enu,
                                                     yrs=yrs,
                                                     fW_detector=fW_detector,
                                                     Ne_Sun=Ne_Sun, fluxes=fluxes, flux_norm=flux_norm,
                                                     bin_edges=bin_edges,
                                                     N_Enu_array=N_Enu_array, N_Te_array=N_Te_array)

    # Sum over flux components and over interaction type (ES/CC)
    N_true = (evs_true[:, :, B8] + evs_true[:, :, HEP]).sum(axis=1)

    # Read background events for DUNE, shape: (IN/OUT, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
    bg_per_bin, _ = evs.background_events_DUNE(Te_rec=Te_rec, yrs=yrs, bin_edges=bin_edges)

    # Total observed events, including backgrounds. N_obs shape: (IN/OUT, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
    N_obs = N_true + bg_per_bin

    indices_for_loop = product(range(num_th12), range(num_th13), range(num_th23), 
                               range(num_dcp), range(num_dm21), range(num_dm31), 
                               range(num_eps_e), range(num_eps_u), range(num_eps_d))
    N_indices = num_th12 * num_th13 * num_th23 * num_dcp * num_dm21 * num_dm31 * num_eps_u * num_eps_d * num_eps_e
    
    # Iterate over test oscillation parameters and NSI parameters, compute the predicted events, minimize over nuisance parameters and compute chi2 for each set of parameters 
    for g, h, i, j, k, l, m, n, p in tqdm(iterable=indices_for_loop, total=N_indices, disable=hide_progress):

        test_osc_params_loop = th12_scan[g], th13_scan[h], th23_scan[i], dcp_scan[j], dm21_scan[k], dm31_scan[l]
        
        # Load or compute predicted events. evs_test shape: (IN/OUT, N_FLUXES, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
        if (load_N_evs): 
            evs_test = evs_test_all[g, h, i, j, k, l, m, n, p, :]

        else:
            evs_test, _ = evs.Nev_in_out_DUNE_axial_NSI(osc_params=test_osc_params_loop,
                                                        eps_matrix_e=test_eps_e_matrix[m],
                                                        eps_matrix_u=test_eps_u_matrix[n],
                                                        eps_matrix_d=test_eps_d_matrix[p],
                                                        dens_matrix_eta_Enu=dens_matrix_eta_Enu,
                                                        yrs=yrs,
                                                        fW_detector=fW_detector,
                                                        Ne_Sun=Ne_Sun, fluxes=fluxes, flux_norm=flux_norm,
                                                        bin_edges=bin_edges,
                                                        N_Enu_array=N_Enu_array, N_Te_array=N_Te_array)
    
        # Store ES events if desired
        if (store_N_evs): 
            evs_test_all[g, h, i, j, k, l, m, n, p, :] = evs_test

        # Compute nuisance parameters that minimize chi2 and store them
        xi_opt, pulls = minimize_over_xi_DUNE(N_test=evs_test,
                                              N_obs=N_obs,
                                              bgs=bg_per_bin, 
                                              both_flux_prior=both_flux_prior)

                                            
        xi_opt_mat[F_PRIORS_ON, :, g, h, i, j, k, l, m, n, p] = xi_opt[F_PRIORS_ON, :]      # with priors terms in the solar fluxes
        xi_opt_mat[F_PRIORS_OFF, :, g, h, i, j, k, l, m, n, p] = xi_opt[F_PRIORS_OFF, :]    # without priors terms in the solar fluxes
        
        # Predicted events that minimize the chi2, with nuisance parameters on solar fluxes, backgrounds and CC events
        N_pred = (evs_test[:, ES, B8] * ( 1 + xi_opt[F_PRIORS_ON, B8] ) + 
                  evs_test[:, ES, HEP] * ( 1 + xi_opt[F_PRIORS_ON, HEP] ) +
                  evs_test[:, CC, B8] * ( 1 + xi_opt[F_PRIORS_ON, B8] + xi_opt[F_PRIORS_ON, XI_CC] ) +
                  evs_test[:, CC, HEP] * ( 1 + xi_opt[F_PRIORS_ON, HEP] + xi_opt[F_PRIORS_ON, XI_CC] ) +
                  bg_per_bin * ( 1 + xi_opt[F_PRIORS_ON, XI_BG] ) )
        # N_pred shape: (IN/OUT, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)

        # Compute the chi2 value for IN/OUT contributions
        chi2_value = chi2_DUNE(N_obs=N_obs, N_pred=N_pred)  

        # The chi2_in_out dimensions are (IN/OUT, F_PRIORS_ON/OFF, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        chi2_in_out[IN, F_PRIORS_ON, g, h, i, j, k, l, m, n, p] = chi2_value[IN] 
        chi2_in_out[OUT, F_PRIORS_ON, g, h, i, j, k, l, m, n, p] = chi2_value[OUT]

        # We add the IN/OUT contributions and the pull terms to the total chi2
        # The chi2_tot dimensions are (IN/OUT, F_PRIORS_ON/OFF, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        chi2_tot[F_PRIORS_ON, g, h, i, j, k, l, m, n, p] = chi2_in_out[IN, F_PRIORS_ON, g, h, i, j, k, l, m, n, p] + chi2_in_out[OUT, F_PRIORS_ON, g, h, i, j, k, l, m, n, p] + pulls[F_PRIORS_ON] # adding the pull terms to the chi2 value

        # If we also want to compute the chi2 without priors on the fluxes, we repeat the procedure using the nuisance parameters obtained without priors on the fluxes
        if both_flux_prior == True:
            N_pred = (evs_test[:, ES, B8] * ( 1 + xi_opt[F_PRIORS_OFF, B8] ) + 
                      evs_test[:, ES, HEP] * ( 1 + xi_opt[F_PRIORS_OFF, HEP] ) +
                      evs_test[:, CC, B8] * ( 1 + xi_opt[F_PRIORS_OFF, B8] + xi_opt[F_PRIORS_OFF, XI_CC] ) +
                      evs_test[:, CC, HEP] * ( 1 + xi_opt[F_PRIORS_OFF, HEP] + xi_opt[F_PRIORS_OFF, XI_CC] ) +
                      bg_per_bin * ( 1 + xi_opt[F_PRIORS_OFF, XI_BG] ) )        
            
            chi2_value = chi2_DUNE(N_obs=N_obs, N_pred=N_pred) 

            chi2_in_out[IN, F_PRIORS_OFF, g, h, i, j, k, l, m, n, p] = chi2_value[IN]
            chi2_in_out[OUT, F_PRIORS_OFF, g, h, i, j, k, l, m, n, p] = chi2_value[OUT]
            # In this case, we only add the pull term for the background and CC events systematics, since we are not including priors on the fluxes
            chi2_tot[F_PRIORS_OFF, g, h, i, j, k, l, m, n, p] = chi2_in_out[IN, F_PRIORS_OFF, g, h, i, j, k, l, m, n, p] + chi2_in_out[OUT, F_PRIORS_OFF, g, h, i, j, k, l, m, n, p] + pulls[F_PRIORS_OFF] # no pulls added in this case
    
    # Store the number of events if desired, along with its corresponding parameters
    if (store_N_evs):
        N_evs_stored = [evs_test_all, true_osc_params, test_osc_params, test_eps_e_matrix, test_eps_u_matrix, test_eps_d_matrix]
        save_run(N_evs_stored)

    # Also returns the chi2 without priors on the fluxes
    if both_flux_prior == True:
        return chi2_tot[F_PRIORS_ON, :], chi2_tot[F_PRIORS_OFF, :], chi2_in_out, xi_opt_mat
    
    else: return chi2_tot[F_PRIORS_ON, :], chi2_in_out, xi_opt_mat
# -------------------------------------------------------------------------------------------------------------------------
# -------------------------------------------------------------------------------------------------------------------------

# CHI2 FOR JUNO -----------------------------------------------------------------------------------------------------------
def minimize_over_xi_JUNO(N_true, N_pred, bgs,
                          both_flux_prior=True):
    """
    Minimize the chi2 with respect to the nuisance parameters (solar neutrino fluxes and backgrounds events systematics).
    
    Parameters
    ----------
    N_true : array of shape (N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
        True number of events (assuming true oscillation parameters).
    N_test : array of shape (N_FLUXES, N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
        Predicted number of events for each flux component (assuming test oscillation parameters).
    bgs : array of shape (N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
        Background events.
    both_flux_prior : bool, optional
        If True, returns nuisance parameters with and without flux priors. Default is True.
            
    Returns
    -------
    xi_opt : array of shape (FLUX_PRIORS_ON/OFF, N_FLUXES)
        Nuisance parameters that minimize the chi2.
    prior : array of shape (N_FLUXES,)
        Pull term to sum to the chi2 due to deviations from the prior.
    """
    # If both_flux_prior == True we get the results of the chi2 both with (last axis: 0) and without priors (last axis: 1) on the solar neutrino fluxes   
    
    # Initialization of nuisance parameters
    xi_opt = np.zeros((2, N_FLUXES+1))
    pull = np.zeros(2) # pull term to sum to the chi2 due to deviations from the prior, for the case with and without priors on solar fluxes 

    # The first dimension indicates if we are using priors on fluxes (0) or not (1) and the second dimension indicates the flux (B8 or hep, ecc.)
    # F_PRIORS_ON = 0
    # F_PRIORS_OFF = 1
    # The second dimension has N_FLUXES + 1 entries because we also include a nuisance parameter for the background events,
    # so xi_opt[F_PRIORS_ON, XI_BG] is the nuisance parameter for the background events when we have priors on fluxes, and xi_opt[F_PRIORS_OFF, XI_BG] is the nuisance parameter for the background events when we do not have priors on fluxes.

    # -----------------------------------------------------------------------------
    # INTRODUCING PRIORS ON THE SOLAR NEUTRINO FLUXES
    # -----------------------------------------------------------------------------
    # Quantity of interest: the relative error on the fluxes
    rel_err_flux = np.zeros(N_FLUXES)
    rel_err_flux[B8], rel_err_flux[HEP] = REL_ERR_B8_FLUX, REL_ERR_HEP_FLUX
    # -----------------------------------------------------------------------------
    # -----------------------------------------------------------------------------

    # Find the nuisance parameters that minimize the chi2. 
    # We first define the system of eqs that give the minimum of the chi2,
    # that is, find {a,b,c} such that d(chi2)/da = 0, d(chi2)/db = 0, d(chi2)/dc = 0, 
    # where a,b are the nuisance parameters for the B8 and hep fluxes respectively, 
    # and c introduces the systematics for the background events
    #       a*D1 + b*E  + c*F1 + G1 == 0 
    #       a*E  + b*D2 + c*F2 + G2 == 0
    #       a*F1 + b*F2 + c*D3 + G3 == 0

    # We first define the auxiliary variables:  
    D1 = + 1 / rel_err_flux[B8]**2
    D2 = + 1 / rel_err_flux[HEP]**2 
    D3 = + 1 / SIGMA_BG**2
    E  = 0
    F1 = 0
    F2 = 0
    G1 = 0
    G2 = 0
    G3 = 0

    Bij = bgs
    Hij = N_pred[B8] 
    Kij = N_pred[HEP] 
    N_obs_ij = N_true[B8] + N_true[HEP] + Bij
    N_pred_ij = Hij + Kij + Bij

    # The error in each bin is defined as sigma_ij^2 = N_{obs, ij}
    # However if N_obs_ij == 0, 1/sigma_ij^2 -> infty. We avoid this by setting the
    # value of sigma_squared_ij -> infty for these entries, so 1/sigma_ij^2 = 0 and 
    # they don't contribute
    sigma_squared_ij = np.where(N_obs_ij < TOL, INFTY, N_obs_ij)

    # and then compute the coefficients in the equations to solve:
    D1 += np.sum(Hij**2 / sigma_squared_ij)  
    D2 += np.sum(Kij**2 / sigma_squared_ij)
    D3 += np.sum(Bij**2 / sigma_squared_ij) 
    E  += np.sum(Hij * Kij / sigma_squared_ij)
    F1 += np.sum(Hij * Bij / sigma_squared_ij)
    F2 += np.sum(Kij * Bij / sigma_squared_ij)
    G1 += np.sum(Hij * (N_pred_ij - N_obs_ij) / sigma_squared_ij)
    G2 += np.sum(Kij * (N_pred_ij - N_obs_ij) / sigma_squared_ij)
    G3 += np.sum(Bij * (N_pred_ij - N_obs_ij) / sigma_squared_ij)
    
    # The solution of the system is given by Cramer's rule for the 3x3 matrix defined by the coefficients multiplying {a,b,c} in the system of equations
    # Let's define A = [[D1, E, F1], [E, D2, F2], [F1, F2, D3]], and the vector of constants G = [-G1, -G2, -G3]
    detA = D1 * (D2 * D3 - F2**2) - E * (E * D3 - F1 * F2) + F1 * (E * F2 - D2 * F1)
    # Then, for example, the solution for a is given by detA_a / detA, where detA_a is the determinant of the matrix obtained by replacing the first column of A with G, and similarly for b and c.
    detA_a = -G1 * (D2 * D3 - F2**2) - E * (-G2 * D3 + G3 * F2) + F1 * (-G2 * F2 + G3 * D2)
    detA_b = D1 * (-G2 * D3 + G3 * F2) - (-G1) * (E * D3 - F1 * F2) + F1 * (-E * G3 + F1 * G2)
    detA_c = D1 * (-D2 * G3 + F2 * G2) - E * (-E * G3 + F1 * G2) + (-G1) * (E * F2 - D2 * F1)

    xi_opt[F_PRIORS_ON, B8] = detA_a / detA
    xi_opt[F_PRIORS_ON, HEP] = detA_b / detA
    xi_opt[F_PRIORS_ON, XI_BG] = detA_c / detA

    if both_flux_prior == True:
        # We now solve the system again, assuming no priors on the solar fluxes but still including the systematics on the background events
        D1 = 0
        D2 = 0
        D3 = + 1 / SIGMA_BG**2 
        E  = 0
        F1 = 0
        F2 = 0
        G1 = 0
        G2 = 0
        G3 = 0

        # Bij = bgs
        # Hij = N_pred[B8] 
        # Kij = N_pred[HEP] 
        # N_obs_ij = N_true[B8] + N_true[HEP] + Bij
        # N_pred_ij = Hij + Kij + Bij
        # sigma_squared_ij = N_obs_ij 

        D1 += np.sum(Hij**2 / sigma_squared_ij)  
        D2 += np.sum(Kij**2 / sigma_squared_ij) 
        D3 += np.sum(Bij**2 / sigma_squared_ij) 
        E  += np.sum(Hij * Kij / sigma_squared_ij)
        F1 += np.sum(Hij * Bij / sigma_squared_ij)
        F2 += np.sum(Kij * Bij / sigma_squared_ij)
        G1 += np.sum(Hij * (N_pred_ij - N_obs_ij) / sigma_squared_ij)
        G2 += np.sum(Kij * (N_pred_ij - N_obs_ij) / sigma_squared_ij)
        G3 += np.sum(Bij * (N_pred_ij - N_obs_ij) / sigma_squared_ij)

        detA = D1 * (D2 * D3 - F2**2) - E * (E * D3 - F1 * F2) + F1 * (E * F2 - D2 * F1)
        detA_a = -G1 * (D2 * D3 - F2**2) - E * (-G2 * D3 + G3 * F2) + F1 * (-G2 * F2 + G3 * D2)
        detA_b = D1 * (-G2 * D3 + G3 * F2) - (-G1) * (E * D3 - F1 * F2) + F1 * (-E * G3 + F1 * G2)
        detA_c = D1 * (-D2 * G3 + F2 * G2) - E * (-E * G3 + F1 * G2) + (-G1) * (E * F2 - D2 * F1)

        xi_opt[F_PRIORS_OFF, B8] = detA_a / detA
        xi_opt[F_PRIORS_OFF, HEP] = detA_b / detA
        xi_opt[F_PRIORS_OFF, XI_BG] = detA_c / detA

    pull_B8 = ( xi_opt[F_PRIORS_ON, B8] / rel_err_flux[B8] )**2
    pull_HEP = ( xi_opt[F_PRIORS_ON, HEP] / rel_err_flux[HEP] )**2
    pull_bg = ( xi_opt[F_PRIORS_ON, XI_BG] / SIGMA_BG )**2

    pull[F_PRIORS_ON] = pull_B8 + pull_HEP + pull_bg

    # In the case without priors on the solar fluxes, we only have the pull term for the background systematics
    pull_bg_nofluxprior = ( xi_opt[F_PRIORS_OFF, XI_BG] / SIGMA_BG )**2
    pull[F_PRIORS_OFF] = pull_bg_nofluxprior
    
    return xi_opt, pull

def chi2_JUNO(N_pred, N_obs):
    """
    Chi2 computation between predicted and observed events.

    Parameters
    ----------
    N_pred : array of shape (N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
        Predicted number of events (assuming test oscillation parameters), including signal and backgrounds.
    N_obs : array of shape (N_ETA_BINS_DUNE + 1, N_TE_BINS_DUNE)
        Observed number of events. Ntrue (assuming true oscillation parameters) + background events.

    Returns
    -------
    chi2 : float
        Chi2 value.
    """

    sigma = np.sqrt(N_obs)
    # Sum over energy AND eta bins
    chi2 = np.sum(((N_pred - N_obs) / sigma)**2)

    return chi2

def chi2_loop_JUNO(true_osc_params, 
                   test_osc_params, 
                   test_eps_e_matrix, test_eps_u_matrix, test_eps_d_matrix,  
                   yrs,
                   fW_detector,
                   Ne_Sun, fluxes, flux_norm, 
                   true_eps_e_matrix=ZERO_NSI_MATRIX, true_eps_u_matrix=ZERO_NSI_MATRIX, true_eps_d_matrix=ZERO_NSI_MATRIX,
                   bin_edges=BIN_EDGES_JUNO, 
                   N_Enu_array=300, N_Te_array=300,
                   both_flux_prior=True,
                   load_N_evs=False, store_N_evs=True,
                   hide_progress=True, 
                   improved_cuts_flag=False):
    
    """
    Computes the chi2 between the number of events computed for the true and test oscillation parameters, marginalizing over the nuisance parameters for the solar neutrino flux and background events normalization.

    Parameters
    ----------
    true_osc_params : array-like  
        True oscillation parameters, (th12, th13, th23, dcp, dm21, dm31).
    test_osc_params : array of shape (num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31)
        Test oscillation parameters to scan over.
    test_eps_X_matrix : array-like of shape (# NSI matrices, 3, 3, 2)
        Array of test NSI matrices for electron/up/down-quark NSI to scan over.
    yrs : float
        Number of years of operation.
    fW_detector : function
        Exposure as a function of the neutrino trajectory, for a given detector.
    Ne_Sun : array-like
        Electron density [number of e-/cm^3] in the Sun.
    fluxes : array-like of functions
        Solar neutrino fluxes for each component, as a function of the neutrino energy.
    flux_norm : array-like
        Solar fluxes normalization for each component.
    true_eps_X_matrix : array, optional
        True NSI matrix for electron/up/down-quark NSI (default: ZERO_NSI_MATRIX).
    bin_edges : array-like, optional
        Bin edges for integration (default: BIN_EDGES_JUNO).
    N_Enu_array, N_Te_array : int, optional
        Number of points to use for the neutrino energy and electron recoil energy grids (default: 300 each).
    both_flux_prior : bool, optional
        If True, returns chi2 with and without priors in the flux normalization (default: True).
    load/store_N_evs : bool, optional
        Whether to load/store the number of events for each set of parameters (default: False for load, True for store).
    hide_progress : bool, optional
        Whether to hide the progress bar during computation (default: True).
    improved_cuts_flag : bool, optional
        Whether to use improved cuts for JUNO presented in arXiv:2510.12873 (default: False).
    
    Returns
    -------
    chi2_tot_fluxprior : array of shape (num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        Chi2 values with flux priors for test parameters.
    chi2_without_fluxprior : array, optional
        Chi2 values without flux priors (only if both_flux_prior == True).
    xi_opt_mat : array of shape (FLUX_PRIORS_ON/OFF, N_FLUXES+1, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        Nuisance parameters that minimize the chi2 for test parameters. 

    If both_flux_prior == True, the output is chi2_tot_fluxprior, chi2_without_fluxprior, xi_opt_mat.
    If both_flux_prior == False, the output is chi2_tot_fluxprior, xi_opt_mat.
    """

    th12_scan, th13_scan, th23_scan, dcp_scan, dm21_scan, dm31_scan = test_osc_params
    
    num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31 = len(th12_scan), len(th13_scan), len(th23_scan), len(dcp_scan), len(dm21_scan), len(dm31_scan)
    # First dimension of test_eps_X_matrix must indicate the number of NSI matrices to scan over (different for each type of NSI)
    num_eps_e, num_eps_u, num_eps_d = test_eps_e_matrix.shape[0], test_eps_u_matrix.shape[0], test_eps_d_matrix.shape[0]

    # Initialization of nuisance parameters. First index: FLUX_PRIORS_ON/OFF, second index: N_FLUXES+XI_BG, rest: oscillation parameters
    xi_opt_mat = np.zeros((2, N_FLUXES+1, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)) 

    # Initialize chi2 variables. First index: FLUX_PRIORS_ON/OFF, rest: oscillation parameters
    chi2_tot = np.zeros((2, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d))
    
    # Store the number of ES events for each set of test parameters (optional)
    if (store_N_evs):
        evs_test_all = np.zeros((num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, 
                                 num_eps_e, num_eps_u, num_eps_d, 
                                 N_FLUXES,
                                 N_ETA_BINS_JUNO + 1, 
                                 N_TE_BINS_JUNO))

    # Load number of events and check that they correspond to the current parameters (optional)
    if (load_N_evs):
        # ATTENTION!! : It loads the latest saved file
        evs_test_all, load_true_params, load_test_params, load_test_eps_e, load_test_eps_u, load_test_eps_d  = load_latest(prefix="N_evs", directory="Files/N_evs") 
        if (not ( np.array_equal(true_osc_params, load_true_params) and 
                  np.array_equal(test_osc_params, load_test_params) and 
                  np.array_equal(test_eps_e_matrix, load_test_eps_e) and 
                  np.array_equal(test_eps_u_matrix, load_test_eps_u) and 
                  np.array_equal(test_eps_d_matrix, load_test_eps_d) )):
            print("ERROR: Loaded N_evs do not correspond to the current parameters. Recompute N_evs")

    # Compute true events. evs_true shape: (N_FLUXES, N_ETA_BINS_JUNO + 1, N_TE_BINS_JUNO)
    evs_true, _, Te_rec = evs.Nev_JUNO(osc_params=true_osc_params, 
                                       eps_matrix_e=true_eps_e_matrix, 
                                       eps_matrix_u=true_eps_u_matrix, 
                                       eps_matrix_d=true_eps_d_matrix,
                                       yrs=yrs,
                                       fW_detector=fW_detector,
                                       Ne_Sun=Ne_Sun, fluxes=fluxes, flux_norm=flux_norm,
                                       bin_edges=bin_edges,
                                       N_Enu_array=N_Enu_array, N_Te_array=N_Te_array,
                                       improved_cuts_flag=improved_cuts_flag)

    # Sum over flux components 
    N_true = (evs_true[B8] + evs_true[HEP])

    # Read background events for JUNO, shape: (N_ETA_BINS_JUNO + 1, N_TE_BINS_JUNO)
    bg_per_bin, _ = evs.background_events_JUNO(Te_rec=Te_rec, yrs=yrs, bin_edges=bin_edges)

    # Total observed events, including backgrounds. N_obs shape: (N_ETA_BINS_JUNO + 1, N_TE_BINS_JUNO)
    N_obs = N_true + bg_per_bin

    indices_for_loop = product(range(num_th12), range(num_th13), range(num_th23), 
                               range(num_dcp), range(num_dm21), range(num_dm31), 
                               range(num_eps_e), range(num_eps_u), range(num_eps_d))
    N_indices = num_th12 * num_th13 * num_th23 * num_dcp * num_dm21 * num_dm31 * num_eps_u * num_eps_d * num_eps_e
    
    # Iterate over test oscillation parameters and NSI parameters, compute the predicted events, minimize over nuisance parameters and compute chi2 for each set of parameters
    for g, h, i, j, k, l, m, n, p in tqdm(iterable=indices_for_loop, total=N_indices, disable=hide_progress):

        test_osc_params_loop = th12_scan[g], th13_scan[h], th23_scan[i], dcp_scan[j], dm21_scan[k], dm31_scan[l]
        
        # Load or compute predicted events. evs_test shape: (N_FLUXES, N_ETA_BINS_JUNO + 1, N_TE_BINS_JUNO)
        if (load_N_evs): 
            evs_test = evs_test_all[g, h, i, j, k, l, m, n, p, :]

        else:
            evs_test, _, _ = evs.Nev_JUNO(osc_params=test_osc_params_loop,
                                          eps_matrix_e=test_eps_e_matrix[m],
                                          eps_matrix_u=test_eps_u_matrix[n],
                                          eps_matrix_d=test_eps_d_matrix[p],
                                          yrs=yrs,
                                          fW_detector=fW_detector,
                                          Ne_Sun=Ne_Sun, fluxes=fluxes, flux_norm=flux_norm,
                                          bin_edges=bin_edges,
                                          N_Enu_array=N_Enu_array, N_Te_array=N_Te_array,
                                          improved_cuts_flag=improved_cuts_flag)
        
        # Store ES events if desired
        if (store_N_evs): 
            evs_test_all[g, h, i, j, k, l, m, n, p, :] = evs_test

        # Compute nuisance parameters that minimize chi2 and store them
        xi_opt, pulls = minimize_over_xi_JUNO(N_true=evs_true, 
                                              N_pred=evs_test, 
                                              bgs=bg_per_bin, 
                                              both_flux_prior=both_flux_prior)
        
        xi_opt_mat[F_PRIORS_ON, :, g, h, i, j, k, l, m, n, p] = xi_opt[F_PRIORS_ON, :]      # with priors in the solar fluxes
        xi_opt_mat[F_PRIORS_OFF, :, g, h, i, j, k, l, m, n, p] = xi_opt[F_PRIORS_OFF, :]    # without priors in the solar fluxes
        
        # Predicted events that minimize the chi2, with nuisance parameters on solar fluxes and backgrounds
        N_pred = (evs_test[B8] * ( 1 + xi_opt[F_PRIORS_ON, B8] ) + 
                  evs_test[HEP] * ( 1 + xi_opt[F_PRIORS_ON, HEP] )
                  + bg_per_bin * ( 1 + xi_opt[F_PRIORS_ON, XI_BG] ) )
        # N_pred shape: (N_ETA_BINS_JUNO + 1, N_TE_BINS_JUNO)
        
        # The chi2_tot dimensions are (F_PRIORS_ON/OFF, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        chi2_tot[F_PRIORS_ON, g, h, i, j, k, l, m, n, p] = chi2_JUNO(N_obs=N_obs, N_pred=N_pred) + pulls[F_PRIORS_ON]

        # If we also want to compute the chi2 without priors on the fluxes, we repeat the procedure using the nuisance parameters obtained without priors on the fluxes
        if both_flux_prior == True:
            N_pred = (evs_test[B8] * ( 1 + xi_opt[F_PRIORS_OFF, B8] ) + 
                      evs_test[HEP] * ( 1 + xi_opt[F_PRIORS_OFF, HEP] )
                      + bg_per_bin * ( 1 + xi_opt[F_PRIORS_OFF, XI_BG] ) )
            
            # In this case, we only add the pull term for the background systematics, since we are not including priors on the fluxes
            chi2_tot[F_PRIORS_OFF, g, h, i, j, k, l, m, n, p] = chi2_JUNO(N_obs=N_obs, N_pred=N_pred) + pulls[F_PRIORS_OFF]
    
    # Store the number of events if desired, along with its corresponding parameters
    if (store_N_evs):
        N_evs_stored = [evs_test_all, true_osc_params, test_osc_params, test_eps_e_matrix, test_eps_u_matrix, test_eps_d_matrix]
        save_run(N_evs_stored)

    # Also returns the chi2 without priors on the fluxes
    if both_flux_prior == True:
        return chi2_tot[F_PRIORS_ON, :], chi2_tot[F_PRIORS_OFF, :], xi_opt_mat
    
    else: 
        return chi2_tot[F_PRIORS_ON, :], xi_opt_mat 

# FOR AXIAL NSI ONLY --------------------------------------------------------------------------------------------------------------------------
def chi2_loop_axial_NSI_JUNO(true_osc_params, 
                        test_osc_params, 
                        test_eps_e_matrix, test_eps_u_matrix, test_eps_d_matrix,  
                        dens_matrix_eta_Enu,
                        yrs,
                        fW_detector,
                        Ne_Sun, fluxes, flux_norm, 
                        true_eps_e_matrix=ZERO_NSI_MATRIX, true_eps_u_matrix=ZERO_NSI_MATRIX, true_eps_d_matrix=ZERO_NSI_MATRIX,
                        bin_edges=BIN_EDGES_JUNO, 
                        N_Enu_array=300, N_Te_array=300,
                        both_flux_prior=True,
                        load_N_evs=False, store_N_evs=True,
                        hide_progress=True, 
                        improved_cuts_flag=False):
    
    """
    Computes the chi2 between the number of events computed for the true and test oscillation parameters, marginalizing over the nuisance parameters for the solar neutrino flux and background events normalization.
    This function is specifically designed for the case of axial NSI, where the density matrix is not modified by the NSI parameters.

    Parameters
    ----------
    true_osc_params : array-like  
        True oscillation parameters, (th12, th13, th23, dcp, dm21, dm31).
    test_osc_params : array of shape (num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31)
        Test oscillation parameters to scan over.
    test_eps_X_matrix : array-like of shape (# NSI matrices, 3, 3, 2)
        Array of test NSI matrices for electron/up/down-quark NSI to scan over.
        The NSI must leave the density matrix unchanged.
    dens_matrix_eta_Enu : array of shape (N_ETA_BINS_DUNE + 1, N_Enu_array, 3, 3)
        Precomputed density matrix for the SM (since axial NSI do not modify it) as a function of eta and Enu.
    yrs : float
        Number of years of operation.
    fW_detector : function
        Exposure as a function of the neutrino trajectory, for a given detector.
    Ne_Sun : array-like
        Electron density [number of e-/cm^3] in the Sun.
    fluxes : array-like of functions
        Solar neutrino fluxes for each component, as a function of the neutrino energy.
    flux_norm : array-like
        Solar fluxes normalization for each component.
    true_eps_X_matrix : array, optional
        True NSI matrix for electron/up/down-quark NSI (default: ZERO_NSI_MATRIX).
    bin_edges : array-like, optional
        Bin edges for integration (default: BIN_EDGES_JUNO).
    N_Enu_array, N_Te_array : int, optional
        Number of points to use for the neutrino energy and electron recoil energy grids (default: 300 each).
    both_flux_prior : bool, optional
        If True, returns chi2 with and without priors in the flux normalization (default: True).
    load/store_N_evs : bool, optional
        Whether to load/store the number of events for each set of parameters (default: False for load, True for store).
    hide_progress : bool, optional
        Whether to hide the progress bar during computation (default: True).
    improved_cuts_flag : bool, optional
        Whether to use improved cuts for JUNO presented in arXiv:2510.12873 (default: False).

    Returns
    -------
    chi2_tot_fluxprior : array of shape (num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        Chi2 values with flux priors for test parameters.
    chi2_without_fluxprior : array, optional
        Chi2 values without flux priors (only if both_flux_prior == True).
    xi_opt_mat : array of shape (FLUX_PRIORS_ON/OFF, N_FLUXES+1, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        Nuisance parameters that minimize the chi2 for test parameters. 

    If both_flux_prior == True, the output is chi2_tot_fluxprior, chi2_without_fluxprior, xi_opt_mat.
    If both_flux_prior == False, the output is chi2_tot_fluxprior, xi_opt_mat.
    """

    th12_scan, th13_scan, th23_scan, dcp_scan, dm21_scan, dm31_scan = test_osc_params
    
    num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31 = len(th12_scan), len(th13_scan), len(th23_scan), len(dcp_scan), len(dm21_scan), len(dm31_scan)
    # First dimension of test_eps_X_matrix must indicate the number of NSI matrices to scan over (different for each type of NSI)
    num_eps_e, num_eps_u, num_eps_d = test_eps_e_matrix.shape[0], test_eps_u_matrix.shape[0], test_eps_d_matrix.shape[0] # first dimension of the array must indicate different several test matrix

    # Initialization of nuisance parameters. First index: FLUX_PRIORS_ON/OFF, second index: N_FLUXES+XI_BG, rest: oscillation parameters
    xi_opt_mat = np.zeros((2, N_FLUXES+1, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)) 

    # Initialize chi2 variables. First index: FLUX_PRIORS_ON/OFF, rest: oscillation parameters
    chi2_tot = np.zeros((2, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d))
    
    # Store the number of ES events for each set of test parameters (optional)
    if (store_N_evs):
        evs_test_all = np.zeros((num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, 
                                 num_eps_e, num_eps_u, num_eps_d, 
                                 N_FLUXES,
                                 N_ETA_BINS_JUNO + 1, 
                                 N_TE_BINS_JUNO))

    # Load number of events and check that they correspond to the current parameters (optional)
    if (load_N_evs):
        # ATTENTION!! : It loads the latest saved file
        evs_test_all, load_true_params, load_test_params, load_test_eps_e, load_test_eps_u, load_test_eps_d  = load_latest(prefix="N_evs", directory="Files/N_evs")
        if (not ( np.array_equal(true_osc_params, load_true_params) and 
                  np.array_equal(test_osc_params, load_test_params) and 
                  np.array_equal(test_eps_e_matrix, load_test_eps_e) and 
                  np.array_equal(test_eps_u_matrix, load_test_eps_u) and 
                  np.array_equal(test_eps_d_matrix, load_test_eps_d) )):
            print("ERROR: Loaded N_evs do not correspond to the current parameters. Recompute N_evs")

    # Compute true events. evs_true shape: (N_FLUXES, N_ETA_BINS_JUNO + 1, N_TE_BINS_JUNO)
    evs_true, _, Te_rec = evs.Nev_JUNO_axial_NSI(osc_params=true_osc_params, 
                                                 eps_matrix_e=true_eps_e_matrix, 
                                                 eps_matrix_u=true_eps_u_matrix, 
                                                 eps_matrix_d=true_eps_d_matrix,
                                                 dens_matrix_eta_Enu=dens_matrix_eta_Enu,
                                                 yrs=yrs,
                                                 fW_detector=fW_detector,
                                                 Ne_Sun=Ne_Sun, fluxes=fluxes, flux_norm=flux_norm,
                                                 bin_edges=bin_edges,
                                                 N_Enu_array=N_Enu_array, N_Te_array=N_Te_array,
                                                 improved_cuts_flag=improved_cuts_flag)

    # Sum over flux components 
    N_true = (evs_true[B8] + evs_true[HEP])

    # Read background events for JUNO, shape: (N_ETA_BINS_JUNO + 1, N_TE_BINS_JUNO)
    bg_per_bin, _ = evs.background_events_JUNO(Te_rec=Te_rec, yrs=yrs, bin_edges=bin_edges)

    # Total observed events, including backgrounds. N_obs shape: (N_ETA_BINS_JUNO + 1, N_TE_BINS_JUNO)
    N_obs = N_true + bg_per_bin

    indices_for_loop = product(range(num_th12), range(num_th13), range(num_th23), 
                               range(num_dcp), range(num_dm21), range(num_dm31), 
                               range(num_eps_e), range(num_eps_u), range(num_eps_d))
    N_indices = num_th12 * num_th13 * num_th23 * num_dcp * num_dm21 * num_dm31 * num_eps_u * num_eps_d * num_eps_e
    
    # Iterate over test oscillation parameters and NSI parameters, compute the predicted events, minimize over nuisance parameters and compute chi2 for each set of parameters
    for g, h, i, j, k, l, m, n, p in tqdm(iterable=indices_for_loop, total=N_indices, disable=hide_progress):

        test_osc_params_loop = th12_scan[g], th13_scan[h], th23_scan[i], dcp_scan[j], dm21_scan[k], dm31_scan[l]
        
        # Load or compute predicted events. evs_test shape: (N_FLUXES, N_ETA_BINS_JUNO + 1, N_TE_BINS_JUNO)
        if (load_N_evs): 
            evs_test = evs_test_all[g, h, i, j, k, l, m, n, p, :]

        else:
            evs_test, _, _ = evs.Nev_JUNO_axial_NSI(osc_params=test_osc_params_loop,
                                                    eps_matrix_e=test_eps_e_matrix[m],
                                                    eps_matrix_u=test_eps_u_matrix[n],
                                                    eps_matrix_d=test_eps_d_matrix[p],
                                                    dens_matrix_eta_Enu=dens_matrix_eta_Enu,
                                                    yrs=yrs,
                                                    fW_detector=fW_detector,
                                                    Ne_Sun=Ne_Sun, fluxes=fluxes, flux_norm=flux_norm,
                                                    bin_edges=bin_edges,
                                                    N_Enu_array=N_Enu_array, N_Te_array=N_Te_array,
                                                    improved_cuts_flag=improved_cuts_flag)
        
        # Store ES events if desired
        if (store_N_evs): 
            evs_test_all[g, h, i, j, k, l, m, n, p, :] = evs_test

        # Compute nuisance parameters that minimize chi2 and store them
        xi_opt, pulls = minimize_over_xi_JUNO(N_true=evs_true, 
                                              N_pred=evs_test, 
                                              bgs=bg_per_bin, 
                                              both_flux_prior=both_flux_prior)
        
        xi_opt_mat[F_PRIORS_ON, :, g, h, i, j, k, l, m, n, p] = xi_opt[F_PRIORS_ON, :]      # with pull terms in the solar fluxes
        xi_opt_mat[F_PRIORS_OFF, :, g, h, i, j, k, l, m, n, p] = xi_opt[F_PRIORS_OFF, :]    # without pull terms in the solar fluxes
        
        # Predicted events that minimize the chi2, with nuisance parameters on solar fluxes and backgrounds
        N_pred = (evs_test[B8] * ( 1 + xi_opt[F_PRIORS_ON, B8] ) + 
                  evs_test[HEP] * ( 1 + xi_opt[F_PRIORS_ON, HEP] )
                  + bg_per_bin * ( 1 + xi_opt[F_PRIORS_ON, XI_BG] ) )
        # N_pred shape: (N_ETA_BINS_JUNO + 1, N_TE_BINS_JUNO)
        
        # The chi2_tot dimensions are (F_PRIORS_ON/OFF, num_th12, num_th13, num_th23, num_dcp, num_dm21, num_dm31, num_eps_e, num_eps_u, num_eps_d)
        chi2_tot[F_PRIORS_ON, g, h, i, j, k, l, m, n, p] = chi2_JUNO(N_obs=N_obs, N_pred=N_pred) + pulls[F_PRIORS_ON]

        # If we also want to compute the chi2 without priors on the fluxes, we repeat the procedure using the nuisance parameters obtained without priors on the fluxes
        if both_flux_prior == True:
            N_pred = (evs_test[B8] * ( 1 + xi_opt[F_PRIORS_OFF, B8] ) + 
                      evs_test[HEP] * ( 1 + xi_opt[F_PRIORS_OFF, HEP] )
                      + bg_per_bin * ( 1 + xi_opt[F_PRIORS_OFF, XI_BG] ) )
            
            # In this case, we only add the pull term for the background systematics, since we are not including priors on the fluxes
            chi2_tot[F_PRIORS_OFF, g, h, i, j, k, l, m, n, p] = chi2_JUNO(N_obs=N_obs, N_pred=N_pred) + pulls[F_PRIORS_OFF]
    
    # Store the number of events if desired, along with its corresponding parameters
    if (store_N_evs):
        N_evs_stored = [evs_test_all, true_osc_params, test_osc_params, test_eps_e_matrix, test_eps_u_matrix, test_eps_d_matrix]
        save_run(N_evs_stored)

    # Also returns the chi2 without priors on the fluxes
    if both_flux_prior == True:
        return chi2_tot[F_PRIORS_ON, :], chi2_tot[F_PRIORS_OFF, :], xi_opt_mat
    
    else: 
        return chi2_tot[F_PRIORS_ON, :], xi_opt_mat 
# -------------------------------------------------------------------------------------------------------------------------
# -------------------------------------------------------------------------------------------------------------------------


# -------------------------------------------------------------------------------------------------------------------------
# ADD PRIORS TO SOLAR PARAMETERS FROM JUNO REACTOR DATA
# -------------------------------------------------------------------------------------------------------------------------

def chi2_JUNO_react(sinsqrth12, sdm, future=False):
    """
    Prior on the solar parameters from the latest JUNO reactor data (60 days). Taken from arXiv:2511.14593.
    If future=True, it uses the prospects for JUNO in 6 years of operation from Table 6 of arXiv:2204.13249.
    """
    sigma_sdm = 0.12e-5
    sigma_sinsqrth12 = 0.0087
    
    # Prospects for JUNO in 6 years of operation. Table 6 of arXiv:2204.13249
    if future:
        sigma_sdm = 0.024e-5
        sigma_sinsqrth12 = 0.0016

    # Best-fit from arXiv:2511.14593 (60 days of JUNO data)
    sinsqrth12_bf = 0.3092 
    sdm_bf = 7.5e-5

    chi2_JUNO_react = ((sinsqrth12 - sinsqrth12_bf) / sigma_sinsqrth12)**2 + ((sdm - sdm_bf) / sigma_sdm)**2
    
    return chi2_JUNO_react