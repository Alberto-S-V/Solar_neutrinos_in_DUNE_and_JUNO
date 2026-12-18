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
import pandas as pd
from scipy import interpolate
import warnings
from scipy.special import ellipk as K
from parameters import *
from density_matrix import eps_from3f, rho_earth_3x3_avg
from xsec import xsec_ES_w_NSI, xsec_i_CC_SM, exc_states

# EXPOSURE AND EFFICIENCIES FOR DUNE AND JUNO -----------------------------------------------------------------------------

# Exposure as a function of time for DUNE
def exposure_DUNE(yrs, int_type=ES):
    """
    Exposure for DUNE, defined as the number of targets times the number of years, for ES and CC events separately.
    For ES events, the number of targets is given by the number of electrons in the detector, while for CC events it is given by the number of argon nuclei.

    NOTE: We consider the first 6 yrs of operation with a fiducial mass of 20 ktons (Phase I). Afterwards, we consider the operation with a fiducial mass of 40 ktons (Phase II).
          This ultimately depends on when the third and fourth FD modules are available. 
          With this assumption, DUNE detector will reach a exposure of 200 kton-years after 8 years of operation.
          For a detailed discussion of the DUNE exposure, see arXiv:2203.06100 (Tab. 2).
          Note that arXiv:2203.06100 considers that the third and fourth FD modules would be available after 4 and 6 years of operation, respectively.

    Parameters
    ----------
    yrs : float
        Number of years of operation (see the note to understand the correspondence between years and kton yrs).
    int_type : str, optional
        Interaction type (ES or CC).

    Returns
    -------
    expos : float
        Exposure in terms of number of targets times years (in seconds), for the given interaction type.
    """

    # First 6 years: 20 kton
    if yrs <= 6: 
        kton_yrs = M_DUNE * yrs

    # We consider that the fiducial mass increases to 40 kton after 6 years of operation. Note that the discussion in arXiv:2203.06100 is slightly different from our assumptions.
    else: 
        kton_yrs = 6 * M_DUNE + (yrs - 6) * 2*M_DUNE

    # Convert kton-year to gr-year
    gr_yrs = kton_yrs * 1e9

    # Detector parameters
    Mol_Ar = 40                     # g/mol of Ar: if molar density is increased, the number of events decreases
    N_argon = gr_yrs * NA / Mol_Ar  # argon number in the detector
    N_electrons = 18 * N_argon      # electron number in the detector, 18 electrons per argon atom

    # For ES events, the exposure is 18 times larger than for CC events
    if int_type == ES: 
        expos = N_electrons * YRS_TO_SEC

    # CC events
    elif int_type == CC:
        expos = N_argon * YRS_TO_SEC
    else:
        raise ValueError("Please provide a valid interaction type (ES or CC)")

    return expos

# Exposure as a function of time for JUNO
def exposure_JUNO(yrs):
    """
    Exposure for JUNO, defined as the number of targets times the number of years, for ES events.
    For JUNO, we only consider ES events, so the number of targets is given by the number of electrons in the detector.

    Parameters
    ----------
    yrs : float
        Number of years of operation. We consider 20 kton fiducial mass (arXiv:2006.11760).
    
    Returns
    -------
    expos : float
        Exposure in terms of number of targets times years (in seconds), for ES events.
    """
    
    Ne_per_kt =  3.38e32                    # number of electrons/kton taken from 2006.11760 (page 9)
    N_electrons = Ne_per_kt * M_JUNO        # for the fiducial mass we take 20 kton, later we will apply some energy-dependent fiducial volume reduction, following arXiv:2006.17760
    expos = N_electrons * YRS_TO_SEC * yrs

    return expos

# Efficiencies for DUNE
# Separation of events into inside/outside the cone contributions (40º half-angle cone, different efficiencies for ES and CC events, see arXiv:1808.08232)
def eff_in_out_DUNE(int_type, eff_in_ES=FRAC_IN_ES, eff_out_CC=FRAC_OUT_CC):
    """
    Separation of events into inside/outside a 40º half-angle cone, see arXiv:1808.08232.
    This separation yields different efficiencies for ES and CC events.

    Parameters
    ----------
    int_type : float
        Interaction type (ES or CC).
    eff_in_ES : float, optional
        Efficiency for ES events inside the cone (default: 0.81).
    eff_out_CC : float, optional
        Efficiency for CC events outside the cone (default: 0.88).
    
    Returns
    -------
    eff_in_out : array-like (eff_in, eff_out)
        Efficiencies for events inside/outside the cone, for the given interaction type.
    """

    if int_type==ES:
        return (eff_in_ES, 1 - eff_in_ES)
    elif int_type==CC:
        return (1 - eff_out_CC, eff_out_CC)
    else:
        raise ValueError("Please provide a valid interaction type (ES or CC)")

# Efficiencies and fiducial volume reduction for JUNO
def FV_JUNO(Te_array):
    """
    Apply energy-dependent fiducial volume cuts for JUNO, as given in Table 4 of arXiv:2006.17760.

    Parameters
    ----------
    Te_array : array-like
        Array of RECONSTRUCTED electron recoil energies (in MeV) for which to compute the fiducial volume reduction.
    
    Returns
    -------
    fid_vol : array-like shape (len(Te_array),)
        Array containing the fiducial volume reduction factor for each reconstructed energy.
    """

    FV_low = 7.9 / M_JUNO
    FV_mid = 12.2 / M_JUNO
    FV_hi = 16.2 / M_JUNO

    fid_vol = np.zeros_like(Te_array)
    fid_vol = np.where(Te_array < 3, FV_low, fid_vol)
    fid_vol = np.where(((Te_array >= 3) & (Te_array < 5)), FV_mid, fid_vol)
    fid_vol = np.where(Te_array >= 5, FV_hi, fid_vol)
    
    return fid_vol

def eff_FV_JUNO(Te_array, improved_cuts_flag=False):
    """
    Apply both detection efficiencies and energy-dependent fiducial volume cuts for JUNO, as given in Table 4 of arXiv:2006.17760.

    Parameters
    ----------
    Te_array : array-like
        Array of RECONSTRUCTED electron recoil energies (in MeV) for which to compute the efficiency detection times fiducial volume reduction.
    improved_cuts_flag : bool, optional
        Default is False, and the detection efficiencies correspond to the JUNO collaboration (arXiv:2006.17760). If True, apply the detection efficiencies corresponding to arXiv:2510.12873, which increases the detection efficiency by decreasing the deadtime associated to muon vetoes.
    
    Returns
    -------
    eff_fv : array-like shape (len(Te_array),)
        Array containing the efficiency times fiducial volume reduction factor for each reconstructed energy.
    """

    eff_low = 0.51 
    eff_mid = 0.41
    eff_hi = 0.52

    # Proposed in arXiv:2510.12873 to decrease deadtime down to 14%
    if improved_cuts_flag:

        eff_low = 0.89
        eff_mid = 0.89
        eff_hi = 0.89

    eff = np.zeros_like(Te_array)
    eff = np.where(Te_array < 3, eff_low, eff)
    eff = np.where(((Te_array >= 3) & (Te_array < 5)), eff_mid, eff)
    eff = np.where(Te_array >= 5, eff_hi, eff)

    # Detection efficiency times fiducial volume reduction, as a function of the reconstructed electron recoil energy
    eff_fv =  eff * FV_JUNO(Te_array) 

    return eff_fv
# -------------------------------------------------------------------------------------------------------------------------
# -------------------------------------------------------------------------------------------------------------------------


# SMEARING ----------------------------------------------------------------------------------------------------------------
# Gaussian smearing, with sigma = SIGMA_RES_DUNE * Te_rec for DUNE, and sigma = RES_JUNO(Te_rec) for JUNO
def gaussian_smearing(x, mu, sigma):
    """
    Compute the Gaussian smearing function for given x, mu and sigma.
    
    Parameters
    -----------
    x : array-like
        True recoil energy values (Te_true), in MeV.
    mu : array-like
        Reconstructed recoil energy values (Te_rec), in MeV.
    sigma : array-like
        Energy resolution of the detector, in MeV. For DUNE, sigma = SIGMA_RES_DUNE * Te_rec, while for JUNO, sigma = RES_JUNO(Te_rec).

    Returns
    -------
    smearing : array-like shape (len(Te_rec), len(Te_true))
        Smearing matrix.
    """
    return 1/(sigma[:, None] * np.sqrt(2*np.pi)) * np.exp(-(x[None, :] - mu[:, None])**2 / (2 * sigma[:, None]**2))

# Energy resolution for DUNE and JUNO
def RES_DUNE(Te):
    """
    Energy resolution for DUNE. By default, energy-independent 7% energy resolution, following arXiv:1601.02984.
    """
    return SIGMA_ERES_DUNE * Te

def RES_JUNO(Evis, a=2.614*0.01, b=0.64*0.01, c=1.205*0.01):
    """
    Energy resolution for JUNO. By default, energy resolution is given by Eq. 12 in arXiv:2405.17860, {a, b, c} taken from the default values in Tab. 5.
    It corresponds to a energy resolution of around 3% at 1 MeV, and ~1% at 10 MeV.
    """
    return Evis * np.sqrt((a / np.sqrt(Evis))**2 + b**2 + (c / Evis)**2)

def add_gaussian_smearing_ES(Te_true, Te_rec, dNdT_true, sigma_res): 
    """
    Apply gaussian smearing and integrate over the TRUE electron recoil energy, for ES events.

    Parameters
    ----------
    Te_true : array-like
        True electron recoil energy, in MeV.
    Te_rec : array-like
        Reconstructed electron recoil energy, in MeV.
    dNdT_true : array-like
        Differential ES event rate as a function of the true electron recoil energy, shape (len(Te_true),).
    sigma_res : array-like shape (len(Te_rec),)
        Energy resolution of the detector.
    
    Returns
    -------
    dNdT_rec : array-like shape (len(Te_rec),)
        Differential ES event rate as a function of the RECONSTRUCTED electron recoil energy.
    """

    # Check that Te_true and dNdT_true have the same shape
    if len(Te_true) != len(dNdT_true):
        raise ValueError('Te_true and dNdT_true should have the same shape')
    
    # Compute smearing matrix with shape (len(Te_rec), len(Te_true))
    smearing = np.array(gaussian_smearing(x=Te_true, mu=Te_rec, sigma=sigma_res))

    # Integrate over Te_true (axis = 1)
    dNdT_rec = np.trapz(smearing * dNdT_true[None, :], Te_true, axis=1)

    return dNdT_rec

def add_gaussian_smearing_CC(Te_true, Te_rec, dNdT_true, Enu_arr, sigma_res):
    """
    Apply gaussian smearing and integrate over the NEUTRINO ENERGY, for CC events.

    Parameters
    ----------
    Te_true : array-like
        True electron recoil energy values, in MeV.
    Te_rec : array-like
        Reconstructed electron recoil energy values, in MeV.
    dNdT_true : array-like
        Differential CC event rate as a function of the true electron recoil energy, shape (len(Te_true),).
    Enu_arr : array-like
        Neutrino energy values (Enu), in MeV.
    sigma_res : array-like shape (len(Te_rec),)
        Energy resolution of the detector.

    Returns
    -------
    dNdT_rec : array-like shape (len(Te_rec),)
        Differential CC event rate as a function of the RECONSTRUCTED electron recoil energy.
    """

    # Check that Te_true and dNdT_true have the same shape
    if (len(Te_true) != len(dNdT_true)) | (len(Enu_arr) != len(Te_true)):
        raise ValueError('Enu, Te_true and dNdT_true should have the same shape')

    # Compute smearing matrix with shape (len(Te_rec), len(Te_true))
    smearing = np.array(gaussian_smearing(x=Te_true, mu=Te_rec, sigma=sigma_res)) 
   
    # Integrate over Enu_arr. For CC events, Te_true is completely determined by Enu (for each one of the excited nuclear states)
    dNdT_rec = np.trapz(smearing * dNdT_true[None, :], Enu_arr, axis=1)

    return dNdT_rec
    
# Integrate dNdT_rec inside each energy bin provided:
def bin_events(dN_dx, x, bin_edges, Nint_for_bin=300):
    """
    Integrate dN/dx over given bins in a variable x.

    Parameters
    ----------
    dN_dx : array-like
        Differential event rate (same shape as x).
    x : array-like
        Fine grid for variable x (must be sorted).
    bin_edges : array-like
        Bin edges for integration (e.g. [0, 1, 2, 3]).
    Nint_for_bin : int, optional
        Number of points to use for the integration inside each bin (default: 300).

    Returns
    -------
    N_per_bin : array-like
        Integrated number of events in each bin.
    """

    Nbins = len(bin_edges) - 1
    N_per_bin = np.zeros(Nbins)
    dN_dx_interp = interpolate.interp1d(y=dN_dx, x=x, kind='linear', bounds_error=False, fill_value=0)

    for i in range(Nbins):
        # Select number of energies to be integrated inside each energy bin with Nint_for_bin
        x_int = np.linspace(bin_edges[i], bin_edges[i+1], Nint_for_bin)
        y_int = dN_dx_interp(x_int)
        N_per_bin[i] = np.trapz(y_int, x_int)
    
    return np.array(N_per_bin)

def midbins_from_edges(bin_edges):
    """
    Compute the mid-bin values from the bin edges.
    """
    bins_L = np.array(bin_edges[:-1])
    bins_R = np.array(bin_edges[1:])
    midbins = (bins_L + bins_R)/2
    return midbins


def smear_and_bin_ES(density_matrix,
                     xsec, 
                     Enu_array, Te_true, Te_rec, 
                     exposure_ES,
                     fluxes, flux_norm,
                     bin_edges,
                     sigma_res,
                     eff,
                     N_Enu_int=400,
                     Nint_for_bin=300,
                     flux_components=FLUX_COMP):
    """
    Compute the predicted number of ES events for each bin in eta and in Te_rec. Smearing, detection efficiencies and binning are already applied.

    Parameters
    ----------
    density_matrix : array-like of shape (N_ETA_BINS + 1, len(Enu), 3, 3)
        Average neutrino density matrix over possible neutrino trajectories, as a function of the neutrino energy and for each eta bin.
    xsec : array-like of shape (3, 3, len(Enu), len(Te_true))
        ES differential cross section, as a function of the neutrino energy and the true electron recoil energy, in flavor space, in units of MeV^-3.
    Enu_array : array-like
        Neutrino energy grid, in MeV.
    Te_true : array-like
        True electron recoil energy grid, in MeV.
    Te_rec : array-like
        Reconstructed electron recoil energy grid, in MeV.
    exposure_ES : float
        Exposure for ES events (in s^-1).
    fluxes : array-like of functions
        Solar neutrino fluxes for each component, as a function of the neutrino energy.
    flux_norm : array-like
        Solar fluxes normalization for each component.
    bin_edges : array-like
        Bin edges for integration.
    sigma_res : array-like of shape (len(Te_rec),)
        Energy resolution of the detector, as a function of the reconstructed electron recoil energy.
    eff : array-like of shape (len(Te_rec),)
        Detection efficiency as a function of the reconstructed electron recoil energy.
    N_Enu_int : int, optional
        Number of points to use for the integration over the neutrino energy (default: 400).
    Nint_for_bin : int, optional
        Number of points to use for the integration over each energy bin (default: 300).
    flux_components : array-like, optional
        List of flux components to be included in the computation (default: B8, HEP).
    
    Returns
    -------
    events_pred_ES : array-like of shape (NUM_FLUXES, N_ETA_BINS + 1, len(bin_edges) - 1)
        Predicted number of ES events in each energy bin, for each flux component and each eta bin.
    dNdT_ES_rec : array-like of shape (NUM_FLUXES, N_ETA_BINS + 1, len(Te_rec))
        Predicted differential ES event rate as a function of the reconstructed electron recoil energy, for each flux component and each eta bin, after smearing and applying detection efficiencies. This is the result before binning, and it can be useful for plotting the
    """
    
    # Number of bins in Te_rec and in eta
    Nbins = len(bin_edges) - 1
    N_eta = len(density_matrix)
    events_pred_ES = np.zeros((N_FLUXES, N_eta, Nbins))

    # Matrix multiplication in flavor space: dens_matrix: (N_ETA_BINS + 1) x len(Enu) x 3 x 3  @  xsec: 3 x 3 x len(Enu) x len(Te_true)
    dens_times_xsec_ES = np.einsum('aeij,jket->ikaet', density_matrix, xsec)  
    # The result is shape 3 x 3 x (N_ETA_BINS + 1) x len(Enu) x len(Te_true)
    # The trace over the first and second axis gives a trace of shape (N_ETA_BINS + 1) x len(Enu) x len(Te_true)
    trace_ES = np.trace(dens_times_xsec_ES, axis1=0, axis2=1)
    # Check that the imaginary part of the trace is negligible
    if np.any(np.abs(np.imag(trace_ES)) > 1e-6): 
        raise ValueError("non-negligible imaginary part found in the computation of ES events!")
    trace_ES = np.real(trace_ES)
    
    # Differential ES event rates as a function of Te
    dNdT_ES_true = np.zeros((N_FLUXES, N_eta, len(Te_true)))
    dNdT_ES_rec = np.zeros((N_FLUXES, N_eta, len(Te_rec)))
    
    # Minimum neutrino energy for a given Te_true, from kinematics of the ES scattering
    Enumin = 0.5 * (Te_true + np.sqrt(Te_true**2 + 2. * M_ELECTRON * Te_true))  # shape (len(Te_true),)

    # For each flux component
    for c in flux_components:
        # Differential solar neutrino flux
        c_flux = flux_norm[c] * fluxes[c](Enu_array)
        # Integrand of the differential event rate
        diff_rates_ES = exposure_ES * c_flux[..., None] * trace_ES          # shape (N_ETA_BINS + 1) x len(Enu) x len(Te_true)
    
        # For each eta bin and for each Te_true
        for j in range(0, N_eta):
            for i in range(0, len(Te_true)):
                # For each Te_true, we interpolate the diff. rates and integrate over Enu
                diff_rates_ES_interp = interpolate.interp1d(y=diff_rates_ES[j, :, i], x=Enu_array)
                x_int = np.linspace(Enumin[i], Enu_array[-1], N_Enu_int)    # (N_Enu_int = 400 by default)
                
                if Enumin[i] > ENU_MAX: 
                    dNdT_ES_true[c, j, i] = 0
                else:
                    y_int = diff_rates_ES_interp(x_int)
                    # Integrate over Enu
                    dNdT_ES_true[c, j, i] = np.trapz(y_int, x_int)
                    
            # Apply gaussian smearing
            dNdT_ES_rec[c, j] = add_gaussian_smearing_ES(Te_true=Te_true,
                                                         Te_rec=Te_rec,
                                                         dNdT_true=dNdT_ES_true[c, j],
                                                         sigma_res=sigma_res)
            
            # Apply efficiency to ES events (energy-dependent for JUNO, equal to 1 for DUNE -we apply it later-)
            dNdT_ES_rec[c, j] *= eff            
            
            # Bin events
            events_pred_ES[c, j] = bin_events(dN_dx=dNdT_ES_rec[c, j], x=Te_rec, bin_edges=bin_edges, Nint_for_bin=Nint_for_bin) 
 
    return events_pred_ES, dNdT_ES_rec


def smear_and_bin_CC(density_matrix,
                     xsec_CC, Te_i_array,
                     Enu_array, Te_rec,
                     exposure_CC,
                     fluxes, flux_norm,
                     bin_edges, 
                     sigma_res,
                     threshold,
                     Nint_for_bin=300,
                     flux_components=FLUX_COMP,
                     excited_states=exc_states):
    """
    Compute the predicted number of ES events for each bin in eta and in Te_rec. Smearing, detection efficiencies and binning are already applied.

    Parameters
    ----------
    density_matrix : array-like of shape (N_ETA_BINS + 1, len(Enu), 3, 3)
        Average neutrino density matrix over possible neutrino trajectories, as a function of the neutrino energy and for each eta bin.
    xsec_CC : array-like of shape (len(Enu_array), 15 (# of excited states))
        Total CC cross section for each excited nuclear state, as a function of the neutrino energy and in units of MeV^-2.
    Te_i_array : array-like of shape (len(Enu_array), 15 (# of excited states))
        True electron recoil energy, determined by the neutrino energy, and for each excited nuclear state, in MeV.
    Enu_array : array-like
        Neutrino energy grid, in MeV.
    Te_rec : array-like
        Reconstructed electron recoil energy grid, in MeV.
    exposure_CC : float
        Exposure for CC events (in s^-1).
    fluxes : array-like of functions
        Solar neutrino fluxes for each component, as a function of the neutrino energy.
    flux_norm : array-like
        Solar fluxes normalization for each component.
    bin_edges : array-like
        Bin edges for integration.
    sigma_res : array-like of shape (len(Te_rec),)
        Energy resolution of the detector, as a function of the reconstructed electron recoil energy.
    threshold : float
        Energy threshold for the detector.
    Nint_for_bin : int, optional
        Number of points to use for the integration over each energy bin (default: 300).
    flux_components : array-like, optional
        List of flux components to be included in the computation (default: B8, HEP).
    excited_states : array-like, optional
        List of excited nuclear states to be included in the computation (default: 15 excited states considered in arXiv:1808.08232).
    
    Returns
    -------
    events_pred_ES : array-like of shape (NUM_FLUXES, N_ETA_BINS + 1, len(bin_edges) - 1)
        Predicted number of ES events in each energy bin, for each flux component and each eta bin.
    dNdT_ES_rec : array-like of shape (NUM_FLUXES, N_ETA_BINS + 1, len(Te_rec))
        Predicted differential ES event rate as a function of the reconstructed electron recoil energy, for each flux component and each eta bin, after smearing and applying detection efficiencies. This is the result before binning, and it can be useful for plotting the
    """

    # Number of bins in Te_rec and in eta
    Nbins = len(bin_edges) - 1
    N_eta = len(density_matrix)
    events_pred_CC = np.zeros((N_FLUXES, N_eta, Nbins))

    # Take ee element of dens_matrix: shape (N_ETA_BINS + 1, len(Enu), 3, 3)  
    Pee = density_matrix[:, :, 0, 0]
    # Check that the imaginary part of Pee is negligible
    if np.any(np.abs(np.imag(Pee)) > 1e-6): 
        raise ValueError("non-negligible imaginary part found in the computation of CC events!") 
    
    Pee = np.real(Pee)
    xsec_Pee = xsec_CC * Pee[:, :, None]        # shape (N_eta, len(Enu), num. of excited states)
    
    # Differential CC event rates as a function of Te_rec (observed)
    dNdT_CC_rec = np.zeros((N_FLUXES, N_eta, len(Te_rec)))

    # We check that the bin edges are above the threshold, otherwise we clip them to the threshold and give a warning:
    if np.any(bin_edges < threshold):
        warnings.warn(
            "Some bin edges are below the energy threshold. "
            "They will be clipped to the threshold.",
            UserWarning,)
        bin_edges = np.maximum(bin_edges, threshold)

    # For each flux component
    for c in flux_components:
        # Differential solar neutrino flux
        c_flux = flux_norm[c] * fluxes[c](Enu_array)
        for j in range(0, N_eta):
            # We sum over all contributions from the excited states:
            for i in range(len(excited_states)):
                
                Te_true_i = Te_i_array[:, i]    # shape (len(Enu),), the true electron recoil energy for each Enu for the ith excited state
                # Differential event rates (for eta bin j), dN/dTrec, should have shape len(Enu)
                dNdT_true_i = exposure_CC * c_flux * xsec_Pee[j, :, i]     # xsec for the ith excited state times P_ee
                # Apply smearing function, centered in Te^i(Enu), and integrate over Enu
                dNdT_CC_rec_i = add_gaussian_smearing_CC(Te_true=Te_true_i, 
                                                         Te_rec=Te_rec, 
                                                         dNdT_true=dNdT_true_i, 
                                                         Enu_arr=Enu_array, 
                                                         sigma_res=sigma_res)
                
                # The result is already in Te_rec. We sum the contributions for all reactions
                dNdT_CC_rec[c, j] += dNdT_CC_rec_i

            # Bin the events in Trec
            events_pred_CC[c, j] = bin_events(dN_dx=dNdT_CC_rec[c, j], x=Te_rec, bin_edges=bin_edges, Nint_for_bin=Nint_for_bin) 

    return events_pred_CC, dNdT_CC_rec


# NUMBER OF EVENTS IN DUNE ------------------------------------------------------------------------------------------------
# Compute number of events in DUNE per energy/eta bin for a given set of input parameters
def Nev_per_type_DUNE(osc_params, 
                      eps_matrix_e, eps_matrix_u, eps_matrix_d, 
                      yrs,                       # t=8years -> exposure of 200kton-yr
                      fW_detector,
                      Ne_Sun, fluxes, flux_norm,
                      bin_edges=BIN_EDGES_DUNE,
                      N_Enu_array=300, N_Te_array=300, 
                      flux_components=FLUX_COMP,
                      excited_states=exc_states):
    """ 
    Returns the number of events in DUNE per energy/eta bin, for each flux component and for ES and CC rates separately.

    Parameters
    ----------
    osc_params : array-like
        Oscillation parameters, in the order: (th12, th13, th23, dcp, dm21, dm31).
    eps_matrix_e, eps_matrix_u, eps_matrix_d : array-like of shape (3, 3, 2)
        NSI parameters for e, u, d in flavor space and for Right (0) and Left (1) chiralities (last axis).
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
    bin_edges : array-like, optional
        Bin edges for integration (default: BIN_EDGES_DUNE).
    N_Enu_array, N_Te_array : int, optional
        Number of points to use for the neutrino energy and electron recoil energy grids (default: 300 each).
    flux_components : array-like, optional
        List of flux components to be included in the computation (default: B8, HEP).
    excited_states : array-like, optional
        List of excited nuclear states to be included in the computation of CC events (default: 15 excited states considered in arXiv:1808.08232).
    
    Returns
    -------
    events : array-like of shape (ES/CC, NUM_FLUXES, N_ETA_BINS_DUNE + 1, len(bin_edges) - 1)
        Number of events in DUNE per energy/eta bin, for each flux component and for ES and CC rates separately. The first axis corresponds to the interaction type (0 for ES, 1 for CC), the second axis corresponds to the flux component, the third/fourth axis corresponds to the eta/energy bins.
    Te_rec : array-like
        Reconstructed electron recoil energy grid, in MeV, for which the events are computed.
    """
        
    # Electron density near the center of the Sun, assumed for the adiabatic approx (in cm^-3)
    NeSun_center = Ne_Sun[I_SUN_CENTER] 
    
    # Unpack oscillation parameters
    th12, th13, th23, dcp, dm21, dm31 = osc_params

    Enu_arr = np.linspace(ENU_MIN, ENU_MAX, N_Enu_array)
    Te_true = np.linspace(ENU_MIN, ENU_MAX, N_Te_array)  
    # To guarantee that the events are properly redistributed, we define Trec_min, Trec_max as
    Te_rec_min = Te_true[0] * (1. - 5.*SIGMA_ERES_DUNE)
    Te_rec_max = min(ENU_MAX, Te_true[-1] * (1. + 5.*SIGMA_ERES_DUNE))
    Te_rec = np.linspace(Te_rec_min, Te_rec_max, N_Te_array) 

    # Exposure for ES and CC events 
    exposure_ES = exposure_DUNE(yrs=yrs, int_type=ES)
    exposure_CC = exposure_DUNE(yrs=yrs, int_type=CC)
    # Efficiency (energy-independent for DUNE; we apply it later)
    eff_DUNE = 1
    # Energy resolution of the detector
    sigma_res = SIGMA_ERES_DUNE * Te_rec

    # Cross section is computed with all NSI (L and R coefficients separately) 
    xsec_ES = xsec_ES_w_NSI(Enu_arr, Te_true, eps_matrix_e)                      # Matrix in flavor space
    # SM CC cross section
    xsec_CC, Te_i_array = xsec_i_CC_SM(Enu_arr, excited_states=exc_states)       # Matrix in flavor space

    # The density matrix only cares about the vector NSI combination, so we add L+R
    eps_matrix_e_vec = eps_matrix_e[:,:,0] + eps_matrix_e[:,:,1]
    eps_matrix_u_vec = eps_matrix_u[:,:,0] + eps_matrix_u[:,:,1]
    eps_matrix_d_vec = eps_matrix_d[:,:,0] + eps_matrix_d[:,:,1]

    # Solar NSI paramters in two families
    epsD_e, epsN_e = eps_from3f(osc_params=osc_params, eps_matrix_V=eps_matrix_e_vec)
    epsD_u, epsN_u = eps_from3f(osc_params=osc_params, eps_matrix_V=eps_matrix_u_vec)
    epsD_d, epsN_d = eps_from3f(osc_params=osc_params, eps_matrix_V=eps_matrix_d_vec)
    
    # Density matrix averaged over possible neutrino trajectories, for each eta bin
    dens_matrix_eta_Enu = rho_earth_3x3_avg(osc_params=osc_params, 
                                            Enu=Enu_arr,
                                            NeSun_0=NeSun_center, 
                                            epsD_vec=[epsD_e, epsD_u, epsD_d], 
                                            epsN_vec=[epsN_e, epsN_u, epsN_d], 
                                            fW_detector=fW_detector,
                                            eta_arr=ETA_ARR_DUNE, idx_eta_mid=IDX_ETA_DUNE,
                                            subdivisions=3)
    
    # Apply smearing and binning for ES and CC events separately. The result is the number of events in each eta/energy bin and for each flux component.
    events_pred_ES, dNdT_ES_rec = smear_and_bin_ES(density_matrix=dens_matrix_eta_Enu, 
                                                   xsec=xsec_ES,
                                                   Enu_array=Enu_arr, Te_true=Te_true, Te_rec=Te_rec,
                                                   exposure_ES=exposure_ES, 
                                                   fluxes=fluxes, flux_norm=flux_norm,
                                                   bin_edges=bin_edges,
                                                   sigma_res=sigma_res,
                                                   eff=eff_DUNE,
                                                   flux_components=flux_components)

    events_pred_CC, dNdT_CC_rec = smear_and_bin_CC(density_matrix=dens_matrix_eta_Enu, 
                                                   xsec_CC=xsec_CC, Te_i_array=Te_i_array,
                                                   Enu_array=Enu_arr, Te_rec=Te_rec,
                                                   exposure_CC=exposure_CC,
                                                   fluxes=fluxes, flux_norm=flux_norm,
                                                   bin_edges=bin_edges,
                                                   sigma_res=sigma_res,
                                                   threshold=DUNE_THRES,
                                                   flux_components=flux_components,
                                                   excited_states=excited_states)
    
    events = [0, 0]
    events[ES] = events_pred_ES
    events[CC] = events_pred_CC
    events = np.array(events) 

    return events, Te_rec

def Nev_in_out_DUNE(osc_params, 
                    eps_matrix_e, eps_matrix_u, eps_matrix_d, 
                    yrs,                       # t=8years -> exposure of 200kton-yr
                    fW_detector,
                    Ne_Sun, fluxes, flux_norm,
                    bin_edges=BIN_EDGES_DUNE,
                    N_Enu_array=300, N_Te_array=300,
                    flux_components=FLUX_COMP,
                    excited_states=exc_states):
    """ 
    Returns the number of events in DUNE per energy/eta bin, for each flux component and for ES and CC rates separately.
    Later, it separates the events into inside and outside the selection cone, according to the efficiency factors for each interaction type.

    Parameters
    ----------
    osc_params : array-like
        Oscillation parameters, in the order: (th12, th13, th23, dcp, dm21, dm31).
    eps_matrix_e, eps_matrix_u, eps_matrix_d : array-like of shape (3, 3, 2)
        NSI parameters for e, u, d in flavor space and for Right (0) and Left (1) chiralities (last axis).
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
    bin_edges : array-like, optional
        Bin edges for integration (default: BIN_EDGES_DUNE).
    N_Enu_array, N_Te_array : int, optional
        Number of points to use for the neutrino energy and electron recoil energy grids (default: 300 each).
    flux_components : array-like, optional
        List of flux components to be included in the computation (default: B8, HEP).
    excited_states : array-like, optional
        List of excited nuclear states to be included in the computation of CC events (default: 15 excited states considered in arXiv:1808.08232).
    
    Returns
    -------
    events_in_out : array-like of shape (IN/OUT, ES/CC, NUM_FLUXES, N_ETA_BINS_DUNE + 1, len(bin_edges) - 1)
        Number of events in DUNE per energy/eta bin, for each flux component and separated into inside and outside the selection cone.
    Te_rec : array-like
        Reconstructed electron recoil energy grid, in MeV, for which the events are computed.
    """

    events, Te_rec = Nev_per_type_DUNE(osc_params=osc_params, 
                                       eps_matrix_e=eps_matrix_e, eps_matrix_u=eps_matrix_u, eps_matrix_d=eps_matrix_d,
                                       yrs=yrs,
                                       fW_detector=fW_detector,
                                       Ne_Sun=Ne_Sun, fluxes=fluxes, flux_norm=flux_norm, 
                                       bin_edges=bin_edges,
                                       N_Enu_array=N_Enu_array, N_Te_array=N_Te_array,
                                       flux_components=flux_components,
                                       excited_states=excited_states)

    
    events_in_out = [[0, 0], [0,  0]]
    events_in_out[IN][ES] = eff_in_out_DUNE(ES)[IN] * events[ES]
    events_in_out[IN][CC] = eff_in_out_DUNE(CC)[IN] * events[CC]
    events_in_out[OUT][ES] = eff_in_out_DUNE(ES)[OUT] * events[ES]
    events_in_out[OUT][CC] = eff_in_out_DUNE(CC)[OUT] * events[CC]
    
    return np.array(events_in_out), Te_rec

def read_bgs_DUNE(filename_bg_in='Files/Backgrounds/background_inside_DUNE.dat',
                  filename_bg_out='Files/Backgrounds/background_outside_DUNE.dat'):
    """
    Read backgrounds in DUNE and interpolate them.
    """

    # IN/OUT contributions
    background_inside = np.array(pd.read_csv(filename_bg_in),dtype=float)
    background_outside = np.array(pd.read_csv(filename_bg_out),dtype=float)

    back_i_model = interpolate.interp1d(background_inside[:,0], background_inside[:,1], bounds_error=False, fill_value=0)
    back_o_model = interpolate.interp1d(background_outside[:,0], background_outside[:,1], bounds_error=False, fill_value=0)
    
    back_model = [0, 0]
    back_model[IN] = back_i_model
    back_model[OUT] = back_o_model

    return back_model

def background_events_DUNE(Te_rec, yrs, bin_edges=BIN_EDGES_DUNE):
    """ 
    Load background events, compute the number of events per bin and rescale the result according to the desired exposure time.

    Parameters
    ----------
    Te_rec : array-like
        Reconstructed electron recoil energy grid, in MeV, for which the background events are computed.
    yrs : float
        Number of years of operation.
    bin_edges : array-like, optional
        Bin edges for integration (default: BIN_EDGES_DUNE).
    
    Returns
    -------
    backgrounds_per_eta : array-like of shape (IN/OUT, N_ETA_BINS_DUNE + 1, len(bin_edges) - 1)
        Background events in DUNE per energy/eta bin, for inside and outside the selection cone. 
        The first axis corresponds to inside (0) and outside (1) the cone, the second axis corresponds to the eta bins (night/day) and the last one corresponds to the energy bins.
    """

    back_model = read_bgs_DUNE()

    # Return midbins in case they are needed
    midbins = midbins_from_edges(bin_edges)

    backgrounds = np.zeros((2, len(midbins)))
    for k in (IN, OUT):
        backgrounds[k, :] = bin_events(back_model[k](Te_rec), Te_rec, bin_edges)

    # Rescale total backgrounds to the desired exposure time 
    backgrounds_rescaled = backgrounds * exposure_DUNE(yrs=yrs, int_type=ES) / exposure_DUNE(yrs=5, int_type=ES)    # (backgrounds do not depend on the interaction type, so int_type just needs to be the same)
    
    # Backgrounds for each eta bin
    backgrounds_per_eta = np.zeros((2, N_ETA_BINS_DUNE + 1, len(midbins)))
    for k in (IN, OUT):
        # return backgrounds binned in eta. For this, we rescale them assuming they are uniform in cos(eta)
        delta_coseta_per_bin = np.diff(np.cos(ETA_BIN_EDGES_DUNE))
        weight_per_bin = 0.5 * delta_coseta_per_bin / delta_coseta_per_bin.sum() # 0.5 factor is the total night weight
        weight_per_bin = np.append(weight_per_bin, 0.5)                          # last bin = day bin (total weight = 0.5)
        backgrounds_per_eta[k] = np.array([backgrounds_rescaled[k] * weight_per_bin[i] for i in range(0, N_ETA_BINS_DUNE + 1)])

    return backgrounds_per_eta, midbins

# AXIAL NSI ONLY ----------------------------------------------------------------------------------------------------------
def Nev_per_type_DUNE_axial_NSI(osc_params, 
                                eps_matrix_e, eps_matrix_u, eps_matrix_d, 
                                dens_matrix_eta_Enu,       # for axial NSI, the density matrix is not modified with respect to the SM, no need to recompute it
                                yrs,                       # t=8years -> exposure corresponding to 100kton-yr
                                fW_detector,
                                Ne_Sun, fluxes, flux_norm,
                                bin_edges=BIN_EDGES_DUNE,
                                N_Enu_array=300, N_Te_array=300, 
                                flux_components=FLUX_COMP,
                                excited_states=exc_states):
    """ 
    Returns the number of events in DUNE per energy/eta bin, for each flux component and for ES and CC rates separately.
    Dedicated to the case of axial NSI, where the density matrix is not modified with respect to the SM case.

    Parameters
    ----------
    osc_params : array-like
        Oscillation parameters, in the order: (th12, th13, th23, dcp, dm21, dm31).
    eps_matrix_e, eps_matrix_u, eps_matrix_d : array-like of shape (3, 3, 2)
        AXIAL NSI parameters for e, u, d in flavor space and for Right (0) and Left (1) chiralities (last axis).
    dens_matrix_eta_Enu : array-like of shape (N_ETA_BINS_DUNE + 1, len(Enu), 3, 3)
        Neutrino density matrix averaged over possible neutrino trajectories, as a function of the neutrino energy and for each eta bin, computed in the SM case (since axial NSI do not modify it).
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
    bin_edges : array-like, optional
        Bin edges for integration (default: BIN_EDGES_DUNE).
    N_Enu_array, N_Te_array : int, optional
        Number of points to use for the neutrino energy and electron recoil energy grids (default: 300 each).
    flux_components : array-like, optional
        List of flux components to be included in the computation (default: B8, HEP).
    excited_states : array-like, optional
        List of excited nuclear states to be included in the computation of CC events (default: 15 excited states considered in arXiv:1808.08232).
    
    Returns
    -------
    events : array-like of shape (ES/CC, NUM_FLUXES, N_ETA_BINS_DUNE + 1, len(bin_edges) - 1)
        Number of events in DUNE per energy/eta bin, for each flux component and for ES and CC rates separately. The first axis corresponds to the interaction type (0 for ES, 1 for CC), the second axis corresponds to the flux component, the third/fourth axis corresponds to the eta/energy bins.
    Te_rec : array-like
        Reconstructed electron recoil energy grid, in MeV, for which the events are computed.
    """

    Enu_arr = np.linspace(ENU_MIN, ENU_MAX, N_Enu_array)
    Te_true = np.linspace(ENU_MIN, ENU_MAX, N_Te_array)  
    # To guarantee that the events are properly redistributed, we define Trec_min, Trec_max as
    Te_rec_min = Te_true[0] * (1. - 5.*SIGMA_ERES_DUNE)
    Te_rec_max = min(ENU_MAX, Te_true[-1] * (1. + 5.*SIGMA_ERES_DUNE))
    Te_rec = np.linspace(Te_rec_min, Te_rec_max, N_Te_array) 

    # Exposure for ES and CC events 
    exposure_ES = exposure_DUNE(yrs=yrs, int_type=ES)
    exposure_CC = exposure_DUNE(yrs=yrs, int_type=CC)
    # Efficiency (energy-independent for DUNE; we apply it later)
    eff_DUNE = 1
    # Energy resolution of the detector
    sigma_res = SIGMA_ERES_DUNE * Te_rec

    # Cross section is computed with all NSI (L and R coefficients separately) 
    xsec_ES = xsec_ES_w_NSI(Enu_arr, Te_true, eps_matrix_e)                      # Matrix in flavor space
    # SM CC cross section
    xsec_CC, Te_i_array = xsec_i_CC_SM(Enu_arr, excited_states=exc_states)       # Matrix in flavor space

    # The density matrix only cares about the vector combination, so we do not need to recompute it again (SM density matrix)
    # Check that the vector combination is null
    # if (np.any(np.abs(eps_matrix_e[:,:,0] + eps_matrix_e[:,:,1]) > 1e-6) or
    #     np.any(np.abs(eps_matrix_u[:,:,0] + eps_matrix_u[:,:,1]) > 1e-6) or
    #     np.any(np.abs(eps_matrix_d[:,:,0] + eps_matrix_d[:,:,1]) > 1e-6)):
    #     raise ValueError("The vector combination of NSI parameters is not null, but we are assuming only axial NSI. Please check the input NSI matrices.")
    
    # Apply smearing and binning for ES and CC events separately. The result is the number of events in each eta/energy bin and for each flux component.
    events_pred_ES, dNdT_ES_rec = smear_and_bin_ES(density_matrix=dens_matrix_eta_Enu, 
                                                   xsec=xsec_ES,
                                                   Enu_array=Enu_arr, Te_true=Te_true, Te_rec=Te_rec,
                                                   exposure_ES=exposure_ES, 
                                                   fluxes=fluxes, flux_norm=flux_norm,
                                                   bin_edges=bin_edges,
                                                   sigma_res=sigma_res,
                                                   eff=eff_DUNE,
                                                   flux_components=flux_components)
    
    events_pred_CC, dNdT_CC_rec = smear_and_bin_CC(density_matrix=dens_matrix_eta_Enu, 
                                                   xsec_CC=xsec_CC, Te_i_array=Te_i_array,
                                                   Enu_array=Enu_arr, Te_rec=Te_rec,
                                                   exposure_CC=exposure_CC,
                                                   fluxes=fluxes, flux_norm=flux_norm,
                                                   bin_edges=bin_edges,
                                                   sigma_res=sigma_res,
                                                   threshold=DUNE_THRES,
                                                   flux_components=flux_components,
                                                   excited_states=excited_states)

    events = [0, 0]
    events[ES] = events_pred_ES
    events[CC] = events_pred_CC
    events = np.array(events) 

    return events, Te_rec

def Nev_in_out_DUNE_axial_NSI(osc_params, 
                              eps_matrix_e, eps_matrix_u, eps_matrix_d, 
                              dens_matrix_eta_Enu,       # for axial NSI, the density matrix is not modified with respect to the SM, no need to recompute it
                              yrs,                       # t=8years -> exposure of 200kton-yr
                              fW_detector,
                              Ne_Sun, fluxes, flux_norm,
                              bin_edges=BIN_EDGES_DUNE,
                              N_Enu_array=300, N_Te_array=300,
                              flux_components=FLUX_COMP,
                              excited_states=exc_states):
    """ 
    Returns the number of events in DUNE per energy/eta bin, for each flux component and for ES and CC rates separately.
    Later, it separates the events into inside and outside the selection cone, according to the efficiency factors for each interaction type.
    Dedicated to the case of axial NSI, where the density matrix is not modified with respect to the SM case.

    NOTE: For simplicity here we sum up the contributions from ES and CC rates, but this is not necessary
    (may be returned separately if needed).

    Parameters
    ----------
    osc_params : array-like
        Oscillation parameters, in the order: (th12, th13, th23, dcp, dm21, dm31).
    eps_matrix_e, eps_matrix_u, eps_matrix_d : array-like of shape (3, 3, 2)
        AXIAL NSI parameters for e, u, d in flavor space and for Right (0) and Left (1) chiralities (last axis).
    dens_matrix_eta_Enu : array-like of shape (N_ETA_BINS_DUNE + 1, len(Enu), 3, 3)
        Neutrino density matrix averaged over possible neutrino trajectories, as a function of the neutrino energy and for each eta bin, computed in the SM case (since axial NSI do not modify it).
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
    bin_edges : array-like, optional
        Bin edges for integration (default: BIN_EDGES_DUNE).
    N_Enu_array, N_Te_array : int, optional
        Number of points to use for the neutrino energy and electron recoil energy grids (default: 300 each).
    flux_components : array-like, optional
        List of flux components to be included in the computation (default: B8, HEP).
    excited_states : array-like, optional
        List of excited nuclear states to be included in the computation of CC events (default: 15 excited states considered in arXiv:1808.08232).
    
    Returns
    -------
    events_in_out : array-like of shape (IN/OUT, NUM_FLUXES, N_ETA_BINS_DUNE + 1, len(bin_edges) - 1)
        Number of events in DUNE per energy/eta bin, for each flux component and separated into inside and outside the selection cone. ES and CC contributions are summed up.
    Te_rec : array-like
        Reconstructed electron recoil energy grid, in MeV, for which the events are computed.
    """

    events, Te_rec = Nev_per_type_DUNE_axial_NSI(osc_params=osc_params, 
                                                 eps_matrix_e=eps_matrix_e, 
                                                 eps_matrix_u=eps_matrix_u, 
                                                 eps_matrix_d=eps_matrix_d, 
                                                 dens_matrix_eta_Enu=dens_matrix_eta_Enu,  # for axial NSI, the density matrix is not modified with respect to the SM, no need to recompute it
                                                 yrs=yrs,                                  # t=8years -> exposure of 200kton-yr
                                                 fW_detector=fW_detector,
                                                 Ne_Sun=Ne_Sun, fluxes=fluxes, flux_norm=flux_norm, 
                                                 bin_edges=bin_edges,
                                                 N_Enu_array=N_Enu_array, N_Te_array=N_Te_array,
                                                 flux_components=flux_components,
                                                 excited_states=excited_states)

    events_in_out = [[0, 0], [0,  0]]
    events_in_out[IN][ES] = eff_in_out_DUNE(ES)[IN] * events[ES]
    events_in_out[IN][CC] = eff_in_out_DUNE(CC)[IN] * events[CC]
    events_in_out[OUT][ES] = eff_in_out_DUNE(ES)[OUT] * events[ES]
    events_in_out[OUT][CC] = eff_in_out_DUNE(CC)[OUT] * events[CC]

    return np.array(events_in_out), Te_rec
# -------------------------------------------------------------------------------------------------------------------------
# -------------------------------------------------------------------------------------------------------------------------

# NUMBER OF EVENTS IN JUNO ------------------------------------------------------------------------------------------------
# Compute number of events in JUNO per energy/eta bin for a given set of input parameters
def Nev_JUNO(osc_params, 
             eps_matrix_e, eps_matrix_u, eps_matrix_d, 
             yrs,                               # t=10years -> exposure of 200kton-yr
             fW_detector,
             Ne_Sun, fluxes, flux_norm,
             bin_edges=BIN_EDGES_JUNO,
             N_Enu_array=300, N_Te_array=300,   # Attention! at least 300 points to obtain accurate results
             flux_components=FLUX_COMP,
             improved_cuts_flag=False):
    """ 
    Returns the number of events in JUNO per energy/eta bin, for each flux component and for ES and CC rates separately.

    Parameters
    ----------
    osc_params : array-like
        Oscillation parameters, in the order: (th12, th13, th23, dcp, dm21, dm31).
    eps_matrix_e, eps_matrix_u, eps_matrix_d : array-like of shape (3, 3, 2)
        NSI parameters for e, u, d in flavor space and for Right (0) and Left (1) chiralities (last axis).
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
    bin_edges : array-like, optional
        Bin edges for integration (default: BIN_EDGES_JUNO).
    N_Enu_array, N_Te_array : int, optional
        Number of points to use for the neutrino energy and electron recoil energy grids (default: 300 each).
    flux_components : array-like, optional
        List of flux components to be included in the computation (default: B8, HEP).
    improved_cuts_flag : bool, optional
        Whether to apply the proposed detection efficiency in arXiv:1808.08232 due to a lower deadtime cut (default: False).
    
    Returns
    -------
    events : array-like of shape (NUM_FLUXES, N_ETA_BINS_JUNO + 1, len(bin_edges) - 1)
        Number of events in JUNO per energy/eta bin, for each flux component. The first axis corresponds to the flux component, the second/third axis corresponds to the eta/energy bins.
    Te_rec : array-like
        Reconstructed electron recoil energy grid, in MeV, for which the events are computed.
    """

    # Electron density near the center of the Sun, assumed for the adiabatic approx (in cm^-3)
    NeSun_center = Ne_Sun[I_SUN_CENTER] 
    
    # Unpack oscillation parameters
    th12, th13, th23, dcp, dm21, dm31 = osc_params

    Enu_arr = np.linspace(ENU_MIN, ENU_MAX, N_Enu_array)
    Te_true = np.linspace(ENU_MIN, ENU_MAX, N_Te_array)  
    # To guarantee that the events are properly redistributed, we define Trec_min, Trec_max as:
    Te_rec_min = Te_true[0] * (1. - 5.*0.03)    # energy resolution is approx 3% at 1 MeV
    Te_rec_max = min(ENU_MAX, Te_true[-1] * (1. + 5.*0.03))
    Te_rec = np.linspace(Te_rec_min, Te_rec_max, N_Te_array)

    # Exposure for ES events 
    exposure_ES = exposure_JUNO(yrs=yrs)
    # Energy-dependent efficiency 
    eff_JUNO = eff_FV_JUNO(Te_rec, improved_cuts_flag=improved_cuts_flag)
    # Energy resolution of the detector
    sigma_res = RES_JUNO(Te_rec)  
    
    # Cross section is computed with all NSI (L and R coefficients separately) 
    xsec_ES = xsec_ES_w_NSI(Enu_arr, Te_true, eps_matrix_e)     # Matrix in flavor space
    
    # The density matrix only cares about the vector combination, so we add L+R
    eps_matrix_e_vec = eps_matrix_e[:,:,0] + eps_matrix_e[:,:,1]
    eps_matrix_u_vec = eps_matrix_u[:,:,0] + eps_matrix_u[:,:,1]
    eps_matrix_d_vec = eps_matrix_d[:,:,0] + eps_matrix_d[:,:,1]

    # Solar NSI paramters in two families
    epsD_e, epsN_e = eps_from3f(osc_params=osc_params, eps_matrix_V=eps_matrix_e_vec)
    epsD_u, epsN_u = eps_from3f(osc_params=osc_params, eps_matrix_V=eps_matrix_u_vec)
    epsD_d, epsN_d = eps_from3f(osc_params=osc_params, eps_matrix_V=eps_matrix_d_vec)

    # Density matrix averaged over possible neutrino trajectories, for each eta bin
    dens_matrix_eta_Enu = rho_earth_3x3_avg(osc_params=osc_params,
                                            Enu=Enu_arr, 
                                            NeSun_0=NeSun_center, 
                                            epsD_vec=[epsD_e, epsD_u, epsD_d], 
                                            epsN_vec=[epsN_e, epsN_u, epsN_d], 
                                            fW_detector=fW_detector,
                                            eta_arr=ETA_ARR_JUNO, idx_eta_mid=IDX_ETA_JUNO,
                                            subdivisions=3)

    # Apply smearing and binning. The result is the number of events in each eta/energy bin and for each flux component.
    events_pred_ES, dNdT_ES_rec = smear_and_bin_ES(density_matrix=dens_matrix_eta_Enu, 
                                                   xsec=xsec_ES,
                                                   Enu_array=Enu_arr, Te_true=Te_true, Te_rec=Te_rec,
                                                   exposure_ES=exposure_ES,
                                                   fluxes=fluxes, flux_norm=flux_norm,
                                                   bin_edges=bin_edges,
                                                   sigma_res=sigma_res,
                                                   eff=eff_JUNO,
                                                   flux_components=flux_components)

    return events_pred_ES, dNdT_ES_rec, Te_rec

# AXIAL NSI ONLY ----------------------------------------------------------------------------------------------------------
def Nev_JUNO_axial_NSI(osc_params, 
                       eps_matrix_e, eps_matrix_u, eps_matrix_d, 
                       dens_matrix_eta_Enu,                 # for axial NSI, the density matrix is not modified with respect to the SM, no need to recompute it
                       yrs,                                 # t=10years -> exposure of 200kton-yr
                       fW_detector,
                       Ne_Sun, fluxes, flux_norm,
                       bin_edges,
                       N_Enu_array=300, N_Te_array=300,     # Attention! at least 300 points to obtain accurate results
                       flux_components=FLUX_COMP,
                       improved_cuts_flag=False):
    """ 
    Returns the number of events in JUNO per energy/eta bin, for each flux component and for ES and CC rates separately.

    Parameters
    ----------
    osc_params : array-like
        Oscillation parameters, in the order: (th12, th13, th23, dcp, dm21, dm31).
    eps_matrix_e, eps_matrix_u, eps_matrix_d : array-like of shape (3, 3, 2)
        AXIAL NSI parameters for e, u, d in flavor space and for Right (0) and Left (1) chiralities (last axis).
    dens_matrix_eta_Enu : array-like of shape (N_ETA_BINS_JUNO + 1, len(Enu), 3, 3)
        Neutrino density matrix averaged over possible neutrino trajectories, as a function of the neutrino energy and for each eta bin, computed in the SM case (since axial NSI do not modify it).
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
    bin_edges : array-like, optional
        Bin edges for integration (default: BIN_EDGES_JUNO).
    N_Enu_array, N_Te_array : int, optional
        Number of points to use for the neutrino energy and electron recoil energy grids (default: 300 each).
    flux_components : array-like, optional
        List of flux components to be included in the computation (default: B8, HEP).
    improved_cuts_flag : bool, optional
        Whether to apply the proposed detection efficiency in arXiv:1808.08232 due to a lower deadtime cut (default: False).
    
    Returns
    -------
    events : array-like of shape (NUM_FLUXES, N_ETA_BINS_JUNO + 1, len(bin_edges) - 1)
        Number of events in JUNO per energy/eta bin, for each flux component. The first axis corresponds to the flux component, the second/third axis corresponds to the eta/energy bins.
    Te_rec : array-like
        Reconstructed electron recoil energy grid, in MeV, for which the events are computed.
    """

    # Electron density near the center of the Sun, assumed for the adiabatic approx (in cm^-3)
    NeSun_center = Ne_Sun[I_SUN_CENTER] 
    
    # Unpack oscillation parameters
    th12, th13, th23, dcp, dm21, dm31 = osc_params

    Enu_arr = np.linspace(ENU_MIN, ENU_MAX, N_Enu_array)
    Te_true = np.linspace(ENU_MIN, ENU_MAX, N_Te_array)  
    # To guarantee that the events are properly redistributed, we define Trec_min, Trec_max as:
    Te_rec_min = Te_true[0] * (1. - 5.*0.03)    # energy resolution is approx 3% at 1 MeV
    Te_rec_max = min(ENU_MAX, Te_true[-1] * (1. + 5.*0.03))
    Te_rec = np.linspace(Te_rec_min, Te_rec_max, N_Te_array)

    # Exposure for ES events 
    exposure_ES = exposure_JUNO(yrs=yrs)
    # Energy-dependent efficiency  
    eff_JUNO = eff_FV_JUNO(Te_rec, improved_cuts_flag=improved_cuts_flag)
    # Energy resolution of the detector
    sigma_res = RES_JUNO(Te_rec)
    
    # Cross section is computed with all NSI (L and R coefficients separately) 
    xsec_ES = xsec_ES_w_NSI(Enu_arr, Te_true, eps_matrix_e)     # Matrix in flavor space
    
    # The density matrix only cares about the vector combination, so we do not need to recompute it again (SM density matrix)
    # Check that the vector combination is null
    if (np.any(np.abs(eps_matrix_e[:,:,0] + eps_matrix_e[:,:,1]) > 1e-6) or
        np.any(np.abs(eps_matrix_u[:,:,0] + eps_matrix_u[:,:,1]) > 1e-6) or
        np.any(np.abs(eps_matrix_d[:,:,0] + eps_matrix_d[:,:,1]) > 1e-6)):
        raise ValueError("The vector combination of NSI parameters is not null, but we are assuming only axial NSI. Please check the NSI matrices.")

    events_pred_ES, dNdT_ES_rec = smear_and_bin_ES(density_matrix=dens_matrix_eta_Enu, 
                                                   xsec=xsec_ES,
                                                   Enu_array=Enu_arr, Te_true=Te_true, Te_rec=Te_rec,
                                                   exposure_ES=exposure_ES,
                                                   fluxes=fluxes, flux_norm=flux_norm,
                                                   bin_edges=bin_edges,
                                                   sigma_res=sigma_res,
                                                   eff=eff_JUNO,
                                                   flux_components=flux_components)

    return events_pred_ES, dNdT_ES_rec, Te_rec

def read_bgs_JUNO(bin_edges=BIN_EDGES_JUNO, 
                  filename_bg_sp='Files/Backgrounds/spallation_bg_JUNO.csv',
                  filename_bg_U='Files/Backgrounds/radio_U_bg_JUNO.csv',
                  filename_bg_Th='Files/Backgrounds/radio_Th_bg_JUNO.csv',
                  filename_bg_reactor='Files/Backgrounds/reactor_bg_JUNO.csv'):
    """
    Read backgrounds in JUNO and interpolate them.
    """

    # Read spallation background, in units of 1/(MeV * day * kton). Taken from Fig. 8 of arXiv:2510.12873
    bg_sp = np.array(pd.read_csv(filename_bg_sp, header=None), dtype=float) 

    # Read radioactivity and reactor backgrounds, in units of Nevents / 0.1 MeV for 10 yrs of operation. 
    # Taken from Fig. 11 of arXiv:2006.11760, thus the binning must be the same 
    # FV cuts and efficiencies are already applied 
    if (np.allclose(np.diff(bin_edges), 0.1*np.ones(len(bin_edges)-1), atol=1e-2) == False):
        raise ValueError("The binning of non-spallation backgrounds events is fixed to 0.1 MeV, as given in arXiv:2006.11760. Please provide bin_edges with a bin width of 0.1 MeV, or adapt the code to rebin the non-spallation backgrounds to the desired binning.")

    Nbg_U = np.array(pd.read_csv(filename_bg_U, header=None), dtype=float) 
    Nbg_Th = np.array(pd.read_csv(filename_bg_Th, header=None), dtype=float) 
    Nbg_reactor = np.array(pd.read_csv(filename_bg_reactor, header=None), dtype=float)
    
    evs_U_model = interpolate.interp1d(Nbg_U[:,0], Nbg_U[:,1], bounds_error=False, fill_value=0) 
    evs_Th_model = interpolate.interp1d(Nbg_Th[:,0], Nbg_Th[:,1], bounds_error=False, fill_value=0)
    evs_reactor_model = interpolate.interp1d(Nbg_reactor[:,0], Nbg_reactor[:,1], bounds_error=False, fill_value=0)

    # For spallation backgrounds, we use the differential spectrum, in units of 1/(MeV * day * kton), as presented in Fig. 8 of arXiv:2510.12873
    # Later we need to apply the FV reduction to this spectrum, and then we can integrate it in bins of energy to obtain the number of events per bin. 
    dNbg_sp_model = interpolate.interp1d(bg_sp[:,0], bg_sp[:,1], bounds_error=False, fill_value=0)

    return dNbg_sp_model, evs_U_model, evs_Th_model, evs_reactor_model 

def background_events_JUNO(Te_rec, yrs, bin_edges=BIN_EDGES_JUNO):
    """ 
    Load background events, compute the number of events per bin and rescale the result according to chosen statistics.

    Parameters
    ----------
    Te_rec : array-like
        Reconstructed electron recoil energy grid, in MeV, for which the background events are computed.
    yrs : float
        Number of years of operation.
    bin_edges : array-like, optional
        Bin edges for integration (default: BIN_EDGES_JUNO).
    
    Returns
    -------
    backgrounds_per_eta : array-like of shape (N_ETA_BINS_JUNO + 1, len(bin_edges)-1)
        Background events in JUNO per energy/eta bin. 
    """

    dNbg_sp_model, evs_U_model, evs_Th_model, evs_reactor_model = read_bgs_JUNO(bin_edges)

    # Return midbins in case they are needed
    midbins = midbins_from_edges(bin_edges) 

    # Apply FV reduction to the spallation background interpolation
    dNbg_sp = dNbg_sp_model(Te_rec) * M_JUNO * FV_JUNO(Te_rec)

    bg_sp_day_kton_binned = bin_events(dN_dx=dNbg_sp, x=Te_rec, bin_edges=bin_edges)
    days_pr_yr = 365
    bg_sp_per_yr_binned = bg_sp_day_kton_binned * days_pr_yr 
    
    # Rescale backgrounds to the desired number of years
    bg_sp = bg_sp_per_yr_binned * yrs 
    
    # Radioactivity and reactor backgrounds (events already binned in energy, for 10 yrs of operation). Taken from Fig. 11 of arXiv:2006.11760. 
    # We rescale them to the desired number of years and then redistribute them uniformly in cos(eta)
    # Radioactive backgrounds already account for the FV reduction.
    bg_U = evs_U_model(midbins) * (yrs/10.)
    bg_Th = evs_Th_model(midbins) * (yrs/10.)
    bg_reactor = evs_reactor_model(midbins) * (yrs/10.)

    total_bgs = bg_sp + bg_U + bg_Th + bg_reactor

    delta_coseta_per_bin = np.diff(np.cos(ETA_BIN_EDGES_JUNO)) 
    weight_per_bin = 0.5 * delta_coseta_per_bin / delta_coseta_per_bin.sum()    # 0.5 factor is the total night weight
    weight_per_bin = np.append(weight_per_bin, 0.5)                             # last bin = day bin (total weight = 0.5)

    backgrounds_per_eta = np.array([total_bgs * weight_per_bin[i] for i in range(0, N_ETA_BINS_JUNO + 1)])
    
    return backgrounds_per_eta, midbins
# -------------------------------------------------------------------------------------------------------------------------
# -------------------------------------------------------------------------------------------------------------------------