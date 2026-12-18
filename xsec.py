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
from scipy.integrate import simpson,trapezoid,quad,cumulative_trapezoid
from scipy import interpolate
from itertools import product
from functools import reduce
import warnings
import time
from scipy.interpolate import RegularGridInterpolator as GridInterp
from scipy.interpolate import interp1d
from scipy.special import ellipk as K
from parameters import *

# ES CROSS-SECTION FOR NU-E SCATTERING -----------------------------------------------

# Effective couplings in presence of NSI (3x3 matrices in flavor space)
def c_NSI_ES(eps_matrix_e):
    """
    Compute the effective couplings for electron-neutrino elastic scattering in the presence of NSI.
    
    Parameters
    ----------
    eps_matrix_e : 3 x 3 x 2 matrix
        eps_matrix_e[:, :, 0] are the right-handed NSI parameters, eps_matrix_e[:, :, 1] are the left-handed NSI parameters. The first two indices correspond to the neutrino flavors (e, mu, tau).
    
    Returns
    -------
    c : 3 x 3 x 2 matrix
        Effective couplings for neutrino-electron ES, including NSI effects. The first two indices correspond to the neutrino flavors, and the last index corresponds to right-handed (0) and left-handed (1) couplings.
    """

    # eps_matrix_e is a 3 x 3 x 2 matrix, where the last axis is for right ([:, :, 0]) and left ([:, :, 1]) couplings
    c = np.zeros((3, 3, 2), dtype=complex)
    
    # SM couplings (no radiative corrections included)
    CR_e = SW2
    CL_e = SW2 - 1/2 + 1
    CR_m = SW2
    CL_m = SW2 - 1/2
    CR_t = CR_m
    CL_t = CL_m

    # Electron
    c[0, 0, 0] = CR_e + eps_matrix_e[0, 0, 0]   # first, right coupling
    c[0, 0, 1] = CL_e + eps_matrix_e[0, 0, 1]   # second, left coupling
    # Mu
    c[1, 1, 0] = CR_m + eps_matrix_e[1, 1, 0]
    c[1, 1, 1] = CL_m + eps_matrix_e[1, 1, 1]
    # Tau
    c[2, 2, 0] = CR_t + eps_matrix_e[2, 2, 0]
    c[2, 2, 1] = CL_t + eps_matrix_e[2, 2, 1]
    
    # Nondiagonal couplings: directly the NSI nondiagonal parameters
    c[0, 1, :] = eps_matrix_e[0, 1, :]
    c[0, 2, :] = eps_matrix_e[0, 2, :]
    c[1, 0, :] = eps_matrix_e[1, 0, :]
    c[1, 2, :] = eps_matrix_e[1, 2, :]
    c[2, 0, :] = eps_matrix_e[2, 0, :] 
    c[2, 1, :] = eps_matrix_e[2, 1, :]
    
    return c

# Generalized ES cross-section with NSI, Eq. (2.8) in arXiv:2204.03011, no radiative corrections included
def xsec_ES_w_NSI(Enu, Te, eps_matrix_e):
    """
    Compute the ES differential cross-section for neutrino-electron elastic scattering in the presence of NSI, as a function of the neutrino energy Enu and the electron recoil energy Te.
    
    Parameters
    ----------
    Enu : array-like 
        Neutrino energy in MeV.
    Te : array-like
        Electron recoil energies in MeV.
    eps_matrix_e : 3 x 3 x 2 matrix
        eps_matrix_e[:, :, 0] are the right-handed NSI parameters, eps_matrix_e[:, :, 1] are the left-handed NSI parameters.
    
    Returns -------
    differential dsigma_dTe : array of shape (3, 3, len(Enu), len(Te))
        Differential cross-section as a function of neutrino energy and electron recoil energy, with NSI effects.
        After the flavor indices, the first axis corresponds to neutrino energy Enu, and the second axis corresponds to electron recoil energy Te.
    """

    y = Te[None, ...]/Enu[..., None]    # first axis corresponds to Enu, second axis corresponds to Te
    y_div = y / (2*Enu[..., None])
    
    Coupl = c_NSI_ES(eps_matrix_e)
    C_R = Coupl[:, :, 0]
    C_L = Coupl[:, :, 1]
    
    dsigma_dTe = 2*GF_MEV**2 * M_ELECTRON / np.pi * ( (C_L @ C_L)[..., None, None]
                                              + (C_R @ C_R)[..., None, None] * ((1 - y)**2)[None, None, ...]
                                              - M_ELECTRON * (C_R @ C_L + C_L @ C_R)[..., None, None] * y_div[None, None, ...])
    
    return dsigma_dTe                   # 3 x 3 x len(Enu) x len(Te), in units of MeV^-3
# ------------------------------------------------------------------------------------


# CC CROSS-SECTION FOR NU_E-ARGON SCATTERING (ONLY FOR DUNE) -------------------------
# For more details, see arXiv:1808.08232.
 
def read_Fermi_func(filename='Files/fermi_function_CC.csv'):
    """
    Read the Fermi function from Fig A1 in arXiv:1808.08232, and create an interpolation function for it.

    Parameters
    ----------
    filename: str
        Path to the file containing the Fermi function data.

    Returns
    -------
    Fermi_f: function
        Interpolation function for the Fermi function, which takes as input the electron momentum pe (in MeV) and returns the corresponding value of the Fermi function.
    """

    Fermi_f = pd.read_csv(filename)
    Fermi_f_int = interp1d(Fermi_f.pe.values, Fermi_f.Fermi_f.values, bounds_error=False, fill_value=0)
    
    return Fermi_f_int

def build_excited_states():
    """
    Store the details of the 15 nuclear transitions from the ground state of 40^Ar to excited states of 40^K*, following the discussion in arXiv:1808.08232.

    Returns
    -------
    excited_states : DataFrame
        DataFrame containing the information about the 15 excited states of 40^K*.
    """

    # The values of DeltaQi (the excitation energies), Bi_F and Bi_GT (Fermi and Gamow-Teller matrix elements) are taken from Table A1 in arXiv:1808.08232
    excited_states = pd.DataFrame.from_dict(
        {'state_i':[i for i in range(1,16)],
         'DeltaQi':[2.333,2.775,3.204,          # DeltaEi in arXiv:1808.08232
                    3.503,3.870,4.384,
                    4.421,4.763,5.162,
                    5.681,6.118,6.790,
                    7.468,7.795,7.952],
         'Bi_F':[0,0,0,                 
                 0,0,4.00,
                 0,0,0,
                 0,0,0,
                 0,0,0],                        
         'Bi_GT':[1.64,1.49,0.06,
                 0.16,0.44,0,
                 0.86,0.48,0.59,
                 0.21,0.48,0.71,
                 0.06,0.14,0.97]})
    
    # Matrix element squared, |M|^2
    excited_states['Msqrd'] = excited_states['Bi_F'] + excited_states['Bi_GT']

    excited_states['Qi_thres'] = excited_states['DeltaQi'] + Q_GS
    excited_states.drop(columns='DeltaQi', inplace=True)

    return excited_states

# Store the dataframe with the excited states information
exc_states = build_excited_states()

def get_CCxsec_forEnu(Enu, excited_states=exc_states):
    """
    For a given neutrino energy, calculate the CC cross section and its corresponding electron recoil energy.

    Parameters
    ----------
    Enu: array-like
        Neutrino energy in MeV.
    excited_states: DataFrame
        DataFrame containing the information about the excited states of 40^K*.
    
    Returns
    -------
    sigma_df: DataFrame
        DataFrame containing the CC cross section in cm^2 and the corresponding electron recoil energies for each excited state, for a given neutrino energy Enu.
    """

    # Eq A2 in arXiv:1808.08232
    sigma_df = excited_states.copy()
    sigma_df['Enu'] = Enu
    # sigma_df['is_allowed'] = (Enu - sigma_df['Qi_thres'])>0
    sigma_df['Te'] = Enu - sigma_df['Qi_thres']

    # Approximation
    sigma_df['Ee'] = sigma_df['Te'] + M_ELECTRON
    sigma_df['pe'] = sigma_df['Ee']             
    
    Fermi_f = read_Fermi_func()
    sigma_df['Fermi'] = Fermi_f(sigma_df.pe.values)

    sigma_df['sigma_CC'] = GF_MEV**2 * V_UD**2 / PI * sigma_df['Msqrd'] * sigma_df['Ee'] * sigma_df['pe'] * sigma_df['Fermi'] 
    sigma_df['sigma_CC'] = sigma_df['sigma_CC'] * (1./MEV_TO_CM_1) ** 2  # convert from MeV^-2 to cm^2

    return sigma_df

def xsec_i_CC_SM(Enu_array, excited_states=exc_states):
    """
    Returns a 2D array containing the total cross section (not differential) and the corresponding electron recoil energies for EACH excited state as a function of the neutrino energy Enu.
    Later, we need to sum over the excited states.

    Parameters
    ----------
    Enu_array : array-like
        Neutrino energy in MeV.
    excited_states : DataFrame
        DataFrame containing the excited states information.

    Returns
    -------
    xsec_i_CC_SM : array-like of shape (len(Enu_array), 15 (# of excited states))
        Cross section (in MeV^-2) for each excited state and neutrino energy.
    Te_i_array : array-like of shape (len(Enu_array), 15 (# of excited states))
        Electron (true) recoil energies (in MeV) corresponding to each excited state and neutrino energy.
    """

    xsec_i_CC_SM = np.zeros((len(Enu_array), len(excited_states)))
    Te_i_array = np.zeros((len(Enu_array), len(excited_states)))

    for j, Enu in enumerate(Enu_array):
        xs_df = get_CCxsec_forEnu(Enu=Enu, excited_states=excited_states)

        sigma = xs_df.sigma_CC.values                   # shape (15,)
        Te_vals = xs_df.Te.values                       # shape (15,)

        xsec_i_CC_SM[j, :] = sigma * (MEV_TO_CM_1)**2   # convert from cm^2 to MeV^-2
        Te_i_array[j, :] = Te_vals

    return xsec_i_CC_SM, Te_i_array                     #  both are shape (len(Enu_array), 15 (# of excited states))
# ------------------------------------------------------------------------------------