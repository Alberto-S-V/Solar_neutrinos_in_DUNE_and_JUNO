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
from math import pi as PI

# CONSTANTS --------------------------------------------------------------------------
NA = 6.022e23                           # Avogadro's number
GF = 1.16637e-5*1/1e18                  # Fermi constant in eV^(-2)
GF_MEV = GF*1e12                        # Fermi constant in MeV^(-2)
V_UD = 0.97367                          # CKM matrix element V_ud

# Units
EV_TO_CM_1 = 1/(197.326980*1e6*1e-13)   # conversion factor 1 eV = EV_TO_CM_1 cm^(-1) 
MEV_TO_CM_1 = EV_TO_CM_1*1e6
HBAR = 6.582e-16
S_1_TO_EV = HBAR                        # conversion factor 1 s^-1 = S_1_TO_EV eV
S_1_TO_MEV = 1e-6 * HBAR
YRS_TO_SEC = 3.154e7                    # conversion factor 1 yr = YRS_TO_SEC s

# Earth
R_EARTH_KM = 6371                       # in km
R_EARTH = R_EARTH_KM * 1e5              # in cm
R_EARTH_MEV = R_EARTH * MEV_TO_CM_1     # Earth radius in MeV^-1
I_RAD = 0.4091                          # Earth's orbit inclination in radians

# Sun
R_SUN = 6.957e10                        # in cm
R0_CM = R_SUN/10.54
R0 = R0_CM*MEV_TO_CM_1
I_SUN_CENTER = 120                      # index for the electron density at the production point inside the Sun (adiab. approx.)

# Neutron to proton ratios in the Earth and in the Sun
YN_EARTH = 1.051                        # n/p ratio in the Earth
YN_SUN = 0.47                           # n/p ratio at the center of the Sun (approx.)

# Electroweak constants
M_ELECTRON = 0.511                      # in MeV
SW2 = 0.2317                            # squared sine of the weak mixing angle
# ------------------------------------------------------------------------------------


# EXPERIMENTAL PARAMETERS (DUNE and JUNO) --------------------------------------------
# Energy range to be used for the differential event rates (both neutrino energy and recoil energy).
ENU_MIN = 1    # MeV
ENU_MAX = 20   # MeV
TE_MIN = 1     # MeV
TE_MAX = 20    # MeV
# ------------------------------------------------------------------------------------

# DUNE -------------------------------------------------------------------------------
DUNE_LATITUDE = 44.352          # DUNE detector latitude, in degrees
M_DUNE = 20                     # detector fiducial mass in kton for DUNE Phase I (see exposure_DUNE() function in events.py)

# Energy resolution of the detector, we take sigma(Te) = SIGMA_RES_DUNE*Te
SIGMA_ERES_DUNE = 0.07 

# Bins of reconstructed electron recoil energy for the number of events in DUNE
DUNE_THRES = 5                  # low energy threshold for solar neutrinos (in MeV)
BIN_EDGES_DUNE = np.array([5.0, 5.5, 6., 6.5, 7, 8, 8.5, 9, 10, 11, 12, 13, 14, 20]) # matches details in App. C.1 of arXiv:1808.08232
MIDBINS_DUNE = (np.array(BIN_EDGES_DUNE[:-1]) + np.array(BIN_EDGES_DUNE[1:])) / 2
BIN_SIZES_DUNE = np.diff(BIN_EDGES_DUNE)
N_TE_BINS_DUNE = len(MIDBINS_DUNE)

# Type of events: ES or CC
ES = 0
CC = 1

# CC events
Q_GS = 1.504                    # CC reaction threshold to reach the ground state of 40^K and create an electron, in MeV - needed for CC xsec, see App. A of arXiv:1808.08232

# Events inside/outside the 40º half-angle cone defined in arXiv:1808.08232
FRAC_IN_ES = 0.81               # Fraction of ES events INSIDE the cone for B8/hep neutrinos
FRAC_OUT_CC = 0.88              # Fraction of CC events OUTSIDE the cone for B8/hep neutrinos
IN = 0
OUT = 1
# ------------------------------------------------------------------------------------

# JUNO -------------------------------------------------------------------------------
JUNO_LATITUDE = 22              # JUNO detector latitude, in degrees
M_JUNO = 20                     # detector fiducial mass in kton

# Bins of energy for the number of events in JUNO
JUNO_THRES = 2.3                                    # low energy threshold for solar neutrinos (in MeV), conservative value taken from arXiv:2510.12873. The collaboratorion uses 2.0 MeV, as in arXiv:2006.11760
BIN_EDGES_JUNO = np.arange(JUNO_THRES, 20, 0.1)     # DeltaTe = 0.1 MeV, as in arXiv:2006.11760
MIDBINS_JUNO = (np.array(BIN_EDGES_JUNO[:-1]) + np.array(BIN_EDGES_JUNO[1:])) / 2
BIN_SIZES_JUNO = np.diff(BIN_EDGES_JUNO)
N_TE_BINS_JUNO = len(MIDBINS_JUNO)
# ------------------------------------------------------------------------------------

# SOLAR FLUXES -----------------------------------------------------------------------
# Define indices for flux components
PP = 0
B8 = 1
N13 = 2
O15 = 3
F17 = 4
BE7_1 = 5
BE7_2 = 6
HEP = 7
PEP = 8

N_FLUXES = 9  # total number of components in the solar flux
FLUX_COMP = (PP, B8, N13, O15, F17, HEP)
# ------------------------------------------------------------------------------------

# OSCILLATION PARAMETERS -------------------------------------------------------------
# Assumed true values for the osc params, in agreement with NuFit v6.1 (2025) 
SIN22TH_13 = 0.087
TH13 = (0.5*np.arcsin(np.sqrt(SIN22TH_13)))
TH23 = (43.29*PI/180)  	    # best-fit of NuFit v6.1  
DCP = 0                     # set to zero for simplicity
# DCP = (207*PI/180)        # best-fit of NuFit v6.1                         
LDM  = 2.51e-3              # best-fit of NuFit v6.1  

# Solar parameters taken at the best-fit from JUNO-r (arXiv:2511.14593),
# since they are mainly unaffected by the presence of NSI.
# SDM = 4.8e-5             	# in eV^2, value used in 2006.11760
SDM = 7.5e-5                # in eV^2
SINSQRD_TH12 = 0.3092 	    # sin^2(theta12) 
TH12 = (np.arcsin(np.sqrt(SINSQRD_TH12))) 
S22TH12 = np.sin(2*TH12)**2

TRUE_OSC_PARAMS = (TH12, TH13, TH23, DCP, SDM, LDM)
#  Zero NSI matrix that corresponds to the SM
ZERO_NSI_MATRIX = np.zeros((3,3,2))
# ------------------------------------------------------------------------------------

# CHI2 PARAMETERS --------------------------------------------------------------------

# Nuisance parameter for the normalization of the background
XI_BG = 9
SIGMA_BG = 0.05                 # 5% background normalization systematic uncertainty
# Nuisance parameter for the normalization of the CC events in DUNE
XI_CC = 10
SIGMA_CC = 0.03                 # 3% CC normalization systematic uncertainty (only for DUNE)

# Priors on the solar osc. params from JUNO-r (arXiv:2511.14593). They are added later 
# SIGMA_SDM = 0.12/7.5		
# SIGMA_S22TH_SOL = 0.008/S22TH12

# Priors on the solar fluxes
F_PRIORS_ON = 0
F_PRIORS_OFF = 1
# We cannot use a determination of solar neutrino fluxes that assumes standard neutrino oscillations;
# but we can use the NC measurements from SNO, since for vector NSI the xsec remains unaffected, and the total sum 
# of the probabilities stays the same. We take the relative error (approx 8%) from nucl-ex/0309004  
# REL_ERR_B8_FLUX = 0.038   # relative error, used in arXiv:2006.11760, only for SM computations
REL_ERR_B8_FLUX = 0.08      # relative error

# The error in the HEP flux is very uncertain. We use a theoretical value, in agreement with the prediction 
# of the standard solar model instead: ~16%, according to table 15 in astro-ph/0511337 
REL_ERR_HEP_FLUX = 0.16     # relative error

PARAM_NAMES = ['th12', 'th13', 'th23', 'dcp', 'sdm', 'ldm', 'epse', 'epsu', 'epsd']

# Parameters set to avoid dividing by zero during the chi2 computation
INFTY = 1e120
TOL = 1e-6
# ------------------------------------------------------------------------------------

# BINNING OVER ZENITH ANGLES ---------------------------------------------------------
def make_equal_cos_eta_bins(eta_arr, dcos):
    """
    Bin eta grid in equal-width bins in cos(eta).

    Parameters
    ----------
    eta_arr : array
        Sorted zenith angle values
    dcos : float
        Bin width in cos(eta), e.g. 0.2. Number of bins will be int(1/dcos).

    Returns
    -------
    bins : list of arrays
        Indices in each bin
    edge_indices : list
        First index of each bin (+ last endpoint)
    eta_edges : array
        Bin edges in eta
    """

    if dcos <= 0 or dcos > 1:
        raise ValueError("dcos must be in (0,1]")

    eta_arr = np.asarray(eta_arr)
    u = np.cos(eta_arr)

    # Build edges: 1, 1-dcos, 1-2dcos, ..., 0
    u_edges = np.linspace(1, 0, int(1/dcos) + 1)

    # Assign points to bins
    labels = np.digitize(u, u_edges[1:-1])

    bins = [np.where(labels==i)[0] for i in range(len(u_edges)-1)]
    bins = [b for b in bins if len(b)>0]

    edge_indices = [b[0] for b in bins]
    edge_indices.append(bins[-1][-1])

    eta_edges = np.arccos(u_edges)

    # Safety checks
    covered = np.concatenate(bins)

    if len(covered) != len(eta_arr):
        raise RuntimeError("Overlapping bins")

    if not np.array_equal(np.sort(covered), np.arange(len(eta_arr))):
        raise RuntimeError("Grid not fully covered")

    return bins, edge_indices, eta_edges

# BINNING IN ETA (DUNE) ------------------------------------------------------------------
ETA_0_DUNE = DUNE_LATITUDE*np.pi/180 - I_RAD           # minimum value of eta for DUNE
ETA_PEAK_DUNE = DUNE_LATITUDE*np.pi/180 + I_RAD        # peak for DUNE's exposure function: DUNE_LATITUDE (in rad) + I_RAD (Earth's orbit inclination)
D_ETA_DUNE = 0.005                                     # spacing in eta

# The array for the nadir angle may be non-uniform, and include denser regions around the peaks
# For these nadir angle we will compute W(eta)
ETA_ARR_DUNE = np.linspace(ETA_0_DUNE, np.pi/2, int((np.pi/2 - ETA_0_DUNE) / D_ETA_DUNE)) # careful ! total number of events is sensitive to the choice of the eta grid,
ETA_ARR_MID_DUNE = (ETA_ARR_DUNE[1:] + ETA_ARR_DUNE[:-1])/2  # midbins for the optimal eta grid

# Binning in equal-width bins in cos(eta), from cos(eta)=1 to cos(eta)=0
DCOS_ETA_DUNE = 0.2                                     # bin width in cos(eta) for the equal-cos-eta binning
# Number of bins will be int(1/dcos_eta). 
# IDX_ETA_DUNE is a list of arrays, where each array contains the indices of the midpoints of the eta grid that belong to each bin.
IDX_ETA_DUNE, EDGE_IDX_DUNE, ETA_BIN_EDGES_DUNE = make_equal_cos_eta_bins(eta_arr=ETA_ARR_MID_DUNE, dcos=DCOS_ETA_DUNE)

N_ETA_BINS_DUNE = len(IDX_ETA_DUNE)
ETA_MIDBINS_DUNE = (np.array(ETA_BIN_EDGES_DUNE[:-1]) + np.array(ETA_BIN_EDGES_DUNE[1:])) / 2
# ----------------------------------------------------------------------------------------

# BINNING IN COS ETA (JUNO) --------------------------------------------------------------
ETA_0_JUNO = 0
ETA_PEAK_JUNO_SMALL = I_RAD - JUNO_LATITUDE*np.pi/180   # 1st peak for JUNO's exposure function (smaller peak)
ETA_PEAK_JUNO = JUNO_LATITUDE*np.pi/180 + I_RAD         # 2nd peak for JUNO's exposure function (larger peak)
D_ETA_JUNO = 0.005                                      # spacing in eta

# The array for the nadir angle may be non-uniform, and include denser regions around the peaks
ETA_ARR_JUNO = np.linspace(ETA_0_JUNO, np.pi/2, int((np.pi/2 - ETA_0_JUNO) / D_ETA_JUNO))
ETA_ARR_MID_JUNO = (ETA_ARR_JUNO[1:] + ETA_ARR_JUNO[:-1])/2  # midbins for the optimal eta grid

# Binning in equal-width bins in cos(eta), from cos(eta)=1 to cos(eta)=0
DCOS_ETA_JUNO = 0.2                                     # bin width in cos(eta) for the equal-cos-eta binning
# Number of bins will be int(1/dcos_eta)
IDX_ETA_JUNO, EDGE_IDX_JUNO, ETA_BIN_EDGES_JUNO = make_equal_cos_eta_bins(eta_arr=ETA_ARR_MID_JUNO, dcos=DCOS_ETA_JUNO)

N_ETA_BINS_JUNO = len(IDX_ETA_JUNO)
ETA_MIDBINS_JUNO = (np.array(ETA_BIN_EDGES_JUNO[:-1]) + np.array(ETA_BIN_EDGES_JUNO[1:])) / 2
# ----------------------------------------------------------------------------------------