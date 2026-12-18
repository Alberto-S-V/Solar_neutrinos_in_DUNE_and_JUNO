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
from scipy.integrate import simpson
from scipy import interpolate
from scipy.special import ellipk as K
from parameters import *

# Earth density profile and day-night asymmetry functions
def read_PREM():
    """
    Read the PREM density profile with 9 shells.

    Returns
    -------
    depths : array-like
        Depths, starting from the core to the surface.
    densities : array-like
        Densities corresponding to the depths array.
    shell_bottoms : array-like
        Divisions of shells proposed by the PREM model.
    """

    # Lower limits of the layers
    shell_bottoms = 1/R_EARTH_KM * np.array([0, 1221.5, 3480, 5701, 5771, 5971, 6151, 6346.6, 6356])
    # Upper limits of the layers
    shell_tops = 1/R_EARTH_KM * np.array([1221.5, 3480, 5701, 5771, 5971, 6151, 6346.6, 6356, 6371])
    
    # PREM model densities
    PREM = np.array(pd.read_csv('Files/PREM_1s.csv'))
    r = PREM[:, 0]
    Dens = PREM[:, 2]

    # PREM includes some layers corresponding to the ocean, we remove them since the detector is in the crust
    Dens[:3] = 2.6
    Dens_crust_mantle = Dens[Dens < 6]      # densities in the crust and mantle
    Dens_core = Dens[Dens > 6]              # densities in the core
    
    # Electron density instead of matter density (taking different electron fractions for core and mantle, following arXiv:hep-ph/9702343)
    Dens = np.concatenate((np.array(Dens_crust_mantle)*0.494, np.array(Dens_core)*0.466))
    
    return np.flip(r/R_EARTH_KM), np.flip(Dens), shell_bottoms 

def get_density_with_shells(subdivisions, subdivide_shells=(0,1,2,4,5)):
    """
    Approximate Earth's density profile as constant-density slabs, 
    taking the PREM model as a reference, with optional subdivisions.
    In particular, we use the PREM model with nine layers, output of the function read_PREM().
    Some shells can be subdivided, to get a finer density profile in the longest layers of the PREM model,
    by default these shells correspond to the indices (0,1,2,4,5).

    Parameters
    ----------
    subdivide_shells : tuple of int
        Indices (0-based) of shells to subdivide for finer detail.
    subdivisions : int
        Number of subdivisions to create within each selected shell. (0,1,2,4,5) are the longest layers in the PREM model.

    Returns
    -------
    slab_bounds : list of (float, float)
        [(top, bottom), ...] for each constant-density slab.
    slab_densities : list
        Mean density in each slab.
    """   
    
    depths, densities, shell_bottoms = read_PREM()

    slab_bounds = []
    slab_densities = []

    for i in range(len(shell_bottoms)-1):
        bottom = shell_bottoms[i]
        top = shell_bottoms[i+1]

        # Subdivide if this shell index is in the list
        if i in subdivide_shells:
            sub_edges = np.linspace(bottom, top, subdivisions+1)
        else:
            sub_edges = [bottom, top]

        for j in range(len(sub_edges)-1):
            z1, z2 = sub_edges[j], sub_edges[j+1]
            mask = (depths >= z1) & (depths <= z2)
            if not np.any(mask):
                continue
            mean_rho = np.mean(densities[mask])
            slab_bounds.append((z1, z2))
            slab_densities.append(mean_rho)

    # Last slab
    z1, z2 = shell_bottoms[-1], 1
    mask = (depths >= z1) & (depths <= z2)
    mean_rho = np.mean(densities[mask])
    slab_bounds.append((z1, z2))
    slab_densities.append(mean_rho)
    
    return slab_bounds, slab_densities

# Define function W(eta), exposure of each neutrino trajectory, following Table II in arXiv:hep-ph/9702343
def W(eta, lambda_detector):
    """
    Compute the function W(eta) that describes the exposure of each neutrino trajectory, following Table II in arXiv:hep-ph/9702343.

    Parameters
    ----------
    eta : array-like
        Nadir angle of the neutrino trajectory, in radians, in the interval [0, pi/2].
        If eta is not in the interval [0, pi/2], W(eta) will be set to zero for those values.
    lambda_detector : float
        Latitude of the detector, in degrees, in the interval [0, 90].
    
    Returns
    -------
    W : array-like
        The function W(eta) for each value of eta, quantifies the exposure of each neutrino trajectory.
    """

    # Check that the latitude is in the correct range
    if not (0 <= lambda_detector <= 90):
        raise ValueError("Detector latitude must be in the interval [0, 90]º")

    # The nadir angle may contain values outside the interval [0, pi/2], but W(eta) will be set to zero for those values
    eta = np.asarray(eta)
    W_ext = np.zeros_like(eta)

    # Check that the nadir angle is in the correct range of [0, pi/2], and W(eta) will be set to zero for values outside this range
    eta_clipped = (eta >= 0) & (eta <= np.pi/2)
    eta = eta[eta_clipped]
    # W for eta in the interval [0, pi/2]
    W = np.zeros_like(eta)

    lambda_rad = lambda_detector * np.pi / 180      # latitude of the detector in radians

    # Define some variables that will be used
    z = np.sqrt(np.sin(I_RAD)*np.cos(lambda_rad)*np.sin(eta))

    arg = (np.sin((I_RAD + lambda_rad + eta)/2)
        * np.sin((I_RAD - lambda_rad + eta)/2)
        * np.cos((I_RAD + lambda_rad - eta)/2)
        * np.cos((I_RAD - lambda_rad - eta)/2)
    )

    # If the argument of the square root is negative, we set it to zero, since W(eta) will be zero for those values of eta
    y = np.sqrt(np.maximum(arg, 0))

    pref = 2*np.sin(eta)/(np.pi**2)

    # ----------------------------------------------------------
    # Region 1: Detector latitude from equator to tropic
    # ----------------------------------------------------------
    if lambda_rad <= I_RAD:

        # If eta == I_RAD + lambda_rad, we set W(eta) to zero, since the elliptic integral K diverges at that point (for both solutions)

        m1 = (eta >= I_RAD-lambda_rad) & (eta < I_RAD+lambda_rad)
        m2 = (eta < I_RAD-lambda_rad) | (eta > I_RAD+lambda_rad)

        W[m1] = pref[m1]/z[m1] * K((y[m1]/z[m1])**2)
        W[m2] = pref[m2]/y[m2] * K((z[m2]/y[m2])**2)

    # ----------------------------------------------------------
    # Region 2: Detector latitude from tropic to polar circle
    # ----------------------------------------------------------
    elif lambda_rad <= np.pi/2 - I_RAD:

        # W(eta < lambda_rad-I_RAD) automatically remains zero

        m1 = (eta >= lambda_rad-I_RAD) & (eta < lambda_rad+I_RAD)
        m2 = eta >= lambda_rad+I_RAD

        W[m1] = pref[m1]/z[m1] * K((y[m1]/z[m1])**2)
        W[m2] = pref[m2]/y[m2] * K((z[m2]/y[m2])**2)

    # ----------------------------------------------------------
    # Region 3: Detector latitude from polar circle to pole
    # ----------------------------------------------------------
    else:

        # W(eta < lambda_rad-I_RAD) automatically remains zero

        m1 = (eta >= lambda_rad-I_RAD) & (eta <= np.pi - lambda_rad - I_RAD)
        m2 = eta > np.pi - lambda_rad - I_RAD

        W[m1] = pref[m1]/z[m1] * K((y[m1]/z[m1])**2)
        W[m2] = pref[m2]/y[m2] * K((z[m2]/y[m2])**2)

    
    # NOTE on the use of the elliptic integral of the first kind: K as implemented in scipy is defined as K(m) = int_0^{pi/2} dt / sqrt(1 - m sin^2(t)), 
    # but in arXiv:hep-ph/9702343, the elliptic integral is defined as K(x) = int_0^{pi/2} dt / sqrt(1 - x^2 sin^2(t)).
    # Consequently, the argument of K in our code is (z/y)**2 or (y/z)**2, not z/y or y/z as in arXiv:hep-ph/9702343.

    # We assign the computed W values to the corresponding positions in W_ext, which may contain some values of eta outside the interval [0, pi/2], but W(eta) will be set to zero for those values
    W_ext[eta_clipped] = W

    return W_ext 

def minimum_nadir_angle(latitude):
    """
    Compute the minimum value of eta for a given detector latitude, which corresponds to the nadir angle of the neutrino trajectory that grazes the Earth's surface.

    Parameters
    ----------
    latitude : float
        Latitude of the detector, in degrees, in the interval [0, 90].
    
    Returns
    -------
    eta_min : float
        Minimum value of eta for the detector, in radians.
    """

    # Check that the latitude is in the correct range
    if not (0 <= latitude <= 90):
        raise ValueError("Detector latitude must be in the interval [0, 90]º")

    latitude_rad = latitude * np.pi / 180

    # Region 1: Detector latitude from equator to tropic
    if latitude_rad <= I_RAD:
        return 0
    
    # Regions 2 and 3: Detector latitude from tropic to pole
    else:
        return latitude_rad - I_RAD

    
# Interpolate W(eta)
def compute_Weta(eta, latitude):
    """
    Interpolate W(eta) for a given array of eta values and a detector latitude, using linear interpolation.

    Parameters
    ----------
    eta : array-like    
        Nadir angle of the neutrino trajectory, in radians, must contain the interval extrema: [eta_min, pi/2].
    latitude : float
        Latitude of the detector, in degrees, in the interval [0, 90].
    
    Returns
    -------
    fW_interpolated : function
        Interpolating function for W(eta), which can be evaluated at any value of eta in the interval [0, pi/2].
        NOTE: If eta does not contain the interval [0, pi/2], W(eta) will be set to zero for those values, since W(eta) is defined to be zero outside that interval.
    """

    eta_min = minimum_nadir_angle(latitude)

    # Check that the eta array contains the interval extrema: [eta_min, pi/2], where eta_min is the minimum value of eta for the detector, which depends on the detector latitude
    if eta[-1] < np.pi/2:
        raise ValueError("The array of eta values must reach pi/2.")

    if (eta[0] > eta_min):
        raise ValueError("The array of eta values must start at or before the minimum nadir angle for the detector.")

    W_vals = W(eta, latitude)
    fW_interpolated = interpolate.interp1d(x=eta, y=W_vals, kind='linear', bounds_error=False, fill_value=0)

    return fW_interpolated

# ETA_ARR_DETECTOR must go from eta_min until np.pi/2
_fW_DUNE_not_norm = compute_Weta(eta=ETA_ARR_DUNE, latitude=DUNE_LATITUDE)
_fW_JUNO_not_norm = compute_Weta(eta=ETA_ARR_JUNO, latitude=JUNO_LATITUDE)

# Factors to correct the normalization of W(eta). The integral from 0 to np.pi/2 must be 1, so the averaged probabilities add to 1
_normW_DUNE_new = simpson(x=ETA_ARR_DUNE, y=_fW_DUNE_not_norm(ETA_ARR_DUNE))
_normW_JUNO_new = simpson(x=ETA_ARR_JUNO, y=_fW_JUNO_not_norm(ETA_ARR_JUNO))

def fW_DUNE(eta):
    """
    Interpolated exposure function W(eta) for DUNE, normalized to 1 over the interval [ETA_0_DUNE, pi/2], where ETA_0_DUNE is the minimum value of eta for DUNE.

    Parameters
    ----------
    eta : array-like
        Nadir angle of the neutrino trajectory, in radians, in the interval [ETA_0_DUNE, pi/2].
        If eta is not in the interval [ETA_0_DUNE, pi/2], W(eta) will be set to zero for those values.
    
    Returns
    -------
    fW_DUNE : array-like
        Interpolated and normalized exposure function W(eta) for DUNE, evaluated at eta in the interval [ETA_0_DUNE, pi/2].
        The function is weighted by 0.5 to account that neutrinos traverse the Earth only during the night.
    """

    night_weight = 0.5
    return night_weight * _fW_DUNE_not_norm(eta)/_normW_DUNE_new

def fW_JUNO(eta):
    """
    Interpolated exposure function W(eta) for JUNO, normalized to 1 over the interval [ETA_0_JUNO, pi/2], where ETA_0_JUNO is the minimum value of eta for JUNO.

    Parameters
    ----------
    eta : array-like
        Nadir angle of the neutrino trajectory, in radians, in the interval [ETA_0_JUNO, pi/2].
        If eta is not in the interval [ETA_0_JUNO, pi/2], W(eta) will be set to zero for those values.
    
    Returns
    -------
    fW_JUNO : array-like
        Interpolated and normalized exposure function W(eta) for JUNO, evaluated at eta in the interval [ETA_0_JUNO, pi/2].
        The function is weighted by 0.5 to account that neutrinos traverse the Earth only during the night.
    """
        
    night_weight = 0.5
    return night_weight * _fW_JUNO_not_norm(eta)/_normW_JUNO_new