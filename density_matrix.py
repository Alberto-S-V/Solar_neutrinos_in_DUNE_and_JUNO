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
from functools import reduce
from scipy.special import ellipk as K
from parameters import *
from earth_layers import get_density_with_shells

# NSI PARAMETERS ----------------------------------------------------------------------------------------------
def build_NSI_matrix(epsee, epsmm, epstt, epsem, epset, epsmt, chiL, chiR):
    """
    Builds the NSI matrix in three families, for a given set of NSI parameters, eps_alpha_beta 
    The NSI matrix is hermitian, so the off-diagonal entries are complex conjugates of each other, whereas the diagonal entries are real. 
    The parameters chiL and chiR multiply the NSI matrix in different ways for left-handed and right-handed couplings.

    Parameters
    ----------
    eps(alpha)(beta) : floats
        Absolute modulus of NSI parameters. 
    chiL, chiR : floats
        Parameters that multiply the NSI absolute modulus for left-handed and right-handed couplings.
    
    Returns
    -------
    eps_matrix : array of shape (3, 3, 2)
        NSI matrix in three families, where the last dimension corresponds to right-handed / left-handed couplings.
    """

    eps_matrix = np.zeros((3, 3, 2), dtype=complex)

    # Check that the chirality factors are between -1 and +1
    if (np.abs(chiL)> 1 or np.abs(chiR)> 1): 
        raise ValueError("chiL and chiR should be between -1 and +1")
    
    # Check that the diagonal entries are real
    if ((np.abs(epsee.imag) > 1e-13) or (np.abs(epsmm.imag) > 1e-13) or (np.abs(epstt.imag) > 1e-13)): 
        raise ValueError("diagonal NSI entries should be real")
    
    # Build the NSI matrix in three families. NSI matrix is hermitian, so the off-diagonal entries are complex conjugates of each other
    eps_matrix[0,0] = [epsee, epsee]
    eps_matrix[0,1] = [epsem, epsem]
    eps_matrix[1,0] = [epsem.conjugate(), epsem.conjugate()]
    eps_matrix[0,2] = [epset, epset]
    eps_matrix[2,0] = [epset.conjugate(), epset.conjugate()]
    eps_matrix[1,1] = [epsmm, epsmm]
    eps_matrix[1,2] = [epsmt, epsmt]
    eps_matrix[2,1] = [epsmt.conjugate(), epsmt.conjugate()]
    eps_matrix[2,2] = [epstt, epstt]

    # The parameters chiL and chiR multiply the NSI absolute modulus to obtain left-handed and right-handed couplings
    # Vector combination: chiR = 1, chiL = 1; axial combination: chiR = -1, chiL = 1
    for i in range(3):
        for j in range(3):
            eps_matrix[i, j, 0] *= chiR     # right-handed couplings
            eps_matrix[i, j, 1] *= chiL     # left-handed couplings

    return eps_matrix


# Mapping from 3 families to solar NSI parameters, in 2 families
def eps_from3f(osc_params, eps_matrix_V):
    """
    Return the effective NSI parameters in the two-family approximation, epsD and epsN, as a function of the NSI parameters in three families, and the oscillation parameters.

    Parameters
    ----------
    osc_params : array-like of length 6
        Oscillation parameters (theta12, theta13, theta23, dcp, dm21, dm31).
    eps_matrix_V : array of shape (3, 3)
        Vector NSI matrix in three families.
    
    Returns
    -------
    epsD : array of shape (len(Enu), 2)
        Effective diagonal NSI parameter in the two-family approximation, for right-handed and left-handed couplings.
    epsN : array of shape (len(Enu), 2)
        Effective off-diagonal NSI parameter in the two-family approximation, for right-handed and left-handed couplings.
    """

    # NSI parameters defined according to 
    # V_NSI = [epsee, |epsem| exp(-i phi_em), |epset| exp(-i phi_et);
    #          |epsem| exp(i phi_em), epsmm, |epsmt| exp(-i phi_mt);
    #          |epset| exp(i phi_et), |epsmt| exp(i phi_mt), epstt]

    epsee = eps_matrix_V[0, 0]
    epsem = eps_matrix_V[0, 1]
    epset = eps_matrix_V[0, 2]
    epsmm = eps_matrix_V[1, 1]
    epsmt = eps_matrix_V[1, 2]
    epstt = eps_matrix_V[2, 2]

    phiem = -np.angle(epsem)
    phiet = -np.angle(epset)
    phimt = -np.angle(epsmt)
    
    epsem_c = epsem.conjugate()
    epset_c = epset.conjugate()
    epsmt_c = epsmt.conjugate()

    # Check that the matrix is indeed hermitian
    if epsem_c != eps_matrix_V[1, 0]: print('WARNING: NSI matrix not hermitian, eps_matrix_V[1, 0] != eps_matrix_V[0, 1].conjugate() ')
    if epset_c != eps_matrix_V[2, 0]: print('WARNING: NSI matrix not hermitian, eps_matrix_V[2, 0] != eps_matrix_V[0, 2].conjugate() ')
    if epsmt_c != eps_matrix_V[2, 1]: print('WARNING: NSI matrix not hermitian, eps_matrix_V[2, 1] != eps_matrix_V[1, 2].conjugate() ')
    
    th12, th13, th23, dcp, dm21, dm31 = osc_params
    # Compute cos and sin of mixing angles
    c12, c13, c23 = np.cos(th12), np.cos(th13), np.cos(th23)
    s12, s13, s23 = np.sin(th12), np.sin(th13), np.sin(th23)
    sin2th13 = np.sin(2*th13)
    sin2th23 = np.sin(2*th23)

    epsN = (epsem * c13 * c23 
            - epset * np.exp(-dcp * 1.j) * c13 * s23  
            + s13 * np.exp(-dcp * 1.j) * (epsmt * s23**2 * np.exp(-dcp*1.j) 
                                              - epsmt_c * c23**2 * np.exp(dcp*1.j) 
                                              + (epstt-epsmm) * s23 * c23)
           )
    
    epsD = 1/2*(- c13**2 * (epsee - epsmm)
                + (epstt - epsmm) * (s23**2 - c23**2 * s13**2)
                + np.abs(epsem) * np.cos(dcp - phiem) * s23 * sin2th13
                + np.abs(epset) * np.cos(phiet) * c23 * sin2th13
                - np.abs(epsmt) * np.cos(-dcp - phimt) * sin2th23 * (1 + s13**2)
                )   
    
    # Check that epsD is real, as it should be
    if (np.abs(np.imag(epsD)) > 1e-13):
        raise ValueError("complex value found for epsD, but it should be real!")
    
    return epsD, epsN
# -------------------------------------------------------------------------------------------------------------

# OSCILLATION PROBABILITY AND DENSITY MATRIX IN PRESENCE OF NSI ----------------------------------------------- 
def deltaM_thetaM(Ne, Enu, osc_params, epsD, epsN):
    """
    Computes the effective mixing angle and mass splitting in matter, for two families. 
    We take into account the effects due to a non-zero theta13 mixing angle.

    Parameters
    ----------
    Ne : float
        Electron density [number of e-/cm^3] in the neutrino propagation path.
    Enu : array-like
        Neutrino energy, in MeV.
    osc_params : array-like of length 6
        Oscillation parameters (theta12, theta13, theta23, dcp, dm21, dm31).
    epsD : float
        Vector diagonal solar NSI parameter, in the two-family approximation. It already accounts for the contributions of NSI with electrons, up quarks, and down quarks, which are different for the Sun and the Earth.
    epsN : float
        Vector off-diagonal solar NSI parameter, in the two-family approximation. It already accounts for the contributions of NSI with electrons, up quarks, and down quarks, which are different for the Sun and the Earth.

    Returns
    -------
    deltaM_NSI : array-like of shape (len(Enu),)
        Effective mass splitting in matter, in MeV^2, with NSI effects. It is a function of the neutrino energy.
    thetaM_NSI : array-like of shape (len(Enu),)
        Effective mixing angle in matter, with NSI effects. It is a function of the neutrino energy.
    """ 

    th12, th13, th23, dcp, dm21, dm31 = osc_params
    deltam21_MeV = dm21 * 1e-12                                     # MeV^2
    Ne_InvMeV3 = Ne * 1. / (MEV_TO_CM_1)**3
    V_e = np.sqrt(2.) * GF_MEV * Ne_InvMeV3                         # potential term

    H_12 = deltam21_MeV / (4. * Enu) * np.sin(2*th12) + V_e * epsN  # off-diagonal term, it may be complex if epsN is complex
    H_22 = deltam21_MeV / (4. * Enu) * np.cos(2*th12) + V_e / 2 * (2. * epsD - np.cos(th13)**2) 
    # The term cos(theta_13)**2 comes from the rotation to decouple the third neutrino, see arXiv:1307.3092
    
    # Sign of cos2theta_NSI is the SAME as the convention in Giunti in which H_diag = U_M^dagger H U_M
    # That is, psi^tilde = U_M phi (phi -> matter eigenstates). 
    deltaM_NSI = 4. * Enu * np.sqrt(np.abs(H_12)**2 + (H_22)**2)    # the absolute value of H_12 accounts for the possibility of a complex epsN
    cos2theta_NSI = 1 / deltaM_NSI * (deltam21_MeV * np.cos(2*th12) + 2 * Enu * V_e * (2 * epsD - np.cos(th13)**2))
    thetaM_NSI = 1 / 2 * np.arccos(cos2theta_NSI)
    
    return deltaM_NSI, thetaM_NSI

def P_ei(NeSun_0, Enu, osc_params, epsD_vec, epsN_vec):
    """
    Probabilities of finding a solar electron neutrino in each of the matter eigenstates, when arriving to the Earth's surface.
    
    Parameters
    ----------
    NeSun_0 : float
        Electron density [number of e-/cm^3] in the neutrino production point (close to the solar center).
    Enu : array-like
        Neutrino energy, in MeV.
    osc_params : array-like of length 6
        Oscillation parameters (theta12, theta13, theta23, dcp, dm21, dm31).
    epsD_vec : (epsD_eV, epsD_uV, epsD_dV)
        Vector diagonal solar NSI parameter for e, u, d, which enter in different combinations for Sun and Earth matter effects.
    epsN_vec : (epsN_eV, epsN_uV, epsN_dV)
        Vector off-diagonal solar NSI parameter for e, u, d, which enter in different combinations for Sun and Earth matter effects.

    Returns
    -------
    (P_e1, P_e2, P_e3) : 3 arrays of shape (len(Enu),)
        Probabilities of finding a solar electron neutrino in each of the matter eigenstates, when arriving to the Earth's surface, as a function of the neutrino energy.
    """

    # Check that epsD_vec and epsN_vec have three components, for NSI with e, u, d
    if (min(len(epsD_vec), len(epsN_vec)) < 3) or ((max(len(epsD_vec), len(epsN_vec)) > 3)):
        raise ValueError('P_ei expects epsD_vec and epsN_vec to be vectors with three components, for NSI with e, u, d')
    
    # NSI combination for propagation in the Sun
    epsD_sun = epsD_vec[0] + epsD_vec[1]*(2 + YN_SUN) + epsD_vec[2]*(1 + 2*YN_SUN)
    epsN_sun = epsN_vec[0] + epsN_vec[1]*(2 + YN_SUN) + epsN_vec[2]*(1 + 2*YN_SUN)

    th12, th13, th23, dcp, dm21, dm31 = osc_params

    # Compute the effective mixing angle at production in the Sun
    thetaM = deltaM_thetaM(Ne=NeSun_0, Enu=Enu, osc_params=osc_params, epsD=epsD_sun, epsN=epsN_sun)[1]
    
    Pe_1 = np.cos(th13)**2 * np.cos(thetaM)**2
    Pe_2 = np.cos(th13)**2 * np.sin(thetaM)**2
    Pe_3 = np.sin(th13)**2 * np.ones(len(Enu))

    return np.array([Pe_1, Pe_2, Pe_3])

# Computation of probabilities during the DAY only, in three families, using the adiabatic approximation
def Pee_day(NeSun_0, Enu, osc_params, epsD_vec, epsN_vec):
    """
    Survival probability for a solar electron neutrino, when arriving to the Earth's surface.
    
    Parameters
    ----------
    NeSun_0 : float
        Electron density [number of e-/cm^3] in the neutrino production point.
    Enu : array-like
        Neutrino energy, in MeV.
    osc_params : array-like of length 6
        Oscillation parameters (theta12, theta13, theta23, dcp, dm21, dm31).
    epsD_vec : (epsD_eV, epsD_uV, epsD_dV)
        Vector diagonal solar NSI parameter for e, u, d, which enter in different combinations for Sun and Earth matter effects.
    epsN_vec : (epsN_eV, epsN_uV, epsN_dV)
        Vector off-diagonal solar NSI parameter for e, u, d, which enter in different combinations for Sun and Earth matter effects.

    Returns
    -------
    P_ee : array of shape (len(Enu),)
        Survival probability for a solar electron neutrino, when arriving to the Earth's surface, as a function of the neutrino energy.
    """
    
    # Probabilities of finding the electron neutrino in each of the MATTER eigenstates, when arriving to the Earth's surface
    P_e1, P_e2, P_e3 = P_ei(NeSun_0=NeSun_0, Enu=Enu, osc_params=osc_params, epsD_vec=epsD_vec, epsN_vec=epsN_vec)
    
    th12, th13, th23, dcp, dm21, dm31 = osc_params
    
    P_ee = (P_e1*np.cos(th12)**2*np.cos(th13)**2
            + P_e2*np.sin(th12)**2*np.cos(th13)**2
            + P_e3*np.sin(th13)**2)
    
    return P_ee

# Definition of the rotation matrix that decouples the third neutrino eigenstate
def compute_Omatrix(osc_params):
    """
    Compute the rotation matrix O = U23 R13, which decouples the third neutrino eigenstate for solar neutrinos, and allows to reduce the problem to two families.

    Parameters
    ----------
    osc_params : array-like of length 6
        Oscillation parameters (theta12, theta13, theta23, dcp, dm21, dm31).
    
    Returns
    -------
    O : array of shape (3, 3)
        Rotation matrix that decouples the third neutrino eigenstate for solar neutrinos, and allows to reduce the problem to two families.
    """

    th12, th13, th23, dcp, dm21, dm31 = osc_params
    O = np.zeros((3, 3), dtype=complex)

    c12, c13, c23 = np.cos(th12), np.cos(th13), np.cos(th23)
    s12, s13, s23 = np.sin(th12), np.sin(th13), np.sin(th23)
    O[0, :] = np.array([c13, 0, s13])
    O[1, :] = np.array([-s13*s23*np.exp(dcp*1j), c23, c13*s23*np.exp(dcp*1j)])
    O[2, :] = np.array([-c23*s13, -s23*np.exp(-dcp*1j), c23*c13])

    return O

# Density matrix
def rho_i_ab(S2, i, alpha, beta, osc_params):
    """
    Density matrix rho^(i)_{alpha beta}. {alpha, beta} are flavour indices, and i is the index of the matter eigenstate.

    Parameters
    ----------
    S2 : array of shape (len(Enu), 2, 2)
        Evolution matrix inside the Earth for two neutrino families. 
    i : int
        Index of the matter eigenstate (0, 1 or 2).
    alpha, beta : int
        Flavour indices (0, 1, or 2).
    osc_params : array-like of length 6
        Oscillation parameters (theta12, theta13, theta23, dcp, dm21, dm31).
    
    Returns
    -------
    rhoi_alphabeta : array of shape (len(Enu),)
        Component {alpha, beta} of the density matrix rho^(i), which corresponds to the contribution of the matter eigenstate i to the density matrix at the arrival at the detector. It is a function of the neutrino energy.    
    """

    th12, th13, th23, dcp, dm21, dm31 = osc_params
    
    # We just need the evolution of the 2x2 subblock
    S11 = S2[:, 0, 0]
    S12 = S2[:, 0, 1]
    S21 = S2[:, 1, 0]
    S22 = S2[:, 1, 1]

    # Note that the S matrix with which rho is constructed has a flavour index and a "matter eigenstates" index
    # In the case in which S = O Stilde R_12^T
    c12 = np.cos(th12)
    s12 = np.sin(th12)
    R12 = np.array([[c12, s12, 0],
                    [-s12, c12, 0],
                    [0, 0, 1]])
    
    # R is real (so the dagger is a transpose)
    Rdag = R12.T
    Ri1 = Rdag[i, 0]
    Ri2 = Rdag[i, 1]
    Ri3 = Rdag[i, 2]

    O = compute_Omatrix(osc_params=osc_params)
    Oa1 = O[alpha, 0]
    Oa2 = O[alpha, 1]
    Oa3 = O[alpha, 2]

    Ob1 = O[beta, 0]
    Ob2 = O[beta, 1]
    Ob3 = O[beta, 2]
    
    A_alpha = Oa1 * S11 + Oa2 * S21
    B_alpha = Oa1 * S12 + Oa2 * S22
    A_beta_c = (Ob1 * S11 + Ob2 * S21).conjugate()
    B_beta_c = (Ob1 * S12 + Ob2 * S22).conjugate()
    
    rhoi_alphabeta = (Ri1**2 * A_alpha * A_beta_c 
                      + Ri2**2 * B_alpha * B_beta_c
                      + Ri3**2 * O[alpha, 2] * O[beta, 2].conjugate() 
                      + Ri1 * Ri2 * A_beta_c * B_alpha 
                      + Ri1 * Ri2 * A_alpha * B_beta_c) 

    return rhoi_alphabeta

# Two-family evolution matrix in the flavor basis for one shell with constant density
def Sj_2x2(deltaLj, Ne, Enu, osc_params, epsD_Earth, epsN_Earth):
    """
    Evolution matrix in the flavor basis for neutrinos crossing one shell with constant matter density, in the presence of NSI.

    Parameters
    ----------
    deltaLj : float
        Length of the neutrino trajectory inside the shell, in MeV^-1.
    Ne : float
        Electron density in the shell.
    Enu : float
        Neutrino energy.
    osc_params : array-like of length 6
        Oscillation parameters (theta12, theta13, theta23, dcp, dm21, dm31).
    epsD_Earth : float
        Vector diagonal solar NSI parameter for the Earth. It already accounts for the contributions of NSI with electrons, up quarks, and down quarks.
    epsN_Earth : float
        Vector off-diagonal solar NSI parameter for the Earth. It already accounts for the contributions of NSI with electrons, up quarks, and down quarks.

    Returns
    -------
    Sj_2x2 : array of shape (len(Enu), 2, 2)
        Evolution matrix in the flavor basis for neutrinos crossing one shell with constant matter density, in the presence of NSI, in the two-family approximation. It is a function of the neutrino energy.
    """
    
    # Effective mixing angle and mass splitting in constant matter, for two families, including NSI effects
    deltaMj, thetaMj = deltaM_thetaM(Ne, Enu, osc_params, epsD_Earth, epsN_Earth)
    cj = np.cos(thetaMj)
    sj = np.sin(thetaMj)
    
    # 2x2 rotation matrix that diagonalizes the Hamiltonian in matter
    R = np.zeros((len(Enu), 2, 2), dtype=complex)
    R[:, 0, 0] = cj
    R[:, 0, 1] = sj
    R[:, 1, 0] = -sj
    R[:, 1, 1] = cj
    
    # Diagonal evolution matrix in matter, for one shell with constant density
    Sdiag = np.zeros((len(Enu), 2, 2), dtype=complex)
    Sdiag[:, 0, 0] = 1
    Sdiag[:, 1, 1] = np.exp(-deltaMj/(2*Enu) * deltaLj *1j)
    
    # Evolution matrix in the flavor basis in the two-family approximation, for one shell with constant density, including NSI effects
    Sj_2x2 = R @ Sdiag @ np.conjugate(np.transpose(R, (0, 2, 1)))
    
    return Sj_2x2

# Two-family evolution matrix in the flavor basis for a given neutrino trajectory that crosses the Earth, approximated as several shells with constant density, following PREM profile.
def S_earth_2x2_eta(eta, slabs, densities, Enu, osc_params, epsD_vec, epsN_vec):
    """
    Evolution matrix in the flavor basis for a given neutrino trajectory that crosses the Earth, approximated as several shells with constant density, following PREM profile, in the presence of NSI.
    The neutrino trajectory is defined by the nadir angle eta, which is the angle between the vertical at the detector and the neutrino trajectory.

    Parameters
    ----------
    eta : float
        Nadir angle, in radians, between the vertical at the detector and the neutrino trajectory. We define it between 0 and pi/2 for half of the night (which is the integration range for the averaged probabilities).
    slabs : list of tuples (r_inner, r_outer)
        List of tuples defining the inner and outer radii of each shell in the Earth. In units of the Earth's radius.
    densities : array-like
        Matter densities for each shell.
    Enu : float
        Neutrino energy in MeV.
    osc_params : array-like of length 6
        Oscillation parameters (theta12, theta13, theta23, dcp, dm21, dm31).
    epsD_vec : (epsD_eV, epsD_uV, epsD_dV)
        Vector diagonal NSI parameters for e, u, d.
    epsN_vec : (epsN_eV, epsN_uV, epsN_dV)
        Vector off-diagonal NSI parameters for e, u, d.
    
    Returns
    -------
    S_2x2 : array of shape (len(Enu), 2, 2)
        Evolution matrix in the flavor basis for a given neutrino trajectory that crosses the Earth, parametrized by the nadir angle eta.
        If eta > pi/2, the evolution matrix corresponds to the day, and no Earth layers are crossed. If eta <= pi/2, the evolution matrix corresponds to the night, and it is computed as the product of the evolution matrices for each shell crossed by the neutrino trajectory.
    """
     
    # Check that epsD_vec and epsN_vec have three components, for NSI with e, u, d
    if (min(len(epsD_vec), len(epsN_vec)) < 3) or ((max(len(epsD_vec), len(epsN_vec)) > 3)):
        raise ValueError('S_earth_2x2_eta expects epsD and epsN to be vectors with three components, for NSI with e, u, d')
    
    # NSI combination for propagation in the Earth
    epsD_Earth = epsD_vec[0] + epsD_vec[1]*(2 + YN_EARTH) + epsD_vec[2]*(1 + 2*YN_EARTH)
    epsN_Earth = epsN_vec[0] + epsN_vec[1]*(2 + YN_EARTH) + epsN_vec[2]*(1 + 2*YN_EARTH)

    U_values = []
    d_values = []

    # If eta <= pi/2, compute evolution inside the Earth
    if (eta <= np.pi/2):

        # First we resolve the geometry of the problem depending on the nadir angle
        r_slabs = np.array(slabs)[:, 1]
        # Keep only those layers that the neutrino trajectory crosses
        r_slabs = r_slabs[r_slabs**2 >= np.sin(eta)**2]
        x_shell = np.sqrt(r_slabs**2 - np.sin(eta)**2)      # in adimensional units!
        # We add x = 0 as initial point in any case
        x_values = np.append(0, x_shell)
        
        # Total number of shells in which we have separated Earth's density 
        n_shells = np.array(slabs).shape[0]
        # Number of shells that the neutrino crosses
        n_crossed_shells = len(x_values) - 1
        # Number of shells that have been skipped
        index_adjustment = n_shells - n_crossed_shells 

        # We begin with the most exteriors shells
        for i in np.flip(range(1, len(x_values))): 
            # i: index of the layer crossed
            # i+1: layer crossed
            # index_adjustment + i: total layer
            # index_adjustment + i - 1: total layer array index

            # Propagation length inside the layer
            deltaxj = x_values[i] - x_values[i - 1]
            # Density inside the layer which coincides with the ordering of x_values. Density is multiplied by Avogadro's number to be in number of e-/cm^3
            dens_j = densities[index_adjustment + i - 1] * NA

            # Evolution matrix in the flavor basis for neutrinos crossing one shell with constant density, in the presence of NSI, in the two-family approximation
            Sj = Sj_2x2(deltaxj * R_EARTH_MEV, dens_j, Enu, osc_params, epsD_Earth, epsN_Earth)

            # Store the evolution matrix for each layer, and their corresponding densities
            U_values.append(Sj)
            d_values.append(dens_j)
            
    # If eta > pi/2, compute the evolution during the day (no Earth layers are crossed)
    elif (eta > np.pi/2):
        deltaxj = 0
        dens_j = 0 
        Sj = Sj_2x2(deltaxj * R_EARTH_MEV, dens_j, Enu, osc_params, epsD_Earth, epsN_Earth)
        U_values.append(Sj)
        d_values.append(dens_j)

    elif ((eta > 3*np.pi/2) or (eta < 0)):
        # Day is defined for eta in [pi/2, 3pi/2], (half-)night is defined for eta in [0, pi/2]
        raise ValueError('eta should be within [0,3*pi/2]')

    U_values = np.array(U_values)
    U_values_flipped = np.flip(U_values, axis=0)            # Store the 2x2 ev. matrices in the inverted order: 1st crossed layer, 2nd crossed layer, ...
    U = reduce(np.matmul, U_values)
    # This is the symmetrical part (from the center of the Earth to the detector)
    Ucommut = reduce(np.matmul, U_values_flipped)

    S_2x2 = U @ Ucommut 
    
    return S_2x2

# Full density matrix as a function of the neutrino energy and for a given nadir angle (neutrino trajectory).
def density_matrix_eta(eta, slabs, densities, NeSun_0, Enu, osc_params, epsD_vec, epsN_vec):
    """
    Full density matrix at the detector for a given neutrino trajectory, including production in the Sun and propagation through the Earth.
    
    Parameters
    ----------
    eta : float
        Nadir angle, in radians, between the vertical at the detector and the neutrino trajectory. We define it between 0 and pi/2 for half of the night (which is the integration range for the averaged probabilities).
    slabs : list of tuples (r_inner, r_outer)
        List of tuples defining the inner and outer radii of each shell in the Earth. In units of the Earth's radius.
    densities : array-like
        Matter densities for each shell.
    NeSun_0 : float
        Electron density [number of e-/cm^3] in the neutrino production point (close to the solar center).
    Enu : array-like
        Neutrino energy, in MeV.
    osc_params : array-like of length 6
        Oscillation parameters (theta12, theta13, theta23, dcp, dm21, dm31).
    epsD_vec : (epsD_eV, epsD_uV, epsD_dV)
        Vector diagonal solar NSI parameter for e, u, d, which enter in different combinations for Sun and Earth matter effects.
    epsN_vec : (epsN_eV, epsN_uV, epsN_dV)
        Vector off-diagonal solar NSI parameter for e, u, d, which enter in different combinations for Sun and Earth matter effects.
    
    Returns
    -------
    density_matrix : array of shape (len(Enu), 3, 3)
        Density matrix at the arrival at the detector, including production/propagation in the Sun and propagation through the Earth, as a function of the neutrino energy.
    """

    # Transition probabilities nu_e -> nu_i (i = 1, 2, 3) at the arrival to the Earth's surface, encapsulate the details of the propagation in the Sun
    P_e1, P_e2, P_e3 = P_ei(NeSun_0, Enu, osc_params, epsD_vec, epsN_vec)

    # Evolution matrix inside the Earth, in two families
    S2_earth_eta = S_earth_2x2_eta(eta, slabs, densities, Enu, osc_params, epsD_vec, epsN_vec)

    # Density matrix associated to S2x2, rho_Earth_i, where i corresponds to a matter eigenstate
    rho_Earth_1 = np.zeros((len(Enu), 3, 3), dtype=complex)
    rho_Earth_2 = np.zeros((len(Enu), 3, 3), dtype=complex)
    rho_Earth_3 = np.zeros((len(Enu), 3, 3), dtype=complex)

    for i, j in product(range(3), range(3)):
        rho_Earth_1[:, i, j] = rho_i_ab(S2_earth_eta, 0, i, j, osc_params)
        rho_Earth_2[:, i, j] = rho_i_ab(S2_earth_eta, 1, i, j, osc_params)
        rho_Earth_3[:, i, j] = rho_i_ab(S2_earth_eta, 2, i, j, osc_params)
    
    # The final density matrix is obtained as rho_{ab} = sum_i rho^i_{ab} * P_ei
    density_matrix = (rho_Earth_1 * P_e1[:, np.newaxis, np.newaxis] + 
                      rho_Earth_2 * P_e2[:, np.newaxis, np.newaxis] + 
                      rho_Earth_3 * P_e3[:, np.newaxis, np.newaxis])
    
    return density_matrix

# Density matrix averaged all possible neutrino trajectories
def rho_earth_3x3_avg(osc_params,
                      Enu,
                      NeSun_0,  
                      epsD_vec, epsN_vec, 
                      fW_detector,
                      eta_arr,
                      idx_eta_mid, 
                      subdivisions):
    """
    Density matrix at the arrival at the detector, averaged over all possible neutrino trajectories (nadir angles), including production/propagation in the Sun and propagation through the Earth, as a function of the neutrino energy.

    Parameters
    ----------
    osc_params : array-like of length 6
        Oscillation parameters (theta12, theta13, theta23, dcp, dm21, dm31).
    Enu : array-like
        Neutrino energy, in MeV.
    NeSun_0 : float
        Electron density [number of e-/cm^3] in the neutrino production point (close to the solar center).
    epsD_vec : (epsD_eV, epsD_uV, epsD_dV)
        Vector diagonal solar NSI parameter for e, u, d, which enter in different combinations for Sun and Earth matter effects.
    epsN_vec : (epsN_eV, epsN_uV, epsN_dV)
        Vector off-diagonal solar NSI parameter for e, u, d, which enter in different combinations for Sun and Earth matter effects.
    fW_detector : function
        Function that returns the exposure function W(eta) for a detector.
    eta_arr : array-like
        Array of nadir angles (neutrino trajectories) at which to compute the density matrix.
    idx_eta_mid : array-like
        Indices of the midpoints of the eta array that correspond to each eta bin.
    subdivisions : int
        Number of subdivisions considered for the PREM density model approximation through 9 layers of constant density.

    Returns
    -------
    rho_eta_times_fW_integrated : array of shape (N_ETA_BINS + 1, len(Enu), 3, 3)
        Averaged density matrix over all possible neutrino trajectories. The last bin in eta corresponds to the neutrino propagation in day.
    """
    
    # Check that epsD_vec and epsN_vec have three components, for NSI with e, u, d
    if (min(len(epsD_vec), len(epsN_vec)) < 3) or ((max(len(epsD_vec), len(epsN_vec)) > 3)):
        raise ValueError('Sj_2x2 expects epsD and epsN to be vectors with three components, for NSI with e, u, d')
    
    # Slabs and densities corresponding to the constant-density Earth shells in which we have divide the PREM profile
    slabs, densities = get_density_with_shells(subdivisions=subdivisions)

    # Compute the average density matrix for each neutrino trajectory (corresponding to eta)
    integrand = np.zeros((len(eta_arr), len(Enu), 3, 3), dtype=complex)
    
    # Step in eta, which is the variable of integration to compute the average density matrix
    d_eta = np.diff(eta_arr)    
    # Exposure for neutrino trajectories
    fW = fW_detector(eta_arr)
    # Averaged quantities at the midpoints of eta_arr
    eta_mid = (eta_arr[:-1] + eta_arr[1:])/2
    fW_mid = (fW[:-1] + fW[1:])/2

    for i in range(len(d_eta)):
        # Density matrix for each neutrino trajectory, evaluated at the midpoint of the eta_arr bin
        rho_eta = density_matrix_eta(eta_mid[i], slabs, densities, NeSun_0, Enu, osc_params, epsD_vec, epsN_vec)
        integrand[i, :] = rho_eta * fW_mid[i] * d_eta[i]
    
    # Integrate in eta within each bin in eta
    rho_eta_times_fW_integrated = np.zeros((len(idx_eta_mid), len(Enu), 3, 3), dtype=complex)
    
    for i in range(0, len(idx_eta_mid)):
        eta_indices = idx_eta_mid[i]
        # Count all eta_arr indices that are inside each eta bin and sum all the contributions
        rho_eta_times_fW_integrated[i, ...] += integrand[eta_indices, :].sum(axis=0) 

    # The last bin corresponds to the density matrix during the day, pi/2 < eta < 3pi/2. The density matrix is independent on eta during the day.
    eta_day = np.pi         # the exact value does not matter, as long as it is larger than pi/2 and smaller than 3pi/2
    day_density_matrix = density_matrix_eta(eta_day, slabs, densities, NeSun_0, Enu, osc_params, epsD_vec, epsN_vec) # shape len(Enu) x 3 x 3
    day_weight = 0.5        # the integral \int W(eta)d\eta during the day should be = 0.5
    rho_eta_times_fW_integrated = np.append(rho_eta_times_fW_integrated, np.array([day_density_matrix * day_weight]), axis=0)

    return rho_eta_times_fW_integrated  # (N_ETA_BINS + 1, len(Enu), 3, 3)
# -------------------------------------------------------------------------------------------------------------
