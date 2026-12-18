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
from parameters import *


# Read electron number density in the Sun 

def read_Ne_sun(filename='Files/Fluxes/Ne.dat'):
    """
    Read the distribution of neutrino fluxes as a function of the radius in the Sun. 
    We use the BS05(OP) solar model, taken from arXiv:astro-ph/0412440, which corresponds to the high-metallicity determination by GS98, favored by the latest Borexino results (arXiv:2311.16226).
    
    Parameters
    ---------- 
    filename: str
        Path to the file containing the neutrino flux data.

    Returns
    ------- 
    Necm: array-like
        Electron number density in the Sun as a function of the radius, in units of cm^-2.
    """

    # Load data of the distribution of neutrino fluxes as a function of the radius in the Sun 
    flux_dist = pd.read_csv(filename, sep=',') 
    flux_dist = flux_dist.to_numpy()
    
    Ne = flux_dist[:, 2]
    Necm = 10**Ne*NA # Units of cm^-2
    
    return Necm


# Energy spectrum of neutrino fluxes (taken from https://www.sns.ias.edu/~jnb/SNdata/sndata.html#bs2005)
# NOTE: monochromatic lines need to be treated separately: {'Be7_1','Be7_2','pep'}

def read_fluxes(flux_components=FLUX_COMP):
    """
    Read the energy spectrum of the different solar neutrino flux components, and create interpolation functions for each of them.
    Monochromatic lines (Be7, pep) are treated separately.

    Parameters
    ----------
    flux_components: list of int
        List of indices corresponding to the flux components to be read. 
        The indices corresponding to the following flux components are defined in parameters.py.
    
    Returns
    -------
    models: list of functions
        List of interpolation functions for the energy spectrum of each flux component.
    """

    models = [[] for i in range(0,N_FLUXES)]
    
    for k in flux_components:

        # pp spectrum
        if k==PP:
            ppspectrum = pd.read_csv('Files/Fluxes/ppspectrum.dat',sep=' ')
            ppspectrum = np.array(ppspectrum)
            
            Epp = np.concatenate((ppspectrum[:,0],ppspectrum[:,2],ppspectrum[:,4],ppspectrum[:,6]))
            lambdapp = np.concatenate((ppspectrum[:,1],ppspectrum[:,3],ppspectrum[:,5],ppspectrum[:,7]))
            
            model_lambdapp = interpolate.interp1d(Epp,lambdapp,bounds_error=False,fill_value=0)
            models[k] = model_lambdapp
        
        # B8 spectrum
        elif k==B8:
            b8spectrum = pd.read_csv('Files/Fluxes/b8spectrum.dat',sep=',')
            b8spectrum = np.array(b8spectrum)
            
            Eb8 = b8spectrum[:,0]
            lambdab8 = b8spectrum[:,1]
            
            model_lambdab8 = interpolate.interp1d(Eb8,lambdab8,bounds_error=False,fill_value=0)
            models[k] = model_lambdab8
        
        # N13 spectrum
        elif k==N13:
            N13spectrum = pd.read_csv('Files/Fluxes/N13spectrum.dat',sep=' ')
            N13spectrum = np.array(N13spectrum)
            
            EN13 = np.concatenate((N13spectrum[:,0],N13spectrum[:,2],N13spectrum[:,4],N13spectrum[:,6]))
            lambdaN13 = np.concatenate((N13spectrum[:,1],N13spectrum[:,3],N13spectrum[:,5],N13spectrum[:,7]))
            
            model_lambdaN13 = interpolate.interp1d(EN13,lambdaN13,bounds_error=False,fill_value=0)
            models[k] = model_lambdaN13
        
        # O15 spectrum
        elif k==O15:
            O15spectrum = pd.read_csv('Files/Fluxes/O15spectrum.dat',sep=' ')
            O15spectrum = np.array(O15spectrum)
            
            EO15 = np.concatenate((O15spectrum[:,0],O15spectrum[:,2],O15spectrum[:,4],O15spectrum[:,6]))
            lambdaO15 = np.concatenate((O15spectrum[:,1],O15spectrum[:,3],O15spectrum[:,5],O15spectrum[:,7]))
            
            model_lambdaO15 = interpolate.interp1d(EO15,lambdaO15,bounds_error=False,fill_value=0)
            models[k] = model_lambdaO15
        
        # F17 spectrum
        elif k==F17:
            F17spectrum = pd.read_csv('Files/Fluxes/F17spectrum.dat',sep=' ')
            F17spectrum = np.array(F17spectrum)
            
            EF17 = np.concatenate((F17spectrum[:,0],F17spectrum[:,2],F17spectrum[:,4],F17spectrum[:,6]))
            lambdaF17 = np.concatenate((F17spectrum[:,1],F17spectrum[:,3],F17spectrum[:,5],F17spectrum[:,7]))
            
            model_lambdaF17 = interpolate.interp1d(EF17,lambdaF17,bounds_error=False,fill_value=0)
            models[k] = model_lambdaF17
        
        # hep spectrum
        elif k==HEP:
            hepspectrum = pd.read_csv('Files/Fluxes/hepspectrum.dat',sep=' ')
            hepspectrum = np.array(hepspectrum)
            
            Ehep = hepspectrum[:,0]
            lambdahep = hepspectrum[:,1]
            
            model_lambdahep = interpolate.interp1d(Ehep,lambdahep,bounds_error=False,fill_value=0)
            models[k] = model_lambdahep
        else: 
            raise ValueError('unknown flux component: {}'.format(k))
            
    # Monochromatic lines (k=0,6,7) need to be treated separately 
    # We now read monochromatic lines (pep, Be7):
    # be7spectrum = pd.read_csv('Files/Fluxes/7belineshape.dat',sep=' ') # first monochromatic line: 861.3 keV
    # be7spectrum_2 = pd.read_csv('Files/Fluxes/7belineshape_2.dat',sep=' ')
    
    # be7spectrum = np.array(be7spectrum)
    # be7spectrum_2 = np.array(be7spectrum_2)
    
    # E_monocrom_be7 = 0.8613 # in MeV
    # E_monocrom_be7_2 = 0.3843 # in MeV
    
    # E_be7 = be7spectrum[:,1]+861.3
    # E_be7_2 = be7spectrum_2[:,1]+384.3
    # prob_be7 = be7spectrum[:,2]
    # prob_be7_2 = be7spectrum_2[:,2]
    # E_be7 = E_be7*1e-3
    # E_be7_2 = E_be7_2*1e-3
    # prob_be7 = prob_be7*1e3
    # prob_be7_2 = prob_be7_2*1e3
    
    # E_monocrom_pep = 1.445

    return models

def get_total_flux_norm():
    """
    Get the normalization of the total solar neutrino flux, in units of MeV^2 s^-1. 
    We use the SSM BS05(OP) model, which corresponds to the high-metallicity determination by GS98, favored by the latest Borexino results (arXiv:2311.16226).

    Returns
    -------
    total_flux: array of shape (N_FLUXES,)
        Array of total fluxes for each component, in units of MeV^2 s^-1.
    """

    # Percentage of the Be7 flux corresponding to the first monochromatic line (lowest energy)
    PCT_7Be = 0.9 

    # Normalization of solar fluxes according to the SSM BS05(OP) in units [Fluxes] = cm^-2 s^-1
    total_fluxes_BS05 = np.zeros(N_FLUXES)
    total_fluxes_BS05[PP] = 1e10 * 5.991E+00
    total_fluxes_BS05[B8] = 1e10 * 5.691E-04
    total_fluxes_BS05[N13] = 1e10 * 3.066E-02
    total_fluxes_BS05[O15] = 1e10 * 2.331E-02
    total_fluxes_BS05[F17] = 1e10 * 5.836E-04
    total_fluxes_BS05[BE7_1] = 1e10 * PCT_7Be * 4.844E-01
    total_fluxes_BS05[BE7_2] = 1e10 * (1 - PCT_7Be) * 4.844E-01
    total_fluxes_BS05[HEP] = 1e10 * 7.930E-07
    total_fluxes_BS05[PEP] = 1e10 * 1.421E-02

    # Change units from cm^-2 s^-1 to MeV^2 s^-1
    total_flux = total_fluxes_BS05 / (MEV_TO_CM_1**2) 

    return total_flux