#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright © 2022 Michael J. Hayford
""" Module for simple optical media definitions

.. Created on Fri Sep 15 17:06:17 2017

.. codeauthor: Michael J. Hayford
"""

import logging
import numpy as np
from typing import (Protocol, runtime_checkable)
from itertools import pairwise
from numpy.typing import NDArray
from abc import abstractmethod

import scipy.interpolate as sciint

from .spectral_lines import get_wavelength

logger = logging.getLogger(__name__)

def glass_code(medium: 'OpticalMedium') -> str:
    """ returns the glass code for the medium, if defined"""
    if medium.within_wl_range('F') and medium.within_wl_range('C'):
        nd = medium.rindex('d')
        nF = medium.rindex('F')
        nC = medium.rindex('C')
        vd = (nd - 1)/(nF - nC)
        return str(glass_encode(nd, vd))
    else:
        return ''


def glass_encode(n: float, v: float) -> str:
    """ encode index and v-number as a 6 digit code. 

    Example::

        In [1]: glass_encode(1.517, 64.2)
        Out[1]: '517.642'

        In [2]: glass_encode(1.5168, 64.17)
        Out[2]: '517.642'
    
    """
    return f'{int(1000*round((n - 1), 3)):3d}.{int(round(10*v)):3d}'


def glass_decode(gc: str) -> tuple[float, float]:
    """ decode a 6 digit code into index and v-number. 

    Example::

        In [1]: gc = glass_decode('517.642'); gc
        Out[1]: (1.517, 64.2)
    
    
    """
    gc_parts = gc.split('.')
    return (round(1.0 + (int(gc_parts[0])/1000), 3), 
            round(100.0*(float(gc_parts[1]) / 1000), 3))


# --- material definitions
@runtime_checkable
class OpticalMedium(Protocol):
    """ Protocol for media with optical properties, e.g. refractive index. """

    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def catalog_name(self) -> str:
        pass

    @abstractmethod
    def calc_rindex(self, wv_nm: float | NDArray) -> float | NDArray:
        """ returns the interpolated refractive index at wv_nm

        Args:
            wv_nm (float or numpy array): wavelength in nm for the refractive index query

        Returns:
            float or numpy array: the refractive index at wv_nm
        """
        pass

    @abstractmethod
    def get_wl_range(self) -> tuple[float, float]:
        """ returns the wavelength range in nm for the medium definition

        Returns:
            tuple: (min_wavelength_nm, max_wavelength_nm)
        """
        pass

    def within_wl_range(self, wvl: float|str) -> bool:
        """ returns True if wvl is within the wavelength range for the medium definition """
        wvl_min, wvl_max = self.get_wl_range()
        return bool(wvl_min <= get_wavelength(wvl) <= wvl_max)
    
    @abstractmethod
    def meas_rindex(self, wvl: str) -> float:
        """ returns the measured refractive index at wvl

        Args:
            wvl: a string with a spectral line identifier

        Returns:
            float: the refractive index at wvl

        Raises:
            KeyError: if *wvl* is not in the :data:`~.spectral_lines.spectra` dictionary
        """
        pass

    def rindex(self, wvl: float | str) -> float:
        """ returns the interpolated refractive index at wvl

        Args:
            wvl: either the wavelength in nm or a string with a spectral line
                 identifier. for the refractive index query

        Returns:
            float: the refractive index at wv_nm

        Raises:
            KeyError: if ``wvl`` is not in the :data:`~.spectral_lines.spectra` dictionary
        """
        return self.calc_rindex(get_wavelength(wvl))

    def transmission_data(self, thi: float) -> tuple[NDArray, NDArray]:
        """ returns an array of transmission data for the glass

        The default implementation returns unit transmittance over the wavelength range given by :meth:`get_wl_range`

        Args:
            thi: the sample thickness in mm for the transmittance data

        Returns: 
            tuple of Numpy arrays of wavelength and transmittance
        """
        t_vals = np.array([1.0, 1.0])
        wvls = np.array(self.get_wl_range)
        return wvls, t_vals

    def __str__(self) -> str:
        return f"{self.name()} ({self.catalog_name()})"


class Air(OpticalMedium):
    """ Optical definition for air (low fidelity definition) """

    def name(self) -> str:
        return 'air'

    def catalog_name(self) -> str:
        return ''

    def calc_rindex(self, wv_nm: float | NDArray) -> float | NDArray:
        return 1.0

    def meas_rindex(self, wvl: str) -> float:
        return 1.0

    def rindex(self,  wvl: str) -> float:
        return 1.0

    def get_wl_range(self) -> tuple[float, float]:
        """ returns the wavelength range in nm for the medium definition """
        return 0., 10.**12


class ConstantIndex(OpticalMedium):
    """ Constant refractive index medium. """

    def __init__(self, nd, lbl, cat=''):
        self.label = lbl
        self.n = nd
        self._catalog_name = cat

    def __repr__(self):
        return ('ConstantIndex(' + str(self.n) + ', ' + f"'{self.label}'" +
                ', cat=' + f"'{self._catalog_name}'" + ')')

    def name(self):
        return self.label

    def catalog_name(self):
        return self._catalog_name

    def calc_rindex(self, wv_nm_):
        return self.n

    def meas_rindex(self, wvl):
        return self.n

    def get_wl_range(self) -> tuple[float, float]:
        """ returns the wavelength range in nm for the medium definition """
        return 0., 10.**12


class InterpolatedMedium(OpticalMedium):
    """ Optical medium defined by a list of wavelength/index pairs

    Attributes:
        label: required string identifier for the material
        wvls: list of wavelengths in nm, used as x axis
        rndx: list of refractive indices corresponding to the values in wvls
        kvals_wvls: list of wavelengths in nm, used as x axis
        kvals: list of absorption coefficents corresponding to the values in 
               kvals_wvls
        rindex_interp: the refractive index interpolation function
        kvals_interp: the kval interpolation function
    """

    def __init__(self, label, pairs=None, wvls=None, 
                 rndx=None, kvals=None, kvals_wvls=None, cat=''):
        self.label = label
        self._catalog = cat

        if pairs is not None:
            wvls_inpt: list[float] = []
            rndx_inpt: list[float] = []
            for w, n in pairs:
                wvls_inpt.append(w)
                rndx_inpt.append(n)
        else:
            wvls_inpt: list[float] = wvls if wvls is not None else []
            rndx_inpt: list[float] = rndx if rndx is not None else []

        wvls, rndx = self.enforce_ascending(wvls_inpt, rndx_inpt)
        self.wvls: list[float] = wvls
        self.rndx: list[float] = rndx

        if kvals is not None:
            if kvals_wvls is None:
                kwvls, kvals = self.enforce_ascending(wvls_inpt, kvals)
            else:
                kwvls, kvals = self.enforce_ascending(kvals_wvls, kvals)
        else:
            kwvls = None

        self.kvals_wvls: list[float]|None = kwvls
        self.kvals: list[float]|None = kvals

        self.update()
    
    def enforce_ascending(self, x: list[float], y: list[float]) -> tuple[list[float], list[float]]:
        """ ensures that the x values be in ascending order. 
        
        This function checks the order and reverses the lists if necessary. This result is then checked to ensure all elements are sorted in ascending order. 
        """
        x = x.copy()
        y = y.copy()
        # if first and last elements are not in ascending order, reverse the lists
        if float(x[0]) > float(x[-1]):
            logging.info(f"InterpolatedMedium -> reversing x: {self.catalog_name()}: {self.name()}")
            x.reverse()
            y.reverse()

        # check that the individual elements are in ascending order
        in_seq = all(x_ele <= y_ele for x_ele, y_ele in pairwise(x))
        if not in_seq: # sort the arrays
            logging.info(f"InterpolatedMedium -> sorting x: {self.catalog_name()}: {self.name()}")
            x_sorted, y_sorted = zip(*sorted(zip(x, y)))
            x, y = list(x_sorted), list(y_sorted)
        return x, y

    def __repr__(self) -> str:
        return ('InterpolatedMedium(' + f"'{self.label}'" +
                ', cat=' + f"'{self._catalog}'" +
                ', wvls=' + repr(self.wvls) +
                ', rndx=' + repr(self.rndx) +
                ', kvals_wvls=' + repr(self.kvals_wvls) +
                ', kvals=' + repr(self.kvals) + ')')

    def __json_encode__(self) -> dict:
        attrs = dict(vars(self))
        del attrs['rindex_interp']
        del attrs['kvals_interp']
        if hasattr(self, 'yaml_data'):
            del attrs['yaml_data']
        return attrs

    def __json_decode__(self, **attrs) -> None:
        """ Rebuild the interpolating functions from the stored data """
        for key, value in attrs.items():
            setattr(self, key, value) 
        # create the interpolation instances, which is not saved in json file
        self.update()

    def sync_to_restore(self) -> None:
        """ rebuild interpolating function """
        self.update()

    def update(self) -> None:
        """ rebuild the interpolation functions """
        
        wvls, rndx = self.wvls, self.rndx
        if (num_wvls:=len(wvls)) == 1:
            self.rindex_interp = lambda wv: rndx[0]
        elif num_wvls == 2:
            self.rindex_interp = lambda wv: (rndx[0] + (wv - wvls[0]) 
                                             * (rndx[1] - rndx[0]) 
                                             / (wvls[1] - wvls[0]))
        else:
            if num_wvls == 3:
                self.rindex_interp = sciint.make_interp_spline(wvls, rndx, k=2)
            else:
                self.rindex_interp = sciint.make_interp_spline(wvls, rndx, k=3)

        kvals_wvls, kvals = self.kvals_wvls, self.kvals
        if kvals_wvls is not None and kvals is not None:
            if (num_wvls:=len(kvals_wvls)) == 1:
                kvals_interp = lambda wv: kvals[0]
            elif num_wvls == 2:
                kvals_interp = lambda wv: (kvals[0] + (wv - kvals_wvls[0]) * 
                                           (kvals[1] - kvals[0]) / 
                                           (kvals_wvls[1] - kvals_wvls[0]))
            else:
                if num_wvls == 3:
                    kvals_interp = sciint.make_interp_spline(kvals_wvls, 
                                                             kvals, k=2)
                else:
                    kvals_interp = sciint.make_interp_spline(kvals_wvls, 
                                                             kvals, k=3)
        else:
            kvals_interp = None
        self.kvals_interp = kvals_interp

    def glass_code(self) -> str:
        return glass_code(self)

    def name(self) -> str:
        if self.label == '':
            return self.glass_code()
        else:
            return self.label

    def catalog_name(self) -> str:
        """ returns the glass catalog name """
        return self._catalog

    def calc_rindex(self, wv_nm: float | NDArray) -> float | NDArray:
        """ returns the interpolated refractive index at wv_nm """
        return self.rindex_interp(wv_nm)

    def get_wl_range(self) -> tuple[float, float]:
        """ returns the wavelength range in nm for the medium definition """
        return min(self.wvls), max(self.wvls)
    
    def meas_rindex(self, wvl: str) -> float:
        """ returns the measured refractive index at wvl

        For `InterpolatedMedium` the measured index isn't directly known. The
        calculated index is used instead. Calling `rindex` handles the spectral 
        line conversion.
        """
        return self.rindex(wvl)

    def transmission_data(self, thi=10.0):
        if self.kvals is None:
            raise Exception("NoTransmissionData", 
                            f"No transmission data for {self.name()}")
        t = thi*1.0e3
        t_vals = np.exp(-4.0*np.pi*t*self.kvals/self.kvals_wvls)
        return self.kvals_wvls, t_vals
