#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright © 2022 Michael J. Hayford
""" Module for optical glass models based on index/v-number

.. Created on Tue Aug 23 22:41:03 2022

.. codeauthor: Michael J. Hayford
"""

from opticalglass.opticalmedium import OpticalMedium, glass_encode
from opticalglass.buchdahl import Buchdahl1, Buchdahl2, Buchdahl3


def model_from_glasses(gla1, gla2):
    """Create a model from the slope between two glasses."""
    bhdl_gla1 = Buchdahl1(gla1)
    bhdl_gla2 = Buchdahl1(gla2)
    # get the Buchdahl quadratic coefficients for the 2 input glasses
    v1_gla1, v2_gla1 = bhdl_gla1.coefs[0], bhdl_gla1.coefs[1]
    v1_gla2, v2_gla2 = bhdl_gla2.coefs[0], bhdl_gla2.coefs[1]
    # calculate the slope and v1 intercept of the line between the 2 glasses
    m = (v1_gla1 - v1_gla2)/(v2_gla1 - v2_gla2)
    b = v1_gla1 - m*v2_gla1
    return b, m


class ModelGlass(OpticalMedium):
    """ Optical medium defined by a glass code, i.e. index - V number pair

    Optionally the deviation of the relative partial dispersion from the
    normal line is given as well. Without it (None) the same Buchdahl2
    maintains perfect backward compatibility - all versions of rayoptics work
    fine without the optional argument.
    """

    def __init__(self, nd: float, vd: float, mat: str, cat: str='user',
                 delta_pgF: float|None=None):
        self.label = mat
        self._catalog_name = cat
        self.n = nd
        self.v = vd
        self.delta_pgF = delta_pgF
        self.bdhl_model = self._make_model()

    def _make_model(self):
        if self.delta_pgF is None:
            return Buchdahl2(self.n, self.v)
        return Buchdahl3(self.n, self.v, self.delta_pgF)

    def __str__(self):
        return 'ModelGlass ' + self.label + ': ' + glass_encode(self.n, self.v)

    def __repr__(self):
        return ('ModelGlass(nd=' + str(self.n) +
                ', vd=' + str(self.v) +
                ('' if self.delta_pgF is None
                 else ', delta_pgF=' + str(self.delta_pgF)) +
                ', mat=' + f"'{self.label}'" +
                ', cat=' + f"'{self._catalog_name}'" + ')')

    def sync_to_restore(self):
        # Older saves have no delta_pgF, and their model coefficients may come
        # from an older version of the model: always rebuild the model.
        if not hasattr(self, 'delta_pgF'):
            self.delta_pgF = None
        self.bdhl_model = self._make_model()

    def __json_decode__(self, **attrs):
        self.__dict__.update(attrs)
        self.sync_to_restore()

    def glass_code(self):
        return glass_encode(self.n, self.v)

    def name(self):
        if self.label == '':
            return glass_encode(self.n, self.v)
        else:
            return self.label

    def catalog_name(self):
        return self._catalog_name

    def calc_rindex(self, wv_nm):
        return self.bdhl_model.calc_rindex(wv_nm)

    def get_wl_range(self) -> tuple[float, float]:
        """ returns the wavelength range in nm for the medium definition """
        return 365., 2500.

    def meas_rindex(self, wvl):
        return self.rindex(wvl)

    def update(self, nd, vd, delta_pgF: float|None=None):
        """ Same arguments as the constructor: delta_pgF None selects the
        glass map model. """
        self.n = nd
        self.v = vd
        self.delta_pgF = delta_pgF
        self.bdhl_model = self._make_model()
