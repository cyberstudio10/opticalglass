#!/usr/bin/env python3
# -*- coding: utf-8 -*-
""" unit test for ModelGlass and the Buchdahl2/Buchdahl3 index models """

import unittest
from opticalglass.buchdahl import Buchdahl2, Buchdahl3
from opticalglass.modelglass import ModelGlass

GLASSES = ((1.497, 81.5), (1.48749, 70.2), (1.8061, 33.3), (1.834, 37.3),
           (1.92286, 18.9))


def vd_of(medium):
    nF, nd, nC = (medium.rindex(w) for w in ('F', 'd', 'C'))
    return (nd - 1)/(nF - nC)


def pgF_of(medium):
    nF, nC, ng = (medium.rindex(w) for w in ('F', 'C', 'g'))
    return (ng - nF)/(nF - nC)


class ModelGlassTestCase(unittest.TestCase):

    def test_buchdahl2_reproduces_nd_vd(self):
        for nd, vd in GLASSES:
            model = Buchdahl2(nd, vd)
            self.assertAlmostEqual(model.rindex('d'), nd, places=12)
            self.assertAlmostEqual(vd_of(model), vd, places=9)

    def test_buchdahl3_reproduces_nd_vd_pgF(self):
        for nd, vd in GLASSES:
            for delta_pgF in (-0.01, 0.0, 0.03):
                model = Buchdahl3(nd, vd, delta_pgF)
                self.assertAlmostEqual(model.rindex('d'), nd, places=12)
                self.assertAlmostEqual(vd_of(model), vd, places=9)
                self.assertAlmostEqual(pgF_of(model),
                                       0.6438 - 0.001682*vd + delta_pgF,
                                       places=9)

    def test_modelglass_default_is_glass_map_model(self):
        glass = ModelGlass(1.497, 81.5, 'fk')
        self.assertIsNone(glass.delta_pgF)
        self.assertIs(type(glass.bdhl_model), Buchdahl2)
        self.assertEqual(repr(glass),
                         "ModelGlass(nd=1.497, vd=81.5, mat='fk', cat='user')")
        self.assertAlmostEqual(vd_of(glass), 81.5, places=9)

    def test_modelglass_delta_pgF(self):
        glass = ModelGlass(1.497, 81.5, 'fk', delta_pgF=0.03)
        self.assertIs(type(glass.bdhl_model), Buchdahl3)
        self.assertIn('delta_pgF=0.03', repr(glass))
        self.assertAlmostEqual(pgF_of(glass), 0.6438 - 0.001682*81.5 + 0.03,
                               places=9)
        glass.update(1.8061, 33.3)
        self.assertIs(type(glass.bdhl_model), Buchdahl2)
        self.assertAlmostEqual(vd_of(glass), 33.3, places=9)

    def test_restore_rebuilds_model(self):
        # a glass saved before delta_pgF existed, with stale coefficients
        stale = ModelGlass(1.497, 81.5, 'fk')
        attrs = dict(stale.__dict__)
        del attrs['delta_pgF']
        attrs['bdhl_model'].coefs = attrs['bdhl_model'].coefs * 1.1
        restored = ModelGlass.__new__(ModelGlass)
        restored.__json_decode__(**attrs)
        self.assertIsNone(restored.delta_pgF)
        self.assertAlmostEqual(vd_of(restored), 81.5, places=9)


if __name__ == '__main__':
    unittest.main(verbosity=2)
