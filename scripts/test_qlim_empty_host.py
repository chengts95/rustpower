"""Analytic Q-control regressions when condensation would empty the host.

No pandapower or case file is required. RUSTPOWER_TEST_LIBRARY may select a
freshly built librustpower.so without replacing the installed package.
"""
import importlib.util
import os
from math import sqrt
import unittest

import numpy as np

if library := os.environ.get('RUSTPOWER_TEST_LIBRARY'):
    spec = importlib.util.spec_from_file_location('rustpower', library)
    rustpower = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rustpower)
else:
    import rustpower


def grid(vset, qd, embedding=None):
    g = rustpower.PowerGrid()
    g.set_base(sn_mva=100.0)
    with g.edit() as e:
        slack, _ = e.add_bus(110.0)
        pv, _ = e.add_bus(110.0)
        e.add_ext_grid(slack, vm_pu=1.0)
        e.add_line(slack, pv, 1.0, r_ohm_per_km=0.0, x_ohm_per_km=24.2,
                   c_nf_per_km=0.0, g_us_per_km=0.0)
        load = e.add_load(pv, p_mw=100.0, q_mvar=qd)
        e.add_gen(pv, p_mw=50.0, vm_pu=vset, q_min=-20.0, q_max=40.0)
        if embedding is not None:
            auxiliary, _ = e.add_bus(110.0)
            e.add_line(embedding, auxiliary, 1.0, r_ohm_per_km=0.0,
                       x_ohm_per_km=36.3, c_nf_per_km=0.0, g_us_per_km=0.0)
    return g, load


def required_q(vset):
    return 100.0 * (vset**2 - sqrt(vset**2 - 0.01)) / 0.2


def analytic_voltage(vset, qd):
    qg = min(max(qd + required_q(vset), -20.0), 40.0)
    q = (qg - qd) / 100.0
    w = (1 + 0.4*q + sqrt(1 + 0.8*q - 0.04)) / 2
    return complex(w - 0.2*q, -0.1), qg


class EmptyCondensedHost(unittest.TestCase):
    def assert_analytic(self, report, vset, qd, embedding=None, index=1):
        self.assertTrue(report.converged, report.error)
        expected, qg = analytic_voltage(vset, qd)
        full_v = np.asarray(report.voltage)
        v = full_v[[0, index]]
        self.assertLess(abs(v[0] - 1), 1e-10)
        self.assertLess(abs(v[1] - expected), 1e-9)
        # Independent original line equation, not the solver's mismatch field.
        s = v[1] * np.conj((v[1] - v[0]) / 0.2j)
        self.assertLess(abs(s.real + 0.5), 1e-10)
        observed_q = 100*s.imag + qd
        self.assertLess(abs(observed_q - qg), 1e-7)
        self.assertLess(abs(report.bus_q_gen_mvar[index] - observed_q), 1e-7)
        self.assertGreaterEqual(observed_q, -20.0 - 1e-7)
        self.assertLessEqual(observed_q, 40.0 + 1e-7)
        vm = abs(v[1])
        valid = (abs(vm-vset) < 1e-9
                 or (abs(observed_q-40) < 1e-7 and vm <= vset+1e-9)
                 or (abs(observed_q+20) < 1e-7 and vm >= vset-1e-9))
        self.assertTrue(valid, (vm, vset, observed_q))
        # Explicit high-root qualification; a small mismatch alone is weaker.
        self.assertGreater(2*vm**2 - (1 + 0.4*s.imag), 0)
        if embedding is not None:
            self.assertLess(abs(full_v[2] - full_v[embedding]), 1e-9)
            self.assertLess(abs(full_v[2]*np.conj((full_v[2]-full_v[embedding])/0.3j)), 1e-10)

    def test_six_analytic_states_both_backends_and_initializations(self):
        cases = [(1.02, 50.0), (1.02, 10.0), (0.92, 0.0), (0.92, 20.0),
                 (1.02, 40.0-required_q(1.02)), (0.92, -20.0-required_q(0.92))]
        for backend in ('global', 'schur'):
            for initialization in ('source', 'base-ac'):
                for vset, qd in cases:
                    with self.subTest(backend=backend, initialization=initialization, vset=vset, qd=qd):
                        g, _ = grid(vset, qd)
                        study = g.prepare_qlim(backend=backend, initialization=initialization)
                        self.assert_analytic(study.run(tol=1e-12), vset, qd)

    def test_inert_embeddings_preserve_control_and_equations(self):
        for backend in ('global', 'schur'):
            for embedding in (0, 1):
                for vset, demands in ((1.02, (50., 10., 50., 10.)), (0.92, (0., 20., 0., 20.))):
                    g, load = grid(vset, demands[0], embedding)
                    for qd in demands:
                        with self.subTest(backend=backend, embedding=embedding, vset=vset, qd=qd):
                            load.q_mvar = qd
                            study = g.prepare_qlim(backend=backend, initialization='source')
                            self.assert_analytic(study.run(tol=1e-12), vset, qd, embedding)
                            study.apply()

    def test_bare_network_upper_and_lower_release(self):
        for backend in ('global', 'schur'):
            for vset, demands in ((1.02, (50., 10., 50., 10.)), (0.92, (0., 20., 0., 20.))):
                g, load = grid(vset, demands[0])
                for qd in demands:
                    with self.subTest(backend=backend, vset=vset, qd=qd):
                        load.q_mvar = qd
                        study = g.prepare_qlim(backend=backend, initialization='source')
                        self.assert_analytic(study.run(tol=1e-12), vset, qd)
                        study.apply()

    def test_original_zero_active_partition_keeps_its_error(self):
        g = rustpower.PowerGrid()
        with g.edit() as e:
            slack, _ = e.add_bus(110.0)
            e.add_ext_grid(slack)
        with self.assertRaisesRegex(ValueError, 'empty active set'):
            g.prepare_qlim()

    def test_multiple_pv_leaves_keep_their_nontrivial_controls(self):
        # Two independent analytic branches share an ideal slack. Condensing
        # both also empties the host, but both local control systems matter.
        for backend in ('global', 'schur'):
            g, upper_load = grid(1.02, 50.)
            with g.edit() as e:
                lower, _ = e.add_bus(110.)
                e.add_line(0, lower, 1., r_ohm_per_km=0., x_ohm_per_km=24.2,
                           c_nf_per_km=0., g_us_per_km=0.)
                lower_load = e.add_load(lower, p_mw=100., q_mvar=0.)
                e.add_gen(lower, p_mw=50., vm_pu=.92, q_min=-20., q_max=40.)
            for upper_qd, lower_qd in ((50., 0.), (10., 20.)):
                with self.subTest(backend=backend, upper_qd=upper_qd, lower_qd=lower_qd):
                    upper_load.q_mvar = upper_qd
                    lower_load.q_mvar = lower_qd
                    study = g.prepare_qlim(backend=backend, initialization='source')
                    report = study.run(tol=1e-12)
                    self.assert_analytic(report, 1.02, upper_qd)
                    self.assert_analytic(report, .92, lower_qd, index=2)
                    study.apply()


if __name__ == '__main__':
    unittest.main(verbosity=2)
