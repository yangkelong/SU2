#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Small positive and negative controls. No SU2 process or GPU required."""
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np

from wedge_regression import check_archive, gpu_target, paired, same_inputs
from cuda_nemo_grid import RefinedWedge
from wedge_metrics import behind, compare, equal_area, jump, measure, position
from reference.verify import STATIONS, angles, classical, frozen_check


class TestFront(unittest.TestCase):
    def test_angles(self):
        y = [0.4*(x-12) for x in STATIONS]
        for beta in angles(y):
            self.assertAlmostEqual(beta, math.degrees(math.atan(.4)), places=11)
        curved = [v+.001*(x-42)**2 for x, v in zip(STATIONS, y)]
        fit, local = angles(curved)
        self.assertNotAlmostEqual(fit, local, places=4)
        self.assertAlmostEqual(local, math.degrees(math.atan(.4)), places=11)
        with self.assertRaises(ValueError):
            angles(y[:-1])

    def test_jump_and_frozen_guard(self):
        beta, y, p = classical()
        rho = np.array([.77, .23, 0., 0., 0.])
        self.assertAlmostEqual(jump(20000., 4*math.sqrt(1.4*20000.), 0, rho, beta), p, places=8)
        frozen = {42: dict(p=p, p_wall=p, beta=beta, y=y)}
        frozen_check(frozen)
        frozen[42]["p"] *= 1.001
        with self.assertRaisesRegex(ValueError, "theta-beta-M"):
            frozen_check(frozen)

    def test_step_and_extrapolation(self):
        y = np.arange(30)*.25
        ys = .25*14.5
        p = np.where(y < ys, 50000., 20000.)
        self.assertAlmostEqual(position(y, p), ys)
        self.assertAlmostEqual(equal_area(y, p, p/10), ys)
        p[:14] += (ys-y[:14])*1000.
        p[13] = 72000.  # a peak inside the discarded shock stencil
        self.assertAlmostEqual(behind(y, p, ys), 50000., places=7)
        with self.assertRaises(ValueError):
            behind(y, p, y[3])

    def test_no_silent_choice_of_crossing(self):
        for p in ([4, 4, 4, 4], [4, 2, 4, 2], [2, 2, 4, 4], [4, np.nan, 2, 2]):
            with self.assertRaises(ValueError):
                position(np.arange(4), np.array(p)*1.e4)

    def test_bad_observables_cannot_cancel(self):
        ref = dict(x_mm=STATIONS, y_mm=[.4*(x-12) for x in STATIONS], y42_mm=12.,
                   beta_fit_deg=21., beta_local_deg=20., p1_Pa=20000., p2_Pa=46000.,
                   p8_Pa=47000., wall_Pa=47500., Tv8_K=2700., Y_O8=.00005)
        baseline = dict(ref, spacing_mm=[.5]*len(STATIONS), jump_Pa=ref["p2_Pa"])
        self.assertTrue(all(q["passed"] for q in compare(baseline, ref, 120).values()))
        for name, delta in (("beta_fit_deg", .24), ("beta_local_deg", -.17), ("y42_mm", -.21),
                            ("p2_Pa", 461.), ("jump_Pa", -700.), ("Y_O8", -ref["Y_O8"])):
            with self.subTest(name=name):
                bad = dict(baseline)
                bad[name] += delta
                self.assertFalse(compare(bad, ref, 120)[name]["passed"])
        bad = dict(baseline, y_mm=list(baseline["y_mm"]))
        bad["y_mm"][-1] += .3
        self.assertFalse(compare(bad, ref, 120)["max_error_cells"]["passed"])

    def test_common_pressure_bias(self):
        # A frozen step is enough to test the complete pressure measurement pipeline.
        # Applying the same bias to both fields defeats pairwise comparisons.
        beta, y42, p2 = classical()
        case = RefinedWedge(2, 120, "cpu")
        x, y = case.xy.T*1000
        post = y < (x-12)*y42/30
        field = np.ones((len(x), 23))
        field[:, :5] = [.77, .23, 0., 0., 0.]
        field[:, 11] = np.where(post, p2, 20000.)
        field[:, 14:16] = [4*math.sqrt(1.4*20000.), 0.]
        truth = dict(x_mm=STATIONS, y_mm=[(s-12)*y42/30 for s in STATIONS], y42_mm=y42,
                     beta_fit_deg=beta, beta_local_deg=beta, p1_Pa=20000., p2_Pa=p2,
                     wall_Pa=p2, p8_Pa=p2, Tv8_K=1., Y_O8=1.)
        self.assertAlmostEqual(measure(case, field)["p2_Pa"], p2, places=7)
        field[post, 11] *= 1.04
        self.assertTrue(all(error == 0 for error, _ in paired(field, field.copy()).values()))
        bad = compare(measure(case, field), truth, case.nx)["p2_Pa"]
        self.assertFalse(bad["passed"])
        self.assertAlmostEqual(bad["error"], .04, places=12)

    def test_pair_and_identity(self):
        a = np.ones((5, 23))
        b = a.copy()
        b[3, 11] += .001
        self.assertGreater(*paired(a, b)["pressure_rel"])
        with tempfile.TemporaryDirectory() as tmp:
            cpu, gpu = Path(tmp)/"cpu", Path(tmp)/"gpu"
            for folder in (cpu, gpu):
                folder.mkdir()
                (folder/"mesh.su2").write_text("mesh")
            (cpu/"run.cfg").write_text("ITER= 880\n")
            (gpu/"run.cfg").write_text("ITER= 880\nENABLE_CUDA= YES\nCUDA_FLOW= YES\n")
            same_inputs(cpu, gpu)
            (gpu/"run.cfg").write_text("ITER= 879\nENABLE_CUDA= YES\nCUDA_FLOW= YES\n")
            with self.assertRaises(ValueError):
                same_inputs(cpu, gpu)

    def test_archived_input_must_match(self):
        case = RefinedWedge(2, 120, "gpu")
        case.output_every = case.steps
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)/"gpu"
            case.write(folder, case.steps, True)
            check_archive(case, folder)
            cfg = folder/"run.cfg"
            cfg.write_text(cfg.read_text().replace("CFL_NUMBER= 2.0", "CFL_NUMBER= 3.0"))
            with self.assertRaisesRegex(ValueError, "run.cfg"):
                check_archive(case, folder)

    def test_regularized_and_legacy_inputs_are_distinct(self):
        for lane in ("cpu", "gpu"):
            current = RefinedWedge(2, 120, lane, regularize_limiter=True)
            legacy = RefinedWedge(2, 120, lane)
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp) / lane
                current.write(folder, current.steps, lane == "gpu")
                check_archive(current, folder)
                with self.assertRaisesRegex(ValueError, "run.cfg"):
                    check_archive(legacy, folder)

    def test_gpu_must_be_explicit(self):
        uid = "GPU-1234abcd-1234-4321-aaaa-0123456789ab"
        self.assertEqual(gpu_target(uid, "00000000:AB:00.0"), (uid, "0000:ab:00.0"))
        for value, pci in [("0", "0000:01:00.0"), (uid, None), (uid+","+uid, "0000:01:00.0")]:
            with self.assertRaises(ValueError):
                gpu_target(value, pci)


if __name__ == "__main__":
    unittest.main()
