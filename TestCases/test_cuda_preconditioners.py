#!/usr/bin/env python3
"""Host-only regression of the CUDA preconditioner benchmark's launch and history checks."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cuda_preconditioners as bench


HEADER = 'Inner_Iter,FlowIterTime(s),rms[Rho],CL,CD,Linear_Solver_Iterations,LinSolRes'
FLOW = '0,0.1,-2,0.5,0.03,4,-5'
TURB = ',LinSolIterTurb,LinSolResTurb'


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        env = patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': 'GPU-A,GPU-B'}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def args(self, *args):
        return bench.parse_args(['unused', str(self.path), '--steps', '1', '--counts', '1', *args])

    def test_device_mask(self):
        self.assertEqual(bench.select_devices(['1', '0'], 2, os.environ), ['GPU-B', 'GPU-A'])
        self.assertEqual(bench.select_devices(['1'], 1, {'CUDA_VISIBLE_DEVICES': '5,4'}), ['4'])
        self.assertEqual(bench.select_devices(['5'], 1, {}), ['5'])
        for mask in ('', '-1', '0,-1,2', '0,0'):
            with self.assertRaises(ValueError):
                bench.select_devices(None, 1, {'CUDA_VISIBLE_DEVICES': mask})
        with self.assertRaises(ValueError):
            bench.select_devices(['2'], 1, os.environ)
        with self.assertRaises(ValueError):
            bench.select_devices(['1', '1'], 2, os.environ)

    def test_preflight(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args('--counts', '1', '4')
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args('--local', '--counts', '2', '--methods', 'amg')
        jobs = list(bench.combinations(self.args('--local', '--counts', '1', '2')))
        self.assertNotIn(('amg', 2), jobs)
        self.assertIn(('amg', 1), jobs)
        self.assertIn(('level', 2), jobs)

    def test_amgx_overrides(self):
        os.environ.update(SU2_CUDA_AMGX_PROFILE='COMPACT', SU2_CUDA_AMGX_COMM='MPI',
                          SU2_CUDA_AMGX_SELECTOR='SIZE_4')
        args = self.args()
        self.assertEqual((args.amgx_profile, args.amgx_comm, args.amgx_selector), ('COMPACT', 'MPI', 'SIZE_4'))
        self.assertEqual(self.args('--amgx-selector', 'SIZE_2').amgx_selector, 'SIZE_2')

    def simulate(self, args, method, n, markers, history):
        def fake(cmd, env, cwd, stdout, **kwargs):
            print('CUDA true linear residual check enabled', markers, file=stdout)
            (cwd / 'history.csv').write_text(history)
            return 0

        with patch.object(bench.subprocess, 'call', fake), contextlib.redirect_stdout(io.StringIO()):
            bench.run(args, 'sst', 'mini', method, n)
        return json.loads(next(self.path.rglob('command.json')).read_text())

    def test_local_metadata(self):
        args = self.args('--local', '--counts', '2', '--cpus', '0')
        meta = self.simulate(args, 'level', 2,
                             'CUDA resident RANS-SST (3D, 2431 points, implicit RESTARTED_FGMRES/LU-SGS(LEVEL))'
                             '\nCUDA partitions: 2', HEADER + TURB + '\n' + FLOW + ',2,-5')
        self.assertEqual((meta['ranks'], meta['gpus']), (1, 2))
        self.assertEqual(meta['env']['CUDA_VISIBLE_DEVICES'], 'GPU-A,GPU-B')

    def test_one_uuid_preserved(self):
        os.environ.update(CUDA_VISIBLE_DEVICES='GPU-B', CUDA_DEVICE_ORDER='FASTEST_FIRST')
        meta = self.simulate(self.args(), 'jacobi', 1,
                             'CUDA resident RANS-SST (3D, 2431 points, implicit RESTARTED_FGMRES/Jacobi)',
                             HEADER + TURB + '\n' + FLOW + ',2,-5')
        self.assertEqual(meta['env']['CUDA_VISIBLE_DEVICES'], 'GPU-B')
        self.assertEqual(meta['env']['CUDA_DEVICE_ORDER'], 'FASTEST_FIRST')

    def test_wrong_communicator(self):
        args = self.args('--counts', '2', '--amgx-comm', 'MPI')
        with self.assertRaisesRegex(RuntimeError, 'communicator MPI '):
            self.simulate(args, 'amg', 2, 'CUDA AmgX communicator MPI_DIRECT', '')

    def test_model_checked(self):
        with self.assertRaisesRegex(RuntimeError, 'RANS-SST'):
            self.simulate(self.args(), 'jacobi', 1, 'CUDA resident Euler (3D, 2431 points)', '')

    def test_history(self):
        path = self.path / 'history.csv'
        path.write_text(HEADER + '\n' + FLOW)
        self.assertEqual(len(bench.read_history(path, 'euler')), 1)
        for model in ('sa', 'sst'):
            with self.assertRaisesRegex(ValueError, 'LinSolIterTurb'):
                bench.read_history(path, model)
        path.write_text(HEADER + TURB + '\n' + FLOW.replace('-5', '-inf') + ',2,-inf')
        data = bench.metrics(bench.read_history(path, 'sst'), 1e-3, .4)
        self.assertEqual((data['max_res'], data['max_res_turb']), (0., 0.))
        for row in (FLOW.replace('-5', 'inf'), FLOW.replace('-5', 'nan'), FLOW.replace('-2', '-inf')):
            path.write_text(HEADER + '\n' + row)
            with self.assertRaises(ValueError):
                bench.read_history(path, 'euler')


if __name__ == '__main__':
    unittest.main()
