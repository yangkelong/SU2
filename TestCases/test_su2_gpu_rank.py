#!/usr/bin/env python3

import os
import unittest
from unittest import mock

import su2_gpu_rank as launcher


class IdListTests(unittest.TestCase):
    def test_parse_ids(self):
        self.assertEqual(
            launcher.parse_id_list("32,33,34,0", "--cpus"), [32, 33, 34, 0]
        )

    def test_duplicate_ids_are_rejected(self):
        for option, text in (("--cpus", "32,33,32"), ("--gpus", "5,4,5")):
            with self.subTest(option=option), self.assertRaisesRegex(
                launcher.LaunchError, "duplicate IDs: 32|duplicate IDs: 5"
            ):
                launcher.parse_id_list(text, option)

    def test_malformed_and_negative_ids_are_rejected(self):
        for text in ("", "1,,2", "one", "-1"):
            with self.subTest(text=text), self.assertRaises(launcher.LaunchError):
                launcher.parse_id_list(text, "--gpus")


class LocalRankTests(unittest.TestCase):
    def test_every_supported_variable(self):
        for index, name in enumerate(launcher.RANK_VARIABLES):
            with self.subTest(name=name):
                self.assertEqual(launcher.local_rank({name: str(index)}), index)

    def test_local_rank_precedes_global_pmi_rank(self):
        environ = {"PMI_RANK": "7", "SLURM_LOCALID": "3", "PMI_LOCAL_RANK": "2"}
        self.assertEqual(launcher.local_rank(environ), 2)

    def test_missing_and_invalid_rank_are_rejected(self):
        with self.assertRaisesRegex(launcher.LaunchError, "cannot determine local rank"):
            launcher.local_rank({})
        for value in ("bad", "-1"):
            with self.subTest(value=value), self.assertRaises(launcher.LaunchError):
                launcher.local_rank({"PMI_RANK": value})


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.cpus = [32, 33, 34, 0]
        self.gpus = [5, 4, 3, 2]
        self.available = set(self.cpus)

    def test_physical_gpu_and_environment(self):
        original = {"OMP_NUM_THREADS": "16", "KEEP_ME": "yes"}
        cpu, environ = launcher.configuration(
            2, self.cpus, self.gpus, original, self.available
        )
        self.assertEqual(cpu, 34)
        self.assertEqual(environ["CUDA_VISIBLE_DEVICES"], "3")
        self.assertEqual(environ["OMP_NUM_THREADS"], "1")
        self.assertEqual(environ["SU2_CUDA_GPUS"], "1")
        self.assertEqual(environ["KEEP_ME"], "yes")
        self.assertEqual(original, {"OMP_NUM_THREADS": "16", "KEEP_ME": "yes"})

    def test_gpus_are_logical_indices_when_devices_are_visible(self):
        original = {"CUDA_VISIBLE_DEVICES": "5,4,3,2"}
        _, environ = launcher.configuration(
            1, self.cpus, [3, 2, 1, 0], original, self.available
        )
        self.assertEqual(environ["CUDA_VISIBLE_DEVICES"], "3")
        self.assertEqual(original["CUDA_VISIBLE_DEVICES"], "5,4,3,2")

    def test_cuda_aware_uses_a_common_device_map(self):
        for key in ("SU2_CUDA_COMM", "SU2_CUDA_AMGX_COMM"):
            for rank in range(4):
                original = {key: "MPI_DIRECT", "CUDA_VISIBLE_DEVICES": "5,4,3,2"}
                _, env = launcher.configuration(rank, self.cpus, [3, 2, 1, 0], original, self.available)
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2,3,4,5")
                self.assertEqual(env["SU2_CUDA_GPUS"], "1")

    def test_cuda_aware_keeps_scheduler_mask(self):
        original = {"SU2_CUDA_COMM": "MPI_DIRECT", "CUDA_VISIBLE_DEVICES": "5"}
        _, env = launcher.configuration(2, self.cpus, [0], original, self.available)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "5")
        self.assertEqual(env["MPIR_CVAR_CH4_IPC_GPU_P2P_THRESHOLD"], "2147483647")
        self.assertNotIn("MPIR_CVAR_CH4_IPC_GPU_P2P_THRESHOLD", original)

    def test_single_scheduler_assigned_gpu_is_preserved(self):
        original = {"CUDA_VISIBLE_DEVICES": "GPU-rank-3"}
        _, environ = launcher.configuration(
            3, self.cpus, [0], original, self.available
        )
        self.assertEqual(environ["CUDA_VISIBLE_DEVICES"], "GPU-rank-3")

    def test_rank_outside_cpu_and_gpu_lists_is_rejected(self):
        with self.assertRaisesRegex(launcher.LaunchError, "rank 4 has no CPU"):
            launcher.configuration(4, self.cpus, self.gpus, {}, self.available)
        with self.assertRaisesRegex(launcher.LaunchError, "rank 3 has no GPU"):
            launcher.configuration(3, self.cpus, [5, 4, 3], {}, self.available)

    def test_logical_gpu_outside_visible_list_is_rejected(self):
        with self.assertRaisesRegex(launcher.LaunchError, "logical GPU 2.*only 2 entries"):
            launcher.configuration(
                0, self.cpus, [2], {"CUDA_VISIBLE_DEVICES": "5,4"}, self.available
            )

    def test_cpu_outside_affinity_mask_is_rejected(self):
        with self.assertRaisesRegex(launcher.LaunchError, "CPU 34 outside.*affinity mask"):
            launcher.configuration(2, self.cpus, self.gpus, {}, {32, 33, 0})

    def test_invalid_existing_device_list_is_rejected(self):
        for value in ("", "5,,4", "5,5"):
            with self.subTest(value=value), self.assertRaises(launcher.LaunchError):
                launcher.configuration(
                    0, self.cpus, self.gpus, {"CUDA_VISIBLE_DEVICES": value}, self.available
                )


class MainTests(unittest.TestCase):
    @mock.patch("su2_gpu_rank.os.execvpe")
    @mock.patch("su2_gpu_rank.os.sched_setaffinity")
    @mock.patch("su2_gpu_rank.os.sched_getaffinity", return_value={0, 32, 33, 34})
    def test_main_pins_and_replaces_process(
        self, get_affinity, set_affinity, execvpe
    ):
        rank_environ = {"MPI_LOCALRANKID": "1", "OMP_NUM_THREADS": "8"}
        with mock.patch.dict(os.environ, rank_environ, clear=True):
            result = launcher.main(
                [
                    "--cpus",
                    "32,33,34,0",
                    "--gpus",
                    "5,4,3,2",
                    "--",
                    "SU2_CFD",
                    "-t",
                    "1",
                    "run.cfg",
                ]
            )
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "8")
        self.assertEqual(result, 0)
        get_affinity.assert_called_once_with(0)
        set_affinity.assert_called_once_with(0, {33})
        command, argv, environ = execvpe.call_args.args
        self.assertEqual(command, "SU2_CFD")
        self.assertEqual(argv, ["SU2_CFD", "-t", "1", "run.cfg"])
        self.assertEqual(environ["CUDA_VISIBLE_DEVICES"], "4")
        self.assertEqual(environ["OMP_NUM_THREADS"], "1")
        self.assertEqual(environ["SU2_CUDA_GPUS"], "1")


if __name__ == "__main__":
    unittest.main()
