# Add any new test files here
# -------------------------------------------------------------------------
# Begin unit test listings
# -------------------------------------------------------------------------

# Direct-mode tests:
su2_cfd_tests = files(['Common/CConfig_tests.cpp',
                       'Common/geometry/primal_grid/CPrimalGrid_tests.cpp',
                       'Common/geometry/dual_grid/CDualGrid_tests.cpp',
                       'Common/geometry/CGeometry_test.cpp',
                       'Common/toolboxes/CQuasiNewtonInvLeastSquares_tests.cpp',
                       'Common/toolboxes/C1DInterpolation_tests.cpp',
                       'Common/vectorization.cpp',
                       'Common/toolboxes/ndflattener_tests.cpp',
                       'Common/containers/CLookupTable_tests.cpp',
                       'SU2_CFD/fluid/CFluidCantera_tests.cpp',
                       'Common/toolboxes/multilayer_perceptron/CLookUp_ANN_tests.cpp',
                       'SU2_CFD/numerics/CNumerics_tests.cpp',
                       'SU2_CFD/fluid/CFluidModel_tests.cpp',
                       'SU2_CFD/output/CNEMOCompOutput_tests.cpp',
                       'SU2_CFD/output/COutput_convergence_tests.cpp',
                       'SU2_CFD/gradients.cpp',
                       'SU2_CFD/periodic_limiters.cpp',
                       'SU2_CFD/solvers/CNEMOEulerSolver_tests.cpp',
                       'SU2_CFD/nemo_viscous_assembly.cpp',
                       'SU2_CFD/windowing.cpp',
                       'Common/toolboxes/random_toolbox_tests.cpp',
                       'Common/linear_algebra/quantization_tests.cpp',
                       'Common/linear_algebra/edge_residual_blocks_tests.cpp'])

if not get_option('enable-singleprec') and not get_option('enable-mixedprec')
  su2_cfd_tests += files('SU2_CFD/fluid/CNEMOWedgeReference_tests.cpp')
endif

if get_option('enable-cuda')
  su2_cfd_tests += files('Common/linear_algebra/cuda_vector_tests.cpp',
                         'SU2_CFD/solvers/cuda_graph_partition_tests.cpp')
  if not get_option('enable-singleprec') and not get_option('enable-mixedprec')
    su2_cfd_tests += files('SU2_CFD/fluid/cuda_nemo_points.cpp', 'SU2_CFD/fluid/cuda_nemo_points.cu')
  endif
endif

# Reverse-mode (algorithmic differentiation) tests:
su2_cfd_tests_ad = files(['Common/simple_ad_test.cpp',
                          'SU2_CFD/solvers/under_relaxation_ad_tests.cpp',
                          'SU2_CFD/fluid/CFluidModel_tests_AD.cpp',
                          'Common/toolboxes/multilayer_perceptron/MLP_Jacobian_tests.cpp'])

# Forward-mode (direct differentiation) tests:
su2_cfd_tests_dd = files(['Common/simple_directdiff_test.cpp',
                          'SU2_CFD/solvers/under_relaxation_ad_tests.cpp'])

# -------------------------------------------------------------------------
# End of unit test listings
# -------------------------------------------------------------------------


if get_option('enable-nemo-gpu-tests') and (not get_option('enable-tests') or not get_option('enable-normal')
    or not get_option('enable-cuda') or get_option('enable-singleprec') or get_option('enable-mixedprec'))
  error('NEMO GPU regressions require enable-tests and a normal FP64 CUDA build')
endif

if get_option('enable-nemo-wedge-tests') and (not get_option('enable-tests') or not get_option('enable-normal')
    or get_option('enable-singleprec') or get_option('enable-mixedprec'))
  error('NEMO wedge regressions require enable-tests and a normal FP64 build')
endif

if get_option('enable-tests')
  if get_option('enable-normal')
    unit_test_files = su2_cfd_tests + files(['test_driver.cpp'])
    dependencies_default = [su2_cfd_dep, common_dep, su2_deps, catch2_dep]
    test_driver = executable(
        'test_driver',
        unit_test_files,
        install : true,
        install_rpath : '$ORIGIN/../lib',
        dependencies : dependencies_default,
        cuda_args: get_option('enable-mpp') ? ['-DSU2_CUDA_MPP'] : [],
        cpp_args: ['-fPIC', default_warning_flags, su2_cpp_args]
    )
    test('Catch2 test driver', test_driver)
    test('NEMO convergence field migration', python,
         args: files('SU2_CFD/output/check_nemo_convergence_migration.py') + [test_driver.full_path()],
         timeout: 300)

    # This executable intentionally has no SU2 or CUDA dependency. Its analytic
    # and refinement checks run even on hosts without NumPy or a GPU.
    wedge_dir = '../TestCases/nemo_wedge/'
    wedge_ref = executable('nemo_wedge_reference', wedge_dir + 'reference/reference.cpp',
                           install: false)
    test('NEMO wedge reference', python,
         args: ['-B', files(wedge_dir + 'reference/verify.py')[0], '--binary', wedge_ref],
         suite: 'nemo-wedge-reference', is_parallel: false, timeout: 180)
    wedge_numpy = run_command(python, '-c', 'import numpy', check: false)
    if wedge_numpy.returncode() == 0
      test('NEMO wedge measurements', python,
           args: ['-B', files(wedge_dir + 'test_wedge_regression.py')[0]],
           suite: 'nemo-wedge-reference', is_parallel: false, timeout: 60)
      if get_option('enable-nemo-gpu-tests')
        nemo_gpu_args = ['-B', files('../TestCases/cuda_nemo_regression.py')[0],
                         '--binary', su2_cfd, '--parity', '--archive-root', meson.project_build_root() / 'meson-logs' / 'nemo-gpu']
        if get_option('enable-mpp')
          nemo_gpu_args += ['--mpp']
        endif
        if not ('-DSU2_NEMO_CUSOLVER' in cuda_flow_args)
          nemo_gpu_args += ['--omit-fgcrodr']
        endif
        test('NEMO resident CPU and GPU', python, args: nemo_gpu_args,
             suite: 'nemo-gpu', is_parallel: false, timeout: 2700,
             env: ['OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1'])
      endif
    elif get_option('enable-nemo-wedge-tests') or get_option('enable-nemo-gpu-tests')
      error('NEMO flow regressions require NumPy for the selected Python interpreter')
    endif

    # Long CFD solves are opt-in. CUDA builds compare both paths, in addition to
    # checking each one against the independent front. Never choose a GPU here.
    if get_option('enable-nemo-wedge-tests')
      wedge_args = ['-B', files(wedge_dir + 'wedge_regression.py')[0],
                    '--reference', wedge_ref, '--cpu', su2_cfd,
                    '--archive-root', meson.project_build_root() / 'meson-logs' / 'nemo-wedge']
      if get_option('enable-cuda')
        wedge_args += ['--gpu', su2_cfd]
      endif
      foreach dim : ['2', '3']
        test('NEMO AIR-5 wedge ' + dim + 'D', python,
             args: wedge_args + ['--dim', dim], suite: 'nemo-wedge',
             env: ['OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1'],
             is_parallel: false, timeout: 7500)
      endforeach
    endif
  endif

  if get_option('enable-autodiff')
    unit_test_files_ad = su2_cfd_tests_ad + files(['test_driver.cpp'])
    test_driver_AD = executable(
        'test_driver_AD',
        unit_test_files_ad,
        install : true,
        install_rpath : '$ORIGIN/../lib',
        dependencies : [su2_cfd_dep_ad, commonAD_dep, su2_deps, codi_dep, catch2_dep],
        cpp_args: ['-fPIC', default_warning_flags, su2_cpp_args, codi_rev_args]
    )
    test('Catch2 test driver (AD)', test_driver_AD)
  endif

  if get_option('enable-directdiff')
    unit_test_files_dd = su2_cfd_tests_dd + files(['test_driver.cpp'])
    test_driver_DD = executable(
        'test_driver_DD',
        unit_test_files_dd,
        install : true,
        install_rpath : '$ORIGIN/../lib',
        dependencies : [su2_cfd_dep_dd, commonDD_dep, su2_deps, codi_dep, catch2_dep],
        cpp_args: ['-fPIC', default_warning_flags, su2_cpp_args, codi_for_args]
    )
    test('Catch2 test driver (DD)', test_driver_DD)
  endif
endif
