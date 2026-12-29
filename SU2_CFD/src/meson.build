su2_cfd_include = include_directories('./')
su2_cfd_src = files(['definition_structure.cpp',
                     'python_wrapper_structure.cpp',
                     'CMarkerProfileReaderFVM.cpp'])

su2_cfd_src += files(['fluid/CFluidModel.cpp',
                      'fluid/CIdealGas.cpp',
                      'fluid/CFluidScalar.cpp',
                      'fluid/CFluidFlamelet.cpp',
                      'fluid/CPengRobinson.cpp',
                      'fluid/CVanDerWaalsGas.cpp',
                      'fluid/CCoolProp.cpp',
                      'fluid/CNEMOGas.cpp',
                      'fluid/CMutationTCLib.cpp',
                      'fluid/CSU2TCLib.cpp',
                      'fluid/CDataDrivenFluid.cpp',
                      'fluid/CFluidCantera.cpp'])

su2_cfd_src += files(['output/COutputFactory.cpp',
                      'output/CAdjElasticityOutput.cpp',
                      'output/CAdjFlowOutput.cpp',
                      'output/CAdjFlowCompOutput.cpp',
                      'output/CAdjFlowIncOutput.cpp',
                      'output/CAdjHeatOutput.cpp',
                      'output/CBaselineOutput.cpp',
                      'output/CMultizoneOutput.cpp',
                      'output/CElasticityOutput.cpp',
                      'output/CFlowCompOutput.cpp',
                      'output/CFlowCompFEMOutput.cpp',
                      'output/CFVMOutput.cpp',
                      'output/CFlowOutput.cpp',
                      'output/CFlowIncOutput.cpp',
                      'output/CHeatOutput.cpp',
                      'output/CMeshOutput.cpp',
                      'output/CNEMOCompOutput.cpp',
                      'output/CTurboOutput.cpp' ,
                      'output/COutput.cpp',
                      'output/filewriter/CParallelDataSorter.cpp',
                      'output/filewriter/CFVMDataSorter.cpp',
                      'output/filewriter/CFEMDataSorter.cpp',
                      'output/filewriter/CSurfaceFEMDataSorter.cpp',
                      'output/filewriter/CSurfaceFVMDataSorter.cpp',
                      'output/filewriter/CParallelFileWriter.cpp',
                      'output/filewriter/CParaviewFileWriter.cpp',
                      'output/filewriter/CParaviewBinaryFileWriter.cpp',
                      'output/filewriter/CTecplotFileWriter.cpp',
                      'output/filewriter/CTecplotBinaryFileWriter.cpp',
                      'output/filewriter/CCSVFileWriter.cpp',
                      'output/filewriter/CSTLFileWriter.cpp',
                      'output/filewriter/CSU2FileWriter.cpp',
                      'output/filewriter/CSU2BinaryFileWriter.cpp',
                      'output/filewriter/CParaviewXMLFileWriter.cpp',
                      'output/filewriter/CParaviewVTMFileWriter.cpp',
                      'output/filewriter/CSU2MeshFileWriter.cpp',
                      'output/filewriter/CSU2MeshBinaryFileWriter.cpp',
                      'output/filewriter/CCGNSFileWriter.cpp',
                      'output/tools/CWindowingTools.cpp'])

su2_cfd_src += files(['variables/CIncNSVariable.cpp',
                      'variables/CTransLMVariable.cpp',
                      'variables/CAdjEulerVariable.cpp',
                      'variables/CHeatVariable.cpp',
                      'variables/CTurbVariable.cpp',
                      'variables/CScalarVariable.cpp',
                      'variables/CSpeciesVariable.cpp',
                      'variables/CSpeciesFlameletVariable.cpp',
                      'variables/CAdjNSVariable.cpp',
                      'variables/CBaselineVariable.cpp',
                      'variables/CDiscAdjFEABoundVariable.cpp',
                      'variables/CDiscAdjMeshBoundVariable.cpp',
                      'variables/CFEABoundVariable.cpp',
                      'variables/CDiscAdjVariable.cpp',
                      'variables/CTurbSAVariable.cpp',
                      'variables/CFEAVariable.cpp',
                      'variables/CMeshVariable.cpp',
                      'variables/CMeshBoundVariable.cpp',
                      'variables/CMeshElement.cpp',
                      'variables/CRadVariable.cpp',
                      'variables/CRadP1Variable.cpp',
                      'variables/CTurbSSTVariable.cpp',
                      'variables/CVariable.cpp',
                      'variables/CNSVariable.cpp',
                      'variables/CAdjTurbVariable.cpp',
                      'variables/CFlowVariable.cpp',
                      'variables/CIncEulerVariable.cpp',
                      'variables/CPoissonVariable.cpp',
                      'variables/CEulerVariable.cpp',
                      'variables/CNEMOEulerVariable.cpp',
                      'variables/CNEMONSVariable.cpp',
                      'variables/CSobolevSmoothingVariable.cpp'])

su2_cfd_src += files(['solvers/CSolverFactory.cpp',
                      'solvers/CAdjEulerSolver.cpp',
                      'solvers/CAdjNSSolver.cpp',
                      'solvers/CAdjTurbSolver.cpp',
                      'solvers/CBaselineSolver.cpp',
                      'solvers/CBaselineSolver_FEM.cpp',
                      'solvers/CDiscAdjFEASolver.cpp',
                      'solvers/CDiscAdjMeshSolver.cpp',
                      'solvers/CRadSolver.cpp',
                      'solvers/CRadP1Solver.cpp',
                      'solvers/CDiscAdjSolver.cpp',
                      'solvers/CEulerSolver.cpp',
                      'solvers/CFEASolver.cpp',
                      'solvers/CFEM_DG_EulerSolver.cpp',
                      'solvers/CFEM_DG_NSSolver.cpp',
                      'solvers/CHeatSolver.cpp',
                      'solvers/CIncEulerSolver.cpp',
                      'solvers/CIncNSSolver.cpp',
                      'solvers/CPoissonSolver.cpp',
                      'solvers/CMeshSolver.cpp',
                      'solvers/CNEMOEulerSolver.cpp',
                      'solvers/CNEMONSSolver.cpp',
                      'solvers/CNSSolver.cpp',
                      'solvers/CSolver.cpp',
                      'solvers/CStaticOverset.cpp',
                      'solvers/COversetSurface.cpp',
                      'output/filewriter/COversetTecplot.cpp',
                      'solvers/CStaticOversetAssembly.cpp',
                      'solvers/CTemplateSolver.cpp',
                      'solvers/CSpeciesSolver.cpp',
                      'solvers/CSpeciesFlameletSolver.cpp',
                      'solvers/CTransLMSolver.cpp',
                      'solvers/CTurbSolver.cpp',
                      'solvers/CTurbSASolver.cpp',
                      'solvers/CTurbSSTSolver.cpp',
                      'solvers/CFEASolverBase.cpp',
                      'solvers/CGradientSmoothingSolver.cpp'])

su2_cfd_src += files(['numerics/CNumerics.cpp',
                      'numerics/template.cpp',
                      'numerics/radiation.cpp',
                      'numerics/flow/convection/roe.cpp',
                      'numerics/flow/convection/fds.cpp',
                      'numerics/flow/convection/fvs.cpp',
                      'numerics/flow/convection/hllc.cpp',
                      'numerics/flow/convection/ausm_slau.cpp',
                      'numerics/flow/convection/centered.cpp',
                      'numerics/flow/convection/pressure_based.cpp',
                      'numerics/flow/flow_diffusion.cpp',
                      'numerics/flow/flow_sources.cpp',
                      'numerics/NEMO/CNEMONumerics.cpp',
                      'numerics/NEMO/convection/lax.cpp',
                      'numerics/NEMO/convection/roe.cpp',
                      'numerics/NEMO/convection/ausm_slau.cpp',
                      'numerics/NEMO/convection/msw.cpp',
                      'numerics/NEMO/NEMO_diffusion.cpp',
                      'numerics/NEMO/NEMO_sources.cpp',
                      'numerics/continuous_adjoint/adj_convection.cpp',
                      'numerics/continuous_adjoint/adj_diffusion.cpp',
                      'numerics/continuous_adjoint/adj_sources.cpp',
                      'numerics/scalar/scalar_sources.cpp',
                      'numerics/species/species_sources.cpp',
                      'numerics/elasticity/CFEAElasticity.cpp',
                      'numerics/elasticity/CFEALinearElasticity.cpp',
                      'numerics/elasticity/CFEANonlinearElasticity.cpp',
                      'numerics/elasticity/nonlinear_models.cpp',
                      'numerics/CGradSmoothing.cpp'])

su2_cfd_src += files(['../include/numerics_simd/CNumericsSIMD.cpp'])

su2_cfd_src += files(['interfaces/CInterface.cpp',
                      'interfaces/cfd/CConservativeVarsInterface.cpp',
                      'interfaces/cfd/CMixingPlaneInterface.cpp',
                      'interfaces/cfd/CSlidingInterface.cpp',
                      'interfaces/cht/CConjugateHeatInterface.cpp',
                      'interfaces/fsi/CDisplacementsInterface.cpp',
                      'interfaces/fsi/CFlowTractionInterface.cpp',
                      'interfaces/fsi/CDiscAdjFlowTractionInterface.cpp'])

su2_cfd_src += files(['drivers/CDriver.cpp',
                      'drivers/CMultizoneDriver.cpp',
                      'drivers/CSinglezoneDriver.cpp',
                      'drivers/CDiscAdjMultizoneDriver.cpp',
                      'drivers/CDiscAdjSinglezoneDriver.cpp',
                      'drivers/CDummyDriver.cpp',
                      'drivers/CDriverBase.cpp'])

su2_cfd_src += files(['integration/CIntegration.cpp',
                      'integration/CIntegrationFactory.cpp',
                      'integration/CSingleGridIntegration.cpp',
                      'integration/CMultiGridIntegration.cpp',
                      'integration/CNewtonIntegration.cpp',
                      'integration/CStructuralIntegration.cpp',
                      'integration/CFEM_DG_Integration.cpp'])

su2_cfd_src += files(['iteration/CIteration.cpp',
                      'iteration/CIterationFactory.cpp',
                      'iteration/CAdjFluidIteration.cpp',
                      'iteration/CDiscAdjFluidIteration.cpp',
                      'iteration/CDiscAdjHeatIteration.cpp',
                      'iteration/CDiscAdjFEAIteration.cpp',
                      'iteration/CFEAIteration.cpp',
                      'iteration/CFEMFluidIteration.cpp',
                      'iteration/CFluidIteration.cpp',
                      'iteration/CPBFluidIteration.cpp',
                      'iteration/CHeatIteration.cpp',
                      'iteration/CTurboIteration.cpp'])

su2_cfd_src += files(['limiters/CLimiterDetails.cpp'])

profiling_args = []
if get_option('enable-gprof')
  profiling_args = ['-pg','-no-pie']
endif


if get_option('enable-normal')
  dependencies_default = [su2_deps, common_dep]
  cfd_install_rpath = '$ORIGIN/../lib'
  # Rank zero uses the serial TecIO 142 interface, even in an MPI run.
  tecio_root = get_option('overset-tecio-root')
  if tecio_root != ''
    assert(fsmod.is_absolute(tecio_root) and fsmod.is_file(tecio_root / 'include/TECIO.h'),
           'Set -Doverset-tecio-root to the absolute Tecplot SDK directory containing include/TECIO.h')
    tecio_libdir = ''
    foreach sub : ['bin', 'lib', 'lib64']
      if fsmod.is_file(tecio_root / sub / 'libtecio.so')
        tecio_libdir = tecio_root / sub
        break
      endif
    endforeach
    assert(tecio_libdir != '', 'Cannot find libtecio.so under ' + tecio_root)
    tecio_cpp = meson.get_compiler('cpp')
    overset_tecio = declare_dependency(
      dependencies: tecio_cpp.find_library('tecio', dirs: tecio_libdir, static: false),
      include_directories: include_directories(tecio_root / 'include'),
      compile_args: ['-DHAVE_OVERSET_TECIO'])
    assert(tecio_cpp.links('#include <TECIO.h>\nint main() { return TECEND142(); }',
                           dependencies: overset_tecio, name: 'TecIO 142 shared library'),
           'Cannot compile and link against the requested TecIO SDK')
    dependencies_default += overset_tecio
    cfd_install_rpath += ':' + tecio_libdir
  endif
  if get_option('enable-cantera')
    dependencies_default += cantera_dep
  endif
  cuda_flow_src = []
  cuda_flow_args = []
  cuda_flow_deps = []
  amgx_root = get_option('cuda-amgx-root')
  if amgx_root != ''
    if not mpi or not get_option('enable-cuda') or get_option('enable-singleprec') or get_option('enable-mixedprec')
      error('cuda-amgx-root requires MPI and double-precision CUDA flow')
    endif
    cuda_flow_args += ['-I' + amgx_root / 'include', '-DSU2_CUDA_AMGX']
    cuda_flow_deps += [meson.get_compiler('cpp').find_library('amgxsh', dirs : [amgx_root / 'lib', amgx_root / 'lib64'])]
  endif
  nccl_root = get_option('cuda-nccl-root')
  if nccl_root != ''
    if not mpi or not get_option('enable-cuda') or get_option('enable-singleprec') or get_option('enable-mixedprec')
      error('cuda-nccl-root requires MPI and double-precision CUDA flow')
    endif
    cuda_flow_args += ['-I' + nccl_root / 'include', '-DSU2_CUDA_NCCL']
    cuda_flow_deps += [meson.get_compiler('cpp').find_library('nccl', dirs : [nccl_root / 'lib', nccl_root / 'lib64'])]
  endif
  if get_option('enable-cuda') and not get_option('enable-singleprec') and not get_option('enable-mixedprec')
    if mpi
      cuda_flow_args += ['-DSU2_CUDA_MPI', '-DMPICH_SKIP_MPICXX', '-DOMPI_SKIP_MPICXX']
      # device_mesh.cu accesses CGeometry directly. MPI/ParMETIS add members
      # to that class even in a one-rank run, so its layout must match C++.
      cuda_flow_args += ['-DHAVE_MPI', '-DHAVE_METIS', '-DHAVE_PARMETIS']
    endif
    cuda_flow_src = files(
      'solvers/CEulerGPU.cpp', 'solvers/CEulerGPU.cu',
      'drivers/device_mesh.cu',
      'drivers/mesh_points.cpp', 'drivers/mesh_points.cu',
      'drivers/mesh_faces.cpp', 'drivers/mesh_faces.cu',
      'drivers/mesh_volume.cpp', 'drivers/mesh_volume.cu',
    )
  endif
  su2_cfd_lib = static_library('SU2core',
                               su2_cfd_src, cuda_flow_src,
                               cuda_args: cuda_flow_args,
                               install : false,
		               dependencies : dependencies_default,
		               cpp_args:  [default_warning_flags, su2_cpp_args])
  su2_cfd_dep = declare_dependency(link_with: su2_cfd_lib,
                                   dependencies: cuda_flow_deps + (get_option('enable-cantera') ? [cantera_dep] : []),
                                   include_directories: su2_cfd_include)
  su2_cfd = executable('SU2_CFD',
                       'SU2_CFD.cpp',
                       install : true,
                       install_rpath : cfd_install_rpath,
                       dependencies : [su2_cfd_dep, su2_deps, common_dep],
                       cpp_args:  ['-fPIC'] + [default_warning_flags, su2_cpp_args] + profiling_args,
                       link_args: profiling_args)
endif

# Cantera works on plain doubles and is not differentiated, so the AD/DD builds compile without it.
cantera_off_args = ['-UHAVE_CANTERA']

if get_option('enable-autodiff')
  su2_cfd_lib_ad = static_library('SU2core_AD',
                               su2_cfd_src,
                               install : false,
		               dependencies : [su2_deps, codi_dep, commonAD_dep],
                               cpp_args: [default_warning_flags, su2_cpp_args, codi_rev_args, cantera_off_args])
  su2_cfd_dep_ad = declare_dependency(link_with: su2_cfd_lib_ad,
                                   include_directories: su2_cfd_include)
  su2_cfd_ad = executable('SU2_CFD_AD',
                          'SU2_CFD.cpp',
                          install : true,
                          install_rpath : '$ORIGIN/../lib',
                          dependencies : [su2_cfd_dep_ad, su2_deps, codi_dep, commonAD_dep],
                          cpp_args: ['-fPIC'] + [default_warning_flags, su2_cpp_args, codi_rev_args, cantera_off_args] + profiling_args,
                          link_args: profiling_args)
endif

if get_option('enable-directdiff')
  su2_cfd_lib_dd = static_library('SU2core_DIRECTDIFF',
                               su2_cfd_src,
                               install : false,
		               dependencies : [su2_deps, codi_dep, commonDD_dep],
                               cpp_args: [default_warning_flags, su2_cpp_args, codi_for_args, cantera_off_args])
  su2_cfd_dep_dd = declare_dependency(link_with: su2_cfd_lib_dd,
                                   include_directories: su2_cfd_include)
  su2_cfd_dd = executable('SU2_CFD_DIRECTDIFF',
                          'SU2_CFD.cpp',
                          install : true,
                          install_rpath : '$ORIGIN/../lib',
                          dependencies : [su2_cfd_dep_dd, su2_deps, codi_dep, commonDD_dep],
                          cpp_args: ['-fPIC'] + [default_warning_flags, su2_cpp_args, codi_for_args, cantera_off_args] + profiling_args,
                          link_args: profiling_args)
endif

