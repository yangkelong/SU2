common_include = include_directories('./')
common_src =files(['graph_coloring_structure.cpp',
           'CConfig.cpp',
           'basic_types/ad_structure.cpp',
           'wall_model.cpp',
           '../include/parallelization/mpi_structure.cpp',
           '../include/parallelization/omp_structure.cpp'])

# The CUDA sources are kept in their own list because nvcc only accepts the defines out of
# su2_cpp_args, not the warning and tuning flags meant for the host compiler. They go into
# the primal and the reverse AD libraries with the same defines as the .cpp sources next to
# them, so su2double means the same thing everywhere; codi_host_only.hpp is what keeps
# CoDiPack out of the device pass. Forward AD gets no kernels, see SU2_ENABLE_CUDA_KERNELS.
common_cuda_src = []
common_cuda_cpp_args = []
foreach arg : su2_cpp_args
  if arg.startswith('-D') or arg.startswith('-U')
    common_cuda_cpp_args += arg
  endif
endforeach

# Note that the OpenMP flags do reach nvcc (through omp_dep), so the .cu objects agree
# with the rest of the library about HAVE_OMP. They must still not instantiate anything
# containing OpenMP directives, because nvcc's host pass rewrites some of them; the
# device path is synchronized in the headers (see SU2_DEVICE_REGION in CSysVector.hpp),
# which only the .cpp sources instantiate.

subdir('linear_algebra')
subdir('toolboxes')
subdir('geometry')
subdir('geometry/elements')
subdir('geometry/dual_grid')
subdir('geometry/primal_grid')
subdir('geometry/meshreader')
subdir('containers')
subdir('interface_interpolation')
subdir('fem')
subdir('grid_movement')
subdir('adt')

# cuBQL is a header dependency of the primal FP64 wall query only.
wall_src = []
wall_cpp_args = []
wall_cuda_args = []
cubql_root = get_option('cuda-cubql-root')
if cubql_root != ''
  if not get_option('enable-cuda') or not get_option('enable-normal') or get_option('enable-singleprec') or get_option('enable-mixedprec')
    error('cuda-cubql-root requires a normal double-precision CUDA build')
  endif
  cubql_root = join_paths(meson.project_source_root(), cubql_root)
  foreach header : ['bvh.h', 'builder/cuda.h', 'traversal/shrinkingRadiusQuery.h']
    if not fsmod.is_file(cubql_root / 'cuBQL' / header)
      error('Missing cuBQL header: ' + header + ' under ' + cubql_root)
    endif
  endforeach
  wall_src = files('geometry/wall_host.cpp', 'geometry/wall_query.cu')
  wall_cpp_args = ['-DSU2_CUDA_CUBQL']
  wall_cuda_args = ['-I' + cubql_root, '--extended-lambda']
endif

if get_option('enable-normal')
  common = static_library('SU2Common',
                          common_src, common_cuda_src, wall_src,
                          install : false,
                          dependencies : su2_deps,
                          cpp_args: [default_warning_flags, su2_cpp_args, wall_cpp_args],
                          cuda_args: common_cuda_cpp_args + wall_cuda_args)

  common_dep = declare_dependency(link_with: common,
                                  include_directories : common_include)
endif

if get_option('enable-autodiff')

  # codi_rev_args is only defined for AD builds, and it is all defines, which nvcc accepts.
  common_cuda_rev_args = common_cuda_cpp_args + codi_rev_args

  commonAD = static_library('SU2CommonAD',
                            common_src, common_cuda_src,
                            install : false,
                            dependencies : [su2_deps, codi_dep],
                            cpp_args: [default_warning_flags, su2_cpp_args, codi_rev_args],
                            cuda_args: common_cuda_rev_args)

  commonAD_dep = declare_dependency(link_with: commonAD,
                                    include_directories : common_include)

endif

if get_option('enable-directdiff')

  commonDD = static_library('SU2CommonDD',
                            common_src,
                            install : false,
                            dependencies : [su2_deps, codi_dep],
                            cpp_args: [default_warning_flags, su2_cpp_args, codi_for_args])

  commonDD_dep = declare_dependency(link_with: commonDD,
                                    include_directories : common_include)

endif
