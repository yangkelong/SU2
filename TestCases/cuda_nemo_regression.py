#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Differential tests of the resident, direct NEMO solver. No downloaded mesh is required.

Supply one full GPU UUID and PCI address per rank. The CPU lane explicitly
hides all devices. Only solver-iteration time contributes to the timing column.
"""
import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from cuda_nemo_air5 import Case, check, conserved, geometry


@dataclass(frozen=True)
class Run:
    name: str
    dim: int
    options: dict
    tol: float = 1.e-9
    reject: str = ""


def unsteady_combinations(by_name):
    """Exercise interactions of BDF history, multigrid, wall and time integration choices."""
    cases = []

    def keys(src, *prefix):
        return {k: v for k, v in by_name[src].options.items() if k.startswith(prefix)}

    def add(name, src, *extra, dim=2, **options):
        current = by_name[src].options.copy()
        for more in extra:
            current.update(more)
        current.update(options)
        current.update(TIME_ITER=5, OUTPUT_FILES="(PARAVIEW)")
        if dim == 3 and "MARKER_PERIODIC" not in current:
            current["MARKER_SYM"] = "(front,back)"
        cases.append(Run("time_" + name, dim, current))

    mg = keys("multigrid", "MG")
    second = keys("second_order", "SLOPE", "NEMO_MUSCL", "NUM_METHOD", "MUSCL")
    heat = keys("heat_flux", "MARKER_ISOTHERMAL", "MARKER_HEATFLUX")
    slip = keys("maxwell", "MARKER_ISOTHERMAL", "MARKER_SMOLUCH")
    for name in ("euler", "ns"):
        dual = "restart_" + name + "_dual2"
        direct = "restart_" + name + "_direct"
        add("rk4_" + name, dual, TIME_DISCRE_FLOW="CLASSICAL_RK4_EXPLICIT")
        add("rk_" + name, dual, TIME_DISCRE_FLOW="RUNGE-KUTTA_EXPLICIT")
        add("ex_" + name, dual, TIME_DISCRE_FLOW="EULER_EXPLICIT")
        add("implicit_3d_" + name, dual, dim=3, LINEAR_SOLVER_PREC="LU_SGS")
        add("muscl_" + name, dual, second)
        add("adapt_" + name, dual, keys("adaptive", "CFL_ADAPT"))
        add("dyncfl_" + name, dual, TIME_STEP=0, UNST_CFL_NUMBER=.01)
        add("mg_muscl_" + name, dual, mg, second)
        add("mg_dual1_" + name, dual, mg, TIME_MARCHING="DUAL_TIME_STEPPING-1ST_ORDER")
        add("mg2_" + name, dual, mg, MGLEVEL=2, MG_PRE_SMOOTH="(1,2,1)", MG_POST_SMOOTH="(0,1,0)",
            MG_CORRECTION_SMOOTH="(1,1,0)", MG_MIN_MESHSIZE=50)
        add("mg_dyncfl_" + name, dual, mg, TIME_STEP=0, UNST_CFL_NUMBER=.01)
        add("periodic_" + name, dual, keys("periodic_lax", "MARKER_PERIODIC"), dim=3)
        add("msw_" + name, dual, CONV_NUM_METHOD_FLOW="MSW")
        add("phys_impl_" + name, direct, keys("dual_time", "TIME_DISCRE", "LINEAR"))
        add("phys_mg_" + name, direct, mg)
    add("heat", "restart_ns_dual2", heat)
    add("slip", "restart_ns_dual2", slip)
    add("catalytic", "restart_ns_dual2", keys("supercatalytic", "CATALYTIC", "SUPERCAT"))
    add("heat_mg", "restart_ns_dual2", heat, mg)
    add("slip_mg", "restart_ns_dual2", slip, mg)
    add("axis", "restart_euler_dual2", AXISYMMETRIC="YES")
    add("axis_visc", "restart_ns_dual2", heat, AXISYMMETRIC="YES")
    add("ax_mg", "restart_ns_dual2", heat, mg, AXISYMMETRIC="YES")
    return cases


def gas_matrix(by_name, mpp=False):
    """Exercise both dimensions and both sets of equations with every NEMO convective flux."""
    rows = []
    gas_cases = ("mpp_wilke", "mpp_ce", "mpp_co2", "mpp_ion") if mpp else (
        "argon", "nitrogen", "flux_ausm", "air7")
    fluxes = ("AUSM", "AUSMPLUSUP2", "AUSMPLUSM", "ROE", "MSW", "LAX-FRIEDRICH")
    base = by_name["flux_ausm"].options
    for key in gas_cases:
        source = by_name[key].options
        gas = {k: v for k, v in source.items() if k.startswith((
            "FLUID_MODEL", "GAS_", "IONIZATION", "TRANSPORT_", "FREESTREAM_", "MACH_", "FROZEN_"))}
        if key == "air7":
            gas["IONIZATION"] = "YES"
        tag = "air5" if key == "flux_ausm" else key
        for dim in (2, 3):
            for family in ("euler", "ns"):
                options = dict(base, **gas)
                if family == "ns":
                    options.update(SOLVER="NEMO_NAVIER_STOKES", MARKER_EULER="(NONE)", MARKER_HEATFLUX="(wall,0.)")
                if dim == 3:
                    options.update(MARKER_SYM="(front,back)")
                for implicit in ((False,) if mpp else (False, True)):
                    scheme = "implicit" if implicit else "explicit"
                    run = dict(options, CFL_NUMBER=.02, ITER=5)
                    if implicit:
                        run.update(TIME_DISCRE_FLOW="EULER_IMPLICIT", LINEAR_SOLVER="FGMRES",
                                   LINEAR_SOLVER_PREC="LU_SGS", LINEAR_SOLVER_ITER=7, LINEAR_SOLVER_ERROR="1e-9")
                    for flux in fluxes:
                        name = f"matrix_{tag}_{dim}d_{family}_{scheme}_{flux.lower()}"
                        rows.append(Run(name, dim, dict(run, CONV_NUM_METHOD_FLOW=flux)))
    return rows


def tests(include_mpp, restart=False, blocks=False, time_combinations=False, outlets=False, spatial=False,
          regularize_limiters=False):
    """Use positive initial concentrations except in the deliberate zero-species cases."""
    base = dict(SOLVER="NEMO_EULER", MATH_PROBLEM="DIRECT", FLUID_MODEL="SU2_NONEQ",
                GAS_MODEL="AIR-5", GAS_COMPOSITION="(.73,.225,.022,.017,.006)",
                MACH_NUMBER=3.2, FREESTREAM_PRESSURE=49000., FREESTREAM_TEMPERATURE=3100.,
                FREESTREAM_TEMPERATURE_VE=2550., INIT_OPTION="TD_CONDITIONS",
                MARKER_FAR="(inlet,top)", MARKER_EULER="(wall)", MARKER_MONITORING="(wall)",
                MARKER_SUPERSONIC_OUTLET="(exit)", NUM_METHOD_GRAD="GREEN_GAUSS",
                CONV_NUM_METHOD_FLOW="AUSM", MUSCL_FLOW="NO", TIME_DISCRE_FLOW="EULER_EXPLICIT",
                CFL_NUMBER=.08, ITER=5, CONV_STARTITER=1000, MESH_FILENAME="mesh.su2",
                OUTPUT_PRECISION=16, OUTPUT_FILES="(PARAVIEW)", VOLUME_OUTPUT_PRECISION="DOUBLE",
                VOLUME_OUTPUT="(COORDINATES,SOLUTION,PRIMITIVE)", VOLUME_FILENAME="field",
                CONV_FILENAME="history", TABULAR_FORMAT="CSV", HISTORY_WRT_FREQ_INNER=1,
                HISTORY_OUTPUT="(ITER,RMS_RES,LINSOL,CFL_NUMBER,LIFT,DRAG,FLOW_ITER_TIME)")
    implicit = dict(TIME_DISCRE_FLOW="EULER_IMPLICIT", LINEAR_SOLVER="FGMRES",
                    LINEAR_SOLVER_PREC="JACOBI", LINEAR_SOLVER_ITER=7, LINEAR_SOLVER_ERROR="1e-9")
    visc = dict(SOLVER="NEMO_NAVIER_STOKES", MARKER_EULER="(NONE)", MARKER_ISOTHERMAL="(wall,1800)")
    second = dict(MUSCL_FLOW="YES", SLOPE_LIMITER_FLOW="VENKATAKRISHNAN_WANG",
                  NUM_METHOD_GRAD="WEIGHTED_LEAST_SQUARES")
    periodic = dict(MARKER_PERIODIC="(front,back,0,0,0,0,0,0,0,0,.002)")
    hot = dict(FREESTREAM_TEMPERATURE=12000., FREESTREAM_TEMPERATURE_VE=4400.,
               FREESTREAM_PRESSURE=7500., MACH_NUMBER=2.5, CFL_NUMBER=.02)
    out = []

    def add(name, *sets, dim=2, tol=1.e-9, **more):
        opt = base.copy()
        for group in (*sets, more):
            opt.update(group)
        if dim == 3 and "MARKER_PERIODIC" not in opt:
            opt.setdefault("MARKER_SYM", "(front,back)")
        if "TIME_MARCHING" in opt:
            opt.pop("ITER")
        out.append(Run(name, dim, opt, tol))

    for flux in ("AUSM", "AUSMPLUSUP2", "AUSMPLUSM", "ROE", "MSW", "LAX-FRIEDRICH"):
        add("flux_" + flux.lower(), CONV_NUM_METHOD_FLOW=flux)
    for flux in ("AUSMPLUSUP2", "AUSMPLUSM"):
        add("inlet_" + flux.lower(), CONV_NUM_METHOD_FLOW=flux, MARKER_FAR="(NONE)",
            MARKER_EULER="(wall,top)", MARKER_SUPERSONIC_INLET="(inlet,3100,49000,3450,0,0)",
            INLET_GAS_COMPOSITION="(.77,.23,0,0,0)", INLET_TEMPERATURE_VE=2550.)
    add("three_dimensional", implicit, second, dim=3, LINEAR_SOLVER_PREC="LU_SGS")
    for name in ("JACOBI", "IDENTITY", "LU_SGS"):
        add("alias_q_" + name.lower(), implicit, second, dim=3, LINEAR_SOLVER_PREC="Q_" + name)
    add("periodic_lax", periodic, dim=3, CONV_NUM_METHOD_FLOW="LAX-FRIEDRICH")
    add("periodic_muscl", periodic, second, dim=3, ITER=10, CFL_NUMBER=.3)
    add("periodic_implicit_viscous", periodic, visc, implicit, dim=3)
    add("argon", GAS_MODEL="ARGON", GAS_COMPOSITION="(1.0)", FROZEN_MIXTURE="YES")
    add("nitrogen", implicit, GAS_MODEL="N2", GAS_COMPOSITION="(.88,.12)")
    # Explicit flux agreement alone cannot catch stale interface Mach numbers
    # or an extra monatomic relaxation Jacobian in a hot wall layer.
    add("implicit_plusup2", implicit, CONV_NUM_METHOD_FLOW="AUSMPLUSUP2", CFL_NUMBER=.02,
        LINEAR_SOLVER_PREC="LU_SGS")
    add("argon_adiabatic", implicit, GAS_MODEL="ARGON", GAS_COMPOSITION="(1.0)", FROZEN_MIXTURE="YES",
        SOLVER="NEMO_NAVIER_STOKES", MARKER_EULER="(NONE)", MARKER_HEATFLUX="(wall,0.)",
        CFL_NUMBER=.02, LINEAR_SOLVER_PREC="LU_SGS")
    add("air7", visc, implicit, GAS_MODEL="AIR-7", TRANSPORT_COEFF_MODEL="GUPTA-YOS",
        GAS_COMPOSITION="(5e-13,.767,.23,.001,.001,.000999999999,5e-13)", CFL_NUMBER=.02)
    add("second_order", implicit, second, GAS_COMPOSITION="(.77,.23,0,0,0)",
        NEMO_MUSCL_POSITIVITY="YES", NEMO_MUSCL_PRESSURE_JACOBIAN="YES")
    add("second_order_ls", implicit, second, NUM_METHOD_GRAD_RECON="LEAST_SQUARES")
    add("rk4", TIME_DISCRE_FLOW="CLASSICAL_RK4_EXPLICIT")
    add("rk", TIME_DISCRE_FLOW="RUNGE-KUTTA_EXPLICIT")
    add("unsteady", TIME_DOMAIN="YES", TIME_MARCHING="TIME_STEPPING", TIME_STEP="1e-9", TIME_ITER=3,
        MAX_TIME=1.e-5, OUTPUT_WRT_FREQ=1, HISTORY_WRT_FREQ_TIME=1)
    add("dual_time", implicit, TIME_DOMAIN="YES", TIME_MARCHING="DUAL_TIME_STEPPING-2ND_ORDER",
        TIME_STEP="1e-9", TIME_ITER=3, INNER_ITER=3, MAX_TIME=1.e-5, OUTPUT_WRT_FREQ=1, HISTORY_WRT_FREQ_TIME=1)
    add("axisymmetric", AXISYMMETRIC="YES")
    # A closed, nonuniform mixture decouples diffusion and chemistry
    # conservation from open-boundary flux integration and local time steps.
    for dim in (2, 3):
        for kind, grad in (("gg", "GREEN_GAUSS"), ("wls", "WEIGHTED_LEAST_SQUARES")):
            walls = "(wall,exit,top,inlet" + (",front,back)" if dim == 3 else ")")
            add(f"closed_ns_{kind}_{dim}d", visc, dim=dim, NUM_METHOD_GRAD=grad, MARKER_SYM=walls,
                MARKER_FAR="(NONE)", MARKER_SUPERSONIC_OUTLET="(NONE)", MARKER_ISOTHERMAL="(NONE)",
                MARKER_MONITORING="(NONE)", TIME_DOMAIN="YES", TIME_MARCHING="TIME_STEPPING",
                RESTART_SOL="YES", RESTART_ITER=1, READ_BINARY_RESTART="NO", SOLUTION_FILENAME="pulse",
                UNST_CFL_NUMBER=0, TIME_STEP=1.e-9, TIME_ITER=11, MAX_TIME=1.e-5,
                OUTPUT_WRT_FREQ=1, HISTORY_WRT_FREQ_TIME=1)
    add("heat_flux", visc, MARKER_ISOTHERMAL="(NONE)", MARKER_HEATFLUX="(wall,5.)")
    add("maxwell", visc, implicit, MARKER_ISOTHERMAL="(NONE)", MARKER_SMOLUCHOWSKI_MAXWELL="(wall,1800)")
    add("maxwell_inlet", visc, MARKER_ISOTHERMAL="(NONE)", MARKER_SMOLUCHOWSKI_MAXWELL="(wall,1600)",
        MARKER_FAR="(top)", MARKER_SUPERSONIC_INLET="(inlet,3100,49000,3450,0,0)",
        INLET_GAS_COMPOSITION="(.77,.23,0,0,0)", INLET_TEMPERATURE_VE=2550.)
    add("supercatalytic", visc, implicit, CATALYTIC_WALL="(wall)", SUPERCATALYTIC_WALL="YES",
        SUPERCATALYTIC_WALL_COMPOSITION="(.77,.23,0,0,0)")
    add("partial_catalytic", visc, CATALYTIC_WALL="(wall)", SUPERCATALYTIC_WALL="NO",
        CATALYTIC_EFFICIENCY=.02)
    for model in ("WILKE", "GUPTA-YOS", "SUTHERLAND"):
        add("transport_" + model.lower(), visc, second, TRANSPORT_COEFF_MODEL=model)
    add("restarted", implicit, LINEAR_SOLVER="RESTARTED_FGMRES", LINEAR_SOLVER_RESTART_FREQUENCY=3)
    add("bicgstab", implicit, LINEAR_SOLVER="BCGSTAB", LINEAR_SOLVER_PREC="ILU")
    add("smoother", implicit, LINEAR_SOLVER="SMOOTHER", LINEAR_SOLVER_ITER=3)
    add("cg", implicit, LINEAR_SOLVER="CONJUGATE_GRADIENT", LINEAR_SOLVER_ITER=2)
    add("ilu_fill", implicit, LINEAR_SOLVER_PREC="ILU", LINEAR_SOLVER_ILU_FILL_IN=1)
    add("linelet", implicit, visc, LINEAR_SOLVER_PREC="LINELET")
    add("nested", implicit, LINEAR_SOLVER_INNER="BCGSTAB")
    add("fgcrodr", implicit, LINEAR_SOLVER="FGCRODR", LINEAR_SOLVER_RESTART_FREQUENCY=4,
        LINEAR_SOLVER_RESTART_DEFLATION=2, tol=5.e-9)
    newton = dict(NEWTON_KRYLOV="YES", NEWTON_KRYLOV_IPARAM="(1,2,1,0)",
                  NEWTON_KRYLOV_DPARAM="(0.1,0.1,-3.,1.e-5,1.)")
    add("newton", implicit, newton, LINEAR_SOLVER_ERROR="1.e-5", tol=1.e-8)
    add("matrix_free", newton, LINEAR_SOLVER="FGMRES", LINEAR_SOLVER_ERROR="1.e-5",
        LINEAR_SOLVER_ITER=6, tol=1.e-8)
    add("adaptive", implicit, CFL_ADAPT="YES", CFL_ADAPT_PARAM="(.5,1.2,.05,2.,.1,1)")
    add("multigrid", implicit, MGLEVEL=1, MG_MIN_MESHSIZE=100, MG_PRE_SMOOTH="(1,2)", MG_POST_SMOOTH="(0,1)",
        MG_CORRECTION_SMOOTH="(1,1)", MG_SMOOTH_EARLY_EXIT="NO")
    if spatial:
        # The NS solver has separate viscous and reconstruction gradients.
        for family, extra in (("euler", {}), ("ns", visc)):
            for base_method in ("GREEN_GAUSS", "WEIGHTED_LEAST_SQUARES"):
                for recon in ("GREEN_GAUSS", "WEIGHTED_LEAST_SQUARES", "LEAST_SQUARES"):
                    tag = base_method[0].lower() + recon[0].lower()
                    add(f"gradient_{family}_{tag}", implicit, extra, second, NUM_METHOD_GRAD=base_method,
                        NUM_METHOD_GRAD_RECON=recon, SLOPE_LIMITER_FLOW="NONE", CFL_NUMBER=.03)
        for limiter in ("NONE", "VENKATAKRISHNAN", "BARTH_JESPERSEN", "VENKATAKRISHNAN_WANG",
                        "NISHIKAWA_R3", "NISHIKAWA_R4", "NISHIKAWA_R5", "VAN_ALBADA_EDGE",
                        "WALL_DISTANCE", "SHARP_EDGES"):
            volume = base["VOLUME_OUTPUT"]
            if limiter not in ("NONE", "VAN_ALBADA_EDGE"):
                volume = volume[:-1] + ",LIMITER,NEMO_LIMITER)"
            add("limiter_" + limiter.lower(), visc, second, SLOPE_LIMITER_FLOW=limiter, VOLUME_OUTPUT=volume)
        add("limiter_three_dimensional", second, dim=3, SLOPE_LIMITER_FLOW="VENKATAKRISHNAN",
            VOLUME_OUTPUT=base["VOLUME_OUTPUT"][:-1] + ",NEMO_LIMITER)")
        add("limiter_min_only", second, VOLUME_OUTPUT=base["VOLUME_OUTPUT"][:-1] + ",NEMO_LIMITER_MIN)")
        if regularize_limiters:
            eligible = {"VENKATAKRISHNAN", "BARTH_JESPERSEN", "NISHIKAWA_R3", "NISHIKAWA_R4", "NISHIKAWA_R5"}
            for test in out:
                if test.name.startswith("limiter_") and test.options["SLOPE_LIMITER_FLOW"] in eligible:
                    test.options["NEMO_LIMITER_REGULARIZATION"] = "YES"
        # Also evaluate the same limiter settings on a nonconstant flow.
        # Both lanes load byte-identical conservative variables.
        for test in list(out):
            if test.name.startswith("limiter_"):
                add("pulse_" + test.name, test.options, dim=test.dim, RESTART_SOL="YES",
                    SOLUTION_FILENAME="pulse", READ_BINARY_RESTART="NO")
    if outlets:
        # Test the characteristic branch and the supersonic extrapolation of MARKER_OUTLET.
        exit_bc = dict(MARKER_SUPERSONIC_OUTLET="(NONE)", MARKER_OUTLET="(exit,47500)", MACH_NUMBER=.63)
        for flux in ("AUSM", "AUSMPLUSUP2", "AUSMPLUSM", "ROE", "MSW", "LAX-FRIEDRICH"):
            add("outlet_" + flux.lower(), exit_bc, CONV_NUM_METHOD_FLOW=flux)
        for name, extra in (("euler", {}), ("ns", visc)):
            for dim in (2, 3):
                add(f"outlet_{name}_{dim}d", exit_bc, extra, implicit, dim=dim)
                add(f"outlet_{name}_{dim}d_gravity", exit_bc, extra, implicit, dim=dim, GRAVITY_FORCE="YES")
        add("outlet_super", exit_bc, MACH_NUMBER=3.2)
        add("outlet_super_gravity", exit_bc, MACH_NUMBER=3.2, GRAVITY_FORCE="YES")
    if include_mpp:
        neutral = dict(FLUID_MODEL="MUTATIONPP", GAS_MODEL="air_5", GAS_COMPOSITION="(.03,.02,.05,.70,.20)")
        add("mpp_wilke", visc, neutral, TRANSPORT_COEFF_MODEL="WILKE")
        for kind, grad in (("gg", "GREEN_GAUSS"), ("wls", "WEIGHTED_LEAST_SQUARES")):
            for wall in ("partial", "super"):
                catalytic = dict(CATALYTIC_WALL="(wall)", SUPERCATALYTIC_WALL="NO", CATALYTIC_EFFICIENCY=.02)
                if wall == "super":
                    catalytic.update(SUPERCATALYTIC_WALL="YES", SUPERCATALYTIC_WALL_COMPOSITION="(0,0,0,.77,.23)")
                add(f"mpp_wall_{kind}_{wall}", visc, neutral, catalytic, NUM_METHOD_GRAD=grad,
                    TRANSPORT_COEFF_MODEL="WILKE", MARKER_PLOTTING="(wall)",
                    HISTORY_OUTPUT=base["HISTORY_OUTPUT"][:-1] + ",HEAT,HEAT_SURF)")
        add("mpp_ce", visc, neutral, TRANSPORT_COEFF_MODEL="CHAPMANN-ENSKOG")
        add("mpp_ion", visc, hot, FLUID_MODEL="MUTATIONPP", GAS_MODEL="air_11", IONIZATION="YES",
            GAS_COMPOSITION="(1.e-8,1.e-4,1.e-4,1.e-5,1.e-6,1.e-6,.012,.020,.01,.74,.21778799)",
            MARKER_ISOTHERMAL="(NONE)", MARKER_HEATFLUX="(wall,0.)")
        add("mpp_co2", hot, FLUID_MODEL="MUTATIONPP", GAS_MODEL="CO2_8", IONIZATION="YES",
            GAS_COMPOSITION="(1.e-8,1.e-4,1.e-4,.09,.11,.02,.55,.22979999)", FROZEN_MIXTURE="YES")
        # Mutation++ uses N, O, NO, N2, O2, unlike native AIR-5.
        add("mpp_implicit_air5", neutral, implicit, CFL_NUMBER=.5)
        add("mpp_implicit_zero", neutral, implicit, GAS_COMPOSITION="(0,0,0,.77,.23)", CFL_NUMBER=.25)
        add("mpp_implicit_frozen", neutral, implicit, FROZEN_MIXTURE="YES", CFL_NUMBER=.5)
        add("mpp_implicit_lusgs", neutral, implicit, LINEAR_SOLVER_PREC="LU_SGS", CFL_NUMBER=.5)
        add("mpp_implicit_muscl", neutral, implicit, second, CONV_NUM_METHOD_FLOW="ROE")
        add("mpp_implicit_ns", neutral, implicit, visc, TRANSPORT_COEFF_MODEL="WILKE")
        add("mpp_implicit_ce", neutral, implicit, visc, TRANSPORT_COEFF_MODEL="CHAPMANN-ENSKOG")
        add("mpp_implicit_wall", neutral, implicit, visc, TRANSPORT_COEFF_MODEL="WILKE",
            CATALYTIC_WALL="(wall)", SUPERCATALYTIC_WALL="YES", SUPERCATALYTIC_WALL_COMPOSITION="(0,0,0,.77,.23)")
        add("mpp_implicit_3d", neutral, implicit, dim=3, CFL_NUMBER=.4, LINEAR_SOLVER_PREC="LU_SGS")
        add("mpp_implicit_air11", next(x.options for x in out if x.name == "mpp_ion"), implicit)
        co2 = next(x.options for x in out if x.name == "mpp_co2")
        add("mpp_implicit_co2", co2, implicit)
        add("mpp_implicit_co2_ns", co2, implicit, visc, MARKER_ISOTHERMAL="(NONE)", MARKER_HEATFLUX="(wall,0.)")
        add("mpp_implicit_air11_euler", next(x.options for x in out if x.name == "mpp_ion"), implicit,
            SOLVER="NEMO_EULER", MARKER_HEATFLUX="(NONE)", MARKER_EULER="(wall)")
        add("mpp_implicit_hot", neutral, implicit, hot, VT_RESIDUAL_LIMITING="YES")
        for dim in (2, 3):
            base_closed = next(x.options for x in out if x.name == f"closed_ns_gg_{dim}d")
            add(f"closed_ns_mpp_{dim}d", base_closed, neutral, implicit, dim=dim, TRANSPORT_COEFF_MODEL="WILKE",
                LINEAR_SOLVER_ITER=12, LINEAR_SOLVER_ERROR=1.e-12)
    if outlets:
        gas_cases = ("argon", "nitrogen", "air7")
        if include_mpp:
            gas_cases += ("mpp_wilke", "mpp_ce", "mpp_ion", "mpp_co2")
        by_name = {c.name: c for c in out}
        for source in gas_cases:
            options = dict(by_name[source].options, **exit_bc)
            pressure = .97 * options["FREESTREAM_PRESSURE"]
            options["MARKER_OUTLET"] = f"(exit,{pressure})"
            out.append(Run("gas_outlet_" + source, 2, options))
    if spatial or outlets:
        # One mole of electrons for each mole of NO+. Nonnegligible ion masses
        # exercise both energy conventions even with a frozen species mixture.
        electron = .02 * 5.4858e-4 / (14.0067 + 15.9994)
        ion_cases = dict(air7=dict(GAS_MODEL="AIR-7",
                                  GAS_COMPOSITION=f"({electron},{.73 - electron},.20,.02,.01,.02,.02)"))
        if include_mpp:
            mixture = next(c.options for c in out if c.name == "mpp_ion")
            ion_cases["mpp"] = {k: mixture[k] for k in ("FLUID_MODEL", "GAS_MODEL", "IONIZATION", "GAS_COMPOSITION")}
        for name, options in ion_cases.items():
            gas = dict(options, FROZEN_MIXTURE="YES", CFL_NUMBER=.02)
            if outlets:
                add("ion_" + name + "_outlet", gas, exit_bc)
            if spatial:
                for flux in ("ROE", "MSW", "AUSMPLUSUP2", "AUSMPLUSM"):
                    add("ion_" + name + "_" + flux.lower(), gas, second, CONV_NUM_METHOD_FLOW=flux)
    # Reuse the same equations across steady, physical-time and pseudo-time updates.
    # All start with nonzero species and chemistry sources, so the normalized
    # species histories do not divide by a numerical zero on the first step.
    by_name = {c.name: c for c in out}
    for source in ("flux_ausm", "three_dimensional", "unsteady", "dual_time", "periodic_implicit_viscous"):
        old = by_name[source]
        history_fields = old.options["HISTORY_OUTPUT"][:-1] + ",RMS_RES_PER_VOLUME)"
        options = dict(old.options, HISTORY_OUTPUT=history_fields)
        if source == "unsteady":
            options["VOLUME_OUTPUT"] = "(COORDINATES,SOLUTION,PRIMITIVE,RESIDUAL)"
        out.append(Run("volume_" + source, old.dim, options))
    if restart or time_combinations:
        for prefix in ("euler", "ns"):
            for mode in ("direct", "cfl", "dual1", "dual2", "dual2_mg"):
                direct = mode in ("direct", "cfl")
                old = by_name["unsteady" if direct else "dual_time"]
                opts = dict(old.options, TIME_ITER=7, OUTPUT_FILES="(RESTART,PARAVIEW)", RESTART_FILENAME="restart",
                            SOLUTION_FILENAME="initial", RESTART_SOL="NO",
                            HISTORY_OUTPUT=old.options["HISTORY_OUTPUT"][:-1] + ",RMS_RES_PER_VOLUME)")
                if prefix == "ns":
                    opts.update(visc, TRANSPORT_COEFF_MODEL="WILKE")
                if mode == "cfl":
                    opts.update(UNST_CFL_NUMBER=.01, TIME_STEP=0)
                if mode == "dual1":
                    opts["TIME_MARCHING"] = "DUAL_TIME_STEPPING-1ST_ORDER"
                if mode == "dual2_mg":
                    opts.update({k: v for k, v in by_name["multigrid"].options.items() if k.startswith("MG")})
                out.append(Run("restart_" + prefix + "_" + mode, old.dim, opts))
    if time_combinations:
        out.extend(unsteady_combinations({c.name: c for c in out}))
    if blocks:
        for source in ("argon", "nitrogen", "flux_ausm", "air7"):
            for dim in (2, 3):
                for prec in ("LU_SGS", "ILU"):
                    name = f"blocks_{source}_{dim}d_{prec.lower()}"
                    gas = by_name[source]
                    options = dict(gas.options, **implicit)
                    # A fixed small CFL isolates the matrix path from flow instability.
                    options.update(CFL_NUMBER=.02, LINEAR_SOLVER_PREC=prec)
                    if dim == 3:
                        options["MARKER_SYM"] = "(front,back)"
                    out.append(Run(name, dim, options))
        for method in ("ilu_fill", "bicgstab"):
            old = by_name[method]
            out.append(Run("blocks_" + method, old.dim, old.options.copy()))
    # A CUDA launch must not reinterpret unsupported input as a simpler boundary.
    cases = {case.name: case for case in out}

    def reject(name, source, reason, **overrides):
        case = cases[source]
        out.append(Run(name, case.dim, dict(case.options, **overrides), reject=reason))

    for source in ("heat_flux", "maxwell"):
        reject("reject_catalytic_" + source, source, "isothermal viscous wall for CATALYTIC_WALL",
               CATALYTIC_WALL="(wall)")
    reject("reject_implicit_partial", "partial_catalytic", "partially catalytic walls require explicit", **implicit)
    reject("reject_short_wall_composition", "supercatalytic", "one SUPERCATALYTIC_WALL_COMPOSITION",
           SUPERCATALYTIC_WALL_COMPOSITION="(.77,.23)")
    reject("reject_short_inlet", "inlet_ausmplusm", "INLET_GAS_COMPOSITION for each gas species",
           INLET_GAS_COMPOSITION="(.77,.23)")
    return out


@dataclass(frozen=True)
class MPI:
    executable: str
    ranks: int
    transport: str


def limiter_initial_state(path, mesh, closed=False, mpp=False):
    """A resolved nonuniform AIR-5 state for direct comparisons of raw limiter values."""
    dim = mesh.dim
    xyz = mesh.xy
    phase = xyz[:, 0]*381. + xyz[:, 1]*183. + (xyz[:, 2]*111. if dim == 3 else 0.)
    species = [.73, .225, .022, .017, .006]
    rhos = np.column_stack([.05 * y * (1. + .08*np.sin(phase + .9*k)) for k, y in enumerate(species)])
    rho = rhos.sum(1)
    vel = np.column_stack([u + 120.*np.cos(phase + k) for k, u in enumerate([3200., 0., 0.][:dim])])
    if closed:
        vel.fill(0.)
    ev = rho*(5.e5 + 1.e5*np.cos(phase-.4))
    et = rho*(3.35e6 + 1.6e5*np.sin(phase+.1) + .5*np.square(vel).sum(1)) + ev
    if mpp:
        rhos = rhos[:, [3, 4, 2, 0, 1]]
    data = np.column_stack([np.arange(len(xyz)), xyz, rhos, rho[:, None]*vel, et, ev])
    labels = ["PointID", *"xyz"[:dim], *(f"Density_{i}" for i in range(5)),
              *(f"Momentum_{k}" for k in "xyz"[:dim]), "Energy", "Energy_ve"]
    name = "pulse_00000.csv" if closed else "pulse.csv"
    np.savetxt(path / name, data, fmt=["%d"] + ["%.17g"]*(data.shape[1]-1),
               delimiter=",", header=",".join(f'"{label}"' for label in labels), comments="")


def parity_cases():
    """Coverage of CPU options that used to be rejected or required host snapshots."""
    base = {c.name: c for c in tests(False)}
    implicit = dict(TIME_DISCRE_FLOW="EULER_IMPLICIT", LINEAR_SOLVER_PREC="JACOBI", LINEAR_SOLVER_ERROR=0)
    for name, solver, budget, extra in (
        ("fgmres", "FGMRES", 7, {}),
        ("restarted", "RESTARTED_FGMRES", 7, dict(LINEAR_SOLVER_RESTART_FREQUENCY=3)),
        ("fgcrodr", "FGCRODR", 7, dict(LINEAR_SOLVER_RESTART_FREQUENCY=4, LINEAR_SOLVER_RESTART_DEFLATION=2)),
        ("bicgstab", "BCGSTAB", 5, {}),
        ("cg", "CONJUGATE_GRADIENT", 2, {}),
        ("smoother", "SMOOTHER", 3, {}),
    ):
        opts = dict(base["flux_ausm"].options, **implicit, LINEAR_SOLVER=solver, LINEAR_SOLVER_ITER=budget, **extra)
        yield Run("zero_" + name, 2, opts, 5.e-9 if name == "fgcrodr" else 1.e-9)
    hist = "(ITER,RMS_RES,LINSOL,CFL_NUMBER,LIFT,DRAG,FLOW_COEFF,FLOW_ITER_TIME)"
    for levels, dim in ((2, 2), (1, 2), (2, 3)):
        for visc in (False, True):
            for adapt in (False, True):
                opts = dict(base["multigrid"].options, MGLEVEL=levels, MGCYCLE="FULLMG_CYCLE",
                            MG_MIN_MESHSIZE=20, MG_CFL_SCALING="(0.35)", MG_STARTUP_ITER=4,
                            MG_STARTUP_STAGNATION=0, MG_STARTUP_CONVERGENCE=-50,
                            MG_PRE_SMOOTH="(1,2,2)" if levels == 2 else "(1,2)",
                            MG_POST_SMOOTH="(0,1,1)" if levels == 2 else "(0,1)",
                            MG_CORRECTION_SMOOTH="(1,1,0)" if levels == 2 else "(1,0)",
                            MG_SMOOTH_OUTPUT="YES", ITER=4*(levels+1)+5, CFL_NUMBER=.2,
                            MARKER_ANALYZE="(exit)", HISTORY_OUTPUT=hist)
                if visc:
                    opts.update(SOLVER="NEMO_NAVIER_STOKES", MARKER_EULER="(NONE)", MARKER_ISOTHERMAL="(wall,1800.)")
                if adapt:
                    opts.update(CFL_ADAPT="YES", CFL_ADAPT_PARAM="(.5,1.2,.005,2.,.1,1)")
                if dim == 3:
                    opts.update(MARKER_SYM="(front,back)")
                suffix = f"{'ns' if visc else 'euler'}_{'adapt' if adapt else 'fixed'}"
                yield Run(f"fmg_{levels}l_{dim}d_{suffix}", dim, opts)
                if dim == 3 and not visc:
                    # Deliberately corrupt the wall energies with the old
                    # projection to exercise coarse-state recovery twice.
                    recovery = dict(opts, HISTORY_OUTPUT=hist[:-1] + ",NONPHYSICAL_POINTS)")
                    yield Run("fmg_recovery_" + suffix, dim, recovery)
                if levels == 2 and dim == 2 and adapt:
                    yield Run("fmg_early_" + suffix, dim, dict(opts, MG_SMOOTH_EARLY_EXIT="YES",
                                                              MG_PRE_SMOOTH="(2,3,3)", MG_POST_SMOOTH="(0,2,2)"))
    for key, average in (("flux_ausm", "MASSFLUX"), ("heat_flux", "AREA"),
                         ("three_dimensional", "AREA"), ("axisymmetric", "MASSFLUX")):
        c = base[key]
        opts = dict(c.options, MARKER_ANALYZE="(exit,inlet)", MARKER_ANALYZE_AVERAGE=average,
                    HISTORY_OUTPUT=hist[:-1] + ",FLOW_COEFF_SURF)")
        yield Run("analyze_" + key, c.dim, opts)
    for mode in ("explicit", "implicit"):
        opts = dict(base["flux_ausm"].options, ITER=7, MUSCL_FLOW="YES", REF_DIMENSIONALIZATION="DIMENSIONAL")
        if mode == "implicit":
            opts.update(TIME_DISCRE_FLOW="EULER_IMPLICIT", LINEAR_SOLVER="FGMRES", LINEAR_SOLVER_PREC="LU_SGS",
                        LINEAR_SOLVER_ITER=7, LINEAR_SOLVER_ERROR="1e-9")
        yield Run("control_" + mode, 2, opts)
        yield Run("internal_" + mode, 2, dict(opts, MARKER_INTERNAL="(plane)", MARKER_ANALYZE="(plane)",
                                              HISTORY_OUTPUT=hist))

    viscous = dict(base["three_dimensional"].options, SOLVER="NEMO_NAVIER_STOKES",
                   MARKER_EULER="(NONE)", MARKER_ISOTHERMAL="(wall,1800.)")
    yield Run("control_3d_ns", 3, viscous)
    yield Run("internal_3d_ns", 3, dict(viscous, MARKER_INTERNAL="(plane)", MARKER_ANALYZE="(plane)",
                                       HISTORY_OUTPUT=hist))


def internal_plane(mesh):
    """Use existing interior edges of the wedge or their quadrilateral extrusion."""
    check(mesh.nx > 34, "Unexpected grid for internal plane test")
    nodes = np.arange(1, mesh.ny) * (mesh.nx + 1) + 34
    faces = np.column_stack((nodes[:-1], nodes[1:]))
    if mesh.dim == 3:
        stride = (mesh.nx + 1) * (mesh.ny + 1)
        quads = np.column_stack((faces, faces[:, ::-1] + stride))
        faces = np.vstack((quads, quads + stride))
    mesh.faces["plane"] = faces


def launch(case, path, binary, target, checkpoints=None, block_solve=None, mpi=None):
    mesh = Case("wedge3d" if case.dim == 3 else "wedge2d")
    if case.options.get("MARKER_INTERNAL"):
        internal_plane(mesh)
    mesh.write(path, 1, False)
    if case.name.startswith("pulse_limiter_"):
        limiter_initial_state(path, mesh)
    if case.name.startswith("closed_ns_"):
        limiter_initial_state(path, mesh, closed=True, mpp=case.options["FLUID_MODEL"] == "MUTATIONPP")
    opts = case.options.copy()
    if checkpoints is not None:
        # Use a nested input path longer than the former 100-byte restart buffer.
        nested = Path("restart-inputs") / ("upstream-solution-" * 5)
        (path / nested).mkdir(parents=True)
        opts["SOLUTION_FILENAME"] = (nested / "initial").as_posix()
        # Use the *other* backend's files. BDF2 needs both previous time levels.
        first = case.options["RESTART_ITER"] - 1
        bdf2 = case.options["TIME_MARCHING"] == "DUAL_TIME_STEPPING-2ND_ORDER"
        for index in range(first - int(bdf2), first + 1):
            shutil.copyfile(checkpoints / f"restart_{index:05d}.dat", path / nested / f"initial_{index:05d}.dat")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SU2_NEMO_", "SU2_CUDA_"))}
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if case.name.startswith("fmg_recovery_"):
        env["SU2_NEMO_MG_LEGACY_WALL"] = "1"
    if target:
        uuid, pci = target
        env.update(CUDA_VISIBLE_DEVICES=uuid, SU2_CUDA_GPUS="1", SU2_CUDA_LU_SGS="LEVEL",
                   SU2_NEMO_LINEAR_REPORT="1")
        if opts.get("MARKER_ANALYZE"):
            env["SU2_NEMO_OUTPUT_REPORT"] = "1"
        if mpi:
            env["SU2_CUDA_COMM"] = mpi.transport
        if block_solve is not None:
            env["SU2_NEMO_BLOCK_SOLVE"] = block_solve
        opts.update(ENABLE_CUDA="YES", CUDA_FLOW="YES")
    (path / "run.cfg").write_text("".join(f"{k}= {v}\n" for k, v in opts.items()))
    command = [str(binary.resolve()), "-t", "1", "run.cfg"]
    if mpi:
        command = [mpi.executable, "-n", str(mpi.ranks)] + command
    with (path / "solver.log").open("w") as log:
        result = subprocess.run(command, env=env, cwd=path,
                                stdout=log, stderr=subprocess.STDOUT, timeout=300)
    log = (path / "solver.log").read_text(errors="replace")
    if case.reject:
        check(target and result.returncode != 0 and case.reject in log and "Exit Success" not in log
              and "[CUDA_NEMO_LINEAR]" not in log, f"Expected rejection {case.reject!r} in {path}")
        return log
    check(not result.returncode and "Exit Success" in log, f"Solver failure in {path}/solver.log")
    devices = re.findall(r"\[CUDA_NEMO\] PCI=(\S+)", log)
    if target:
        if mpi:
            used = re.findall(r"\[CUDA_NEMO_MPI\] transport=(\S+)", log)
            check(len(used) >= mpi.ranks and set(used) == {mpi.transport}, f"Missing {mpi.transport} in {path}")
        check(devices and {s.lower() for s in devices} == set(pci.split(",")) and "FP64" in log,
              f"Bad GPU identity or solver in {path}")
        if opts["TIME_DISCRE_FLOW"] == "EULER_IMPLICIT" or opts.get("NEWTON_KRYLOV") == "YES":
            check("reduction=DETERMINISTIC" in log and "[CUDA_NEMO_LINEAR]" in log, f"Missing solve in {path}")
        check(f"FP64 {opts['CONV_NUM_METHOD_FLOW']} " in log, f"Wrong convective flux in {path}")
        if opts.get("MARKER_ANALYZE") and not mpi:
            # One compact record per tag per step, only the final VTU needs a full snapshot.
            count = opts["MARKER_ANALYZE"].count(",") + 1
            levels = opts.get("MGLEVEL", 0)
            expected = [max(0, levels - i // opts.get("MG_STARTUP_ITER", 1)) for i in range(opts["ITER"])]
            records = re.findall(r"\[CUDA_NEMO_ANALYZE\] level=(\d+) markers=(\d+) bytes=(\d+)", log)
            check(records == [(str(level), str(count), str(104*count)) for level in expected],
                  f"Incorrect analysis levels or transfer sizes in {path}")
            snapshots = re.findall(r"\[CUDA_NEMO_SNAPSHOT\] time=(\d+) inner=(\d+)", log)
            check(snapshots == [("0", str(opts["ITER"] - 1))], f"Unexpected full field transfer in {path}")
        if block_solve:
            check(f"block_solve={block_solve}" in log, "Wrong block-solve backend")
        if "CATALYTIC_WALL" in opts:
            subtype = int(opts.get("SUPERCATALYTIC_WALL") == "YES")
            check(re.search(rf"catalytic_vertices=[1-9][0-9]* super={subtype}\b", log),
                  "No catalytic wall or wrong wall model")
        if opts.get("NEWTON_KRYLOV") == "YES":
            check("matrix_free=YES" in log and "startup=NO" in log, "Did not exercise Newton products")
        elif opts["TIME_DISCRE_FLOW"] == "EULER_IMPLICIT":
            if opts["FLUID_MODEL"] == "MUTATIONPP":
                chemistry = "FROZEN" if opts.get("FROZEN_MIXTURE") == "YES" else "ON"
                check(f"Mutation++ implicit Jacobian: chemistry={chemistry} energy_transfer=ON" in log,
                      "Missing device Mutation++ linearization")
            prec = opts["LINEAR_SOLVER_PREC"]
            if prec.startswith("Q_"):
                check("quantization=OFF precision=FP64" in log, "Did not verify NEMO Q_* compatibility")
                prec = prec[2:]
            if prec == "ILU":
                prec = f"ILU({opts.get('LINEAR_SOLVER_ILU_FILL_IN', 0)})"
            check(f"[CUDA_NEMO] {opts['LINEAR_SOLVER']} {prec} " in log, "Incorrect linear solver or preconditioner")
            check(f"inner={opts.get('LINEAR_SOLVER_INNER', 'NONE')}" in log, "Incorrect inner solver")
        if "MARKER_PERIODIC" in opts:
            check("periodic pairs=1" in log, "No periodic faces linked")
        if opts.get("MGLEVEL", 0):
            if opts.get("TIME_MARCHING") == "TIME_STEPPING":
                # CConfig forces nMGLevels=0 on the CPU and GPU for direct time stepping.
                check(len(devices) == (mpi.ranks if mpi else 1) and "FAS levels=" not in log, "Unexpected multigrid in direct time stepping")
            else:
                check(len(devices) > (mpi.ranks if mpi else 1), "No coarse NEMO levels")
    else:
        check(not devices, f"CPU reference used a GPU in {path}")
    return log


def fields(file):
    """Read SU2's raw, little-endian, FP64 appended Paraview output without VTK."""
    raw = file.read_bytes()
    start = raw.index(b"_", raw.index(b"<AppendedData")) + 1
    header = raw[:start].decode("ascii")
    check('byte_order="LittleEndian"' in header and 'header_type="UInt64"' in header, "Bad VTU layout")
    count = int(re.search(r'NumberOfPoints="(\d+)"', header)[1])
    arrays = {}
    types = {"Float64": "<f8", "UInt8": "u1", "Int32": "<i4", "Int64": "<i8"}
    pattern = r'DataArray type="(\w+)" Name="([^"]*)" NumberOfComponents=\s*"(\d+)" offset="(\d+)"'
    for kind, key, cols, offset in re.findall(pattern, header):
        pos = start + int(offset)
        size = int.from_bytes(raw[pos:pos + 8], "little")
        check(kind in types and key not in arrays, f"Invalid type or duplicate array for {key}")
        dtype = np.dtype(types[kind])
        a = np.frombuffer(raw, dtype, size // dtype.itemsize, pos + 8).reshape(-1, int(cols))
        if kind == "Float64":
            check(len(a) == count and np.all(np.isfinite(a)), f"Invalid {key} in {file}")
        arrays[key] = a
    required = {"", "connectivity", "offsets", "types", "Pressure", "Temperature_tr", "Temperature_ve",
                "Momentum", "Energy", "Energy_ve", "Density_0"}
    check(required <= set(arrays), f"Missing arrays in {file}")
    return arrays


def history(path, case):
    start = case.options.get("RESTART_ITER", 0)
    filename = f"history_{start:05d}.csv" if start else "history.csv"
    with (path / filename).open() as stream:
        names, *rows = csv.reader(stream, skipinitialspace=True)
    names = [s.strip() for s in names]
    options = case.options
    steps = (options.get("TIME_ITER", 1) - start) * options.get("INNER_ITER", options.get("ITER", 1))
    check(len(rows) == steps and len(names) == len(set(names)), f"Invalid history length or header in {path}")
    arr = np.array(rows, dtype=float)
    check(arr.shape == (steps, len(names)) and np.isfinite(arr).all(), f"Invalid history in {path}")
    output = dict(zip(names, arr.T))
    check({"Linear_Solver_Iterations", "FlowIterTime(s)", "CL", "CD"} <= set(names), "Missing history columns")
    check(np.all(output["FlowIterTime(s)"] > 0), "Expected a positive solver iteration time")
    if "TIME_ITER" in options:
        expected = np.repeat(np.arange(start, options["TIME_ITER"]), options.get("INNER_ITER", 1))
        check(np.array_equal(output["Time_Iter"], expected), "Incorrect physical time indices")
    if "RMS_RES_PER_VOLUME" in options["HISTORY_OUTPUT"]:
        expected = {"relVol[" + k[4:] for k in output if k.startswith("rms[")}
        check(expected and expected == {k for k in output if k.startswith("relVol[")}, "Wrong volume equations")
        dual = "DUAL_TIME" in options.get("TIME_MARCHING", "")
        first = output["Inner_Iter"] == 0 if dual else np.arange(steps) == 0
        check(all(np.all(output[k][first] == 0.) for k in expected), "Incorrect volume reference reset")
        check(np.any(output["relVol[Rho_0]"][~first] != 0.), "Volume statistics stuck at zero")
    return output


def volume_oracle(folder, names, logs):
    """Rebuild each median dual volume from the grid, independently of SU2."""
    mesh = Case("wedge2d")
    volume, _ = geometry(mesh)
    labels = [f"Rho_{i}" for i in range(5)] + ["RhoU", "RhoV", "RhoE", "RhoEve"]
    check(len(names) == len(logs["Time_Iter"]), "Missing one or more physical time levels")
    norms = []
    for name in names:
        arrays = fields(folder / name)
        check(np.array_equal(arrays[""][:, :2], mesh.xy), "Expected mesh ordering for dual volumes")
        defects = np.column_stack([arrays[f"Residual_Density_{i}"] for i in range(5)] +
                                  [arrays["Residual_Momentum"][:, :2], arrays["Residual_Energy"],
                                   arrays["Residual_Energy_ve"]])
        norms.append(np.sqrt(np.mean((defects / volume[:, None]) ** 2, axis=0)))
    absolute = np.log10(np.maximum(norms, 1.e-32))
    recorded = np.column_stack([logs[f"relVol[{label}]"] for label in labels])
    error = float(np.max(abs((absolute - absolute[0]) - recorded)))
    check(error < 1.e-10, f"RMS(R/V) disagrees with the independent dual volumes by {error:.3g}")
    return error


def limiter_fields(case, arrays):
    """Independently reconstruct the pointwise minimum over the species-first primitive layout."""
    selection = case.options.get("VOLUME_OUTPUT", "").strip("()").split(",")
    prefix = "NEMO_Limiter_"
    if "NEMO_LIMITER" in selection:
        ns = len(case.options["GAS_COMPOSITION"].split(","))
        parts = [f"Density_{i}" for i in range(ns)] + ["Temperature_tr", "Temperature_ve", "Velocity",
                 "Pressure", "Mixture_Density", "Enthalpy", "Sound_Speed", "RhoCvtr", "RhoCvve"]
        expected = {prefix + name for name in parts + ["Min"]}
        check(expected == {k for k in arrays if k.startswith(prefix)}, "Incomplete NEMO primitive limiter output")
        values = np.column_stack([arrays[prefix + k][:, :case.dim] if k == "Velocity" else arrays[prefix + k]
                                  for k in parts])
        check(values.shape[1] == ns + case.dim + 8, "Incorrect limiter layout")
        check(np.array_equal(np.minimum(2., values.min(axis=1)), arrays[prefix + "Min"][:, 0]),
              "NEMO limiter minimum differs from the primitive components")
    if "NEMO_LIMITER_MIN" in selection:
        check({k for k in arrays if k.startswith(prefix)} == {prefix + "Min"}, "Single field selection failed")
        check(np.ptp(arrays[prefix + "Min"]) > 0., "Empty limiter output")


def closed_balance(case, folder, files):
    """Relative drift of conserved integrals on a closed, fixed-dt AIR-5 domain."""
    mesh = Case("wedge3d" if case.dim == 3 else "wedge2d")
    vol, _ = geometry(mesh)
    raw = np.loadtxt(folder / "pulse_00000.csv", delimiter=",", skiprows=1)
    initial = raw[:, case.dim + 1:]
    names = ("mass", "N", "O", "energy")

    def integral(rhos, energy):
        # Use conserved()'s species order and atomic masses, including N and O in NO.
        if case.options["FLUID_MODEL"] == "MUTATIONPP":
            check(case.options["GAS_MODEL"] == "air_5", "Unknown Mutation++ species order")
            rhos = rhos[:, [3, 4, 2, 0, 1]]
        state = np.column_stack((rhos, np.zeros((len(vol), 3)), energy))
        quantities = conserved(state)[:, [0, 1, 2, 6]]
        return np.sum(vol[:, None] * quantities, axis=0, dtype=np.longdouble)

    start = integral(initial[:, :5], initial[:, -2])
    check(len(files) == case.options["TIME_ITER"] - case.options["RESTART_ITER"], "Missing balance samples")
    worst = np.zeros(len(names))
    for file in files:
        data = fields(folder / file)
        check(np.array_equal(mesh.xy, data[""][:, :case.dim]), "Unexpected control volume ordering")
        rhos = np.column_stack([data[f"Density_{s}"] for s in range(5)])
        check(np.min(rhos) >= 0., "Negative partial density")
        drift = np.abs(integral(rhos, data["Energy"]) - start) / start
        worst = np.maximum(worst, drift)
    check(np.max(worst) < 1.e-11, f"Closed-system conservation failure in {folder}: {worst}")
    return dict(zip(names, map(float, worst)))


def mpp_convergence(case, h):
    """Require a sustained six-decade decrease in every species and both energy equations."""
    check(np.all(h["Nonphysical_Points"] == 0), f"{case.name}: nonphysical points")
    keys = [f"rms[Rho_{s}]" for s in range(5)] + ["rms[RhoE]", "rms[RhoEve]"]
    drops = np.array([h[k][0] - h[k] for k in keys])
    # Do not count a transient crossing. Require the entire tail, at least 20 samples.
    stable = np.minimum.accumulate(drops.min(axis=0)[::-1])[::-1]
    passed = np.flatnonzero(stable >= 6.)
    check(len(passed) >= 20, f"{case.name}: last 20 steps dropped by only {stable[-20]:.3f} decades")
    step = int(passed[0]) + 1
    return dict(first_sustained_step=step, seconds_to_target=math.fsum(h["FlowIterTime(s)"][:step]),
                min_drop_last20=float(stable[-20]),
                drops_last20=dict(zip(keys, map(float, drops[:, -20:].min(axis=1)))))


def compare(case, folder):
    cpu, gpu = folder / "cpu", folder / "gpu"
    check((cpu / "mesh.su2").read_bytes() == (gpu / "mesh.su2").read_bytes(), "Different grids")
    if case.name.startswith("closed_ns_"):
        check((cpu / "pulse_00000.csv").read_bytes() == (gpu / "pulse_00000.csv").read_bytes(),
              "Different closed-domain initial states")
    if case.name.startswith("pulse_limiter_"):
        check((cpu / "pulse.csv").read_bytes() == (gpu / "pulse.csv").read_bytes(), "Different initial data")
    raw = (gpu / "run.cfg").read_text()
    check(raw == (cpu / "run.cfg").read_text() + "ENABLE_CUDA= YES\nCUDA_FLOW= YES\n", "Different inputs")
    file_list = sorted(p.name for p in cpu.glob("field*.vtu"))
    check(file_list and file_list == sorted(p.name for p in gpu.glob("field*.vtu")), "Different output times")
    values = {}
    for file in file_list:
        a, b = fields(cpu / file), fields(gpu / file)
        check(a.keys() == b.keys(), "Different volume fields")
        limiter_fields(case, a)
        limiter_fields(case, b)
        for key, ref in a.items():
            if key in ("", "connectivity", "offsets", "types"):
                check(np.array_equal(ref, b[key]), f"Different {key or 'coordinates'}")
                continue
            delta = np.max(np.abs(b[key] - ref))
            scale = np.max(np.abs(ref))
            # An absolute floor is necessary for empty species and uniform transverse momenta.
            values[key] = max(values.get(key, 0.), float(delta / max(1., scale)))
    ch, gh = history(cpu, case), history(gpu, case)
    check(ch.keys() == gh.keys(), "Different history fields")
    if case.name.startswith("fmg_recovery_"):
        # Compare mesh-zero recovery at the end of every outer iteration.
        log = (gpu / "solver.log").read_text(errors="replace")
        check("FAS levels=3 wall_projection=LEGACY" in log, "Expected legacy-wall recovery test")
        counts = [h["Nonphysical_Points"] for h in (ch, gh)]
        start = case.options["MG_STARTUP_ITER"] * case.options["MGLEVEL"]
        for count in counts:
            check(not np.any(count[:start]) and np.any(count[start:] > 0), "Unexpected Full-MG recovery sequence")
        # MPI CPU preprocessing includes halo points, the GPU counts owners only.
        if "[CUDA_NEMO_MPI]" not in log:
            check(np.array_equal(*counts), "Different fine-grid recovery counts")
    if case.name.startswith("zero_"):
        for hist in (ch, gh):
            check(np.all(hist["Linear_Solver_Iterations"] == case.options["LINEAR_SOLVER_ITER"]),
                  f"Unexpected early termination for {case.name}")
    surfaces = {}
    balance = {}
    if case.name.startswith("closed_ns_"):
        check((cpu / "pulse_00000.csv").read_bytes() == (gpu / "pulse_00000.csv").read_bytes(),
              "Different closed-system initial fields")
        balance = {lane.name: closed_balance(case, lane, file_list) for lane in (cpu, gpu)}
    if case.name.startswith("mpp_wall_"):
        # VTU is assembled from the host snapshot. The history comes from
        # independent device reductions, so exercise both output paths.
        for data in (a, b):
            wall = data["Heat_Flux"].ravel()
            check(np.count_nonzero(wall) == Case("wedge2d").nx + 1, "Missing catalytic wall heat flux")
        for key in ("HF", "maxHF", "HF(wall)", "maxHF(wall)"):
            check(key in ch and np.any(ch[key]), f"Missing wall history {key}")
            surfaces[key] = float(np.max(abs(ch[key] - gh[key])) / max(1., np.max(abs(ch[key]))))
    if case.options.get("MARKER_ANALYZE"):
        names = {"Avg_Massflow", "Avg_Mach", "Avg_Temp", "Avg_Press", "Avg_Density", "Avg_Enthalpy",
                 "Avg_NormalVel", "Uniformity", "Secondary_Strength", "Momentum_Distortion",
                 "Secondary_Over_Uniformity", "Avg_TotalTemp", "Avg_TotalPress"}
        if "," in case.options["MARKER_ANALYZE"]:
            names.add("Pressure_Drop")
        check(names <= ch.keys(), f"Missing analysis columns in {folder}")
        for k, v in ch.items():
            if k.partition("(")[0] in names:
                surfaces[k] = float(np.max(abs(gh[k] - v)) / max(1., np.max(abs(v))))
        if "FLOW_COEFF_SURF" in case.options["HISTORY_OUTPUT"]:
            expected = {f"{name}({tag})" for name in names - {"Pressure_Drop"}
                        for tag in case.options["MARKER_ANALYZE"].strip("()").split(",")}
            check(expected <= surfaces.keys(), "Missing individual marker data")
        if case.options.get("MARKER_INTERNAL"):
            check(np.all(abs(gh["Avg_Massflow"]) > 1.e-6), "Internal plane has no throughflow")
    volume_errors = {}
    if case.name == "volume_unsteady":
        volume_errors = dict(cpu=volume_oracle(cpu, file_list, ch), gpu=volume_oracle(gpu, file_list, gh))
    for name in ("Time_Iter", "Inner_Iter", "Outer_Iter"):
        check(np.array_equal(ch[name], gh[name]), f"Different {name}")
    hist = {key: float(np.max(np.abs(gh[key] - v))) for key, v in ch.items() if key != "FlowIterTime(s)"}
    # Compare RMS in physical units as well. A near-zero residual can move
    # several logarithmic units without changing the solution measurably.
    rms = {key: float(np.max(abs(10.**v - 10.**gh[key])) / max(1., np.max(10.**v)))
           for key, v in ch.items() if key.startswith("rms[")}
    check(rms, "No residual history")
    seconds = {name: math.fsum(data["FlowIterTime(s)"]) for name, data in (("cpu", ch), ("gpu", gh))}
    convergence = {}
    if case.name.startswith("mpp_convergence_"):
        convergence = dict(cpu=mpp_convergence(case, ch), gpu=mpp_convergence(case, gh))
    return dict(case=case.name, convergence=convergence, tolerance=case.tol, fields=values, history=hist, rms=rms, seconds=seconds,
                volume_oracle=volume_errors, surface=surfaces, balance=balance,
                linear_mismatches=int(np.count_nonzero(ch["Linear_Solver_Iterations"] != gh["Linear_Solver_Iterations"])),
                steps=len(gh["FlowIterTime(s)"]), final_hash=sha256((gpu / file_list[-1]).read_bytes()).hexdigest())


def validate(result):
    name, tol = result["case"], result["tolerance"]
    for key, value in result["fields"].items():
        check(value <= tol, f"{name} {key}: scaled field difference {value:.3e} > {tol:g}")
    for key, value in result["surface"].items():
        check(value <= tol, f"{name} {key}: scaled surface difference {value:.3e}")
    for key, value in result["rms"].items():
        check(value <= tol * 10, f"{name} {key}: scaled residual difference {value:.3e}")
    for key in ("CL", "CD", "Min CFL", "Max CFL", "Avg CFL"):
        check(result["history"][key] <= tol * 10, f"{name} {key}: history mismatch")
    for key, value in result["history"].items():
        # Uniform incoming momenta have a roundoff-sized first residual.
        if key.startswith("relVol[") and key not in ("relVol[RhoU]", "relVol[RhoV]", "relVol[RhoW]"):
            check(value < 1.e-7, f"{name} {key}: relative residual mismatch {value:.3g}")
    check(not result["linear_mismatches"], f"{name}: different linear iteration counts")


def restart_check(case, path, binary, target, mpi=None):
    """Compare CPU-to-GPU and GPU-to-CPU restarts against uninterrupted trajectories."""
    restart = Run(case.name, case.dim, dict(case.options, RESTART_SOL="YES", RESTART_ITER=3), case.tol)
    folder = path / "resume"
    launch(restart, folder / "gpu", binary, target, path / "cpu", mpi=mpi)
    launch(restart, folder / "cpu", binary, None, path / "gpu", mpi=mpi)
    result = compare(restart, folder)
    validate(result)
    expected = {f"field_{i:05d}.vtu" for i in range(3, case.options["TIME_ITER"])}
    worst = {}
    for lane in ("cpu", "gpu"):
        check(expected == {f.name for f in (folder / lane).glob("field*.vtu")}, "Wrong restart time slices")
        worst[lane] = 0.
        for name in sorted(expected):
            a, b = fields(path / lane / name), fields(folder / lane / name)
            check(a.keys() == b.keys(), "Restart changed output variables")
            for key, ref in a.items():
                if key in ("", "connectivity", "offsets", "types"):
                    check(np.array_equal(ref, b[key]), "Restart changed the grid")
                    continue
                error = float(np.max(abs(ref - b[key])) / max(1., np.max(abs(ref))))
                worst[lane] = max(worst[lane], error)
        check(worst[lane] <= case.tol, f"{case.name} {lane} restart error {worst[lane]:.3e}")
    result["continuous"] = worst
    return result


def block_check(case, path, binary, target, mpi=None):
    """The two preconditioner kernels must produce the same bits in the same executable."""
    a, b = path / "gpu", path / "serial"
    serial = launch(case, b, binary, target, block_solve="SERIAL", mpi=mpi)
    for name in ("mesh.su2", "run.cfg"):
        check((a / name).read_bytes() == (b / name).read_bytes(), f"Different {name}")
    files = sorted(p.name for p in a.glob("field*.vtu"))
    check(files and files == sorted(p.name for p in b.glob("field*.vtu")), "Missing block test output")
    for name in files:
        check((a / name).read_bytes() == (b / name).read_bytes(), f"Different block-solve output {name}")
    first, second = history(a, case), history(b, case)
    check(first.keys() == second.keys(), "Different block-solve histories")
    for k in first:
        if k != "FlowIterTime(s)":
            check(first[k].tobytes() == second[k].tobytes(), f"Different block-solve history {k}")

    def linear(log):
        lines = [s for s in log.splitlines() if s.startswith("[CUDA_NEMO_LINEAR]")]
        return sorted(lines) if mpi else lines

    report = linear(serial)
    check(report and report == linear((a / "solver.log").read_text()), "Different nonlinear or Krylov trajectory")
    return dict(fields=len(files), solves=len(report), identical=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", type=Path, required=True, help="OpenMP + CUDA SU2_CFD executable")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--out", type=Path, help="New directory for inputs, outputs and comparison")
    where.add_argument("--archive-root", type=Path, help="Create a fresh run directory inside this archive")
    ap.add_argument("--parity", action="store_true",
                    help="Include zero tolerance, Full-MG startup, internal planes and surface integrals")
    ap.add_argument("--mpp", action="store_true", help="Include external Mutation++ cases")
    ap.add_argument("--mpp-convergence", action="store_true",
                    help="Only run 300-step Mutation++ 2D/3D implicit wedges (requires --mpp)")
    ap.add_argument("--gas-matrix", action="store_true",
                    help="Run only the gas/flux matrix (192 native or 96 explicit Mutation++ cases with --mpp)")
    ap.add_argument("--restart", action="store_true", help="Include binary restart interchange in both directions")
    ap.add_argument("--time-combinations", action="store_true",
                    help="Include restarts and 38 additional unsteady time integration and boundary combinations")
    ap.add_argument("--spatial", action="store_true", help="Test gradient combinations and all slope limiters")
    ap.add_argument("--regularize-limiters", action="store_true",
                    help="Enable NEMO_LIMITER_REGULARIZATION on the applicable --spatial limiter tests")
    ap.add_argument("--outlets", action="store_true", help="Include pressure outlets and the elevation correction")
    ap.add_argument("--blocks", action="store_true", help="Compare cooperative and serial block preconditioners")
    ap.add_argument("--mpiexec", help="MPI launcher on one host. Supply comma-separated UUIDs and PCI addresses")
    ap.add_argument("--transport", choices=("HOST", "MPI_DIRECT", "NCCL"), default="HOST")
    ap.add_argument("--device", default=os.getenv("CUDA_VISIBLE_DEVICES"))
    ap.add_argument("--pci", default=os.getenv("SU2_NEMO_TEST_PCI"))
    ap.add_argument("--case", dest="names", action="append", help="Select one named test (repeatable)")
    ap.add_argument("--omit-fgcrodr", action="store_true", help="Use with CUDA toolkits lacking cusolverDnXgeev")
    args = ap.parse_args()
    devices = (args.device or "").split(",")
    addresses = (args.pci or "").lower().split(",")
    uuid = r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
    pci = r"(?:0000)?[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]"
    if not all(re.fullmatch(uuid, v) for v in devices) or len(set(v.lower() for v in devices)) != len(devices):
        ap.error("Pass distinct full UUIDs with --device or CUDA_VISIBLE_DEVICES")
    buses = [s[-12:] for s in addresses]
    if (not all(re.fullmatch(pci, s) for s in addresses) or len(buses) != len(devices)
            or len(set(buses)) != len(devices)):
        ap.error("Pass one distinct PCI address per device with --pci or SU2_NEMO_TEST_PCI")
    if len(devices) > 1 and not args.mpiexec:
        ap.error("Multiple GPUs require --mpiexec")
    if len(devices) == 1 and (args.mpiexec or args.transport != "HOST"):
        ap.error("MPI tests require at least two distinct devices")
    mpi = None
    if args.mpiexec:
        launcher = shutil.which(args.mpiexec)
        if not launcher:
            ap.error("MPI launcher not found")
        mpi = MPI(str(Path(launcher).absolute()), len(devices), args.transport)
    target = args.device, ",".join(buses)
    if args.regularize_limiters and not args.spatial:
        ap.error("--regularize-limiters requires --spatial")
    candidates = tests(args.mpp, args.restart, args.blocks, args.time_combinations, args.outlets, args.spatial,
                       args.regularize_limiters)
    if args.parity:
        candidates.extend(parity_cases())
    if args.gas_matrix:
        if args.parity or args.restart or args.blocks or args.time_combinations or args.outlets or args.spatial:
            ap.error("--gas-matrix is a separate suite, use --mpp to select the Mutation++ matrix")
        candidates = gas_matrix({case.name: case for case in candidates}, args.mpp)
    if args.mpp_convergence:
        if not args.mpp or any((args.gas_matrix, args.parity, args.restart, args.blocks, args.time_combinations,
                               args.outlets, args.spatial)):
            ap.error("--mpp-convergence is a separate suite and requires --mpp")
        source = {c.name: c for c in candidates}
        candidates = []
        for name in ("mpp_implicit_air5", "mpp_implicit_3d"):
            orig = source[name]
            opts = dict(orig.options, ITER=300, CONV_STARTITER=301, CFL_NUMBER=4., LINEAR_SOLVER_PREC="LU_SGS",
                        LINEAR_SOLVER_ITER=12, LINEAR_SOLVER_ERROR=0.,
                        HISTORY_OUTPUT=orig.options["HISTORY_OUTPUT"][:-1] + ",NONPHYSICAL_POINTS)")
            candidates.append(Run(f"mpp_convergence_{orig.dim}d", orig.dim, opts))
    selection = [c for c in candidates if (not args.names or c.name in args.names)
                 and not (args.omit_fgcrodr and c.name in ("fgcrodr", "zero_fgcrodr"))]
    if not selection or set(args.names or []) - {c.name for c in selection}:
        ap.error("Unknown or disabled case in selection")
    report = dict(binary=str(args.binary.resolve()), binary_hash=sha256(args.binary.read_bytes()).hexdigest(),
                  device=args.device, pci=target[1], ranks=len(devices), transport=mpi.transport if mpi else None,
                  results=[], rejected={}, failures={})
    if args.archive_root:
        args.archive_root.mkdir(parents=True, exist_ok=True)
        args.out = Path(tempfile.mkdtemp(prefix="run-", dir=args.archive_root))
    else:
        args.out.mkdir(parents=True)
    print("Run directory", args.out, flush=True)
    for case in selection:
        path = args.out / case.name
        try:
            if case.reject:
                launch(case, path / "gpu", args.binary, target, mpi=mpi)
                report["rejected"][case.name] = case.reject
                print("PASS", case.name, "expected rejection", flush=True)
            else:
                launch(case, path / "cpu", args.binary, None, mpi=mpi)
                blocks = case.name.startswith("blocks_")
                launch(case, path / "gpu", args.binary, target,
                       block_solve="COOPERATIVE" if blocks else None, mpi=mpi)
                result = compare(case, path)
                if case.name.startswith("internal_") and not mpi:
                    control = args.out / case.name.replace("internal_", "control_")
                    if control.exists():
                        for lane in ("cpu", "gpu"):
                            check((control / lane / "field.vtu").read_bytes() == (path / lane / "field.vtu").read_bytes(),
                                  f"Internal marker changed the {lane} solution")
                        result["internal_plane_field_identical"] = True
                validate(result)
                if case.name.startswith("restart_"):
                    result["resumed"] = restart_check(case, path, args.binary, target, mpi=mpi)
                if blocks:
                    result["block_comparison"] = block_check(case, path, args.binary, target, mpi=mpi)
                report["results"].append(result)
                print("PASS", case.name, "max field", f"{max(result['fields'].values()):.3e}", flush=True)
        except (RuntimeError, ValueError, subprocess.SubprocessError, OSError) as err:
            report["failures"][case.name] = str(err)
            print("FAIL", case.name, str(err), file=sys.stderr, flush=True)
        (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    check(not report["failures"], f"{len(report['failures'])}/{len(selection)} cases failed in {args.out}")
    print(f"PASS {len(report['results'])} CPU/GPU cases and {len(report['rejected'])} rejected inputs")


if __name__ == "__main__":
    main()
