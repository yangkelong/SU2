# SPDX-License-Identifier: LGPL-2.1-or-later
"""Measure a captured front without using the fitted solution to locate it."""
import math
import numpy as np

from cuda_nemo_grid_analysis import crossing, profile
from cuda_nemo_air5 import MASS
from reference.verify import STATIONS, angles, require


def position(y, p):
    require(np.all(np.isfinite(p)) and np.all(np.diff(y) > 0), "Invalid pressure section")
    ys, count = crossing(y, p, 35000.)
    require(count == 1 and p[0] > 35000. > p[-1], f"Expected one downstream-to-upstream 35 kPa crossing, got {count}")
    return float(ys)


def behind(y, p, ys, start=4):
    """Extrapolate to the captured front excluding the shock-capturing stencil."""
    distance = (ys-y)/(y[1]-y[0])
    ix = (distance >= start) & (distance <= start+6)
    require(ix.sum() >= 6, "Insufficient post-shock data for a one-sided fit")
    return float(np.polyfit(distance[ix], p[ix], 1)[1])


def equal_area(y, p, mass_flux):
    """Fit a discontinuity preserving the integral of rho*u, on refined meshes only."""
    i = np.argmax(-np.diff(p))
    require(i >= 9 and i+10 < len(y), "Insufficient smooth states for mass flux fit")
    h = y[1]-y[0]
    center = (y[i]+y[i+1])/2
    z = (y-center)/h
    down, up = slice(i-9, i-3), slice(i+5, i+11)
    left = np.polyint(np.polyfit(z[down], mass_flux[down], 1))
    right = np.polyint(np.polyfit(z[up], mass_flux[up], 1))
    lo, hi = i-5, i+6
    total = .5*(mass_flux[lo]+mass_flux[hi])+mass_flux[lo+1:hi].sum()

    def defect(at):
        return np.polyval(left-right, at)+np.polyval(right, z[hi])-np.polyval(left, z[lo])-total

    lower, upper = -2., 2.
    require(defect(lower) < 0 < defect(upper), "Cannot bracket equal-area discontinuity")
    for _ in range(48):
        mid = (lower+upper)*.5
        if defect(mid) < 0:
            lower = mid
        else:
            upper = mid
    return float(center+mid*h)


def jump(p, u, v, density, beta):
    """Frozen Rankine-Hugoniot pressure using only measured upstream state and local angle."""
    mol = density/MASS
    gamma = 1+mol.sum()/(mol @ [2.5, 2.5, 2.5, 1.5, 1.5])
    b = math.radians(beta)
    un = u*math.sin(b)-v*math.cos(b)
    mn2 = density.sum()*un**2/(gamma*p)
    require(un > 0 and mn2 > 1, "Expected a compressive shock")
    return float(p*(1+2*gamma/(gamma+1)*(mn2-1)))


def measure(case, field):
    """Extract 2-D or midspan quantities, in mm and Pa. Field ordering follows read_field()."""
    require(case.nx in (120, 240), "No validated wedge tolerances for this grid")
    y35, spacing, area = [], [], []
    for x in STATIONS:
        y, p = profile(case, field[:, 11], x)
        ys = position(y, p)
        y35.append(ys)
        spacing.append(float(y[1]-y[0]))
        if case.nx == 240:
            area.append(equal_area(y, p, profile(case, field[:, 5], x)[1]))
    fit, local = angles(y35)
    y, p = profile(case, field[:, 11], 42.)
    ys = y35[STATIONS.index(42)]
    require(y[0] < 8 < ys < 15 < y[-1], "Pressure probes straddle the wrong regions")

    def sample(column, at):
        return float(np.interp(at, y, profile(case, field[:, column], 42.)[1]))

    p1 = sample(11, 15.)
    species = np.array([sample(k, 15.) for k in range(5)])
    rh = jump(p1, sample(14, 15.), sample(15, 15.), species, local)
    result = dict(y_mm=y35, spacing_mm=spacing, beta_fit_deg=fit, beta_local_deg=local,
                  y42_mm=ys, p1_Pa=p1, p2_Pa=behind(y, p, ys), jump_Pa=rh,
                  wall_Pa=float(p[0]), p8_Pa=sample(11, 8.), Tv8_K=sample(13, 8.), Y_O8=sample(22, 8.),
                  peak_Pa=float(p.max()), peak_y_mm=float(y[p.argmax()]),
                  p2_3_9_Pa=behind(y, p, ys, 3), p2_5_11_Pa=behind(y, p, ys, 5))
    if area:
        result["area_mm"] = area
        result["area_fit_deg"], result["area_local_deg"] = angles(area)
    return result


def compare(measured, reference, nx):
    """Generate every acceptance check before deciding pass/fail. Relative errors are fractions."""
    require(list(reference["x_mm"]) == list(STATIONS), "Unexpected reference stations")
    checks = {}
    fine = nx == 240

    def test(key, target, limit, relative=False, value=None):
        q = measured[key] if value is None else value
        error = abs(q/target-1) if relative else abs(q-target)
        checks[key] = dict(value=q, reference=target, kind="relative" if relative else "absolute",
                           error=error, limit=limit, passed=bool(error <= limit))

    def max_cells(key):
        require(len(measured[key]) == len(reference["y_mm"]) == len(measured["spacing_mm"]) == len(STATIONS),
                "Incomplete station comparison")
        return max(abs(a-b)/h for a, b, h in zip(measured[key], reference["y_mm"], measured["spacing_mm"]))

    test("max_error_cells", 0., .45 if fine else .5, value=max_cells("y_mm"))
    test("y42_mm", reference["y42_mm"], .10 if fine else .20)
    test("beta_fit_deg", reference["beta_fit_deg"], .15 if fine else .23)
    test("beta_local_deg", reference["beta_local_deg"], .10 if fine else .16)
    test("p2_Pa", reference["p2_Pa"], .006 if fine else .01, True)
    test("jump_Pa", reference["p2_Pa"], .01 if fine else .015, True)
    test("p1_Pa", reference["p1_Pa"], .003, True)
    test("wall_Pa", reference["wall_Pa"], .003 if fine else .005, True)
    test("p8_Pa", reference["p8_Pa"], .003 if fine else .006, True)
    # Pressure alone is insensitive to removing chemistry at this state.
    test("Tv8_K", reference["Tv8_K"], .01, True)
    test("Y_O8", reference["Y_O8"], .08, True)
    if fine:
        test("area_max_cells", 0., .25, value=max_cells("area_mm"))
        test("area_fit_deg", reference["beta_fit_deg"], .08)
        test("area_local_deg", reference["beta_local_deg"], .08)
    return checks
