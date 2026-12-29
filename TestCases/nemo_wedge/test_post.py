#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Check shock extraction and convergence rates on synthetic nested fields."""
import numpy as np
from cuda_nemo_grid_analysis import RefinedWedge, shock, orders, PINF
grids=[]
for dim in [2,3]:
    grids.clear()
    for n in (30,60,120):
        c=RefinedWedge(dim,n,"cpu")
        h=1/n
        p=65000-2.5e6*c.xy[:,1]+h*h*PINF
        m=shock(c,p)
        assert abs(m["y42"]-12-8*h*h)<1e-10 and m["multi35"]==0
        assert abs(m["thickness"]-6.48)<1e-11
        grids.append((c,p,dict(CD=h*h,**m)))
    r=orders(grids)
    for k in ["order_L1","order_L2","order_trap","order_shared","order_GL3","order_y42"]:
        assert abs(r[k]-2)<1e-8,(k,r[k])
    print(dim, "synthetic shock crossing + L1/L2 + exact order 2 passed")
