import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from grid_astar_planner import GridAStarPlanner
import math

with TemporaryDirectory() as tmp:
    res=.12
    xs=np.arange(0,5.04,res)
    ys=np.arange(0,5.04,res)
    occ=np.zeros((len(ys),len(xs)),dtype=bool)
    # vertical block wall, from y 1.6 to 3.4, x2 to 2.4
    for iy,y in enumerate(ys):
        for ix,x in enumerate(xs):
            if 1.65<=y<=3.45 and 1.95<=x<=2.4:
                occ[iy,ix]=True
    p=Path(tmp)/'test.npz'
    np.savez_compressed(p,xs=xs,ys=ys,occupied=occ,resolution=res)
    planner=GridAStarPlanner(p)
    pose=(.72,2.40,0.4)
    wpworld=np.column_stack([np.linspace(1.00,4.20,10),np.full(10,2.4)])
    xy=(wpworld-np.asarray(pose[:2]))@np.array([[math.cos(.4),-math.sin(.4)],[math.sin(.4),math.cos(.4)]])
    raw=np.column_stack([xy,np.zeros(10)])
    ans=planner.plan(raw,pose)
    print('Detour', planner.last_status, planner.last_nodes, planner.last_path_length_m,'wps',len(ans) if ans else None)
    assert planner.last_status=='astar_detour' and ans is not None
    rot=np.array([[math.cos(.4),-math.sin(.4)],[math.sin(.4),math.cos(.4)]])
    reverse=np.asarray([p[:2] for p in ans])@rot.T+np.array(pose[:2])
    assert planner.grid.path_free(np.vstack((pose[:2],reverse)))
    print('Local/world last point:',reverse[-1], 'target:',wpworld[-1])
    assert np.linalg.norm(reverse[-1]-wpworld[-1])<1e-6
    safe_wp=[(.1,0,0),(.2,0,0)]
    result=planner.plan(safe_wp,(0.72,0.72,0))
    print('Original',planner.last_status)
    assert planner.last_status=='original_safe'
    outside=planner.plan([(100,0,0)],(.72,.72,0))
    print('Outside',planner.last_status)
    assert outside is None and planner.last_status=='goal_outside_map'
    wallgoal=planner.plan([(2.22-.72,2.40-.72,0)],(.72,.72,0))
    print('Goal projected',planner.last_status,planner.last_goal_projected)
    assert wallgoal is not None and planner.last_goal_projected
print('ALL TESTS PASSED')
