"""Offline sensitivity test, no ROS, no mower. Run from workspace root."""
from pathlib import Path
import sys
import numpy as np
import cv2
import yaml

root = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(root/'lawn_mower_mission'))
from lawn_mower_mission.grass_model import GrassField

def params(p):
    return yaml.safe_load(p.read_text())['grass_manager']['ros__parameters']

cfg = params(root/'lawn_mower_mission/config/mission.yaml')
ko = np.array(params(next(root.rglob('layout.yaml')))['keep_out']).reshape(-1,3)
occ = (cv2.imread(str(root/'lawn_mower_navigation/maps/lawn.pgm'),0)[::-1] <= 191)*100
print('version,seed,t0,t300,t1086,t1440')
for ver in ['V1','V2','V3']:
    for seed in (7,11,23):
        settings = {} if ver == 'V1' else {k:cfg[k] for k in
            ['base_growth','hotspot_rate','hotspot_growth','hotspot_sigma']}
        if ver == "V3": settings["initial_height"]=(.03,.065)
        f = GrassField(-15,15,-10,10,seed=seed,**settings)
        f.mask_from_occupancy(occ,.05,-16,-11,.35,ko)
        f.seed_overgrown(5)
        counts=[]
        for i in range(7201):
            if i in (0,1500,5430,7200):
                counts.append(len(f.overgrown_patches(.08)))
            f.grow(.2)
        print(ver,seed,*counts,sep=',')
