"""Grass growth / mowing model (pure numpy, no ROS dependency).

The lawn is discretised into small *cells* (default 0.5 m) that carry a grass
height. Cells are grouped into larger *patches* (default 2 m x 2 m); a patch is
the unit the mission planner reasons about ("overgrown patch -> target").

Growth model
------------
Every cell grows with a slow base rate plus the contribution of random
"growth hotspots". Hotspots appear at random times and places (Poisson
process), boost growth with a Gaussian footprint and expire after a while.
This produces the "grass grows randomly across different patches over time"
behaviour required by the task description.
"""
import math

import numpy as np


class GrassField:

    def __init__(self, x_min, x_max, y_min, y_max, cell_size=0.5, patch_size=2.0,
                 initial_height=(0.03, 0.09), max_height=0.15, cut_height=0.03,
                 base_growth=0.0004, hotspot_rate=0.02, hotspot_growth=0.004,
                 hotspot_sigma=2.0, hotspot_lifetime=(60.0, 180.0), seed=None):
        self.x_min, self.x_max = float(x_min), float(x_max)
        self.y_min, self.y_max = float(y_min), float(y_max)
        self.cell = float(cell_size)
        self.patch = float(patch_size)
        self.nx = int(round((self.x_max - self.x_min) / self.cell))
        self.ny = int(round((self.y_max - self.y_min) / self.cell))
        self.cells_per_patch = int(round(self.patch / self.cell))
        if self.nx % self.cells_per_patch or self.ny % self.cells_per_patch:
            raise ValueError('lawn size must be a multiple of patch_size')
        self.px = self.nx // self.cells_per_patch
        self.py = self.ny // self.cells_per_patch

        self.max_height = max_height
        self.cut_height = cut_height
        self.base_growth = base_growth          # m/s
        self.hotspot_rate = hotspot_rate        # hotspots / s
        self.hotspot_growth = hotspot_growth    # m/s at hotspot centre
        self.hotspot_sigma = hotspot_sigma      # m
        self.hotspot_lifetime = hotspot_lifetime
        self.rng = np.random.default_rng(seed)

        # Cell centre coordinates, shape (ny, nx)  (row = y index, col = x index)
        xs = self.x_min + (np.arange(self.nx) + 0.5) * self.cell
        ys = self.y_min + (np.arange(self.ny) + 0.5) * self.cell
        self.cx, self.cy = np.meshgrid(xs, ys)

        lo, hi = initial_height
        self.height = self.rng.uniform(lo, hi, size=(self.ny, self.nx))
        self.mowable = np.ones((self.ny, self.nx), dtype=bool)
        self.hotspots = []      # list of [x, y, remaining_lifetime]

    # ------------------------------------------------------------------ setup
    def set_mowable_mask(self, mask):
        """mask: bool array (ny, nx); False = obstacle / keep-out (no grass)."""
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != self.height.shape:
            raise ValueError('mask shape mismatch')
        self.mowable = mask
        self.height[~mask] = 0.0

    def mask_from_occupancy(self, occ, resolution, origin_x, origin_y, clearance=0.3,
                            keep_out=(), boundary_patches=0):
        """Build the mowable mask from an occupancy grid (row 0 = origin_y).

        occ: 2D int array, values >= 50 are obstacles, < 0 unknown.
        A cell is mowable if no obstacle lies within `clearance` of its centre
        and it is not inside one of the `keep_out` circles (x, y, r).
        """
        occ = np.asarray(occ)
        blocked = (occ >= 50) | (occ < 0)
        r = int(math.ceil(clearance / resolution))
        mask = np.ones((self.ny, self.nx), dtype=bool)
        h, w = occ.shape
        for j in range(self.ny):
            for i in range(self.nx):
                gx = int((self.cx[j, i] - origin_x) / resolution)
                gy = int((self.cy[j, i] - origin_y) / resolution)
                x0, x1 = max(gx - r, 0), min(gx + r + 1, w)
                y0, y1 = max(gy - r, 0), min(gy + r + 1, h)
                if x0 >= x1 or y0 >= y1 or blocked[y0:y1, x0:x1].any():
                    mask[j, i] = False
        for (kx, ky, kr) in keep_out:
            mask &= np.hypot(self.cx - kx, self.cy - ky) > kr
        # V6: operational boundary margin - the outermost `boundary_patches`
        # rings of patches carry no simulated grass (never targets, not counted
        # in the coverage, no Gazebo tile). Navigation is not affected.
        b = int(boundary_patches) * self.cells_per_patch
        if b > 0:
            mask[:b, :] = False
            mask[-b:, :] = False
            mask[:, :b] = False
            mask[:, -b:] = False
        self.set_mowable_mask(mask)
        return mask

    def seed_overgrown(self, n, height_range=(0.09, 0.13)):
        """Make `n` random valid patches overgrown (so the demo starts with work)."""
        valid = np.argwhere(self.patch_valid())
        if n <= 0 or len(valid) == 0:
            return []
        pick = self.rng.choice(len(valid), size=min(n, len(valid)), replace=False)
        out = []
        for k in pick:
            pj, pi = valid[k]
            sl = self.patch_slice(pi, pj)
            self.height[sl] = np.where(self.mowable[sl],
                                       self.rng.uniform(*height_range, size=self.height[sl].shape),
                                       0.0)
            out.append((int(pi), int(pj)))
        return out

    # --------------------------------------------------------------- dynamics
    def grow(self, dt):
        """Advance grass growth by dt seconds."""
        if dt <= 0.0:
            return
        # spawn new hotspots (Poisson process)
        n_new = self.rng.poisson(self.hotspot_rate * dt)
        for _ in range(n_new):
            hx = self.rng.uniform(self.x_min, self.x_max)
            hy = self.rng.uniform(self.y_min, self.y_max)
            life = self.rng.uniform(*self.hotspot_lifetime)
            self.hotspots.append([hx, hy, life])

        rate = np.full_like(self.height, self.base_growth)
        for hs in self.hotspots:
            d2 = (self.cx - hs[0]) ** 2 + (self.cy - hs[1]) ** 2
            rate += self.hotspot_growth * np.exp(-d2 / (2.0 * self.hotspot_sigma ** 2))
            hs[2] -= dt
        self.hotspots = [hs for hs in self.hotspots if hs[2] > 0.0]

        self.height = np.minimum(self.height + rate * dt, self.max_height)
        self.height[~self.mowable] = 0.0

    def mow(self, x, y, radius):
        """Cut every cell whose centre is within `radius` of (x, y).

        Returns the cut grass volume in m^3 (height removed * cell area).
        """
        sel = (np.hypot(self.cx - x, self.cy - y) <= radius) & self.mowable
        excess = np.clip(self.height[sel] - self.cut_height, 0.0, None)
        self.height[sel] = np.minimum(self.height[sel], self.cut_height)
        return float(excess.sum() * self.cell * self.cell)

    # ---------------------------------------------------------------- queries
    def patch_center(self, pi, pj):
        """Centre (x, y) of patch with column index pi and row index pj."""
        return (self.x_min + (pi + 0.5) * self.patch,
                self.y_min + (pj + 0.5) * self.patch)

    def patch_slice(self, pi, pj):
        c = self.cells_per_patch
        return slice(pj * c, (pj + 1) * c), slice(pi * c, (pi + 1) * c)

    def patch_valid(self, min_fraction=0.5):
        """Bool array (py, px): patch has enough mowable cells to be a target."""
        c = self.cells_per_patch
        frac = self.mowable.reshape(self.py, c, self.px, c).mean(axis=(1, 3))
        return frac >= min_fraction

    def patch_heights(self):
        """Mean grass height over the mowable cells of each patch, (py, px)."""
        c = self.cells_per_patch
        h = self.height.reshape(self.py, c, self.px, c)
        m = self.mowable.reshape(self.py, c, self.px, c)
        cnt = m.sum(axis=(1, 3))
        s = (h * m).sum(axis=(1, 3))
        with np.errstate(invalid='ignore', divide='ignore'):
            mean = np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0)
        return mean

    def overgrown_patches(self, threshold, min_fraction=0.5, exclude=()):
        """List (pi, pj, x, y, mean_height) of patches above threshold.

        Sorted tallest first. `exclude` is a set of (pi, pj) to skip (blacklist).
        """
        heights = self.patch_heights()
        valid = self.patch_valid(min_fraction)
        out = []
        for pj in range(self.py):
            for pi in range(self.px):
                if valid[pj, pi] and heights[pj, pi] >= threshold and (pi, pj) not in exclude:
                    x, y = self.patch_center(pi, pj)
                    out.append((pi, pj, x, y, float(heights[pj, pi])))
        out.sort(key=lambda t: -t[4])
        return out

    def coverage_waypoints(self, pi, pj, swath=0.5, is_free=None, margin=0.25):
        """Boustrophedon (lawnmower stripe) waypoints that cover one patch.

        Stripes run along x; `swath` is the blade cutting width. Waypoints
        for which `is_free(x, y)` is False are dropped.
        """
        x0 = self.x_min + pi * self.patch + margin
        x1 = self.x_min + (pi + 1) * self.patch - margin
        y_start = self.y_min + pj * self.patch
        n = max(1, int(round(self.patch / swath)))
        pts = []
        for k in range(n):
            y = y_start + (k + 0.5) * (self.patch / n)
            row = [(x0, y), (x1, y)] if k % 2 == 0 else [(x1, y), (x0, y)]
            pts.extend(row)
        if is_free is not None:
            pts = [p for p in pts if is_free(p[0], p[1])]
        return pts

    def mowed_fraction(self, threshold):
        """Fraction of mowable area whose height is below threshold."""
        m = self.mowable
        if not m.any():
            return 1.0
        return float((self.height[m] < threshold).mean())
