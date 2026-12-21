"""ArUco marker detection + pose estimation, compatible with OpenCV 4.6 .. 5.x.

Ubuntu 24.04's python3-opencv is 4.6 (old cv2.aruco API); pip/conda builds are
>= 4.7 (ArucoDetector class). Both are supported here.

Marker pose is computed with cv2.solvePnP (estimatePoseSingleMarkers was
removed in recent OpenCV versions).
"""
import math

import cv2
import numpy as np


def _get_dictionary(name='DICT_4X4_50'):
    dict_id = getattr(cv2.aruco, name)
    if hasattr(cv2.aruco, 'getPredefinedDictionary'):
        return cv2.aruco.getPredefinedDictionary(dict_id)
    return cv2.aruco.Dictionary_get(dict_id)  # pragma: no cover (old API)


class MarkerDetector:

    def __init__(self, dictionary='DICT_4X4_50', marker_size=0.18, try_flipped=True):
        self.dictionary = _get_dictionary(dictionary)
        self.marker_size = marker_size
        self.try_flipped = try_flipped
        if hasattr(cv2.aruco, 'ArucoDetector'):
            params = cv2.aruco.DetectorParameters()
            self._detector = cv2.aruco.ArucoDetector(self.dictionary, params)
            self._detect = lambda img: self._detector.detectMarkers(img)[:2]
        else:  # pragma: no cover (OpenCV < 4.7)
            params = cv2.aruco.DetectorParameters_create()
            self._detect = lambda img: cv2.aruco.detectMarkers(
                img, self.dictionary, parameters=params)[:2]
        s = marker_size / 2.0
        # Object points in the marker frame (x right, y up, z out of the marker),
        # order: top-left, top-right, bottom-right, bottom-left (ArUco order).
        self.obj_pts = np.array([[-s, s, 0.0], [s, s, 0.0],
                                 [s, -s, 0.0], [-s, -s, 0.0]], dtype=np.float64)

    def detect(self, gray):
        """Return {id: corners(4,2)} in image coordinates (ArUco corner order).

        If `try_flipped` is set and nothing is found, the mirrored image is
        tried as well; this makes docking robust against a simulator that
        maps the marker texture mirrored. Corners are mapped back to the
        original image and re-ordered so that pose estimation stays correct.
        """
        found = self._detect_raw(gray)
        if found or not self.try_flipped:
            return found
        h, w = gray.shape[:2]
        for flip_code in (1, 0):            # 1: horizontal mirror, 0: vertical
            raw = self._detect_raw(cv2.flip(gray, flip_code))
            for mid, c in raw.items():
                c = c.copy()
                if flip_code == 1:
                    c[:, 0] = (w - 1) - c[:, 0]
                    c = c[[1, 0, 3, 2]]     # TL<->TR, BR<->BL
                else:
                    c[:, 1] = (h - 1) - c[:, 1]
                    c = c[[3, 2, 1, 0]]     # TL<->BL, TR<->BR
                found[mid] = c
            if found:
                break
        return found

    def _detect_raw(self, gray):
        corners, ids = self._detect(gray)
        out = {}
        if ids is not None:
            for c, i in zip(corners, ids.flatten()):
                out[int(i)] = np.asarray(c, dtype=np.float64).reshape(4, 2)
        return out

    def estimate_pose(self, corners, camera_matrix, dist_coeffs=None):
        """Marker pose in the camera optical frame: (rvec, tvec) or None."""
        if dist_coeffs is None:
            dist_coeffs = np.zeros(5)
        # IPPE_SQUARE is the right tool for planar squares but can return a
        # wrong solution for an exactly fronto-parallel view; therefore solve
        # with both methods and keep the one with the smaller reprojection error.
        if not all(np.isfinite(x).all() for x in (corners, camera_matrix, dist_coeffs)):
            return None
        best = None
        flags = [cv2.SOLVEPNP_ITERATIVE]
        if hasattr(cv2, 'SOLVEPNP_IPPE_SQUARE'):
            flags.insert(0, cv2.SOLVEPNP_IPPE_SQUARE)
        for flag in flags:
            try:
                ok, rvec, tvec = cv2.solvePnP(self.obj_pts, corners, camera_matrix,
                                              dist_coeffs, flags=flag)
            except cv2.error:
                continue
            if (not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all()
                    or tvec.flat[2] <= 0):
                continue
            proj, _ = cv2.projectPoints(self.obj_pts, rvec, tvec, camera_matrix, dist_coeffs)
            err = float(np.abs(proj.reshape(4, 2) - corners).max())
            if not math.isfinite(err):
                continue
            if best is None or err < best[0]:
                best = (err, rvec.reshape(3), tvec.reshape(3))
        if best is None or best[0] > 5.0:
            return None
        return best[1], best[2]


def marker_relative_pose(rvec, tvec):
    """Robot-centric docking errors from a marker pose in the optical frame.

    Optical frame: x right, y down, z forward. The marker normal (its +z axis)
    points back toward the camera when the robot faces the marker.

    Returns (distance, lateral, heading):
      distance: forward distance from camera to marker plane centre [m]
      lateral:  signed offset of the camera from the marker normal line,
                expressed in the marker frame, + = robot is to the marker's
                right side as seen by the robot -> robot must move left [m]
      heading:  angle between robot forward axis and the direction pointing
                into the marker (-normal); + = robot must turn left [rad]
    """
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    n = R[:, 2]                     # marker normal in the optical frame
    t = np.asarray(tvec, dtype=np.float64)
    # Work in the horizontal plane of the optical frame: (x right, z forward)
    nx, nz = n[0], n[2]
    # Direction the robot should face = -normal; heading error = angle from
    # camera forward (0, 1) to (-nx, -nz) measured counter-clockwise (left +).
    # In (x right, z fwd) coordinates a left turn is toward -x.
    heading = math.atan2(nx, -nz)
    # Camera position in the marker frame: p_cam = -R^T t
    p = -R.T @ t
    lateral = float(p[0])           # marker x axis (right as seen facing it)
    distance = float(p[2])          # along the normal, in front of the marker
    return distance, lateral, heading
