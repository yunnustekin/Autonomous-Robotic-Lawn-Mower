"""Shared ROS helpers for the mission nodes."""
from geometry_msgs.msg import PoseStamped
import numpy as np
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time

from .geometry import quaternion_to_yaw, yaw_to_quaternion

# QoS used by nav2 map_server for /map (latched)
MAP_QOS = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)


def lookup_pose2d(tf_buffer, target_frame, source_frame, timeout=0.0):
    """(x, y, yaw) of source_frame in target_frame, or None if unavailable."""
    try:
        t = tf_buffer.lookup_transform(target_frame, source_frame, Time(),
                                       timeout=Duration(seconds=timeout))
    except Exception:  # noqa: BLE001 (tf2 raises several exception types)
        return None
    tr = t.transform.translation
    q = t.transform.rotation
    return tr.x, tr.y, quaternion_to_yaw(q.x, q.y, q.z, q.w)


def make_pose_stamped(x, y, yaw, frame_id='map', stamp=None):
    p = PoseStamped()
    p.header.frame_id = frame_id
    if stamp is not None:
        p.header.stamp = stamp
    p.pose.position.x = float(x)
    p.pose.position.y = float(y)
    qx, qy, qz, qw = yaw_to_quaternion(yaw)
    p.pose.orientation.x = qx
    p.pose.orientation.y = qy
    p.pose.orientation.z = qz
    p.pose.orientation.w = qw
    return p


def occupancy_to_array(msg):
    """nav_msgs/OccupancyGrid -> (array[h, w], resolution, origin_x, origin_y)."""
    arr = np.asarray(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
    o = msg.info.origin.position
    return arr, msg.info.resolution, o.x, o.y


def image_to_gray(msg):
    """sensor_msgs/Image -> uint8 grayscale numpy array (no cv_bridge needed)."""
    enc = msg.encoding.lower()
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc in ('mono8', '8uc1'):
        return buf.reshape(msg.height, msg.step)[:, :msg.width].copy()
    if enc in ('rgb8', 'bgr8', '8uc3'):
        img = buf.reshape(msg.height, msg.step)[:, :msg.width * 3]
        img = img.reshape(msg.height, msg.width, 3).astype(np.float32)
        r, g, b = (img[..., 0], img[..., 1], img[..., 2]) if enc == 'rgb8' else \
            (img[..., 2], img[..., 1], img[..., 0])
        return (0.299 * r + 0.587 * g + 0.114 * b).astype(np.uint8)
    if enc in ('rgba8', 'bgra8'):
        img = buf.reshape(msg.height, msg.step)[:, :msg.width * 4]
        img = img.reshape(msg.height, msg.width, 4)[..., :3].astype(np.float32)
        return img.mean(axis=2).astype(np.uint8)
    raise ValueError(f'unsupported image encoding {msg.encoding}')
