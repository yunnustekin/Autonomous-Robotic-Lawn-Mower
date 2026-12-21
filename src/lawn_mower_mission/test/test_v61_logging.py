"""V6.1 regression: MissionManager.event() with alternating severities.

Uses the real rclpy logger. The old dynamic dispatch raised
'ValueError: Logger severity cannot be changed between calls.'
"""
import os

import pytest

rclpy = pytest.importorskip('rclpy')


def test_event_alternating_severities_real_rclpy_logger():
    os.environ.setdefault('ROS_DOMAIN_ID', '231')
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    from lawn_mower_mission.mission_manager_node import MissionManager
    rclpy.init()
    node = MissionManager()
    try:
        for lvl in ('warn', 'info', 'error', 'info', 'warning', 'warn', 'info'):
            node.event(f'regression test {lvl}', lvl)
        node.event('no overgrown grass: waiting for new mowing targets')
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_old_dynamic_dispatch_fails_with_real_rclpy_logger():
    """Document the root cause: one call site, changing severity."""
    rclpy.init()
    node = rclpy.create_node('v61_old_pattern')
    try:
        def old_event(level):
            getattr(node.get_logger(), level)('EVENT old pattern')
        old_event('warn')
        with pytest.raises(ValueError, match='severity cannot be changed'):
            old_event('info')
    finally:
        node.destroy_node()
        rclpy.shutdown()
