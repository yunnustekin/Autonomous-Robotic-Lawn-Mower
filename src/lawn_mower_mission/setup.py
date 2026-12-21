from glob import glob

from setuptools import find_packages, setup

package_name = 'lawn_mower_mission'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    extras_require={'test': ['pytest']},
    maintainer='ME48B Team',
    maintainer_email='student@boun.edu.tr',
    description='Mission logic for the autonomous lawn mower: grass growth, route '
                'planning, battery/bin simulation, people detection, visual docking.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'drive_guard = lawn_mower_mission.drive_guard:main',
            'grass_manager = lawn_mower_mission.grass_manager_node:main',
            'robot_state = lawn_mower_mission.robot_state_node:main',
            'people_detector = lawn_mower_mission.people_detector_node:main',
            'docking_server = lawn_mower_mission.docking_node:main',
            'mission_manager = lawn_mower_mission.mission_manager_node:main',
        ],
    },
)
