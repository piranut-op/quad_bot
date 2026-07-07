from setuptools import setup
from glob import glob
package_name = 'quadruped_bringup'
setup(
    name=package_name, version='0.1.0', packages=[],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/'+package_name]),
        ('share/'+package_name, ['package.xml']),
        ('share/'+package_name+'/launch', glob('launch/*.launch.py')),
        ('share/'+package_name+'/rviz', glob('rviz/*.rviz')),
        ('share/'+package_name+'/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='quadbot', maintainer_email='dev@quadbot.local',
    description='Single-command bringup', license='MIT',
)
