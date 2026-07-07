from setuptools import setup
package_name = 'quadruped_sim'
setup(
    name=package_name, version='0.1.0', packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/'+package_name]),
        ('share/'+package_name, ['package.xml']),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='quadbot', maintainer_email='dev@quadbot.local',
    description='MuJoCo sim + gait controller bridge node', license='MIT',
    entry_points={'console_scripts': ['sim_node = quadruped_sim.sim_node:main']},
)
