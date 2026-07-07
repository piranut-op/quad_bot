from setuptools import setup
package_name = 'quadruped_gui_bridge'
setup(
    name=package_name, version='0.1.0', packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/'+package_name]),
        ('share/'+package_name, ['package.xml']),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='quadbot', maintainer_email='dev@quadbot.local',
    description='Web GUI backend as an rclpy node', license='MIT',
    entry_points={'console_scripts': ['gui_node = quadruped_gui_bridge.gui_node:main']},
)
