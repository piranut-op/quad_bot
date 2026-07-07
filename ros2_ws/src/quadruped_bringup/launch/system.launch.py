"""Single-command bringup for the hybrid ROS 2 quadruped system.

    ros2 launch quadruped_bringup system.launch.py            # viewer + web GUI
    ros2 launch quadruped_bringup system.launch.py rviz:=true # + RViz2
    ros2 launch quadruped_bringup system.launch.py viewer:=false

Starts the sim-bridge (opens the MuJoCo viewer), the autonomy node, and the GUI
bridge (serves http://127.0.0.1:8080). The sim node is the /clock source
(use_sim_time=false); every other node runs use_sim_time:=true. Ctrl+C shuts all
of them down (each Node action is a tracked child process).
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    root = os.environ.get("QUADBOT_ROOT", "/home/piranut/quad_bot")
    rviz_cfg = os.path.join(get_package_share_directory("quadruped_bringup"), "rviz", "quadruped.rviz")
    viewer = LaunchConfiguration("viewer")
    use_rviz = LaunchConfiguration("rviz")

    sim = Node(
        package="quadruped_sim", executable="sim_node", name="sim_node", output="screen",
        parameters=[{"viewer": ParameterValue(viewer, value_type=bool), "use_sim_time": False}])
    # start autonomy + GUI slightly after the sim so /clock is already flowing
    autonomy = TimerAction(period=3.0, actions=[Node(
        package="quadruped_autonomy", executable="autonomy_node", name="autonomy_node",
        output="screen", parameters=[{"use_sim_time": True}])])
    gui = TimerAction(period=3.0, actions=[Node(
        package="quadruped_gui_bridge", executable="gui_node", name="gui_node",
        output="screen", parameters=[{"use_sim_time": True}])])
    rviz = Node(
        package="rviz2", executable="rviz2", name="rviz2", output="log",
        arguments=["-d", rviz_cfg], parameters=[{"use_sim_time": True}],
        condition=IfCondition(use_rviz))

    return LaunchDescription([
        SetEnvironmentVariable("QUADBOT_ROOT", root),
        SetEnvironmentVariable("MUJOCO_GL", "egl"),
        DeclareLaunchArgument("viewer", default_value="true",
                              description="open the interactive MuJoCo viewer window"),
        DeclareLaunchArgument("rviz", default_value="false",
                              description="also launch RViz2 with the provided config"),
        sim, autonomy, gui, rviz,
        TimerAction(period=7.0, actions=[LogInfo(msg=(
            "\n"
            "  ============================================================\n"
            "   Quad-Bot ROS 2 system is up.\n"
            "   >>> Operator GUI:  http://127.0.0.1:8080  <<<\n"
            "   MuJoCo viewer window is open (viewer:=false to disable).\n"
            "   rviz:=true to add RViz2.  Ctrl+C stops everything.\n"
            "  ============================================================\n"))]),
    ])
