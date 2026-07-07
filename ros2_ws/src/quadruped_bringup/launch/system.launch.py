"""Single-command bringup — hybrid ROS 2 quadruped, with Mapping / Navigation modes.

    ros2 launch quadruped_bringup system.launch.py                     # mapping (default)
    ros2 launch quadruped_bringup system.launch.py mode:=navigation map:=<name>
    ros2 launch quadruped_bringup system.launch.py rviz:=true viewer:=false

Always starts the sim-bridge (opens the MuJoCo viewer + is the /clock source), the
autonomy node, and the GUI bridge (http://127.0.0.1:8080). In `mapping` mode it adds
slam_toolbox (online_async) building a savable map + owning map->odom. In
`navigation` mode it adds nav2 map_server (loads maps/<name>) + AMCL localizing
against it. The sim node runs use_sim_time=false (clock source); all others true.
Ctrl+C stops everything.
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, LogInfo, SetEnvironmentVariable,
                            TimerAction, ExecuteProcess)
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    root = os.environ.get("QUADBOT_ROOT", "/home/piranut/quad_bot")
    share = get_package_share_directory("quadruped_bringup")
    rviz_cfg = os.path.join(share, "rviz", "quadruped.rviz")
    slam_cfg = os.path.join(share, "config", "slam_mapping.yaml")
    nav_cfg = os.path.join(share, "config", "nav_localization.yaml")

    viewer = LaunchConfiguration("viewer")
    use_rviz = LaunchConfiguration("rviz")
    mode = LaunchConfiguration("mode")
    mapname = LaunchConfiguration("map")
    is_mapping = IfCondition(PythonExpression(["'", mode, "' == 'mapping'"]))
    is_nav = IfCondition(PythonExpression(["'", mode, "' == 'navigation'"]))
    map_yaml = PathJoinSubstitution([root, "maps", PythonExpression(["'", mapname, "' + '.yaml'"])])

    sim = Node(package="quadruped_sim", executable="sim_node", name="sim_node", output="screen",
               parameters=[{"viewer": ParameterValue(viewer, value_type=bool), "use_sim_time": False}])
    autonomy = TimerAction(period=3.0, actions=[Node(
        package="quadruped_autonomy", executable="autonomy_node", name="autonomy_node",
        output="screen", parameters=[{"use_sim_time": True}])])
    gui = TimerAction(period=3.0, actions=[Node(
        package="quadruped_gui_bridge", executable="gui_node", name="gui_node",
        output="screen", parameters=[{"use_sim_time": True}])])

    # --- Mapping: slam_toolbox online_async ---
    slam = TimerAction(period=4.0, actions=[Node(
        package="slam_toolbox", executable="async_slam_toolbox_node", name="slam_toolbox",
        output="screen", parameters=[slam_cfg, {"use_sim_time": True}], condition=is_mapping)])

    # --- Navigation: nav2 map_server + AMCL (+ lifecycle manager) ---
    map_server = Node(
        package="nav2_map_server", executable="map_server", name="map_server", output="screen",
        parameters=[{"use_sim_time": True, "yaml_filename": map_yaml, "frame_id": "map"}],
        condition=is_nav)
    amcl = Node(
        package="nav2_amcl", executable="amcl", name="amcl", output="screen",
        parameters=[nav_cfg, {"use_sim_time": True}], condition=is_nav)
    lifecycle = TimerAction(period=4.0, actions=[Node(
        package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_loc",
        output="screen", condition=is_nav,
        parameters=[{"use_sim_time": True, "autostart": True, "node_names": ["map_server", "amcl"]}])])

    rviz = Node(package="rviz2", executable="rviz2", name="rviz2", output="log",
                arguments=["-d", rviz_cfg], parameters=[{"use_sim_time": True}],
                condition=IfCondition(use_rviz))

    # Auto-open the operator GUI in the default browser once it is actually
    # listening, so the URL never has to be found in the scrolling launch log.
    # Polls the port (up to ~45 s) so it opens exactly when the server is ready.
    open_gui_py = (
        "import socket, time, webbrowser\n"
        "url = 'http://127.0.0.1:8080'\n"
        "deadline = time.time() + 45\n"
        "while time.time() < deadline:\n"
        "    try:\n"
        "        socket.create_connection(('127.0.0.1', 8080), 1).close()\n"
        "    except OSError:\n"
        "        time.sleep(0.5); continue\n"
        "    try:\n"
        "        webbrowser.open(url)\n"
        "        print('\\n  >>> opened the Operator GUI in your browser: ' + url + '\\n')\n"
        "    except Exception as e:\n"
        "        print('  (could not auto-open a browser: %s) -> open %s yourself' % (e, url))\n"
        "    break\n"
    )
    open_browser = ExecuteProcess(
        cmd=["python3", "-c", open_gui_py], output="screen",
        condition=IfCondition(LaunchConfiguration("browser")))

    return LaunchDescription([
        DeclareLaunchArgument("viewer", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("mode", default_value="drive",
                              description="drive (default: core system, current behavior) | "
                                          "mapping (adds slam_toolbox) | navigation (adds amcl on a saved map)"),
        DeclareLaunchArgument("map", default_value="",
                              description="map name in maps/<name>.yaml for navigation mode"),
        DeclareLaunchArgument("browser", default_value="true",
                              description="auto-open the operator GUI in the default browser"),
        SetEnvironmentVariable("QUADBOT_ROOT", root),
        SetEnvironmentVariable("MUJOCO_GL", "egl"),
        SetEnvironmentVariable("QUADBOT_MODE", mode),
        SetEnvironmentVariable("QUADBOT_MAP", mapname),
        sim, autonomy, gui, slam, map_server, amcl, lifecycle, rviz, open_browser,
        TimerAction(period=8.0, actions=[LogInfo(msg=[
            "\n  ============================================================\n",
            "   Quad-Bot up in ", mode, " mode.\n",
            "   >>> Operator GUI:  http://127.0.0.1:8080  <<<\n",
            "   (opening it in your browser automatically; browser:=false to skip)\n",
            "   MuJoCo viewer open.  Ctrl+C stops everything.\n",
            "  ============================================================\n"])]),
    ])
