cmake_minimum_required(VERSION 3.8)
project(quadruped_interfaces)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/AddWaypoint.srv"
  "srv/AddZone.srv"
  "srv/Snapshot.srv"
  "action/RunMission.action"
  DEPENDENCIES std_msgs
)
ament_package()
