cmake_minimum_required(VERSION 3.8)
project(pp_gazebo_plugins)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(pp_proj_interfaces REQUIRED)
find_package(gz-sim8 REQUIRED)
find_package(gz-plugin2 REQUIRED)
find_package(gz-math7 REQUIRED)
find_package(gz-msgs10 REQUIRED)   # aggiunto

add_library(ball_state_system SHARED
  src/ball_state_system.cpp
)

add_library(manipulator_state_system SHARED
  src/manipulator_state_system.cpp
)

target_link_libraries(ball_state_system
  gz-sim8::gz-sim8
  gz-plugin2::gz-plugin2
  gz-math7::gz-math7
  gz-msgs10::gz-msgs10
)

target_link_libraries(manipulator_state_system
  gz-sim8::gz-sim8
  gz-plugin2::gz-plugin2
)

ament_target_dependencies(ball_state_system
  rclcpp
  geometry_msgs
  pp_proj_interfaces
)

ament_target_dependencies(manipulator_state_system
  rclcpp
  std_srvs
)

install(
  TARGETS ball_state_system manipulator_state_system
  LIBRARY DESTINATION lib
)

ament_package()
