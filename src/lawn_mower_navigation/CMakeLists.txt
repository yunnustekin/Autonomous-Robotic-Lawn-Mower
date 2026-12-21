cmake_minimum_required(VERSION 3.10)
project(lawn_mower_navigation)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config maps launch DESTINATION share/${PROJECT_NAME})

ament_package()
