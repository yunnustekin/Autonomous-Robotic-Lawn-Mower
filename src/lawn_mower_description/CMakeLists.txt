cmake_minimum_required(VERSION 3.10)
project(lawn_mower_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY urdf launch rviz meshes DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  # Check that the xacro expands to a valid URDF (requires xacro + liburdfdom-tools)
  find_program(XACRO_EXE xacro)
  find_program(CHECK_URDF_EXE check_urdf)
  if(XACRO_EXE AND CHECK_URDF_EXE)
    add_test(NAME urdf_check
      COMMAND sh -c "${XACRO_EXE} ${CMAKE_CURRENT_SOURCE_DIR}/urdf/lawn_mower.urdf.xacro use_gazebo:=false > ${CMAKE_CURRENT_BINARY_DIR}/lawn_mower.urdf && ${CHECK_URDF_EXE} ${CMAKE_CURRENT_BINARY_DIR}/lawn_mower.urdf")
  endif()
endif()

ament_package()
