cmake_minimum_required(VERSION 3.10)
project(lawn_mower_gazebo)

find_package(ament_cmake REQUIRED)

install(DIRECTORY worlds models config launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_program(GZ_EXE gz)
  if(GZ_EXE)
    add_test(NAME world_sdf_check
      COMMAND ${CMAKE_COMMAND} -E env SDF_PATH=${CMAKE_CURRENT_SOURCE_DIR}/models
              ${GZ_EXE} sdf -k ${CMAKE_CURRENT_SOURCE_DIR}/worlds/lawn.sdf)
  endif()
endif()

ament_package()
