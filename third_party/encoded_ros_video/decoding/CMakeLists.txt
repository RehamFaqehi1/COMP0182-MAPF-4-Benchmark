cmake_minimum_required(VERSION 3.16)
project(ros_video_decoder)

find_package(ament_cmake REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(ffmpeg_encoder_decoder REQUIRED)
find_package(ffmpeg_image_transport_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS aruco core imgproc)
find_package(rcl_interfaces REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(Threads REQUIRED)
find_package(yaml_cpp_vendor REQUIRED)
find_package(yaml-cpp REQUIRED)
include(cmake/third_party/extern/json.cmake)

add_library(decoder SHARED src/decoder.cpp)
set_target_properties(decoder PROPERTIES OUTPUT_NAME ros_video_decoder)
ament_target_dependencies(decoder PUBLIC ffmpeg_encoder_decoder ffmpeg_image_transport_msgs sensor_msgs)

add_library(aruco SHARED src/aruco_processor.cpp src/aruco_worker.cpp)
set_target_properties(aruco PROPERTIES OUTPUT_NAME ros_video_aruco)
ament_target_dependencies(aruco PUBLIC ffmpeg_image_transport_msgs sensor_msgs rclcpp cv_bridge)
target_link_libraries(aruco PUBLIC ${OpenCV_LIBS} PRIVATE yaml-cpp Threads::Threads nlohmann_json::nlohmann_json)

foreach(target decoder aruco)
  target_compile_features(${target} PUBLIC cxx_std_17)
  target_include_directories(${target} PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>")
endforeach()

add_executable(decoder_node src/decoder_node.cpp)
set_target_properties(decoder_node PROPERTIES OUTPUT_NAME decoder)
ament_target_dependencies(decoder_node PUBLIC rclcpp rcl_interfaces std_msgs)
target_link_libraries(decoder_node PRIVATE decoder aruco)

install(TARGETS decoder aruco EXPORT export_ros_video_decoder LIBRARY DESTINATION lib)
install(TARGETS decoder_node DESTINATION lib/${PROJECT_NAME})
install(FILES include/ros_video_decoder/decoder.hpp include/ros_video_decoder/types.hpp
  DESTINATION include/ros_video_decoder)
ament_export_targets(export_ros_video_decoder HAS_LIBRARY_TARGET)
ament_export_dependencies(ffmpeg_encoder_decoder ffmpeg_image_transport_msgs sensor_msgs rclcpp cv_bridge OpenCV)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_ros REQUIRED)
  ament_add_ros_isolated_gtest(test_decoder test/test_decoder.cpp TIMEOUT 45)
  target_compile_definitions(test_decoder PRIVATE
    TEST_MEDIA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/data" DECODER_NODE_PATH="$<TARGET_FILE:decoder_node>")
  add_dependencies(test_decoder decoder_node)
  ament_target_dependencies(test_decoder rclcpp)
  target_link_libraries(test_decoder decoder)
  ament_add_gtest(test_aruco_processor test/test_aruco_processor.cpp)
  target_compile_definitions(test_aruco_processor PRIVATE TEST_MEDIA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/data")
  target_link_libraries(test_aruco_processor aruco nlohmann_json::nlohmann_json)
endif()
ament_package()
