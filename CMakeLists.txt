cmake_minimum_required(VERSION 3.0.2)
project(lidar_obstacle_detector)

## Compile as C++11, supported in ROS Kinetic and newer
add_compile_options(-std=c++14 -O3)

## std::async multithreaded ground segmentation needs pthreads
find_package(Threads REQUIRED)

## Find catkin macros and libraries
## if COMPONENTS list like find_package(catkin REQUIRED COMPONENTS xyz)
## is used, also find other catkin packages
find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  std_msgs
  pcl_ros
  tf2_ros
  tf2_geometry_msgs
  dynamic_reconfigure
  pluginlib
  rviz
##  autoware_msgs
##  jsk_recognition_msgs
  message_generation
  visualization_msgs
  sensor_msgs
  nav_msgs
  cv_bridge
  image_transport
  message_filters
)

## 图像融合：OpenCV 必需（投影/去畸变）；推理后端自动探测——
##   CUDA+TensorRT → TRT 后端；否则 CANN(昇腾 ACL) → Ascend 后端；
##   都没有 → 节点编译为无推理后端（LIDAR_YOLO_INFER 未定义），运行降级为全 pillar 不跟踪
find_package(OpenCV REQUIRED)

set(TENSORRT_ROOT "" CACHE PATH "TensorRT install root (contains include/ and lib/)")
option(YOLO_TENSORRT "Build TensorRT YOLO inference backend" ON)

if(YOLO_TENSORRT)
  find_package(CUDA QUIET)
  find_path(TRT_INCLUDE_DIR NvInfer.h
    HINTS ${TENSORRT_ROOT}/include /usr/include/x86_64-linux-gnu /usr/include /usr/local/include)
  find_library(TRT_NVINFER nvinfer
    HINTS ${TENSORRT_ROOT}/targets/x86_64-linux-gnu/lib ${TENSORRT_ROOT}/lib
          /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/lib)
  find_library(TRT_NVONNXPARSER nvonnxparser
    HINTS ${TENSORRT_ROOT}/targets/x86_64-linux-gnu/lib ${TENSORRT_ROOT}/lib
          /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/lib)
  if(CUDA_FOUND AND TRT_INCLUDE_DIR AND TRT_NVINFER AND TRT_NVONNXPARSER AND CUDA_NVCC_EXECUTABLE)
    set(YOLO_TRT_AVAILABLE ON)
    # GPU 架构（RTX 5070=Blackwell sm_120；其他卡用 -DCUDA_ARCH_BIN=xx 覆盖）
    set(CUDA_ARCH_BIN "120" CACHE STRING "GPU compute capability for nvcc (e.g. 120, 89, 75)")
    set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -gencode arch=compute_${CUDA_ARCH_BIN},code=sm_${CUDA_ARCH_BIN}")
    message(STATUS "TensorRT YOLO backend: ON (nvcc=${CUDA_NVCC_EXECUTABLE}, TRT=${TRT_NVINFER}, sm_${CUDA_ARCH_BIN})")
  else()
    set(YOLO_TRT_AVAILABLE OFF)
    message(STATUS "TensorRT YOLO backend: OFF (CUDA=${CUDA_FOUND}, NvInfer.h=${TRT_INCLUDE_DIR})")
  endif()
endif()

## 昇腾后端探测（无 CUDA/TRT 的机器：银河麒麟 aarch64 + Atlas 310P 等）
if(NOT YOLO_TRT_AVAILABLE)
  set(ASCEND_ROOT "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN toolkit installation")
  find_path(ASCEND_INCLUDE_DIR acl/acl.h HINTS ${ASCEND_ROOT} PATH_SUFFIXES include)
  find_library(ASCEND_ACL_LIBRARY ascendcl HINTS ${ASCEND_ROOT} PATH_SUFFIXES lib64 lib)
  if(ASCEND_INCLUDE_DIR AND ASCEND_ACL_LIBRARY)
    set(YOLO_ASCEND_AVAILABLE ON)
    message(STATUS "Ascend YOLO backend: ON (acl=${ASCEND_INCLUDE_DIR}, lib=${ASCEND_ACL_LIBRARY})")
  else()
    set(YOLO_ASCEND_AVAILABLE OFF)
    message(STATUS "Ascend YOLO backend: OFF (acl.h=${ASCEND_INCLUDE_DIR}, ascendcl=${ASCEND_ACL_LIBRARY}) — fusion degrades to pillars-only")
  endif()
endif()

## System dependencies are found with CMake's conventions
# find_package(Boost REQUIRED COMPONENTS system)


## Uncomment this if the package has a setup.py. This macro ensures
## modules and global scripts declared therein get installed
## See http://ros.org/doc/api/catkin/html/user_guide/setup_dot_py.html
# catkin_python_setup()

################################################
## Declare ROS messages, services and actions ##
################################################

## To declare and build messages, services or actions from within this
## package, follow these steps:
## * Let MSG_DEP_SET be the set of packages whose message types you use in
##   your messages/services/actions (e.g. std_msgs, actionlib_msgs, ...).
## * In the file package.xml:
##   * add a build_depend tag for "message_generation"
##   * add a build_depend and a exec_depend tag for each package in MSG_DEP_SET
##   * If MSG_DEP_SET isn't empty the following dependency has been pulled in
##     but can be declared for certainty nonetheless:
##     * add a exec_depend tag for "message_runtime"
## * In this file (CMakeLists.txt):
##   * add "message_generation" and every package in MSG_DEP_SET to
##     find_package(catkin REQUIRED COMPONENTS ...)
##   * add "message_runtime" and every package in MSG_DEP_SET to
##     catkin_package(CATKIN_DEPENDS ...)
##   * uncomment the add_*_files sections below as needed
##     and list every .msg/.srv/.action file to be processed
##   * uncomment the generate_messages entry below
##   * add every package in MSG_DEP_SET to generate_messages(DEPENDENCIES ...)

## Generate messages in the 'msg' folder
# add_message_files(
#   FILES
#   Message1.msg
#   Message2.msg
# )
add_message_files(DIRECTORY msg
  FILES
  DetectedObject.msg
  DetectedObjectArray.msg
  Vech_state.msg
  Localization.msg
  Ins.msg
)

generate_messages(
  DEPENDENCIES
  std_msgs
  geometry_msgs
  sensor_msgs
  visualization_msgs
  nav_msgs
)
## Generate services in the 'srv' folder
# add_service_files(
#   FILES
#   Service1.srv
#   Service2.srv
# )

## Generate actions in the 'action' folder
# add_action_files(
#   FILES
#   Action1.action
#   Action2.action
# )

## Generate added messages and services with any dependencies listed here
# generate_messages(
#   DEPENDENCIES
#   std_msgs
# )

################################################
## Declare ROS dynamic reconfigure parameters ##
################################################

## To declare and build dynamic reconfigure parameters within this
## package, follow these steps:
## * In the file package.xml:
##   * add a build_depend and a exec_depend tag for "dynamic_reconfigure"
## * In this file (CMakeLists.txt):
##   * add "dynamic_reconfigure" to
##     find_package(catkin REQUIRED COMPONENTS ...)
##   * uncomment the "generate_dynamic_reconfigure_options" section below
##     and list every .cfg file to be processed

## Generate dynamic reconfigure parameters in the 'cfg' folder
generate_dynamic_reconfigure_options(
  cfg/obstacle_detector.cfg
)

###################################
## catkin specific configuration ##
###################################
## The catkin_package macro generates cmake config files for your package
## Declare things to be passed to dependent projects
## INCLUDE_DIRS: uncomment this if your package contains header files
## LIBRARIES: libraries you create in this project that dependent projects also need
## CATKIN_DEPENDS: catkin_packages dependent projects also need
## DEPENDS: system dependencies of this project that dependent projects also need
catkin_package(
  INCLUDE_DIRS include
  LIBRARIES lidar_obstacle_detector obstacle_reconfigure_panel
##  CATKIN_DEPENDS roscpp rospy std_msgs pcl_ros tf2_ros tf2_geometry_msgs dynamic_reconfigure autoware_msgs jsk_recognition_msgs message_generation message_runtime visualization_msgs sensor_msgs
  CATKIN_DEPENDS roscpp rospy std_msgs pcl_ros tf2_ros tf2_geometry_msgs dynamic_reconfigure message_generation message_runtime visualization_msgs sensor_msgs nav_msgs rviz
  DEPENDS system_lib
)

###########
## Build ##
###########

## Specify additional locations of header files
## Your package locations should be listed before other locations
include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${dynamic_reconfigure_PACKAGE_PATH}/cmake/cfgbuild.cmake
)

## ---- 各模块：头文件在 include/<模块>/，实现在 src/<模块>/，各编成一个静态库 ----
## 模板类的实现放在 .cpp 里并对 PointXYZILID 显式实例化（节点只用这一种点类型）

## 多目标跟踪库（移植自 cbb/移植版 object_tracker，源码原样；其 main.cpp 为测试程序不移植）
add_library(object_tracker STATIC
  src/object_tracker/Hungarian.cpp
  src/object_tracker/IDManager.cpp
  src/object_tracker/objecttracker.cpp
  src/object_tracker/size_kf.cpp
  src/object_tracker/tools.cpp
  src/object_tracker/ukf.cpp
)
target_include_directories(object_tracker PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

## FugSeg 地面分割（github.com/Leo-YuLi/FugSeg，MIT，T-ITS 2026）。
## 只编算法本体；dataset.cpp/utils.cpp 是 KITTI 读取与文件遍历（依赖 Boost.Filesystem），工程内不使用
add_library(fugseg STATIC
  src/fugseg/fugseg.cpp
  src/fugseg/cloud.cpp
)
target_include_directories(fugseg PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

## 本工程自己的模块（点云流水线 / 图像融合 / pillar 层 / Box / 共用参数），
## 头文件在 include/lidar_obstacle_detector/，实现在 src/lidar_obstacle_detector/；地面分割封装依赖 FugSeg
add_library(${PROJECT_NAME} STATIC
  src/${PROJECT_NAME}/box.cpp
  src/${PROJECT_NAME}/param_utils.cpp
  src/${PROJECT_NAME}/obstacle_detector.cpp
  src/${PROJECT_NAME}/image_fusion.cpp
  src/${PROJECT_NAME}/pillar_map.cpp
)
target_link_libraries(${PROJECT_NAME} fugseg ${catkin_LIBRARIES} ${OpenCV_LIBS})

## Patchwork++ 地面分割（github.com/url-kaist/patchwork-plusplus-ros）
add_library(patchwork_plusplus STATIC
  src/patchwork_plusplus/patchwork_plusplus.cpp
)
target_include_directories(patchwork_plusplus PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(patchwork_plusplus PUBLIC ${catkin_LIBRARIES} ${PROJECT_NAME})  # 共用参数读取 params::getFor 在本工程库里

## TRAVEL（github.com/url-kaist/TRAVEL）：TGS 地面分割 + AOS 障碍物聚类 + 公共工具（评价辅助函数）
add_library(travel STATIC
  src/travel/tgs.cpp
  src/travel/aos.cpp
  src/travel/common.cpp
)
target_include_directories(travel PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(travel PUBLIC ${catkin_LIBRARIES} ${PROJECT_NAME})             # 共用参数读取 params::getFor 在本工程库里

## 可行驶区域栅格（移植自 byssZi/pointcloud2_to_occupancy）
add_library(free_space STATIC
  src/free_space/free_space_map.cpp
)
target_include_directories(free_space PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(free_space ${catkin_LIBRARIES})

## Add cmake target dependencies of the library
## as an example, code may need to be generated before libraries
## either from message generation or dynamic reconfigure
add_dependencies(${PROJECT_NAME} ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})

## Declare a C++ executable
## With catkin_make all packages are built within a single CMake context
## The recommended prefix ensures target names across packages don't collide
add_executable(obstacle_detector_node src/obstacle_detector_node.cpp)

## TensorRT YOLO 推理后端（可选；检测到 CUDA+TRT 才编译，否则节点按降级语义运行）
if(YOLO_TRT_AVAILABLE)
  cuda_add_library(yolo_infer SHARED
    src/yolo/infer.cpp
    src/yolo/preprocess.cu
    src/yolo/postprocess.cu
    src/yolo/draw.cu
    src/yolo/calibrator.cpp
  )
  target_include_directories(yolo_infer PRIVATE include ${catkin_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS} ${CUDA_INCLUDE_DIRS} ${TRT_INCLUDE_DIR})
  target_link_libraries(yolo_infer ${TRT_NVINFER} ${TRT_NVONNXPARSER} ${CUDA_LIBRARIES} ${OpenCV_LIBS})
  add_dependencies(yolo_infer ${catkin_EXPORTED_TARGETS})
  set_target_properties(obstacle_detector_node PROPERTIES COMPILE_DEFINITIONS "LIDAR_YOLO_INFER=1;LIDAR_YOLO_TRT=1")
  target_include_directories(obstacle_detector_node PRIVATE ${TRT_INCLUDE_DIR} ${CUDA_INCLUDE_DIRS})
  target_link_libraries(obstacle_detector_node yolo_infer)
endif()

## 昇腾 Ascend YOLO 推理后端（无 CUDA/TRT 的机器：ACL 执行 + CPU 前后处理，对照参考工程）
if(YOLO_ASCEND_AVAILABLE)
  add_library(yolo_cpu_postprocess src/yolo/ascend_seg_postprocess.cpp)
  set_target_properties(yolo_cpu_postprocess PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(yolo_cpu_postprocess PRIVATE include ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(yolo_cpu_postprocess ${OpenCV_LIBS})

  add_library(yolo_infer SHARED src/yolo/ascend_infer.cpp)
  target_compile_definitions(yolo_infer PUBLIC YOLO_USE_ASCEND=1)
  target_include_directories(yolo_infer PRIVATE include ${OpenCV_INCLUDE_DIRS} ${ASCEND_INCLUDE_DIR})
  target_link_libraries(yolo_infer yolo_cpu_postprocess ${ASCEND_ACL_LIBRARY} ${OpenCV_LIBS} Threads::Threads)
  add_dependencies(yolo_infer ${catkin_EXPORTED_TARGETS})

  # 昇腾冒烟测试（免 ROS：om 模型 + 一张图直接推理）
  add_executable(ascend_smoke test/ascend_smoke.cpp)
  target_include_directories(ascend_smoke PRIVATE include)
  target_link_libraries(ascend_smoke yolo_infer)

  set_target_properties(obstacle_detector_node PROPERTIES COMPILE_DEFINITIONS "LIDAR_YOLO_INFER=1;LIDAR_YOLO_ASCEND=1")
  target_include_directories(obstacle_detector_node PRIVATE ${ASCEND_INCLUDE_DIR})
  target_link_libraries(obstacle_detector_node yolo_infer)
endif()

## Rename C++ executable without prefix
## The above recommended prefix causes long target names, the following renames the
## target back to the shorter version for ease of user use
## e.g. "rosrun someones_pkg node" instead of "rosrun someones_pkg someones_pkg_node"
# set_target_properties(${PROJECT_NAME}_node PROPERTIES OUTPUT_NAME node PREFIX "")

## Add cmake target dependencies of the executable
## same as for the library above
add_dependencies(obstacle_detector_node 
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
  # obstacle_detector_gencfg
  ${PROJECT_NAME}
  ${PROJECT_NAME}_generate_messages_cpp
)

## Specify libraries to link a library or executable target against
target_link_libraries(obstacle_detector_node
  ${catkin_LIBRARIES}
  ${CMAKE_THREAD_LIBS_INIT}
  ${OpenCV_LIBS}
  ${${PROJECT_NAME}_LIBRARY}
  ${PROJECT_NAME}
  object_tracker
  fugseg
  patchwork_plusplus
  travel
  free_space
)

#############
## rviz 内嵌参数面板插件（dynamic_reconfigure GUI，替代独立 rqt 窗口） ##
#############
find_package(Qt5 REQUIRED COMPONENTS Widgets Core)

# 显式 moc（AUTOMOC 对 include/ 下的头文件扫描不可靠，曾漏生成导致 vtable 缺符号）
qt5_wrap_cpp(PANEL_MOC include/lidar_obstacle_detector/obstacle_reconfigure_panel.h)
add_library(obstacle_reconfigure_panel src/lidar_obstacle_detector/obstacle_reconfigure_panel.cpp ${PANEL_MOC})
target_include_directories(obstacle_reconfigure_panel PRIVATE
  include
  ${catkin_INCLUDE_DIRS}
  ${Qt5Widgets_INCLUDE_DIRS}
)
target_link_libraries(obstacle_reconfigure_panel
  ${catkin_LIBRARIES}
  ${rviz_LIBRARIES}
  Qt5::Widgets
)
add_dependencies(obstacle_reconfigure_panel ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})

#############
## Install ##
#############

# all install targets should use catkin DESTINATION variables
# See http://ros.org/doc/api/catkin/html/adv_user_guide/variables.html

## Mark executable scripts (Python etc.) for installation
## in contrast to setup.py, you can choose the destination
# catkin_install_python(PROGRAMS
#   scripts/my_python_script
#   DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
# )

## Mark executables for installation
## See http://docs.ros.org/melodic/api/catkin/html/howto/format1/building_executables.html
# install(TARGETS ${PROJECT_NAME}_node
#   RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
# )

## Mark libraries for installation
## See http://www.ros.org/doc/api/catkin/html/howto/format1/building_libraries.html
# install(TARGETS ${PROJECT_NAME}
#   ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
#   LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
#   RUNTIME DESTINATION ${CATKIN_GLOBAL_BIN_DESTINATION}
# )
install(TARGETS obstacle_reconfigure_panel
  ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
)
install(FILES plugin_description.xml
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

## Mark cpp header files for installation
# install(DIRECTORY include/${PROJECT_NAME}/
#   DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
#   FILES_MATCHING PATTERN "*.h"
#   PATTERN ".svn" EXCLUDE
# )

## Mark other files for installation (e.g. launch and bag files, etc.)
# install(FILES
#   # myfile1
#   # myfile2
#   DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
# )

#############
## Testing ##
#############

## Add gtest based cpp test target and link libraries
# catkin_add_gtest(${PROJECT_NAME}-test test/test_lidar_obstacle_detector.cpp)
# if(TARGET ${PROJECT_NAME}-test)
#   target_link_libraries(${PROJECT_NAME}-test ${PROJECT_NAME})
# endif()

## Add folders to be run by python nosetests
# catkin_add_nosetests(test)
