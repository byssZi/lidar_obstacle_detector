#pragma once

// 全流水线点类型：与官方 TRAVEL 同款 PointXYZILID（x, y, z + intensity + uint16 label + uint16 id）。
// 地面分割 / 聚类 / 可行驶区域 / 节点共用这一个定义；各模块的 .cpp 都包含本文件做显式实例化，
// 所以这里只放类型定义，不放任何函数（原 utils.hpp 即 TRAVEL 的 common.h，其评价函数在 travel/common）
// 自定义点类型不在 PCL 预编译类型之列：用到它的 PCL 模板须显式包含对应的 impl 头（见 src/lidar_obstacle_detector/obstacle_detector.cpp）

#include <cstdint>

#include <pcl/point_types.h>

/** Euclidean Velodyne coordinate, including intensity and ring number, and label. */
struct PointXYZILID
{
  PCL_ADD_POINT4D;                    // quad-word XYZ
  float    intensity;                 ///< laser intensity reading
  uint16_t label;                     ///< point label
  uint16_t id;
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW     // ensure proper alignment
} EIGEN_ALIGN16;

// Register custom point struct according to PCL
POINT_CLOUD_REGISTER_POINT_STRUCT(PointXYZILID,
                                  (float, x, x)
                                  (float, y, y)
                                  (float, z, z)
                                  (float, intensity, intensity)
                                  (std::uint16_t, label, label)
                                  (std::uint16_t, id, id))
