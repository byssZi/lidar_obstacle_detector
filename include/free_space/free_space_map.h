#ifndef LIDAR_OBSTACLE_DETECTOR_FREE_SPACE_MAP_H
#define LIDAR_OBSTACLE_DETECTOR_FREE_SPACE_MAP_H
// 可行驶区域（自由空间）栅格 —— 移植自 byssZi/pointcloud2_to_occupancy（2026-11）
//
// 思路：非地面点 = 障碍边界。
//   ① 极角扫掠：point_num 个方向各自记录最近非地面点（平方距离，含邻域三方向取小防缝隙）
//   ② 从传感器向每个方向扫到 边界-0.5m 安全余量 处，按弧长分辨率自适应角宽标记可行驶
//   ③ 输出 nav_msgs/OccupancyGrid：可行驶=25，其余=0（与参考工程取值一致，rviz costmap
//      配色下可行驶区呈蓝色调）
// 与参考工程的差异：发布数据按 ROS 标准行列序 data[y*W+x]（参考实现的内外层循环
// 互为转置，非对称场景会沿对角线镜像）；预处理用 pcl::PointXYZ 原生实例（免自定义
// 点型的滤波模板展开）；栅格坐标越界保护。
// 实现见 src/free_space/free_space_map.cpp（对 PointXYZILID 显式实例化）

#include <vector>

#include <Eigen/Dense>
#include <std_msgs/Header.h>
#include <nav_msgs/OccupancyGrid.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace free_space {

struct FreeSpaceParams
{
  double resolution = 0.25;    // 栅格分辨率(m)
  int length = 100;            // 半边长(m)：地图 2*length × 2*length，传感器在中心
  int point_num = 360;         // 极角方向数（360 的约数/倍数）
  double min_height = 2.4;     // 只统计低于该高度(传感器系, m)的点为障碍边界
  double min_range = 1.0;      // 忽略该距离内的点（自车近场噪声）
  double azimuth_min = -180.0; // 扫掠方位角范围(度, 传感器系: 0=正前, 逆时针正)。
  double azimuth_max = 180.0;  // 范围外方向不标记可行驶（角雷达盲区防"假自由"）
  double max_range = 0.0;      // 额外径向上限(m)；0=不启用（ROI 已限制）
  double outlier_radius = 1.0; // 离群点滤波：搜索半径(m)
  int outlier_count = 5;       // 离群点滤波：邻域最小点数
};

class FreeSpaceMap
{
 public:
  void setParams(const FreeSpaceParams& p) { params_ = p; }
  const FreeSpaceParams& params() const { return params_; }

  // 输入：非地面点云（传感器系）；roi_min/roi_max 为 XY 感兴趣区域（传感器系，
  // 每帧传入——面板热调 ROI 后可行驶区域随动）；输出：可行驶区域占据栅格
  template <typename PointT>
  nav_msgs::OccupancyGrid build(const pcl::PointCloud<PointT>& nonground, const std_msgs::Header& header,
                                const Eigen::Vector4f& roi_min, const Eigen::Vector4f& roi_max) const;

 private:
  FreeSpaceParams params_;
};

}  // namespace free_space

#endif  // LIDAR_OBSTACLE_DETECTOR_FREE_SPACE_MAP_H
