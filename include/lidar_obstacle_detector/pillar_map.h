// 2.5D pillar 层（行为对齐 SS47816/lidar_obstacle_detector 上游 occupancy.hpp 语义，单帧起步）：
// 无 label 的非地面障碍物压成柱：每格 z_min=格内最低点（≈局部地面）、z=z_max=格内最高点；
// 被跟踪目标框 footprint 覆盖的格子清除（上游"识别目标单向接管"）；不做时间融合（二期
// pillar_memory log-odds，可用 /odomData 位姿转世界系）。
// 输出 MarkerArray：全部格子合成单条 TRIANGLE_LIST 半透明灰方柱群（单次绘制，
// 替代每格一条 CUBE 的多 Marker 方案——后者数千场景节点是 rviz 卡顿根源）。
#ifndef LIDAR_OBSTACLE_DETECTOR_PILLAR_MAP_H
#define LIDAR_OBSTACLE_DETECTOR_PILLAR_MAP_H

#include <vector>
#include <Eigen/Core>
#include <std_msgs/Header.h>
#include <visualization_msgs/MarkerArray.h>

#include "lidar_obstacle_detector/box.h"

namespace lidar_obstacle_detector
{
namespace pillar
{

struct PillarParams
{
  float resolution = 0.25f;  // 栅格分辨率(m)，与可行驶区域一致
};

class PillarMap
{
public:
  void setParams(const PillarParams& p);

  // 可视化接口：MarkerArray = [DELETEALL, 单条 TRIANGLE_LIST]。
  // 全部柱子合成一个三角网格（每柱顶面+四侧面 10 个三角形，省底面）——rviz 只渲染
  // 一个对象（单次绘制调用），替代旧版"每格一条 CUBE"的数千 Marker（每条都要建/删
  // 场景节点，是卡顿根源）。逐面深浅差伪造光照（顶亮/侧两档），整体保持透明灰
  // 模板实现在 src/lidar_obstacle_detector/pillar_map.cpp，对 pcl::PointCloud<PointXYZILID>::Ptr 显式实例化；
  // 换点类型时在 .cpp 追加一行实例化
  template <typename CloudPtr>
  visualization_msgs::MarkerArray buildMarkers(const std::vector<CloudPtr>& unlabeled_clusters,
                                               const std::vector<Box>& tracked_boxes,
                                               const std_msgs::Header& header,
                                               const Eigen::Vector4f& roi_min, const Eigen::Vector4f& roi_max);

private:
  struct Cell
  {
    float x, y, zmin, zmax;
  };

  // 共享的格子计算：聚合 z 区间 + 被跟踪框 footprint 清除
  template <typename CloudPtr>
  std::vector<Cell> computeCells(const std::vector<CloudPtr>& unlabeled_clusters,
                                 const std::vector<Box>& tracked_boxes,
                                 const Eigen::Vector4f& roi_min, const Eigen::Vector4f& roi_max) const;
  // 与节点侧 tracking::boxYaw 同式（这里独立实现避免头依赖环）
  static float boxYaw(const Box& box);

  PillarParams params_;
};

}  // namespace pillar
}  // namespace lidar_obstacle_detector

#endif  // LIDAR_OBSTACLE_DETECTOR_PILLAR_MAP_H
