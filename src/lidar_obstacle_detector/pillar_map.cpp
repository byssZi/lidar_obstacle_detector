#include "lidar_obstacle_detector/pillar_map.h"

#include <cmath>
#include <limits>
#include <ros/duration.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "lidar_obstacle_detector/point_types.h"

namespace lidar_obstacle_detector
{
namespace pillar
{

void PillarMap::setParams(const PillarParams& p) { params_ = p; }

template <typename CloudPtr>
visualization_msgs::MarkerArray PillarMap::buildMarkers(const std::vector<CloudPtr>& unlabeled_clusters,
                                                        const std::vector<Box>& tracked_boxes,
                                                        const std_msgs::Header& header,
                                                        const Eigen::Vector4f& roi_min, const Eigen::Vector4f& roi_max)
{
  const float res = params_.resolution > 0.01f ? params_.resolution : 0.25f;
  const auto cells = computeCells(unlabeled_clusters, tracked_boxes, roi_min, roi_max);

  visualization_msgs::MarkerArray arr;
  arr.markers.reserve(2);

  // 先发一条 DELETEALL 清上一帧（避免逐 id 对账）
  visualization_msgs::Marker clear;
  clear.header = header;
  clear.ns = "pillars";
  clear.action = visualization_msgs::Marker::DELETEALL;
  arr.markers.push_back(clear);

  // 单条三角网格：顶点即 header 坐标系绝对坐标（scale=1）
  visualization_msgs::Marker mk;
  mk.header = header;
  mk.ns = "pillars";
  mk.id = 0;
  mk.type = visualization_msgs::Marker::TRIANGLE_LIST;
  mk.action = visualization_msgs::Marker::ADD;
  mk.pose.orientation.w = 1.0;
  mk.scale.x = mk.scale.y = mk.scale.z = 1.0;
  // marker 级颜色 = 透传系数：rviz 把顶点色 alpha 乘上 color.a（默认 0 会全透明！）
  mk.color.r = mk.color.g = mk.color.b = 1.0f;
  mk.color.a = 1.0f;
  mk.points.reserve(cells.size() * 30);
  mk.colors.reserve(cells.size() * 30);

  // 四边形 → 两个三角形；shade 为该面灰度（0~1），α 统一 0.55
  const auto quad = [&mk](const float ax, const float ay, const float az,
                          const float bx, const float by, const float bz,
                          const float cx, const float cy, const float cz,
                          const float dx, const float dy, const float dz,
                          const float shade) {
    const float vx[6] = {ax, bx, cx, ax, cx, dx};
    const float vy[6] = {ay, by, cy, ay, cy, dy};
    const float vz[6] = {az, bz, cz, az, cz, dz};
    std_msgs::ColorRGBA col;
    col.r = col.g = col.b = shade;
    col.a = 0.55f;
    for (int k = 0; k < 6; ++k)
    {
      geometry_msgs::Point gp;
      gp.x = vx[k];
      gp.y = vy[k];
      gp.z = vz[k];
      mk.points.push_back(gp);
      mk.colors.push_back(col);
    }
  };

  const float half = 0.46f * res;  // 0.92 倍格宽（柱间留缝更清晰）
  for (const auto& cell : cells)
  {
    const float x0 = cell.x - half, x1 = cell.x + half;
    const float y0 = cell.y - half, y1 = cell.y + half;
    const float zb = cell.zmin, zt = cell.zmax;
    quad(x0, y0, zt, x1, y0, zt, x1, y1, zt, x0, y1, zt, 0.74f);  // 顶面（最亮）
    quad(x0, y0, zb, x0, y1, zb, x0, y1, zt, x0, y0, zt, 0.58f);  // -x 侧面
    quad(x1, y0, zb, x1, y1, zb, x1, y1, zt, x1, y0, zt, 0.58f);  // +x 侧面
    quad(x0, y0, zb, x1, y0, zb, x1, y0, zt, x0, y0, zt, 0.66f);  // -y 侧面
    quad(x0, y1, zb, x1, y1, zb, x1, y1, zt, x0, y1, zt, 0.66f);  // +y 侧面
  }
  mk.lifetime = ros::Duration(0.2);  // 短暂驻留，停发自动消失
  arr.markers.push_back(mk);
  return arr;
}

template <typename CloudPtr>
std::vector<PillarMap::Cell> PillarMap::computeCells(const std::vector<CloudPtr>& unlabeled_clusters,
                                                     const std::vector<Box>& tracked_boxes,
                                                     const Eigen::Vector4f& roi_min, const Eigen::Vector4f& roi_max) const
{
  std::vector<Cell> cells;
  const float res = params_.resolution > 0.01f ? params_.resolution : 0.25f;
  const int W = static_cast<int>((roi_max.x() - roi_min.x()) / res) + 1;
  const int H = static_cast<int>((roi_max.y() - roi_min.y()) / res) + 1;
  if (W <= 0 || H <= 0) return cells;

  constexpr float kEmpty = std::numeric_limits<float>::max();
  std::vector<float> zmin(static_cast<size_t>(W) * H, kEmpty);
  std::vector<float> zmax(static_cast<size_t>(W) * H, std::numeric_limits<float>::lowest());
  for (const auto& cloud : unlabeled_clusters)
  {
    if (!cloud) continue;
    for (const auto& p : cloud->points)
    {
      const int m = static_cast<int>((p.x - roi_min.x()) / res);
      const int n = static_cast<int>((p.y - roi_min.y()) / res);
      if (m < 0 || n < 0 || m >= W || n >= H) continue;
      const size_t idx = static_cast<size_t>(n) * W + m;
      zmin[idx] = std::min(zmin[idx], p.z);
      zmax[idx] = std::max(zmax[idx], p.z);
    }
  }

  // 被跟踪目标框 footprint（BEV 旋转矩形栅格化）覆盖的格子清除
  for (const auto& box : tracked_boxes)
  {
    const float yaw = boxYaw(box);
    const float c = std::cos(-yaw), s = std::sin(-yaw);  // 世界→框局部
    const float hl = 0.5f * box.dimension[0], hw = 0.5f * box.dimension[1];
    // 框的外接范围（旋转后的 AABB）
    const float ext_x = std::abs(c) * hl + std::abs(s) * hw;
    const float ext_y = std::abs(s) * hl + std::abs(c) * hw;
    const int m0 = std::max(0, static_cast<int>((box.position.x() - ext_x - roi_min.x()) / res));
    const int m1 = std::min(W - 1, static_cast<int>((box.position.x() + ext_x - roi_min.x()) / res));
    const int n0 = std::max(0, static_cast<int>((box.position.y() - ext_y - roi_min.y()) / res));
    const int n1 = std::min(H - 1, static_cast<int>((box.position.y() + ext_y - roi_min.y()) / res));
    for (int n = n0; n <= n1; ++n)
      for (int m = m0; m <= m1; ++m)
      {
        const float dx = (roi_min.x() + (m + 0.5f) * res) - box.position.x();
        const float dy = (roi_min.y() + (n + 0.5f) * res) - box.position.y();
        const float lx = c * dx - s * dy;
        const float ly = s * dx + c * dy;
        if (std::abs(lx) <= hl && std::abs(ly) <= hw)
          zmin[static_cast<size_t>(n) * W + m] = kEmpty;  // 标记清除
      }
  }

  cells.reserve(256);
  for (int n = 0; n < H; ++n)
    for (int m = 0; m < W; ++m)
    {
      const size_t idx = static_cast<size_t>(n) * W + m;
      if (zmin[idx] == kEmpty || zmax[idx] == std::numeric_limits<float>::lowest()) continue;
      cells.push_back(Cell{roi_min.x() + (m + 0.5f) * res, roi_min.y() + (n + 0.5f) * res,
                           zmin[idx], zmax[idx]});
    }
  return cells;
}

float PillarMap::boxYaw(const Box& box)
{
  return std::atan2(2.0f * (box.quaternion.w() * box.quaternion.z() + box.quaternion.x() * box.quaternion.y()),
                    1.0f - 2.0f * (box.quaternion.y() * box.quaternion.y() + box.quaternion.z() * box.quaternion.z()));
}

// 节点只用 pcl::PointCloud<PointXYZILID>::Ptr 这一种点云指针类型，在这里显式实例化；换点类型时追加一行
template visualization_msgs::MarkerArray PillarMap::buildMarkers<pcl::PointCloud<::PointXYZILID>::Ptr>(
    const std::vector<pcl::PointCloud<::PointXYZILID>::Ptr>& unlabeled_clusters, const std::vector<Box>& tracked_boxes,
    const std_msgs::Header& header, const Eigen::Vector4f& roi_min, const Eigen::Vector4f& roi_max);
template std::vector<PillarMap::Cell> PillarMap::computeCells<pcl::PointCloud<::PointXYZILID>::Ptr>(
    const std::vector<pcl::PointCloud<::PointXYZILID>::Ptr>& unlabeled_clusters, const std::vector<Box>& tracked_boxes,
    const Eigen::Vector4f& roi_min, const Eigen::Vector4f& roi_max) const;

}  // namespace pillar
}  // namespace lidar_obstacle_detector
