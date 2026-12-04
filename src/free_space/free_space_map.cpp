// 可行驶区域栅格实现（移植自 byssZi/pointcloud2_to_occupancy）
#include "free_space/free_space_map.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/radius_outlier_removal.h>

#include "lidar_obstacle_detector/point_types.h"

template <typename PointT>
nav_msgs::OccupancyGrid free_space::FreeSpaceMap::build(const pcl::PointCloud<PointT>& nonground, const std_msgs::Header& header,
                                                        const Eigen::Vector4f& roi_min, const Eigen::Vector4f& roi_max) const
{
    nav_msgs::OccupancyGrid grid;
    grid.header = header;
    grid.info.resolution = params_.resolution;
    grid.info.width = static_cast<uint32_t>(params_.length * 2 / params_.resolution);
    grid.info.height = grid.info.width;
    grid.info.origin.position.x = -params_.length;
    grid.info.origin.position.y = -params_.length;
    grid.info.origin.position.z = 0.0;
    grid.info.origin.orientation.w = 1.0;
    grid.data.assign(grid.info.width * grid.info.height, 0);
    const int W = static_cast<int>(grid.info.width);

    // 预处理（参考工程）：0.1 体素 + 半径离群剔除；用 PointXYZ 原生实例
    pcl::PointCloud<pcl::PointXYZ> filtered;
    {
      pcl::PointCloud<pcl::PointXYZ> xyz;
      xyz.points.reserve(nonground.size());
      for (const auto& p : nonground.points)
      {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        pcl::PointXYZ q; q.x = p.x; q.y = p.y; q.z = p.z;
        xyz.points.push_back(q);
      }
      xyz.width = xyz.points.size(); xyz.height = 1; xyz.is_dense = true;

      pcl::PointCloud<pcl::PointXYZ> voxed;
      pcl::VoxelGrid<pcl::PointXYZ> voxel;
      voxel.setLeafSize(0.1f, 0.1f, 0.1f);
      voxel.setInputCloud(xyz.makeShared());
      voxel.filter(voxed);

      pcl::RadiusOutlierRemoval<pcl::PointXYZ> outrem;
      outrem.setInputCloud(voxed.makeShared());
      outrem.setRadiusSearch(params_.outlier_radius);
      outrem.setMinNeighborsInRadius(params_.outlier_count);
      outrem.filter(filtered);
    }

    // ① 每方向最近非地面点（平方距离）
    std::vector<float> nearest(params_.point_num,
                               std::pow(static_cast<float>(params_.length), 2));
    const float alpha = params_.point_num / 360.0f;
    for (const auto& p : filtered.points)
    {
      if (p.z >= params_.min_height) continue;  // 高处（天桥等）不作为边界
      const float d2 = p.x * p.x + p.y * p.y;
      if (d2 <= static_cast<float>(params_.min_range * params_.min_range)) continue;
      int theta_id = static_cast<int>((std::atan2(p.y, p.x) + M_PI) * 180.0f * alpha / M_PI + 0.5f)
                     % params_.point_num;
      if (nearest[theta_id] > d2) nearest[theta_id] = d2;
    }

    // ② 扫掠标记：径向步长 0.75×分辨率，角宽随半径自适应（弧长≈0.65×分辨率），
    //    邻域三方向取最小边界防缝隙，边界留 0.5m 安全余量
    const float pixel = static_cast<float>(params_.resolution);
    const float delta_r = pixel * 0.75f;
    const float delta_d_in_r = pixel * 0.65f;
    const float theta_border = static_cast<float>(M_PI) / params_.point_num * 1.2f;
    std::vector<float> delta_t;
    for (float j = 0.0001f; j < static_cast<float>(params_.length); j += delta_r)
      delta_t.push_back(delta_d_in_r / j);

    for (int i = 0; i < params_.point_num; ++i)
    {
      const float deg = i / alpha - 180.0f;  // 该方向方位角(度)
      // 雷达覆盖范围外的方向（角雷达盲区）不扫掠：保持 0=未确认，
      // 防止背后无点云方向被误标为可行驶（假自由）
      if (deg < static_cast<float>(params_.azimuth_min) - 1e-3f ||
          deg > static_cast<float>(params_.azimuth_max) + 1e-3f)
        continue;
      float r = std::min({nearest[i], nearest[(i + 1) % params_.point_num],
                          nearest[(i - 1 + params_.point_num) % params_.point_num]});
      r = std::sqrt(r);
      const float theta = deg * static_cast<float>(M_PI) / 180.0f;
      // 沿该方向的 ROI 出射距离（射线-AABB 求交，传感器在原点）：
      // 扫掠半径 = min(最近障碍, ROI 出射, max_range)——
      // 无障碍方向不再扫到 length 边界，ROI 外"无证据假自由"一并消除
      {
        const float dx = std::cos(theta), dy = std::sin(theta);
        float t_roi = std::numeric_limits<float>::max();
        if (dx > 1e-6f) t_roi = std::min(t_roi, roi_max.x() / dx);
        else if (dx < -1e-6f) t_roi = std::min(t_roi, roi_min.x() / dx);
        if (dy > 1e-6f) t_roi = std::min(t_roi, roi_max.y() / dy);
        else if (dy < -1e-6f) t_roi = std::min(t_roi, roi_min.y() / dy);
        if (params_.max_range > 0.0) t_roi = std::min(t_roi, static_cast<float>(params_.max_range));
        r = std::min(r, std::max(t_roi, 0.0f));
      }
      int k = 0;
      for (float j = 0; j < r - 0.5f; j += delta_r)
      {
        const float dt = delta_t[k++];
        for (float t = theta - theta_border; t < theta + theta_border; t += dt)
        {
          const float cx = j * std::cos(t), cy = j * std::sin(t);
          // 逐格硬校验：格心必须在 ROI 矩形内（角向子步进的离散越界一并不允许）
          if (cx < roi_min.x() || cx > roi_max.x() || cy < roi_min.y() || cy > roi_max.y()) continue;
          const int m = static_cast<int>((params_.length + cx) / pixel);
          const int n = static_cast<int>((params_.length + cy) / pixel);
          if (m < 0 || m >= W || n < 0 || n >= W) continue;
          grid.data[n * W + m] = 25;  // 可行驶
        }
      }
    }
    return grid;
}

// 本工程全流水线只用 PointXYZILID 一种点类型：显式实例化，实现留在 .cpp（节点链接 free_space 库即可）
template nav_msgs::OccupancyGrid free_space::FreeSpaceMap::build<::PointXYZILID>(
    const pcl::PointCloud<::PointXYZILID>& nonground, const std_msgs::Header& header,
    const Eigen::Vector4f& roi_min, const Eigen::Vector4f& roi_max) const;
