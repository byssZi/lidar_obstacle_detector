#pragma once

// 点云流水线：ROI/自车盒过滤 + 体素降采样、FugSeg 地面分割封装、地面高度图精修、
// 欧氏 / 距离自适应欧氏聚类、track 引导聚合、凸包与包围盒拟合（AABB / PCA / L 形）。
// 模板类：实现在 src/lidar_obstacle_detector/obstacle_detector.cpp，对 PointXYZILID 显式实例化
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>
#include <Eigen/Core>
#include <pcl/point_cloud.h>

#include "lidar_obstacle_detector/box.h"

namespace fugseg
{
class GroundExtractor;  // FugSeg 工作实例只在 .cpp 里用到，头文件前置声明即可
}

namespace lidar_obstacle_detector
{

// FugSeg 地面分割参数（yaml 的 /fugseg/ 段）。前 5 项与传感器/安装相关，换雷达必改；
// 其余为论文全数据集固定值（T-ITS 2026, Table II）
struct FugSegParams
{
  // ---- 传感器相关：来自 yaml 的 lidar: 段（与 Patchwork++ / TGS / AOS 共用同一份）----
  float sensor_height = 1.73f;   // 雷达离地高度 H_s [m]（>0）
  float range_acc = 0.02f;       // 测距精度 σ_R [m]（查雷达手册）
  float hor_acc_deg = 0.009f;    // 水平测角精度 σ_θ [deg]
  float ver_acc_deg = 0.033f;    // 垂直测角精度 σ_φ [deg]
  float range_min = 0.5f;        // 处理范围近/远界 [m]，界外点直接判非地面
  float range_max = 80.0f;
  // ---- 算法参数（各数据集固定）----
  float seed_height = 0.3f;      // 地面种子相对地面的高度上限 [m]（库内阈值 T_h = seed_height - sensor_height）
  float ang_res_deg = 3.0f;      // 极坐标角分辨率 Δα [deg] → 段数 360/Δα
  float bin_res = 1.0f;          // 径向格分辨率 [m]
  float inlier_thre = 0.15f;     // 点级地面判定高度阈值 T_Z [m]
  float dslope_deg = 7.0f;       // 相邻格最大坡度变化 T_Δslope [deg]
  float gap_radial = 10.0f;      // 径向最大可容忍间隙 T_Δr [m]
};

template <typename PointT>
class ObstacleDetector
{
 public:
  ObstacleDetector();
  virtual ~ObstacleDetector();

  // ****************** Detection ***********************

  typename pcl::PointCloud<PointT>::Ptr filterCloud(const typename pcl::PointCloud<PointT>::ConstPtr& cloud, const float filter_res, const Eigen::Vector4f& min_pt, const Eigen::Vector4f& max_pt);

  // 自车盒参数化（替代硬编码 roof box）
  Eigen::Vector4f ego_min_ = Eigen::Vector4f(-1.5, -1.7, -1.0, 1);
  Eigen::Vector4f ego_max_ = Eigen::Vector4f(2.6, 1.7, -0.4, 1);
  void setEgoBox(const Eigen::Vector4f& min_pt, const Eigen::Vector4f& max_pt);

  // FugSeg 地面分割（替代 RANSAC；MIT, github.com/Leo-YuLi/FugSeg）：输出 pair(非地面, 地面)，
  // 点均为输入点云的原样拷贝（UNION 模式按位求并集依赖这一点）
  std::pair<typename pcl::PointCloud<PointT>::Ptr, typename pcl::PointCloud<PointT>::Ptr> segmentGroundFugseg(const typename pcl::PointCloud<PointT>::ConstPtr& cloud);
  void setFugSegParams(const FugSegParams& params);
  // 地面高度图精修（参考上游 2.0 refineGround）：把贴近局部地面高度的非地面点捞回地面，
  // 修复被分割器整体拒绝的地面块（如 Patchwork++ 某块含车被整块拒绝）
  bool ground_refine_enabled_ = true;
  float ground_refine_threshold_ = 0.3f;
  void setGroundRefine(bool enable, float threshold);
  void refineGround(typename pcl::PointCloud<PointT>::Ptr& nonground, typename pcl::PointCloud<PointT>::Ptr& ground) const;

  std::vector<typename pcl::PointCloud<PointT>::Ptr> clustering(const typename pcl::PointCloud<PointT>::ConstPtr& cloud, const float cluster_tolerance, const int min_size, const int max_size);
  // 距离自适应欧氏聚类（参考上游 2.0）：搜索半径 r(p)=max(tolerance, range_gain*|p_xy|)，
  // 补偿远距离光束发散导致的稀疏碎裂
  float cluster_range_gain_ = 0.0f;  // 0 = 关闭（普通欧氏）
  void setClusterRangeGain(float gain);
  std::vector<typename pcl::PointCloud<PointT>::Ptr> adaptiveClustering(const typename pcl::PointCloud<PointT>::ConstPtr& cloud, const float cluster_tolerance, const int min_size, const int max_size) const;
  // track 引导聚合（参考上游 2.0 cluster_track_guided）：confirmed track 的预测框
  // 把重叠的簇碎片重新合并（长卡车分段问题）。输出为合并后的簇集合
  bool track_guided_enabled_ = false;
  void setTrackGuided(bool enable);
  std::vector<typename pcl::PointCloud<PointT>::Ptr> mergeTrackGuided(std::vector<typename pcl::PointCloud<PointT>::Ptr>& clusters, const std::vector<Box>& tracked_boxes) const;

  std::vector<typename pcl::PointCloud<PointT>::Ptr> computeConvexHulls(const std::vector<typename pcl::PointCloud<PointT>::Ptr>& cloud_clusters);

  Box axisAlignedBoundingBox(const typename pcl::PointCloud<PointT>::ConstPtr& cluster, const int id) const;

  Box pcaBoundingBox(typename pcl::PointCloud<PointT>::Ptr& cluster, const int id);

  // L 形拟合（参考上游 2.0，Zhang et al. IV 2017 closeness 准则 + 粗细两段角度搜索）
  Box lshapeBoundingBox(const typename pcl::PointCloud<PointT>::ConstPtr& cluster, const int id, float angle_step_deg = 1.0f) const;

 private:
  // FugSeg 工作实例：构造一次逐帧复用（工作数组随点数扩容时重设传感器参数）
  void applyFugsegSensorParams(size_t max_points);
  FugSegParams fugseg_params_;
  std::unique_ptr<fugseg::GroundExtractor> fugseg_;
  size_t fugseg_capacity_ = 0;  // 库内逐点工作数组当前容量（点数）
  // 地面高度图精修（ground_map）与 L 形拟合（lshape_fit）的辅助实现只在 obstacle_detector.cpp 内部使用
};

} // namespace lidar_obstacle_detector
