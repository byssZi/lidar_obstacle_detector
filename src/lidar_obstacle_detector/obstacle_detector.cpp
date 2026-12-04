#include "lidar_obstacle_detector/obstacle_detector.h"

// 原头文件的全部依赖照搬。PCL 模板实现头必须在下方显式实例化之前包含：
// 自定义点类型（PointXYZILID）不在 PCL 预编译类型之列，否则链接期缺少符号
#include <iostream>
#include <string>
#include <vector>
#include <array>
#include <algorithm>
#include <ctime>
#include <chrono>
#include <unordered_set>
#include <unordered_map>
#include <queue>
#include <memory>
#include <ros/console.h>
#include <pcl/common/common.h>
#include <pcl/common/pca.h>
#include <pcl/common/transforms.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/crop_box.h>
#include <pcl/kdtree/kdtree.h>
#include <pcl/surface/convex_hull.h>
#include <pcl/console/print.h>
// 自定义点类型（PointXYZILID）不在 PCL 预编译类型之列，
// 必须显式包含模板实现头，否则链接期缺少符号
#include <pcl/impl/pcl_base.hpp>
#include <pcl/filters/impl/extract_indices.hpp>
#include <pcl/filters/impl/voxel_grid.hpp>
#include <pcl/filters/impl/crop_box.hpp>
#include <pcl/kdtree/impl/kdtree_flann.hpp>
#include <pcl/search/impl/kdtree.hpp>
#include <pcl/search/impl/organized.hpp>
#include <pcl/segmentation/impl/extract_clusters.hpp>
#include <pcl/surface/impl/convex_hull.hpp>
#include "lidar_obstacle_detector/point_types.h"
#include "fugseg/fugseg.h"

namespace lidar_obstacle_detector
{

// constructor:
template <typename PointT>
ObstacleDetector<PointT>::ObstacleDetector() {}

// de-constructor:
template <typename PointT>
ObstacleDetector<PointT>::~ObstacleDetector() {}

// 开关设置（原为类内一行定义）
template <typename PointT>
void ObstacleDetector<PointT>::setEgoBox(const Eigen::Vector4f& min_pt, const Eigen::Vector4f& max_pt) { ego_min_ = min_pt; ego_max_ = max_pt; }

template <typename PointT>
void ObstacleDetector<PointT>::setGroundRefine(bool enable, float threshold) { ground_refine_enabled_ = enable; ground_refine_threshold_ = threshold; }

template <typename PointT>
void ObstacleDetector<PointT>::setClusterRangeGain(float gain) { cluster_range_gain_ = gain; }

template <typename PointT>
void ObstacleDetector<PointT>::setTrackGuided(bool enable) { track_guided_enabled_ = enable; }

template <typename PointT>
typename pcl::PointCloud<PointT>::Ptr ObstacleDetector<PointT>::filterCloud(const typename pcl::PointCloud<PointT>::ConstPtr& cloud, const float filter_res, const Eigen::Vector4f& min_pt, const Eigen::Vector4f& max_pt)
{
  // 顺序参考上游 2.0：先 ROI 裁剪、再剔自车盒、最后降采样——
  // ROI 裁剪 + 去车顶盒：单遍条件过滤（等价于 CropBox(ROI) ∩ !CropBox(ego)，
  // 省一趟 4.6MB 遍历与两次 PCL 滤波器的索引构造），再 voxel 降采样
  typename pcl::PointCloud<PointT>::Ptr cloud_roi(new pcl::PointCloud<PointT>);
  cloud_roi->points.reserve(cloud->size());
  for (const auto& p : cloud->points)
  {
    if (p.x < min_pt.x() || p.x > max_pt.x() ||
        p.y < min_pt.y() || p.y > max_pt.y() ||
        p.z < min_pt.z() || p.z > max_pt.z()) continue;      // ROI 外
    if (p.x >= ego_min_.x() && p.x <= ego_max_.x() &&
        p.y >= ego_min_.y() && p.y <= ego_max_.y() &&
        p.z >= ego_min_.z() && p.z <= ego_max_.z()) continue; // 自车盒内（车顶/车体）
    cloud_roi->points.push_back(p);
  }
  cloud_roi->width = static_cast<uint32_t>(cloud_roi->points.size());
  cloud_roi->height = 1;
  cloud_roi->is_dense = true;

  pcl::VoxelGrid<PointT> vg;
  vg.setInputCloud(cloud_roi);
  vg.setLeafSize(filter_res, filter_res, filter_res);
  typename pcl::PointCloud<PointT>::Ptr cloud_filtered(new pcl::PointCloud<PointT>);
  vg.filter(*cloud_filtered);

  return cloud_filtered;
}

// ==================== FugSeg 地面分割（替代 RANSAC）====================
// 极坐标栅格投影 → 纵向分段/横向跨段地面传播 → 地面高程插值做点级判定；
// 坡度判据按测距/测角不确定度自适应放宽（远距离不误判），并显式处理镜面反射噪声
template <typename PointT>
void ObstacleDetector<PointT>::setFugSegParams(const FugSegParams& params)
{
  fugseg_params_ = params;
  const int num_segs = std::max(8, static_cast<int>(std::lround(360.0f / std::max(params.ang_res_deg, 0.5f))));
  fugseg_.reset(new fugseg::GroundExtractor(num_segs, params.bin_res, params.inlier_thre,
                                            params.dslope_deg, params.gap_radial, params.range_min, params.range_max));
  // 库构造函数自带 KITTI 的自车近场盒（x/y 足迹内的点直接判非地面）。自车回波统一由输入过滤的
  // ego 盒剔除（与另两种地面分割一致），这里显式关闭（y 半宽 <= 0 即关闭），免得把足迹内的真实地面判成障碍
  fugseg_->setEgoBoundary(0.0f, 0.0f, 0.0f);
  fugseg_capacity_ = 0;  // 促使首帧按实际点数重设缓冲
}

template <typename PointT>
void ObstacleDetector<PointT>::applyFugsegSensorParams(size_t max_points)
{
  const FugSegParams& p = fugseg_params_;
  fugseg_->setSensorParams(p.sensor_height, p.seed_height, p.range_acc, p.hor_acc_deg, p.ver_acc_deg, max_points);
  fugseg_capacity_ = max_points;
}

template <typename PointT>
std::pair<typename pcl::PointCloud<PointT>::Ptr, typename pcl::PointCloud<PointT>::Ptr> ObstacleDetector<PointT>::segmentGroundFugseg(
    const typename pcl::PointCloud<PointT>::ConstPtr& cloud)
{
  if (!fugseg_) setFugSegParams(FugSegParams{});  // 未配置时用默认参数
  // 库内逐点工作数组按全局点索引访问：点数超过当前容量才扩容（只增不减，不小于上游 KITTI 默认 134400）
  if (cloud->size() > fugseg_capacity_)
    applyFugsegSensorParams(std::max<size_t>(cloud->size(), 134400));

  fugseg::Cloud scan;
  scan.Reset(cloud->size());
  for (size_t i = 0; i < cloud->size(); ++i)
  {
    const auto& p = cloud->points[i];
    scan.points().row(static_cast<Eigen::Index>(i)) << p.x, p.y, p.z, p.intensity;
  }
  fugseg::Cluster3D ground_ids, nonground_ids;
  if (!fugseg_->ExtractGround(scan, ground_ids, nonground_ids))
  {
    // 库内部异常：保守处理，全部按非地面输出（不丢点，交由下游其他分割/精修兜底）
    ground_ids.clear();
    nonground_ids.resize(cloud->size());
    for (size_t i = 0; i < cloud->size(); ++i) nonground_ids[i] = i;
  }

  typename pcl::PointCloud<PointT>::Ptr ground(new pcl::PointCloud<PointT>);
  typename pcl::PointCloud<PointT>::Ptr nonground(new pcl::PointCloud<PointT>);
  ground->points.reserve(ground_ids.size());
  nonground->points.reserve(nonground_ids.size());
  for (const size_t i : ground_ids) ground->points.push_back(cloud->points[i]);
  for (const size_t i : nonground_ids) nonground->points.push_back(cloud->points[i]);
  ground->width = static_cast<uint32_t>(ground->points.size());
  ground->height = 1;
  ground->is_dense = true;
  nonground->width = static_cast<uint32_t>(nonground->points.size());
  nonground->height = 1;
  nonground->is_dense = true;
  return {nonground, ground};
}

template <typename PointT>
std::vector<typename pcl::PointCloud<PointT>::Ptr> ObstacleDetector<PointT>::clustering(const typename pcl::PointCloud<PointT>::ConstPtr& cloud, const float cluster_tolerance, const int min_size, const int max_size)
{
  // Time clustering process
  // const auto start_time = std::chrono::steady_clock::now();

  std::vector<typename pcl::PointCloud<PointT>::Ptr> clusters;

  // Perform euclidean clustering to group detected obstacles
  typename pcl::search::KdTree<PointT>::Ptr tree(new pcl::search::KdTree<PointT>);
  tree->setInputCloud(cloud);

  std::vector<pcl::PointIndices> cluster_indices;
  pcl::EuclideanClusterExtraction<PointT> ec;
  ec.setClusterTolerance(cluster_tolerance);
  ec.setMinClusterSize(min_size);
  ec.setMaxClusterSize(max_size);
  ec.setSearchMethod(tree);
  ec.setInputCloud(cloud);
  ec.extract(cluster_indices);

  for (auto& getIndices : cluster_indices)
  {
    typename pcl::PointCloud<PointT>::Ptr cluster(new pcl::PointCloud<PointT>);

    for (auto& index : getIndices.indices)
      cluster->points.push_back(cloud->points[index]);

    cluster->width = cluster->points.size();
    cluster->height = 1;
    cluster->is_dense = true;

    clusters.push_back(cluster);
  }

  // const auto end_time = std::chrono::steady_clock::now();
  // const auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
  // std::cout << "clustering took " << elapsed_time.count() << " milliseconds and found " << clusters.size() << " clusters" << std::endl;

  return clusters;
}

template <typename PointT>
std::vector<typename pcl::PointCloud<PointT>::Ptr> ObstacleDetector<PointT>::computeConvexHulls(const std::vector<typename pcl::PointCloud<PointT>::Ptr>& cloud_clusters)
{
    std::vector<typename pcl::PointCloud<PointT>::Ptr> convex_hulls;

    // Andrew 单调链求 2D 凸包（XY 平面），输出严格逆时针绕序：
    // PCL qhull 的 2D 输出按"顶点绕质心极角排序"，对细长/近共线簇
    // （墙面、护栏、车辆侧面）质心贴近边界，极角排序会交叉绕序，
    // 导致按序连线可视化时打结；单调链绕序是构造性保证的
    auto cross2 = [](double ax, double ay, double bx, double by, double cx, double cy) {
        return (bx - ax) * (cy - by) - (by - ay) * (cx - bx);
    };

    for (const auto& cluster : cloud_clusters)
    {
        typename pcl::PointCloud<PointT>::Ptr hull(new pcl::PointCloud<PointT>);
        convex_hulls.push_back(hull);
        if (!cluster || cluster->points.size() < 3u)
            continue;

        // 按 (x, y) 字典序排序（单调链前置条件），重复点自然相邻
        std::vector<size_t> order(cluster->points.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const auto& pa = cluster->points[a];
            const auto& pb = cluster->points[b];
            if (pa.x != pb.x) return pa.x < pb.x;
            return pa.y < pb.y;
        });

        std::vector<size_t> lower, upper;  // 下链（左→右）/上链（右→左）
        for (const size_t i : order)
        {
            const auto& p = cluster->points[i];
            while (lower.size() >= 2 &&
                   cross2(cluster->points[lower[lower.size() - 2]].x, cluster->points[lower[lower.size() - 2]].y,
                          cluster->points[lower.back()].x, cluster->points[lower.back()].y,
                          p.x, p.y) <= 0)
                lower.pop_back();  // 共线点一并剔除，可视化更干净
            lower.push_back(i);
        }
        for (size_t j = order.size(); j-- > 0;)
        {
            const size_t i = order[j];
            const auto& p = cluster->points[i];
            while (upper.size() >= 2 &&
                   cross2(cluster->points[upper[upper.size() - 2]].x, cluster->points[upper[upper.size() - 2]].y,
                          cluster->points[upper.back()].x, cluster->points[upper.back()].y,
                          p.x, p.y) <= 0)
                upper.pop_back();
            upper.push_back(i);
        }
        lower.pop_back();
        upper.pop_back();
        for (const size_t i : lower) hull->points.push_back(cluster->points[i]);
        for (const size_t i : upper) hull->points.push_back(cluster->points[i]);
        hull->width = hull->points.size();
        hull->height = 1;
        hull->is_dense = true;
    }

    return convex_hulls;
}

template <typename PointT>
Box ObstacleDetector<PointT>::axisAlignedBoundingBox(const typename pcl::PointCloud<PointT>::ConstPtr& cluster, const int id) const
{
  // Find bounding box for one of the clusters
  PointT min_pt, max_pt;
  pcl::getMinMax3D(*cluster, min_pt, max_pt);
  
  const Eigen::Vector3f position((max_pt.x + min_pt.x)/2, (max_pt.y + min_pt.y)/2, (max_pt.z + min_pt.z)/2);
  const Eigen::Vector3f dimension((max_pt.x - min_pt.x), (max_pt.y - min_pt.y), (max_pt.z - min_pt.z));

  return Box(id, position, dimension);
}

template <typename PointT>
Box ObstacleDetector<PointT>::pcaBoundingBox(typename pcl::PointCloud<PointT>::Ptr& cluster, const int id)
{
  // Compute the bounding box height (to be used later for recreating the box)
  PointT min_pt, max_pt;
  pcl::getMinMax3D(*cluster, min_pt, max_pt);
  const float box_height = max_pt.z - min_pt.z;
  const float box_z = (max_pt.z + min_pt.z)/2;

  // Compute the cluster centroid 
  Eigen::Vector4f pca_centroid;
  pcl::compute3DCentroid(*cluster, pca_centroid);

  // Squash the cluster to x-y plane with z = centroid z
  // 修复（参考上游 2.0）：不再原地改写输入云——在副本上做 PCA，
  // 避免调用方（凸包/发布）拿到被压平的簇
  typename pcl::PointCloud<PointT>::Ptr flat(new pcl::PointCloud<PointT>);
  flat->points = cluster->points;
  for (size_t i = 0; i < flat->size(); ++i)
  {
    flat->points[i].z = pca_centroid(2);
  }

  // Compute principal directions & Transform the original cloud to PCA coordinates
  typename pcl::PointCloud<PointT>::Ptr pca_projected_cloud(new pcl::PointCloud<PointT>);
  pcl::PCA<PointT> pca;
  pca.setInputCloud(flat);
  pca.project(*flat, *pca_projected_cloud);
  
  const auto eigen_vectors = pca.getEigenVectors();

  // Get the minimum and maximum points of the transformed cloud.
  pcl::getMinMax3D(*pca_projected_cloud, min_pt, max_pt);
  const Eigen::Vector3f meanDiagonal = 0.5f * (max_pt.getVector3fMap() + min_pt.getVector3fMap());

  // Final transform
  const Eigen::Quaternionf quaternion(eigen_vectors); // Quaternions are a way to do rotations https://www.youtube.com/watch?v=mHVwd8gYLnI
  const Eigen::Vector3f position = eigen_vectors * meanDiagonal + pca_centroid.head<3>();
  const Eigen::Vector3f dimension((max_pt.x - min_pt.x), (max_pt.y - min_pt.y), box_height);

  return Box(id, position, dimension, quaternion);
}

// ==================== 上游 2.0 移植：地面高度图精修 ====================
namespace ground_map {
// 局部地面高度 BEV 图：每格地面点均值 z，查询回退到最近有地面值的环
class GroundHeightMap
{
 public:
  explicit GroundHeightMap(float cell = 1.f, int search_cells = 3) : cell_(cell), search_(search_cells) {}

  template <typename PointT>
  bool build(const pcl::PointCloud<PointT>& ground)
  {
    nx_ = ny_ = 0;
    if (ground.empty()) return false;
    min_x_ = min_y_ = std::numeric_limits<float>::max();
    float max_x = std::numeric_limits<float>::lowest(), max_y = max_x;
    for (const auto& p : ground.points)
    {
      min_x_ = std::min(min_x_, p.x); min_y_ = std::min(min_y_, p.y);
      max_x = std::max(max_x, p.x); max_y = std::max(max_y, p.y);
    }
    nx_ = static_cast<int>((max_x - min_x_) / cell_) + 1;
    ny_ = static_cast<int>((max_y - min_y_) / cell_) + 1;
    if (static_cast<int64_t>(nx_) * ny_ > (int64_t{1} << 24)) { nx_ = ny_ = 0; return false; }
    sum_.assign(static_cast<size_t>(nx_) * ny_, 0.f);
    count_.assign(sum_.size(), 0);
    for (const auto& p : ground.points)
    {
      const int ix = static_cast<int>((p.x - min_x_) / cell_), iy = static_cast<int>((p.y - min_y_) / cell_);
      if (ix < 0 || iy < 0 || ix >= nx_ || iy >= ny_) continue;
      const size_t c = static_cast<size_t>(ix) * ny_ + iy;
      sum_[c] += p.z;
      count_[c]++;
    }
    return true;
  }

  bool height(float x, float y, float* h) const
  {
    if (nx_ == 0) return false;
    const int ix = static_cast<int>(std::floor((x - min_x_) / cell_));
    const int iy = static_cast<int>(std::floor((y - min_y_) / cell_));
    for (int r = 0; r <= search_; ++r)
    {
      float s = 0.f; int n = 0;
      for (int dx = -r; dx <= r; ++dx)
        for (int dy = -r; dy <= r; ++dy)
        {
          if (std::max(std::abs(dx), std::abs(dy)) != r) continue;
          const int x2 = ix + dx, y2 = iy + dy;
          if (x2 < 0 || y2 < 0 || x2 >= nx_ || y2 >= ny_) continue;
          const size_t c = static_cast<size_t>(x2) * ny_ + y2;
          s += sum_[c]; n += count_[c];
        }
      if (n > 0) { *h = s / static_cast<float>(n); return true; }
    }
    return false;
  }

 private:
  float cell_; int search_;
  float min_x_ = 0.f, min_y_ = 0.f;
  int nx_ = 0, ny_ = 0;
  std::vector<float> sum_;
  std::vector<int> count_;
};
}  // namespace ground_map

template <typename PointT>
void ObstacleDetector<PointT>::refineGround(typename pcl::PointCloud<PointT>::Ptr& nonground, typename pcl::PointCloud<PointT>::Ptr& ground) const
{
  if (!ground_refine_enabled_ || ground->empty() || nonground->empty()) return;
  ground_map::GroundHeightMap map(1.f, 3);
  if (!map.build(*ground)) return;
  typename pcl::PointCloud<PointT>::Ptr still(new pcl::PointCloud<PointT>);
  still->points.reserve(nonground->points.size());
  for (const auto& p : nonground->points)
  {
    float h;
    if (map.height(p.x, p.y, &h) && p.z < h + ground_refine_threshold_)
      ground->points.push_back(p);
    else
      still->points.push_back(p);
  }
  nonground->swap(*still);
}

// ==================== 上游 2.0 移植：距离自适应欧氏聚类 ====================
template <typename PointT>
std::vector<typename pcl::PointCloud<PointT>::Ptr> ObstacleDetector<PointT>::adaptiveClustering(const typename pcl::PointCloud<PointT>::ConstPtr& cloud, const float cluster_tolerance, const int min_size, const int max_size) const
{
  std::vector<typename pcl::PointCloud<PointT>::Ptr> clusters;
  if (cloud->empty()) return clusters;
  pcl::KdTreeFLANN<PointT> tree;
  tree.setInputCloud(cloud);

  std::vector<bool> visited(cloud->size(), false);
  std::vector<int> neighbours;
  std::vector<float> sq_dists;
  for (size_t seed = 0; seed < cloud->size(); ++seed)
  {
    if (visited[seed]) continue;
    std::vector<int> cluster{static_cast<int>(seed)};
    visited[seed] = true;
    for (size_t k = 0; k < cluster.size(); ++k)
    {
      const auto& p = cloud->points[cluster[k]];
      const float radius = std::max(cluster_tolerance, cluster_range_gain_ * std::hypot(p.x, p.y));
      tree.radiusSearch(p, radius, neighbours, sq_dists);
      for (const auto n : neighbours)
      {
        if (!visited[n]) { visited[n] = true; cluster.push_back(n); }
      }
    }
    if (static_cast<int>(cluster.size()) >= min_size && static_cast<int>(cluster.size()) <= max_size)
    {
      typename pcl::PointCloud<PointT>::Ptr c(new pcl::PointCloud<PointT>);
      c->points.reserve(cluster.size());
      for (const auto i : cluster) c->points.push_back(cloud->points[i]);
      c->width = cluster.size(); c->height = 1; c->is_dense = true;
      clusters.push_back(c);
    }
  }
  return clusters;
}

// ==================== 上游 2.0 移植：track 引导聚合 ====================
// 已确认航迹预测范围内的碎片簇重新合并；航迹框由节点在跟踪完成后回传（跟踪本体见 object_tracker 库）
template <typename PointT>
std::vector<typename pcl::PointCloud<PointT>::Ptr> ObstacleDetector<PointT>::mergeTrackGuided(
    std::vector<typename pcl::PointCloud<PointT>::Ptr>& clusters, const std::vector<Box>& tracked_boxes) const
{
  std::vector<typename pcl::PointCloud<PointT>::Ptr> merged;
  std::vector<bool> used(clusters.size(), false);
  for (const auto& tb : tracked_boxes)  // 上一帧已确认航迹的输出框
  {
    const float reach = std::max(tb.dimension[0], tb.dimension[1]) * 1.5f + 0.5f;
    const Eigen::Vector2f pc(tb.position[0] + tb.velocity[0] * 0.13f,
                             tb.position[1] + tb.velocity[1] * 0.13f);
    typename pcl::PointCloud<PointT>::Ptr combined(new pcl::PointCloud<PointT>);
    for (size_t i = 0; i < clusters.size(); ++i)
    {
      if (used[i] || clusters[i]->points.empty()) continue;
      // 簇中任一点落入预测范围即纳入
      bool near = false;
      for (const auto& p : clusters[i]->points)
      {
        if (std::hypot(p.x - pc.x(), p.y - pc.y()) < reach) { near = true; break; }
      }
      if (near)
      {
        combined->points.insert(combined->points.end(), clusters[i]->points.begin(), clusters[i]->points.end());
        used[i] = true;
      }
    }
    if (combined->points.size() > 1)
    {
      combined->width = combined->points.size(); combined->height = 1; combined->is_dense = true;
      merged.push_back(combined);
    }
  }
  for (size_t i = 0; i < clusters.size(); ++i)
    if (!used[i]) merged.push_back(clusters[i]);
  return merged;
}

// ==================== 上游 2.0 移植：L 形拟合（Zhang et al. IV 2017）====================
namespace lshape_fit {
inline float wrapPi(float a)
{
  // 角度归一化（cbb 版 UKF 同款）：fmod 一次 + 单次加减 2π，替代双 while 迭代
  a = std::fmod(a, 2.f * static_cast<float>(M_PI));
  if (a > static_cast<float>(M_PI))
    a -= 2.f * static_cast<float>(M_PI);
  else if (a < -static_cast<float>(M_PI))
    a += 2.f * static_cast<float>(M_PI);
  return a;
}

// Closeness 准则：L 形扫描点贴近正确矩形的两条垂直边
inline float closenessScore(const std::vector<Eigen::Vector2f>& xy, float theta)
{
  const Eigen::Vector2f e1(std::cos(theta), std::sin(theta));
  const Eigen::Vector2f e2(-e1.y(), e1.x());
  const size_t n = xy.size();
  std::vector<float> c1(n), c2(n);
  float min1 = std::numeric_limits<float>::max(), max1 = std::numeric_limits<float>::lowest();
  float min2 = min1, max2 = max1;
  for (size_t i = 0; i < n; ++i)
  {
    c1[i] = xy[i].dot(e1); c2[i] = xy[i].dot(e2);
    min1 = std::min(min1, c1[i]); max1 = std::max(max1, c1[i]);
    min2 = std::min(min2, c2[i]); max2 = std::max(max2, c2[i]);
  }
  float n1_min = 0.f, n1_max = 0.f, n2_min = 0.f, n2_max = 0.f;
  for (size_t i = 0; i < n; ++i)
  {
    n1_min += (c1[i] - min1) * (c1[i] - min1);
    n1_max += (max1 - c1[i]) * (max1 - c1[i]);
    n2_min += (c2[i] - min2) * (c2[i] - min2);
    n2_max += (max2 - c2[i]) * (max2 - c2[i]);
  }
  const bool use_min1 = n1_min < n1_max, use_min2 = n2_min < n2_max;
  constexpr float kD0 = 0.01f;
  float score = 0.f;
  for (size_t i = 0; i < n; ++i)
  {
    const float d1 = use_min1 ? c1[i] - min1 : max1 - c1[i];
    const float d2 = use_min2 ? c2[i] - min2 : max2 - c2[i];
    score += 1.f / std::max(std::min(d1, d2), kD0);
  }
  return score;
}

// 沿朝向 theta 的最小外接矩形；长边为 length，yaw 归一到 (-pi/2, pi/2]
inline void rectangleAt(const std::vector<Eigen::Vector2f>& xy, float theta,
                        float z_min, float z_max, Eigen::Vector2f* ctr,
                        float* length, float* width, float* yaw_out)
{
  const Eigen::Vector2f e1(std::cos(theta), std::sin(theta));
  const Eigen::Vector2f e2(-e1.y(), e1.x());
  float min1 = std::numeric_limits<float>::max(), max1 = std::numeric_limits<float>::lowest();
  float min2 = min1, max2 = max1;
  for (const auto& p : xy)
  {
    const float c1 = p.dot(e1), c2 = p.dot(e2);
    min1 = std::min(min1, c1); max1 = std::max(max1, c1);
    min2 = std::min(min2, c2); max2 = std::max(max2, c2);
  }
  *ctr = 0.5f * (min1 + max1) * e1 + 0.5f * (min2 + max2) * e2;
  float length_ = max1 - min1, width_ = max2 - min2, yaw = theta;
  if (width_ > length_) { std::swap(length_, width_); yaw += static_cast<float>(M_PI_2); }
  yaw = wrapPi(yaw);
  if (yaw <= -static_cast<float>(M_PI_2)) yaw += static_cast<float>(M_PI);
  if (yaw > static_cast<float>(M_PI_2)) yaw -= static_cast<float>(M_PI);
  *length = length_; *width = width_; *yaw_out = yaw;
  (void)z_min; (void)z_max;
}
}  // namespace lshape_fit

template <typename PointT>
Box ObstacleDetector<PointT>::lshapeBoundingBox(const typename pcl::PointCloud<PointT>::ConstPtr& cluster, const int id, float angle_step_deg) const
{
  if (cluster->points.size() < 3) return axisAlignedBoundingBox(cluster, id);
  // z 范围与中心化 xy（远离传感器时提高浮点精度）
  PointT mn, mx;
  pcl::getMinMax3D(*cluster, mn, mx);
  Eigen::Vector2f mean = Eigen::Vector2f::Zero();
  std::vector<Eigen::Vector2f> xy;
  xy.reserve(cluster->points.size());
  for (const auto& p : cluster->points)
  {
    xy.emplace_back(p.x, p.y);
    mean += xy.back();
  }
  mean /= static_cast<float>(std::max<size_t>(xy.size(), 1));
  for (auto& p : xy) p -= mean;

  // 粗搜 + 细搜（参考上游 2.0 fitLShapeBox）
  const float step = angle_step_deg * static_cast<float>(M_PI) / 180.f;
  float best_theta = 0.f, best_score = -1.f;
  for (float theta = 0.f; theta < static_cast<float>(M_PI_2); theta += step)
  {
    const float s = lshape_fit::closenessScore(xy, theta);
    if (s > best_score) { best_score = s; best_theta = theta; }
  }
  const float fine = step / 10.f;
  for (float theta = best_theta - step + fine; theta < best_theta + step; theta += fine)
  {
    const float s = lshape_fit::closenessScore(xy, theta);
    if (s > best_score) { best_score = s; best_theta = theta; }
  }
  Eigen::Vector2f ctr; float length, width, yaw;
  lshape_fit::rectangleAt(xy, best_theta, mn.z, mx.z, &ctr, &length, &width, &yaw);
  ctr += mean;
  Box box(id, Eigen::Vector3f(ctr.x(), ctr.y(), 0.5f * (mn.z + mx.z)),
          Eigen::Vector3f(length, width, mx.z - mn.z),
          Eigen::Quaternionf(Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitZ())));
  return box;
}

// 节点只用 PointXYZILID 这一种点类型，在这里显式实例化；换点类型时追加一行
template class ObstacleDetector<::PointXYZILID>;

} // namespace lidar_obstacle_detector
