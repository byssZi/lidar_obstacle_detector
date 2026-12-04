#include "lidar_obstacle_detector/image_fusion.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "lidar_obstacle_detector/point_types.h"
#include "yolo/seg_postprocess.hpp"

namespace lidar_obstacle_detector
{
namespace fusion
{

void ImageFusion::setCalibration(const std::array<double, 9>& K, const std::array<double, 16>& RT)
{
  K_ = K;
  RT_ = RT;
}

void ImageFusion::setPolicy(const std::vector<std::string>& track_labels, const float conf_thresh, const float min_vote)
{
  track_labels_ = track_labels;
  conf_thresh_ = conf_thresh;
  min_vote_ = min_vote;
}

bool ImageFusion::trackableClass(const int class_id, const std::string& name) const
{
  for (const auto& l : track_labels_)
    if (l == name)
      return true;
  (void)class_id;
  return false;
}

template <typename CloudPtr>
std::vector<ClusterLabel> ImageFusion::labelClusters(const std::vector<CloudPtr>& clusters,
                                                     const std::vector<Detection>& detections,
                                                     const cv::Size& image_size) const
{
  std::vector<ClusterLabel> labels(clusters.size());
  if (detections.empty() || clusters.empty()) return labels;

  struct Candidate { int cluster; int det; float ratio; int votes; };
  std::vector<Candidate> candidates;

  for (size_t c = 0; c < clusters.size(); ++c)
  {
    const auto& cloud = *clusters[c];
    std::vector<int> votes(detections.size(), 0);
    const float total = static_cast<float>(cloud.points.size());  // 占比分母 = 簇总点数
    if (total <= 0.f) continue;
    for (const auto& p : cloud.points)
    {
      float u, v;
      if (!projectPoint(p.x, p.y, p.z, u, v)) continue;
      // 对照参考：cvRound(x/z) 后按整数像素查 mask
      const int x2d = cvRound(u), y2d = cvRound(v);
      if (x2d < 0 || y2d < 0 || x2d >= image_size.width || y2d >= image_size.height) continue;
      // 命中多个 mask 时取置信度最高者（ProjectToRawMat 同语义）
      int hit = -1;
      float hit_conf = -1.f;
      for (size_t j = 0; j < detections.size(); ++j)
      {
        if (maskContains(detections[j], x2d, y2d, image_size.width, image_size.height) &&
            detections[j].conf > hit_conf)
        {
          hit = static_cast<int>(j);
          hit_conf = detections[j].conf;
        }
      }
      if (hit >= 0) ++votes[hit];
    }

    for (size_t j = 0; j < detections.size(); ++j)
    {
      if (votes[j] <= 0) continue;
      const float ratio = static_cast<float>(votes[j]) / total;
      if (ratio >= min_vote_ && detections[j].conf >= conf_thresh_ && detections[j].classId >= 0)
        candidates.push_back(Candidate{static_cast<int>(c), static_cast<int>(j), ratio, votes[j]});
    }
  }

  // 一对一互斥分配：占比降序 → 同占比命中数多者优先
  std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
    if (a.ratio != b.ratio) return a.ratio > b.ratio;
    return a.votes > b.votes;
  });
  std::vector<bool> cluster_used(clusters.size(), false), det_used(detections.size(), false);
  for (const auto& cand : candidates)
  {
    if (cluster_used[cand.cluster] || det_used[cand.det]) continue;  // 互斥
    cluster_used[cand.cluster] = true;
    det_used[cand.det] = true;
    const auto& d = detections[cand.det];
    labels[cand.cluster].class_id = d.classId;
    labels[cand.cluster].conf = d.conf;
    labels[cand.cluster].tracked = trackableClass(d.classId, className(d.classId));
  }
  return labels;
}

void ImageFusion::drawBoxes(cv::Mat& img, const std::vector<Box>& boxes) const
{
  for (const auto& box : boxes)
  {
    // 局部系 8 角点（±l/2, ±w/2, ±h/2）经四元数旋转 + 平移
    const float hl = 0.5f * box.dimension[0], hw = 0.5f * box.dimension[1], hh = 0.5f * box.dimension[2];
    const Eigen::Vector3f c[8] = {
      box.quaternion * Eigen::Vector3f(-hl, -hw, -hh) + box.position,
      box.quaternion * Eigen::Vector3f( hl, -hw, -hh) + box.position,
      box.quaternion * Eigen::Vector3f( hl,  hw, -hh) + box.position,
      box.quaternion * Eigen::Vector3f(-hl,  hw, -hh) + box.position,
      box.quaternion * Eigen::Vector3f(-hl, -hw,  hh) + box.position,
      box.quaternion * Eigen::Vector3f( hl, -hw,  hh) + box.position,
      box.quaternion * Eigen::Vector3f( hl,  hw,  hh) + box.position,
      box.quaternion * Eigen::Vector3f(-hl,  hw,  hh) + box.position};
    cv::Point2f p[8];
    bool all_in = true;
    for (int i = 0; i < 8; ++i)
    {
      float u, v;
      if (!projectPoint(c[i].x(), c[i].y(), c[i].z(), u, v)) { all_in = false; break; }
      p[i] = cv::Point2f(u, v);
    }
    if (!all_in) continue;  // 有角点在相机后面，整框跳过避免画错
    static const int edges[12][2] = {{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
    const cv::Scalar color(255, 200, 0);  // 青蓝色，区别于红检测框/绿点
    for (const auto& e : edges)
      cv::line(img, p[e[0]], p[e[1]], color, 2, cv::LINE_AA);
    // 类别+ID 标签放最上方角点
    int top = 0;
    for (int i = 1; i < 8; ++i)
      if (p[i].y < p[top].y) top = i;
    cv::putText(img, box.label + "#" + std::to_string(box.id), p[top] + cv::Point2f(2, -4),
                cv::FONT_HERSHEY_PLAIN, 1.2, color, 2, cv::LINE_AA);
  }
}

std::string ImageFusion::className(const int class_id)
{
  static const char* kCoco[] = {
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
    "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
    "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
    "potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard",
    "cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors",
    "teddy bear","hair drier","toothbrush"};
  if (class_id < 0 || class_id >= 80) return "unknown";
  return kCoco[class_id];
}

bool ImageFusion::projectPoint(const float x, const float y, const float z, float& u, float& v) const
{
  const double cx = RT_[0]*x + RT_[1]*y + RT_[2]*z + RT_[3];
  const double cy = RT_[4]*x + RT_[5]*y + RT_[6]*z + RT_[7];
  const double cz = RT_[8]*x + RT_[9]*y + RT_[10]*z + RT_[11];
  if (cz <= 0.05) return false;
  u = static_cast<float>((K_[0]*cx + K_[1]*cy + K_[2]*cz) / cz);
  v = static_cast<float>((K_[3]*cx + K_[4]*cy + K_[5]*cz) / cz);
  return true;
}

// 节点只用 pcl::PointCloud<PointXYZILID>::Ptr 这一种点云指针类型，在这里显式实例化；换点类型时追加一行
template std::vector<ClusterLabel> ImageFusion::labelClusters<pcl::PointCloud<::PointXYZILID>::Ptr>(
    const std::vector<pcl::PointCloud<::PointXYZILID>::Ptr>& clusters, const std::vector<Detection>& detections,
    const cv::Size& image_size) const;

}  // namespace fusion
}  // namespace lidar_obstacle_detector
