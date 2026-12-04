// 图像-点云融合：非地面点逐点投影到图像，落入检测分割 mask 判定该点类别（对照参考工程
// projector_lidar.hpp 逐点逻辑：maskContains 命中中取置信度最高者），簇内多数票聚合。
// 投影前提：图像先经 initUndistortRectifyMap 去畸变到 K 下（参考工程同做法），点云用原始雷达系
// （节点 ROTATE_* 刚体变换须保持单位阵，否则标定 RT 失效）。
#ifndef LIDAR_OBSTACLE_DETECTOR_IMAGE_FUSION_H
#define LIDAR_OBSTACLE_DETECTOR_IMAGE_FUSION_H

#include <array>
#include <string>
#include <vector>
#include <opencv2/core.hpp>

#include "lidar_obstacle_detector/box.h"
#include "yolo/types.h"

namespace lidar_obstacle_detector
{
namespace fusion
{

// 簇级融合结果
struct ClusterLabel
{
  int class_id = -1;          // -1 = 未识别（无 label）
  float conf = 0.f;           // 匹配检测的 YOLO 置信度
  bool tracked = false;       // 是否属于允许跟踪的类别
};

class ImageFusion
{
public:
  // 标定与门限（相机系 = RT * 雷达系；K 为去畸变后内参）
  void setCalibration(const std::array<double, 9>& K, const std::array<double, 16>& RT);
  void setPolicy(const std::vector<std::string>& track_labels, const float conf_thresh, const float min_vote);

  bool trackableClass(const int class_id, const std::string& name) const;

  // 非地面点逐点投影 + mask 判定 + 簇-mask 一对一互斥配对：
  // 1) 每团簇逐点投影查 maskContains（命中多个取置信度最高者，对照参考 ProjectToRawMat）
  // 2) 生成 (簇, mask, 占比) 候选对，占比 = 命中该 mask 的点数 / 簇总点数
  //    （分母为簇内全部点：FOV 外/图像外的点不投票但计入分母，抑制边缘簇误配）
  // 3) 贪心一对一分配（按占比降序，同占比取命中数多者）：
  //    一团簇最多配一个 mask，一个 mask 最多配一团簇——
  //    防标定不准时一个 mask 吞两团簇、或一团簇散进两个 mask
  // CloudPtr = 点云智能指针（避免 pcl::PointCloud<PointT>::Ptr 非推导上下文）
  // 模板实现在 src/lidar_obstacle_detector/image_fusion.cpp，对 pcl::PointCloud<PointXYZILID>::Ptr 显式实例化；
  // 换点类型时在 .cpp 追加一行实例化
  template <typename CloudPtr>
  std::vector<ClusterLabel> labelClusters(const std::vector<CloudPtr>& clusters,
                                          const std::vector<Detection>& detections,
                                          const cv::Size& image_size) const;

  // 调试图：目标 3D 框投影（8 角点 12 棱线 + 类别标签），画在已有点/检测框之上
  void drawBoxes(cv::Mat& img, const std::vector<Box>& boxes) const;

  static std::string className(const int class_id);

private:
  // 针孔投影（图像已去畸变）：p_cam = RT * [x,y,z,1]，近平面 0.05m 裁剪
  bool projectPoint(const float x, const float y, const float z, float& u, float& v) const;

  std::array<double, 9> K_{};
  std::array<double, 16> RT_{};
  std::vector<std::string> track_labels_{"car", "truck", "bus", "person"};
  float conf_thresh_ = 0.25f;
  float min_vote_ = 0.5f;
};

}  // namespace fusion
}  // namespace lidar_obstacle_detector

#endif  // LIDAR_OBSTACLE_DETECTOR_IMAGE_FUSION_H
