#include <ros/ros.h>
#include <ros/console.h>

#include <geometry_msgs/PoseStamped.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>

//#include <jsk_recognition_msgs/BoundingBox.h>
//#include <jsk_recognition_msgs/BoundingBoxArray.h>
//#include <autoware_msgs/DetectedObjectArray.h>

#include "lidar_obstacle_detector/DetectedObjectArray.h"
#include "lidar_obstacle_detector/DetectedObject.h"
#include "lidar_obstacle_detector/Vech_state.h"
#include "lidar_obstacle_detector/Localization.h"
#include "lidar_obstacle_detector/Ins.h"
#include <visualization_msgs/MarkerArray.h>

#include <pcl_ros/point_cloud.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/conversions.h>
#include <pcl/common/common.h>   // getMinMax3D（自定义点类型需随附 impl 实现，原先经 obstacle_detector.hpp 间接包含）
#include <pcl/console/print.h>
#include <pcl/filters/filter.h>
#include <pcl/filters/impl/filter.hpp>  // 自定义点类型需要显式实例化 removeNaNFromPointCloud

#include <dynamic_reconfigure/server.h>
#include <lidar_obstacle_detector/obstacle_detector_Config.h>

#include <future>
#include <algorithm>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <functional>
#include <unordered_set>


// ---- 本工程自己的代码（点云流水线 / 图像融合 / pillar 层 / 共用参数）----
#include "lidar_obstacle_detector/obstacle_detector.h"
#include "lidar_obstacle_detector/point_types.h"
#include "lidar_obstacle_detector/image_fusion.h"
#include "lidar_obstacle_detector/pillar_map.h"
#include "lidar_obstacle_detector/param_utils.h"  // 共用参数（标量/按算法分项）读取
// ---- 各算法模块（头文件在 include/<模块>/，实现在 src/<模块>/，各自编成库）----
#include "travel/tgs.h"                              // TRAVEL 地面分割（TGS）
#include "travel/aos.h"                              // TRAVEL 障碍物聚类（AOS）
#include "patchwork_plusplus/patchwork_plusplus.h"   // Patchwork++ 地面分割
#include "free_space/free_space_map.h"               // 可行驶区域栅格
#include "object_tracker/objecttracker.h"            // 多目标跟踪库（源码原样移植；对接转换见下方 namespace tracking）
#include "yolo/types.h"

// 图像融合（TensorRT 推理；未检测到 CUDA/TensorRT 时编译期关闭，运行降级为全 pillar）
#ifdef LIDAR_YOLO_INFER
#include "yolo/infer.h"
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <image_transport/subscriber_filter.h>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <mutex>
#endif

namespace lidar_obstacle_detector
{
// 与官方 TRAVEL 对齐的点类型（定义在 lidar_obstacle_detector/point_types.h，官方 v0.1 同款）：
// x,y,z + intensity + uint16 label + uint16 id
using PointT = ::PointXYZILID;

// ==================== object_tracker 库对接层 ====================
// 库（include/object_tracker/、src/object_tracker/）不做任何修改：这里只负责
// "检测框 → 库的 Bndbox"与"库航迹 → 输出框"的字段映射。仅本节点使用，故直接放在节点源码里
namespace tracking
{

// 类别名（COCO）↔ 库内目标类别枚举。可跟踪类别只有 car/truck/bus/person，其余归 OTHER
inline Bndbox::ObjectType objectTypeFromName(const std::string& label)
{
  if (label == "person") return Bndbox::PERSON;
  if (label == "car") return Bndbox::CAR;
  if (label == "truck") return Bndbox::TRUCK;
  if (label == "bus") return Bndbox::BUS;
  if (label == "bicycle") return Bndbox::BYCICLE;
  if (label == "motorcycle") return Bndbox::MOTOCYCLE;
  if (label == "unknown" || label.empty()) return Bndbox::NONE;
  return Bndbox::OTHER;
}

inline std::string objectTypeName(const Bndbox::ObjectType type)
{
  switch (type)
  {
    case Bndbox::PERSON: return "person";
    case Bndbox::CAR: return "car";
    case Bndbox::TRUCK: return "truck";
    case Bndbox::BUS: return "bus";
    case Bndbox::BYCICLE: return "bicycle";
    case Bndbox::MOTOCYCLE: return "motorcycle";
    case Bndbox::OTHER: return "other";
    default: return "unknown";
  }
}

// 四元数 → 绕 z 的偏航角（ZYX 欧拉的 yaw 分量）
inline float boxYaw(const Box& box)
{
  return std::atan2(2.0f * (box.quaternion.w() * box.quaternion.z() + box.quaternion.x() * box.quaternion.y()),
                    1.0f - 2.0f * (box.quaternion.y() * box.quaternion.y() + box.quaternion.z() * box.quaternion.z()));
}

// 检测框（传感器系；dimension = 长/宽/高，长边沿框自身 x 轴）→ 库的激光雷达检测结果
inline Bndbox toDetection(const Box& box)
{
  const Bndbox::ObjectType type = objectTypeFromName(box.label);
  return Bndbox(box.position.x(), box.position.y(), box.position.z(),
                box.dimension.x(), box.dimension.y(), box.dimension.z(),
                boxYaw(box), box.velocity.x(), box.velocity.y(),
                box.score, static_cast<int>(type), type, Bndbox::LIDAR);
}

// 库航迹 → 输出框：位置/速度取 UKF 估计，尺寸取 SizeKF 估计，高度/朝向/类别/置信度取航迹记忆值
inline Box toBox(const Track& track, const std::vector<geometry_msgs::Point32>& convex_hull)
{
  const Bndbox& b = track.Box;
  Box box(track.id, Eigen::Vector3f(b.x, b.y, b.z), Eigen::Vector3f(b.length, b.width, b.height),
          Eigen::Quaternionf(Eigen::AngleAxisf(b.rotation, Eigen::Vector3f::UnitZ())), convex_hull);
  box.velocity = Eigen::Vector3f(b.vx, b.vy, 0.0f);
  box.label = objectTypeName(b.object_type);
  box.score = b.score;
  return box;
}

// 已确认（is_pub）航迹 → 本帧输出框。
// 凸包是逐帧几何量，库不维护：missed_count==0 说明航迹本帧匹配到了检测，按库同款代价
//（中心距 / 两者较小最大边长）把最近的未占用检测凸包挂上去；未匹配的延续帧凸包留空
inline std::vector<Box> trackedBoxes(const std::vector<Track>& tracks, const std::vector<Box>& detections,
                                     const float distance_threshold)
{
  std::vector<Box> out;
  std::vector<bool> det_used(detections.size(), false);
  for (const auto& track : tracks)
  {
    if (!track.is_pub) continue;
    std::vector<geometry_msgs::Point32> hull;
    if (track.missed_count == 0)
    {
      int best = -1;
      float best_cost = distance_threshold;
      const float trk_max_dim = std::max(track.Box.length, std::max(track.Box.width, track.Box.height));
      for (size_t j = 0; j < detections.size(); ++j)
      {
        if (det_used[j]) continue;
        const Box& d = detections[j];
        const float dx = track.Box.x - d.position.x(), dy = track.Box.y - d.position.y(), dz = track.Box.z - d.position.z();
        const float det_max_dim = std::max(d.dimension.x(), std::max(d.dimension.y(), d.dimension.z()));
        const float cost = std::sqrt(dx * dx + dy * dy + dz * dz) / std::min(trk_max_dim, det_max_dim);
        if (cost < best_cost) { best_cost = cost; best = static_cast<int>(j); }
      }
      if (best >= 0)
      {
        det_used[best] = true;
        hull = detections[best].convex_hull;
      }
    }
    out.push_back(toBox(track, hull));
  }
  return out;
}

// 库的有效参数：ObjectTracker 构造函数对越界值回退库默认（max_missed 合法 [2,10] 默认 4，
// min_birth 合法 [1,5] 默认 2）。节点侧推进生命周期时要用同一个有效值
inline int effectiveMaxMissed(const int v) { return (v < 2 || v > 10) ? 4 : v; }
inline int effectiveMinBirth(const int v)  { return (v < 1 || v > 5) ? 2 : v; }

// 零检测帧推进一帧航迹生命周期（库源码原样保留，这一步由节点代劳）。
// ObjectTracker::ProcessMeasurement 在检测列表为空时直接返回，既不累加 missed_count 也不调
// RemoveDeadTracks：场景里再没有可跟踪目标时，全部已确认航迹会冻结在最后一帧位置一直输出。
// 这里按库同款流程走一帧（全部航迹视为未匹配）：确认判定 → missed_count+1 → 达上限的移除。
// 移除不经过库的私有 ID 回收，这些 ID 不再复用（库自增发号，不影响唯一性）
inline void advanceTracksNoDetection(std::vector<Track>& tracks, const int max_missed, const int min_birth)
{
  for (auto& track : tracks)
  {
    if (track.birth_count >= min_birth)
    {
      track.is_pub = true;
      track.birth_count = 0;
    }
    ++track.missed_count;
  }
  tracks.erase(std::remove_if(tracks.begin(), tracks.end(),
                               [max_missed](const Track& track) { return track.missed_count >= max_missed; }),
               tracks.end());
}

}  // namespace tracking

float ROTATE_X, ROTATE_Y, ROTATE_Z, ROTATE_ROLL, ROTATE_PITCH, ROTATE_YAW;

// 位级精确匹配的哈希与相等比较。
// 三种地面分割方法（FugSeg/RGPF/TRAVEL）输出的点均为 filtered_cloud 点的原样拷贝，
// 因此用精确浮点相等做并集匹配是可靠的。
struct PointXYZHash
{
  std::size_t operator()(const PointT& p) const
  {
    const std::size_t hx = std::hash<float>{}(p.x);
    const std::size_t hy = std::hash<float>{}(p.y);
    const std::size_t hz = std::hash<float>{}(p.z);
    return hx ^ (hy << 1) ^ (hz << 2);
  }
};
struct PointXYZEqual
{
  bool operator()(const PointT& a, const PointT& b) const
  {
    return a.x == b.x && a.y == b.y && a.z == b.z;
  }
};
using GroundPointSet = std::unordered_set<PointT, PointXYZHash, PointXYZEqual>;

// Pointcloud Filtering Parameters
std::string BOX_METHOD;
bool USE_TRACKING;
std::string GROUND_SEGMENT_TYPE;
std::string CLUSTER_METHOD;
float VOXEL_GRID_SIZE;
Eigen::Vector4f ROI_MAX_POINT, ROI_MIN_POINT;
float CLUSTER_THRESH;
int CLUSTER_MAX_SIZE, CLUSTER_MIN_SIZE;
float MAX_OBJECT_SIZE;
bool GROUND_REFINE; float GROUND_REFINE_THRESHOLD;  // 超大簇视为结构不发目标框（0=禁用）
float TRACK_DISTANCE_THRESHOLD;  // 关联距离阈值（中心距/目标最大边长，归一化；库默认 1.0，范围 [0.1,3.0]）
int TRACK_MAX_MISSED, TRACK_MIN_BIRTH;
// 图像融合（/fusion/ 段，常开语义）：有相机（图像新鲜+推理可用）时只有带跟踪类别的目标进跟踪；
// 无相机/推理不可用时不执行跟踪、全部压 pillar
float FUSION_CONF_THRESH, FUSION_MIN_VOTE, FUSION_MAX_IMAGE_AGE, FUSION_EROSION_FACTOR;

// 分割 mask 腐蚀（语义对照参考工程 erodeMask：面积自适应核去边界像素，
// 抵消雷达-相机标定误差背景点；实现改为只在检测框 ROI 内运算——mask 在框外
// 本就为 0，全图循环是参考工程的性能浪费，1080p 下每检测 4M 像素×2 遍会拖爆 10Hz 回调）
static void erodeMask(Detection& det, int img_w, int img_h, float erosion_factor) {
    std::vector<float>& mask = det.maskMatrix;
    if (mask.size()!=static_cast<size_t>(img_w)*img_h || erosion_factor<=0) return;
    // ROI = 检测框（mask 裁剪时框外已置 0）
    int x0 = std::max(0, static_cast<int>(det.bbox[0]));
    int y0 = std::max(0, static_cast<int>(det.bbox[1]));
    int x1 = std::min(img_w - 1, static_cast<int>(det.bbox[2]));
    int y1 = std::min(img_h - 1, static_cast<int>(det.bbox[3]));
    const int w = x1 - x0, h = y1 - y0;
    if (w <= 0 || h <= 0) return;

    // 1. ROI 内 float mask (0~1) → 二值 CV_8UC1
    cv::Mat roi(h, w, CV_8UC1);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            roi.at<uint8_t>(y, x) = (mask[(y0 + y) * img_w + (x0 + x)] > 0.5f) ? 255 : 0;

    // 2. 面积自适应核（sqrt(面积)/factor，夹 [3,30] 取奇数）
    int area = cv::countNonZero(roi);
    if (area < 10) return;  // mask 太小，不腐蚀
    int kernel_size = static_cast<int>(std::sqrt(area) / erosion_factor);
    kernel_size = std::max(3, std::min(30, kernel_size));
    if (kernel_size % 2 == 0) ++kernel_size;

    // 3. 形态学腐蚀（BORDER_ISOLATED+0：ROI 外按 0 处理，与全图腐蚀等价）
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(kernel_size, kernel_size));
    cv::Mat eroded;
    cv::erode(roi, eroded, kernel, cv::Point(-1, -1), 1, cv::BORDER_CONSTANT | cv::BORDER_ISOLATED, cv::Scalar(0));

    // 4. 写回 ROI
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            mask[(y0 + y) * img_w + (x0 + x)] = (eroded.at<uint8_t>(y, x) > 0) ? 1.0f : 0.0f;
}
// 采集系统占位点剔除：无回波像素被填成 (x,y 沿光线, z≈0)。
// 实测 rosbag-0025 每帧 ~3.3 万个（z==0.0 精确值 + z≈2.7e-9 两档，占 25%）；
// 速腾M1（zhenkong bag）另有 (x≈±6e-14, y≈0, z=任意) 竖线垃圾 ~1.7 万/帧，
// 以 |x|<1e-6（1μm，真实点不可能）一并覆盖，不引入额外语义
bool REMOVE_PLACEHOLDER;

class ObstacleDetectorNode
{
 public:
  ObstacleDetectorNode();
  virtual ~ObstacleDetectorNode() {};

 private:
  Eigen::Affine3f main_transform_;
  size_t obstacle_id_;
  size_t last_num_boxes_ = 0;
  std::string bbox_target_frame_, bbox_source_frame_;
  std::vector<Box> curr_boxes_;
  std::shared_ptr<ObstacleDetector<PointT>> obstacle_detector;
  // 多目标跟踪（object_tracker 库，源码原样移植）：仅跟踪开启时创建，bag 循环时间回卷时重建
  std::unique_ptr<ObjectTracker> tracker_;
  int64_t tracker_stamp_us_ = 0;        // 上帧消息时间戳（时间回卷检测）
  std::vector<Box> last_tracked_boxes_;  // 上帧已确认航迹的输出框（track 引导聚合用）
  std::vector<Box> runTracking(const std::vector<Box>& detections, const int64_t stamp_us);
  double veh_x, veh_y, veh_z;
  float veh_course;

  ros::NodeHandle nh;
  dynamic_reconfigure::Server<lidar_obstacle_detector::obstacle_detector_Config> server;
  dynamic_reconfigure::Server<lidar_obstacle_detector::obstacle_detector_Config>::CallbackType f;

  ros::Subscriber sub_lidar_points;
  ros::Subscriber sub_odom_topic;
  ros::Publisher pub_cloud_ground;
  ros::Publisher pub_cloud_clusters;
  ros::Publisher pub_cloud_labeled;
  ros::Publisher pub_boxes_id;    // 目标 ID 文本（参考 byssZi/multi_object_tracker 的 bounding_boxes_id）
  ros::Publisher pub_boxes_hull;  // 底面凸包
  ros::Publisher pub_drivable_area;  // 可行驶区域占据栅格（移植 pointcloud2_to_occupancy）
  free_space::FreeSpaceMap free_space_map_;
  bool DRIVABLE_AREA_ENABLE;

  // 缓存 ROS 消息 → PointT 的字段映射：
  // fromROSMsg 每帧重建映射并对消息缺失的字段（label/id）打印警告，缓存后只建一次
  pcl::MsgFieldMap msg_field_map_;
  std::string msg_field_sig_;
  //ros::Publisher pub_jsk_bboxes;
  //ros::Publisher pub_autoware_objects;
  ros::Publisher pub_marker_bboxes;
  ros::Publisher pub_objects;
  ros::Publisher pub_pillars_markers;  // 无 label 障碍 2.5D 立体柱可视化（半透明方柱按高度渐变色）
  ros::Publisher pub_debug_image;   // 相机画面（含融合叠加：检测框/投影点/3D 框线框）
  pillar::PillarMap pillar_map_;
  fusion::ImageFusion image_fusion_;
#ifdef LIDAR_YOLO_INFER
  std::unique_ptr<YoloDetector> yolo_detector_;
  // 图像+点云软同步（对照参考工程：过滤器订阅 + ApproximateTime，配对即融合）
  using SyncPolicy = message_filters::sync_policies::ApproximateTime<sensor_msgs::Image, sensor_msgs::PointCloud2>;
  using Sync = message_filters::Synchronizer<SyncPolicy>;
  image_transport::SubscriberFilter sub_image_filter_;
  message_filters::Subscriber<sensor_msgs::PointCloud2> sub_cloud_filter_;
  std::shared_ptr<Sync> sync_;
  std::mutex image_mutex_;          // 最新一帧（去畸变后）图像缓存（相机画面降级连发用）
  cv::Mat latest_image_;
  bool undistort_ready_ = false;
  cv::Mat undistort_map1_, undistort_map2_;
  cv::Mat camera_K_;                // 内参（去畸变后投影用）
  cv::Mat camera_D_;                // 畸变系数（全零则图像为已校正图）
  bool has_distortion_ = false;
#endif

  void lidarPointsCallback(const sensor_msgs::PointCloud2::ConstPtr& lidar_points);
  void odomCallback(const lidar_obstacle_detector::Localization::ConstPtr& odom);
#ifdef LIDAR_YOLO_INFER
  // 软同步配对回调（唯一输入路径）：图像去畸变入缓存 → 完整融合流程
  void syncCallback(const sensor_msgs::ImageConstPtr& img_msg, const sensor_msgs::PointCloud2::ConstPtr& lidar_points);
  void imageCallback(const sensor_msgs::ImageConstPtr& img_msg);  // 仅去畸变+缓存
#endif
  void processCloud(const sensor_msgs::PointCloud2::ConstPtr& lidar_points, const bool synced_image);
  void publishClouds(const pcl::PointCloud<PointT>::Ptr& cloud_ground, const pcl::PointCloud<PointT>::Ptr& cloud_nonground, const std_msgs::Header& header);
  visualization_msgs::Marker transformMarker(const Box& box, const std_msgs::Header& header, const geometry_msgs::Pose& pose_transformed);
  lidar_obstacle_detector::DetectedObject transformObject(const Box& box, const std_msgs::Header& header, const geometry_msgs::Pose& pose_transformed);
  //jsk_recognition_msgs::BoundingBox transformJskBbox(const Box& box, const std_msgs::Header& header, const geometry_msgs::Pose& pose_transformed);
  //autoware_msgs::DetectedObject transformAutowareObject(const Box& box, const std_msgs::Header& header, const geometry_msgs::Pose& pose_transformed);
  void publishDetectedObjects(std::vector<pcl::PointCloud<PointT>::Ptr>&& cloud_clusters, std::vector<pcl::PointCloud<PointT>::Ptr>&& convex_clusters,
                              const std_msgs::Header& header, const int64_t stamp_us,
                              const std::vector<fusion::ClusterLabel>& cluster_labels, const bool fusion_active,
                              const std::vector<Detection>& detections, const cv::Mat& debug_image);

  boost::shared_ptr<travel::TravelGroundSeg<PointT>> travel_ground_seg;
  boost::shared_ptr<travel::ObjectCluster<PointT>> travel_object_seg;

  boost::shared_ptr<PatchWorkpp<PointT>> PatchworkppGroundSeg;
};

// Dynamic parameter server callback function
void dynamicParamCallback(lidar_obstacle_detector::obstacle_detector_Config& config, uint32_t level)
{
  ROTATE_X = config.rotate_x;
  ROTATE_Y = config.rotate_y;
  ROTATE_Z = config.rotate_z;
  ROTATE_ROLL = config.rotate_roll;
  ROTATE_PITCH = config.rotate_pitch;
  ROTATE_YAW = config.rotate_yaw;

  // Pointcloud Filtering Parameters
  BOX_METHOD = config.box_method;
  GROUND_SEGMENT_TYPE = config.ground_segment;
  CLUSTER_METHOD = config.cluster_method;
  ROI_MAX_POINT = Eigen::Vector4f(config.roi_max_x, config.roi_max_y, config.roi_max_z, 1);
  ROI_MIN_POINT = Eigen::Vector4f(config.roi_min_x, config.roi_min_y, config.roi_min_z, 1);
}

ObstacleDetectorNode::ObstacleDetectorNode() : veh_x(0.0), veh_y(0.0), veh_z(0.0), veh_course(0.0)
{
  ros::NodeHandle private_nh("~");
  
  std::string lidar_points_topic;
  std::string cloud_ground_topic;
  std::string cloud_clusters_topic;
  std::string cloud_labeled_topic;
  std::string boxes_id_topic;
  std::string boxes_hull_topic;
  std::string drivable_area_topic;
  //std::string jsk_bboxes_topic;
  //std::string autoware_objects_topic;
  std::string marker_bboxes_topic;
  std::string objects_topic;

  private_nh.param("lidar_points_topic", lidar_points_topic, std::string("/PCD_DATA0"));
  private_nh.param("cloud_ground_topic", cloud_ground_topic, std::string("obstacle_detector/cloud_ground"));
  private_nh.param("cloud_clusters_topic", cloud_clusters_topic, std::string("obstacle_detector/cloud_clusters"));
  private_nh.param("cloud_labeled_topic", cloud_labeled_topic, std::string("obstacle_detector/cloud_labeled"));
  private_nh.param("boxes_id_topic", boxes_id_topic, std::string("obstacle_detector/bounding_boxes_id"));
  private_nh.param("boxes_hull_topic", boxes_hull_topic, std::string("obstacle_detector/bounding_boxes_hull"));
  private_nh.param("drivable_area_topic", drivable_area_topic, std::string("obstacle_detector/drivable_area"));
  private_nh.param("jsk_bboxes_topic", marker_bboxes_topic, std::string("obstacle_detector/jsk_bboxes"));
  private_nh.param("autoware_objects_topic", objects_topic, std::string("/autoware_tracker/cluster/objects"));
  // tf2 禁止 frame_id 带前导斜杠（"/PCD_DATA0" 会触发 canTransform Invalid argument 告警）
  private_nh.param("bbox_target_frame", bbox_target_frame_, std::string("PCD_DATA0"));
  

#ifndef LIDAR_YOLO_INFER
  // 无 TensorRT 构建：无相机无同步，纯点云订阅（降级语义：不跟踪、全 pillar）
  sub_lidar_points = nh.subscribe(lidar_points_topic, 1, &ObstacleDetectorNode::lidarPointsCallback, this);
#endif
  sub_odom_topic = nh.subscribe("/odomData", 1, &ObstacleDetectorNode::odomCallback, this);
  pub_cloud_ground = nh.advertise<sensor_msgs::PointCloud2>(cloud_ground_topic, 1);
  pub_cloud_clusters = nh.advertise<sensor_msgs::PointCloud2>(cloud_clusters_topic, 1);
  pub_cloud_labeled = nh.advertise<sensor_msgs::PointCloud2>(cloud_labeled_topic, 1);
  pub_boxes_id = nh.advertise<visualization_msgs::MarkerArray>(boxes_id_topic, 1);
  pub_boxes_hull = nh.advertise<visualization_msgs::MarkerArray>(boxes_hull_topic, 1);
  pub_drivable_area = nh.advertise<nav_msgs::OccupancyGrid>(drivable_area_topic, 1);
  pub_marker_bboxes = nh.advertise<visualization_msgs::MarkerArray>(marker_bboxes_topic, 1);
  pub_objects = nh.advertise<lidar_obstacle_detector::DetectedObjectArray>(objects_topic, 1);
  {
    std::string pillars_marker_topic, camera_view_topic;
    private_nh.param("pillars_marker_topic", pillars_marker_topic, std::string("obstacle_detector/pillars_markers"));
    private_nh.param("camera_view_topic", camera_view_topic, std::string("/fusion/camera_view"));
    pub_pillars_markers = nh.advertise<visualization_msgs::MarkerArray>(pillars_marker_topic, 1);
    pub_debug_image = nh.advertise<sensor_msgs::Image>(camera_view_topic, 1);
  }
  //pub_jsk_bboxes = nh.advertise<jsk_recognition_msgs::BoundingBoxArray>(jsk_bboxes_topic, 1);
  //pub_autoware_objects = nh.advertise<autoware_msgs::DetectedObjectArray>(autoware_objects_topic, 1);

  // Dynamic Parameter Server & Function
  f = boost::bind(&dynamicParamCallback, _1, _2);
  server.setCallback(f);

  // Create point processor
  obstacle_detector = std::make_shared<ObstacleDetector<PointT>>();
  obstacle_id_ = 0;

  travel_ground_seg.reset(new travel::TravelGroundSeg<PointT>(&nh));
  travel_object_seg.reset(new travel::ObjectCluster<PointT>(&nh)); 
  PatchworkppGroundSeg.reset(new PatchWorkpp<PointT>(&nh));

  // 运行参数（yaml 的 /runtime/ 段：输入过滤 / 地面精修 / 结构降级 / 跟踪）
  nh.param("/runtime/use_tracking", USE_TRACKING, true);
  nh.param("/runtime/voxel_grid_size", VOXEL_GRID_SIZE, 0.2f);
  nh.param("/runtime/ground_refine", GROUND_REFINE, true);
  nh.param("/runtime/ground_refine_threshold", GROUND_REFINE_THRESHOLD, 0.3f);
  nh.param("/runtime/max_object_size", MAX_OBJECT_SIZE, 15.0f);
  nh.param("/runtime/track_max_missed", TRACK_MAX_MISSED, 4);
  nh.param("/runtime/track_min_birth", TRACK_MIN_BIRTH, 2);
  nh.param("/runtime/track_distance_threshold", TRACK_DISTANCE_THRESHOLD, 1.0f);
  nh.param("/runtime/remove_placeholder", REMOVE_PLACEHOLDER, true);

  // 可行驶区域（yaml 的 /free_space/ 段，移植 pointcloud2_to_occupancy）
  {
    free_space::FreeSpaceParams fsp;
    double res = 0.25, min_h = 2.4, min_r = 1.0, out_r = 1.0, az_min = -180.0, az_max = 180.0;
    int out_n = 5;
    nh.param("/free_space/enabled", DRIVABLE_AREA_ENABLE, true);
    nh.param("/grid/resolution", res, 0.25);  // 与 pillar 栅格共用
    nh.param("/free_space/length", fsp.length, 100);
    nh.param("/free_space/point_num", fsp.point_num, 360);
    nh.param("/free_space/min_height", min_h, 2.4);
    min_r = params::getFor<double>(nh, "/lidar/min_range", "free_space", 1.0);  // 与地面分割/聚类共用近距盲区
    nh.param("/free_space/azimuth_min", az_min, -180.0);
    nh.param("/free_space/azimuth_max", az_max, 180.0);
    nh.param("/free_space/max_range", fsp.max_range, 0.0);
    nh.param("/free_space/outlier_radius", out_r, 1.0);
    nh.param("/free_space/outlier_count", out_n, 5);
    fsp.resolution = res; fsp.min_height = min_h; fsp.min_range = min_r;
    fsp.outlier_radius = out_r; fsp.outlier_count = out_n;
    fsp.azimuth_min = az_min; fsp.azimuth_max = az_max;
    free_space_map_.setParams(fsp);
  }

  // 图像融合（yaml 的 /fusion/ 段；标定数值来自 multi_sensor_calibration 标定包）
  {
    std::vector<double> K9, D5, RT16;
    std::vector<std::string> track_labels;
    double conf_thresh = 0.25, min_vote = 0.5;
    nh.param("/fusion/conf_thresh", conf_thresh, 0.25);
    nh.param("/fusion/min_vote", min_vote, 0.5);
    nh.param("/fusion/max_image_age", FUSION_MAX_IMAGE_AGE, 0.5f);
    double erosion_factor = 18.0;
    nh.param("/fusion/erosion_factor", erosion_factor, 18.0);
    FUSION_EROSION_FACTOR = static_cast<float>(erosion_factor);
    nh.param("/fusion/track_labels", track_labels, std::vector<std::string>{"car", "truck", "bus", "person"});
    nh.param("/fusion/camera_matrix", K9, std::vector<double>{640, 0, 960, 0, 640, 520, 0, 0, 1});
    nh.param("/fusion/distort", D5, std::vector<double>(5, 0.0));
    nh.param("/fusion/lidar2camera", RT16, std::vector<double>(16, 0.0));
    FUSION_CONF_THRESH = static_cast<float>(conf_thresh);
    FUSION_MIN_VOTE = static_cast<float>(min_vote);

    std::array<double, 9> K{};
    std::array<double, 16> RT{};
    std::copy_n(K9.begin(), std::min<size_t>(K9.size(), 9), K.begin());
    std::copy_n(RT16.begin(), std::min<size_t>(RT16.size(), 16), RT.begin());
    image_fusion_.setCalibration(K, RT);  // 外参按标定原样使用，对齐与否由联调判定
    image_fusion_.setPolicy(track_labels, FUSION_CONF_THRESH, FUSION_MIN_VOTE);

    pillar::PillarParams pp;
    double pillar_res = 0.25;
    nh.param("/grid/resolution", pillar_res, 0.25);  // 与可行驶区域栅格共用
    pp.resolution = static_cast<float>(pillar_res);
    pillar_map_.setParams(pp);

#ifdef LIDAR_YOLO_INFER
    {
      camera_K_ = cv::Mat(3, 3, CV_64F, K.data()).clone();
      camera_D_ = cv::Mat(1, 5, CV_64F, cv::Scalar(0));
      if (D5.size() == 5)
        for (int i = 0; i < 5; ++i) camera_D_.at<double>(i) = D5[i];
      has_distortion_ = std::any_of(D5.begin(), D5.end(), [](double v) { return std::abs(v) > 1e-9; });
      std::string onnx_path, plan_path;
      nh.param("/fusion/onnx_path", onnx_path, std::string("/home/czj/catkin_ws/src/lidar_obstacle_detector/model/yolo11s-seg.onnx"));
      nh.param("/fusion/plan_path", plan_path, std::string("/home/czj/catkin_ws/src/lidar_obstacle_detector/model/yolo11s-seg.plan"));
      try
      {
#ifdef LIDAR_YOLO_ASCEND
        // 昇腾后端：atc 转出的 om 模型（onnx 参数留空，接口同形）
        std::string om_path;
        nh.param("/fusion/om_path", om_path, std::string("/run/media/sda1/czj/catkin_ws/src/lidar_obstacle_detector/model/yolo11s-seg.om"));
        yolo_detector_.reset(new YoloDetector(om_path, ""));
        ROS_INFO("Image fusion: Ascend ACL YOLO detector ready (om=%s)", om_path.c_str());
#else
        yolo_detector_.reset(new YoloDetector(plan_path, onnx_path));
        ROS_INFO("Image fusion: TensorRT YOLO detector ready (onnx=%s)", onnx_path.c_str());
#endif
      }
      catch (const std::exception& e)
      {
        ROS_ERROR("Image fusion: inference backend init failed (%s) — degraded, no tracking", e.what());
        yolo_detector_.reset();
      }
      std::string image_topic;
      nh.param("/fusion/image_topic", image_topic, std::string("/camera/image_raw"));
      // 图像+点云软同步——对照参考工程 yolo_pointcloud_detect_node 原样：
      // 两条过滤器订阅（队列10，图像带 TransportHints）+ ApproximateTime(队列10)，
      // 仅此一条输入路径（无独立点云订阅、无仲裁回退）
      double sync_slop = 0.06;
      nh.param("/fusion/sync_slop", sync_slop, 0.06);
      image_transport::ImageTransport it(nh);
      sub_image_filter_.subscribe(it, image_topic, 10,
                                  image_transport::TransportHints("raw", ros::TransportHints(), nh));
      sub_cloud_filter_.subscribe(nh, lidar_points_topic, 10);
      sync_.reset(new Sync(SyncPolicy(10), sub_image_filter_, sub_cloud_filter_));
      sync_->setMaxIntervalDuration(ros::Duration(sync_slop));
      sync_->setReset(true);  // 时间回卷（bag 循环）时重置同步
      sync_->registerCallback(boost::bind(&ObstacleDetectorNode::syncCallback, this, _1, _2));
      ROS_INFO("Image fusion: soft-sync %s + %s (slop=%.2fs)", image_topic.c_str(), lidar_points_topic.c_str(), sync_slop);
    }
#else
    ROS_WARN("Built without TensorRT — no camera/no tracking, all obstacles -> pillars");
#endif
  }

  // 地面分割 · FugSeg：专有参数在 yaml 的 fugseg: 段；传感器/处理范围等共用参数在 lidar: 段
  {
    FugSegParams fp;
    nh.param("/fugseg/seed_height", fp.seed_height, fp.seed_height);
    nh.param("/fugseg/angular_resolution", fp.ang_res_deg, fp.ang_res_deg);
    nh.param("/fugseg/bin_resolution", fp.bin_res, fp.bin_res);
    nh.param("/fugseg/inlier_threshold", fp.inlier_thre, fp.inlier_thre);
    nh.param("/fugseg/dslope_max", fp.dslope_deg, fp.dslope_deg);
    nh.param("/fugseg/gap_radial_max", fp.gap_radial, fp.gap_radial);
    nh.param("/lidar/sensor_height", fp.sensor_height, fp.sensor_height);
    nh.param("/lidar/range_accuracy", fp.range_acc, fp.range_acc);
    nh.param("/lidar/hor_angle_accuracy", fp.hor_acc_deg, fp.hor_acc_deg);
    nh.param("/lidar/ver_angle_accuracy", fp.ver_acc_deg, fp.ver_acc_deg);
    fp.range_min = params::getFor<float>(nh, "/lidar/min_range", "fugseg", fp.range_min);
    fp.range_max = params::getFor<float>(nh, "/lidar/max_range", "fugseg", fp.range_max);
    obstacle_detector->setFugSegParams(fp);
  }

  // 聚类 · 欧氏/ADAPTIVE（专有参数在 yaml 的 euclidean: 段；簇点数上下限与 AOS 共用 cluster_size:）
  nh.param("/euclidean/threshold", CLUSTER_THRESH, 0.6f);
  CLUSTER_MIN_SIZE = params::getFor<int>(nh, "/cluster_size/min", "euclidean", 10);
  CLUSTER_MAX_SIZE = params::getFor<int>(nh, "/cluster_size/max", "euclidean", 5000);
  double range_gain = 0.02;
  bool track_guided = false;
  nh.param("/euclidean/range_gain", range_gain, 0.02);
  nh.param("/euclidean/track_guided", track_guided, false);
  obstacle_detector->setClusterRangeGain(range_gain);
  obstacle_detector->setTrackGuided(track_guided);

  // 输入预过滤：自车盒（yaml 的 /runtime/ 段）
  {
    std::vector<double> ego_min_v, ego_max_v;
    nh.param("/runtime/ego_min", ego_min_v, std::vector<double>{-1.5, -1.7, -1.0});
    nh.param("/runtime/ego_max", ego_max_v, std::vector<double>{2.6, 1.7, -0.4});
    if (ego_min_v.size() == 3 && ego_max_v.size() == 3)
      obstacle_detector->setEgoBox(Eigen::Vector4f(ego_min_v[0], ego_min_v[1], ego_min_v[2], 1),
                                    Eigen::Vector4f(ego_max_v[0], ego_max_v[1], ego_max_v[2], 1));
  }
}

void ObstacleDetectorNode::odomCallback(const lidar_obstacle_detector::Localization::ConstPtr& odom )
{
  veh_x = odom->location.pose.pose.position.x;
  veh_y = odom->location.pose.pose.position.y;
  veh_z = 0;

  tf2::Quaternion quat;
  quat.setValue(
    odom->location.pose.pose.orientation.x,
    odom->location.pose.pose.orientation.y,
    odom->location.pose.pose.orientation.z,
    odom->location.pose.pose.orientation.w);
  tf2::Matrix3x3 m(quat);
  double roll, pitch, yaw;
  m.getRPY(roll, pitch, yaw);
  veh_course = yaw;
}

#ifdef LIDAR_YOLO_INFER
// 图像回调：cv_bridge 转 BGR → 需要时按内参去畸变（之后所有投影按无畸变 K 进行，
// 参考工程同做法）→ 缓存最新一帧供雷达帧触发异步推理
void ObstacleDetectorNode::imageCallback(const sensor_msgs::ImageConstPtr& img_msg)
{
  cv_bridge::CvImageConstPtr cv_ptr;
  try
  {
    cv_ptr = cv_bridge::toCvShare(img_msg, sensor_msgs::image_encodings::BGR8);
  }
  catch (const cv_bridge::Exception& e)
  {
    ROS_ERROR_THROTTLE(2.0, "Image fusion: cv_bridge failed: %s", e.what());
    return;
  }
  if (cv_ptr->image.empty()) return;

  // 去畸变输出到新缓冲：禁止原地 remap（源缓冲与异步推理线程共享，原地写会竞争）
  cv::Mat rectified;
  if (has_distortion_)
  {
    if (undistort_map1_.empty() || undistort_map1_.size() != cv_ptr->image.size())
      cv::initUndistortRectifyMap(camera_K_, camera_D_, cv::Mat(), camera_K_, cv_ptr->image.size(), CV_32F,
                                  undistort_map1_, undistort_map2_);
    cv::remap(cv_ptr->image, rectified, undistort_map1_, undistort_map2_, cv::INTER_LINEAR);
  }
  else
  {
    rectified = cv_ptr->image.clone();  // 独立缓冲，脱离消息生命周期
  }

  {
    std::lock_guard<std::mutex> lk(image_mutex_);
    latest_image_ = rectified;
  }
}
#endif

#ifdef LIDAR_YOLO_INFER
// 软同步配对回调（唯一输入路径，对照参考工程）：图像去畸变入缓存 → 走完整融合流程
void ObstacleDetectorNode::syncCallback(const sensor_msgs::ImageConstPtr& img_msg,
                                        const sensor_msgs::PointCloud2::ConstPtr& lidar_points)
{
  imageCallback(img_msg);
  processCloud(lidar_points, true);
}
#endif

// 纯点云回调（仅无 TensorRT 构建接线；TRT 构建下软同步是唯一输入路径）
void ObstacleDetectorNode::lidarPointsCallback(const sensor_msgs::PointCloud2::ConstPtr& lidar_points)
{
  processCloud(lidar_points, false);
}

void ObstacleDetectorNode::processCloud(const sensor_msgs::PointCloud2::ConstPtr& lidar_points, const bool synced_image)
{
  ROS_DEBUG("lidar points recieved");
  // Time the whole process + 每步耗时
  const auto start_time = std::chrono::steady_clock::now();
  auto tp = start_time;
  auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  double t_convert = 0, t_filter = 0, t_ground = 0, t_refine = 0, t_freespace = 0,
         t_cluster = 0, t_merge = 0, t_label = 0, t_yolo_wait = 0, t_publish = 0, t_total = 0;
  const auto pointcloud_header = lidar_points->header;
  const int64_t stamp_us = pointcloud_header.stamp.toNSec() / 1000;  // 消息时间戳：跟踪器的时间回卷检测用
  bbox_source_frame_ = lidar_points->header.frame_id;

  // ---- 图像融合：同步配对帧取缓存图像异步起 YOLO 推理（与地面分割/聚类并行）----
  // 配对由 ApproximateTime(slop) 保证时间一致；降级帧沿用最近缓存供相机画面连续发布
  cv::Mat fusion_image;
  bool fusion_image_fresh = false;
  std::future<std::vector<Detection>> yolo_future;
#ifdef LIDAR_YOLO_INFER
  if (yolo_detector_)
  {
    {
      std::lock_guard<std::mutex> lk(image_mutex_);
      fusion_image = latest_image_;
    }
    if (synced_image && !fusion_image.empty())
    {
      fusion_image_fresh = true;
      cv::Mat img = fusion_image;
      yolo_future = std::async(std::launch::async, [this, img]() mutable {
        return yolo_detector_->inference(img);  // img 为独立缓冲，推理含全图 maskMatrix 生成
      });
    }
  }
#endif

  pcl::PointCloud<PointT>::Ptr raw_cloud(new pcl::PointCloud<PointT>);
  {
    // 带缓存的转换：字段结构变化（换雷达）时才重建映射
    pcl::PCLPointCloud2 pcl_msg;
    pcl_conversions::toPCL(*lidar_points, pcl_msg);
    std::string sig;
    sig.reserve(pcl_msg.fields.size() * 12);
    for (const auto& f : pcl_msg.fields) { sig += f.name; sig += ';'; }
    if (sig != msg_field_sig_)
    {
      msg_field_map_.clear();
      pcl::createMapping<PointT>(pcl_msg.fields, msg_field_map_);
      msg_field_sig_ = sig;
    }
    pcl::fromPCLPointCloud2(pcl_msg, *raw_cloud, msg_field_map_);
  }
  // 剔除采集系统占位点/竖线垃圾 + NaN 空洞 + 刚体变换 + label/id 复位：
  // 统一在下方单遍融合循环完成（占位判据按传感器系坐标，在变换前判定）
  main_transform_ = Eigen::Affine3f::Identity();
  main_transform_.rotate(Eigen::AngleAxisf(ROTATE_YAW, Eigen::Vector3f::UnitZ()));
        // Y 轴上旋转 pitch 弧度
  main_transform_.rotate(Eigen::AngleAxisf(ROTATE_PITCH, Eigen::Vector3f::UnitY()));
        // X 轴上旋转 roll 弧度
  main_transform_.rotate(Eigen::AngleAxisf(ROTATE_ROLL, Eigen::Vector3f::UnitX()));
        //在 X Y Z 轴上的平移.
  main_transform_.translation() << ROTATE_X, ROTATE_Y, ROTATE_Z;
  // 恒等变换（ROTATE 全零，融合部署的标准形态）时跳过逐点矩阵乘
  const bool identity_tf =
      ROTATE_YAW == 0.f && ROTATE_PITCH == 0.f && ROTATE_ROLL == 0.f &&
      ROTATE_X == 0.f && ROTATE_Y == 0.f && ROTATE_Z == 0.f;

  // 单遍融合：占位剔除 → NaN 剔除（组织化点云空洞进 TGS 网格索引是 UB）→
  // 刚体变换 → label/id 复位。替代原先 remove_if/transform/removeNaN/重置四趟遍历
  {
    pcl::PointCloud<PointT> fused;
    fused.reserve(raw_cloud->size());
    for (const auto& p : raw_cloud->points)
    {
      if (REMOVE_PLACEHOLDER && (std::fabs(p.z) < 1e-4f || std::fabs(p.x) < 1e-6f)) continue;
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
      PointT q = p;
      if (!identity_tf)
        q.getVector3fMap() = main_transform_ * p.getVector3fMap();
      q.label = 0;
      q.id = 0;
      fused.points.push_back(q);
    }
    fused.width = static_cast<uint32_t>(fused.points.size());
    fused.height = 1;
    fused.is_dense = true;
    *raw_cloud = std::move(fused);
  }


  // Downsampleing, ROI, and removing the car roof
  t_convert = ms(tp, std::chrono::steady_clock::now()); tp = std::chrono::steady_clock::now();
  auto filtered_cloud = obstacle_detector->filterCloud(raw_cloud, VOXEL_GRID_SIZE, ROI_MIN_POINT, ROI_MAX_POINT);
  t_filter = ms(tp, std::chrono::steady_clock::now()); tp = std::chrono::steady_clock::now();

  pcl::PointCloud<PointT>::Ptr cloud_nonground = boost::make_shared<pcl::PointCloud<PointT>>();
  pcl::PointCloud<PointT>::Ptr cloud_ground = boost::make_shared<pcl::PointCloud<PointT>>();

  // 根据 ground_segment 参数执行不同的操作
  if (GROUND_SEGMENT_TYPE == "UNION") {
    ROS_INFO_ONCE("Using UNION (FugSeg + RGPF + TRAVEL in parallel) for ground segmentation");
    // 三种地面分割并行执行，耗时约为最慢者而非三者之和
    auto fugseg_future = std::async(std::launch::async, [&] {
      return obstacle_detector->segmentGroundFugseg(filtered_cloud);
    });
    auto rgpf_future = std::async(std::launch::async, [&] {
      return PatchworkppGroundSeg->estimate_ground(*filtered_cloud);
    });
    auto travel_future = std::async(std::launch::async, [&] {
      return travel_ground_seg->estimateGround(*filtered_cloud);
    });
    const auto fugseg_result = fugseg_future.get();
    const auto rgpf_result = rgpf_future.get();
    const auto travel_result = travel_future.get();

    // 地面点取并集：任一方法判为地面即视为地面（宁可多删地面，减少地面漏点进入障碍物）
    GroundPointSet ground_set;
    ground_set.reserve(fugseg_result.second->size() + rgpf_result.second.size() + travel_result.second.size());
    for (const auto& p : fugseg_result.second->points) ground_set.insert(p);
    for (const auto& p : rgpf_result.second.points) ground_set.insert(p);
    for (const auto& p : travel_result.second.points) ground_set.insert(p);

    cloud_ground->points.reserve(filtered_cloud->size());
    cloud_nonground->points.reserve(filtered_cloud->size());
    for (const auto& p : filtered_cloud->points)
    {
      if (ground_set.count(p) > 0) cloud_ground->points.push_back(p);
      else cloud_nonground->points.push_back(p);
    }
    cloud_ground->width = cloud_ground->points.size();
    cloud_ground->height = 1;
    cloud_ground->is_dense = true;
    cloud_nonground->width = cloud_nonground->points.size();
    cloud_nonground->height = 1;
    cloud_nonground->is_dense = true;

    ROS_DEBUG("UNION ground: FugSeg %zu, RGPF %zu, TRAVEL %zu -> union %zu of %zu filtered points",
              fugseg_result.second->size(), rgpf_result.second.size(), travel_result.second.size(),
              cloud_ground->size(), filtered_cloud->size());
  } else if (GROUND_SEGMENT_TYPE == "FUGSEG") {
    ROS_INFO_ONCE("Using FugSeg for ground segmentation");
    auto segmented_clouds = obstacle_detector->segmentGroundFugseg(filtered_cloud);
    cloud_nonground = segmented_clouds.first;
    cloud_ground = segmented_clouds.second;
  } else if (GROUND_SEGMENT_TYPE == "RGPF") {
    ROS_INFO_ONCE("Using RGPF (Patchwork++) for ground segmentation");
    auto segmented_clouds = PatchworkppGroundSeg->estimate_ground(*filtered_cloud);
    cloud_nonground = boost::make_shared<pcl::PointCloud<PointT>>(std::move(segmented_clouds.first));
    cloud_ground = boost::make_shared<pcl::PointCloud<PointT>>(std::move(segmented_clouds.second));
  } else if (GROUND_SEGMENT_TYPE == "TRAVEL") {
    ROS_INFO_ONCE("Using TRAVEL (TGS) for ground segmentation");
    auto segmented_clouds = travel_ground_seg->estimateGround(*filtered_cloud);
    cloud_nonground = boost::make_shared<pcl::PointCloud<PointT>>(std::move(segmented_clouds.first));
    cloud_ground = boost::make_shared<pcl::PointCloud<PointT>>(std::move(segmented_clouds.second));
  } else {
    ROS_WARN("Unknown ground segment type: %s", GROUND_SEGMENT_TYPE.c_str());
  }

  t_ground = ms(tp, std::chrono::steady_clock::now()); tp = std::chrono::steady_clock::now();
  // 地面高度图精修（参考上游 2.0）：把贴近局部地面的非地面点捞回地面，
  // 修复被分割器整块拒绝的地面（否则这些地面点会并进障碍物簇）。
  // 热调下发（幂等）；低矮障碍被吸回地面时可调小阈值或关闭
  obstacle_detector->setGroundRefine(GROUND_REFINE, GROUND_REFINE_THRESHOLD);
  obstacle_detector->refineGround(cloud_nonground, cloud_ground);

  t_refine = ms(tp, std::chrono::steady_clock::now()); tp = std::chrono::steady_clock::now();
  // 可行驶区域（移植 byssZi/pointcloud2_to_occupancy）：非地面点为障碍边界，
  // 极角扫掠标记自由空间，发布 OccupancyGrid（可行驶=25，其余=0）。
  // 与聚类并行（两者都只读 cloud_nonground，互不依赖）——耗时取两者较大者而非之和；
  // 无订阅者时直接跳过构建（省一整段极角扫掠）
  std::future<nav_msgs::OccupancyGrid> fs_future;
  if (DRIVABLE_AREA_ENABLE && pub_drivable_area.getNumSubscribers() > 0)
  {
    const auto fs_cloud = cloud_nonground;
    const auto fs_header = lidar_points->header;
    fs_future = std::async(std::launch::async, [this, fs_cloud, fs_header]() {
      return free_space_map_.build(*fs_cloud, fs_header, ROI_MIN_POINT, ROI_MAX_POINT);
    });
  }

  // Cluster objects (AOS 按实际点间距在距离图像上做图聚类，稀疏远距点云不易碎裂)
  std::vector<pcl::PointCloud<PointT>::Ptr> cloud_clusters;
  if (CLUSTER_METHOD == "AOS") {
    ROS_INFO_ONCE("Using TRAVEL AOS for clustering");
    // sphericalProjection 会原地改写输入云，必须传拷贝以保护待发布点云
    auto aos_input = cloud_nonground->makeShared();
    travel_object_seg->segmentObjects(aos_input);
    cloud_clusters = travel_object_seg->getClusterClouds();
  } else if (CLUSTER_METHOD == "EUCLIDEAN") {
    ROS_INFO_ONCE("Using Euclidean clustering");
    cloud_clusters = obstacle_detector->clustering(cloud_nonground, CLUSTER_THRESH, CLUSTER_MIN_SIZE, CLUSTER_MAX_SIZE);
  } else if (CLUSTER_METHOD == "ADAPTIVE") {
    ROS_INFO_ONCE("Using range-adaptive Euclidean clustering");
    cloud_clusters = obstacle_detector->adaptiveClustering(cloud_nonground, CLUSTER_THRESH, CLUSTER_MIN_SIZE, CLUSTER_MAX_SIZE);
  } else {
    ROS_WARN("Unknown cluster method: %s", CLUSTER_METHOD.c_str());
  }

  // 等待并发布并行构建的可行驶区域栅格。计时语义：t_freespace = 聚类∥自由空间
  // 并行区间的总耗时（已含两者较大者），t_cluster 置 0 避免日志重复累加
  if (fs_future.valid())
    pub_drivable_area.publish(fs_future.get());

  t_freespace = ms(tp, std::chrono::steady_clock::now()); tp = std::chrono::steady_clock::now();
  t_cluster = 0.0;
  // track 引导聚合（参考上游 2.0）：上帧已确认航迹预测范围内的碎片簇重新合并
  if (obstacle_detector->track_guided_enabled_)
    cloud_clusters = obstacle_detector->mergeTrackGuided(cloud_clusters, last_tracked_boxes_);

  // 超大簇视为结构（参考上游 2.0）：不发目标框、不进跟踪——
  // 墙体/卡车群的分段漂移不再产生伪速度目标；点仍保留在 cloud_clusters 点云中
  if (MAX_OBJECT_SIZE > 0.0f)
  {
    cloud_clusters.erase(std::remove_if(cloud_clusters.begin(), cloud_clusters.end(),
        [this](const pcl::PointCloud<PointT>::Ptr& c) {
          if (c->points.empty()) return true;
          PointT mn, mx;
          pcl::getMinMax3D(*c, mn, mx);
          return (mx.x - mn.x > MAX_OBJECT_SIZE) || (mx.y - mn.y > MAX_OBJECT_SIZE);
        }), cloud_clusters.end());
  }

  // 发布逐点实例标签云（簇 id 编码进 intensity，标准 PointXYZI 无填充布局；
  // 对所有聚类方法统一生成——原实现只在 AOS 分支发布，EUCLIDEAN 模式下话题无输出）
  {
    pcl::PointCloud<pcl::PointXYZI> labeled_xyzi;
    size_t labeled_total = 0;
    for (const auto& c : cloud_clusters) labeled_total += c->size();
    labeled_xyzi.points.reserve(labeled_total);
    for (size_t ci = 0; ci < cloud_clusters.size(); ++ci)
      for (const auto& p : cloud_clusters[ci]->points)
      {
        pcl::PointXYZI q; q.x = p.x; q.y = p.y; q.z = p.z;
        q.intensity = static_cast<float>(ci);  // 簇序号存 intensity，rviz 按 Intensity 着色即分簇视图
        labeled_xyzi.points.push_back(q);
      }
    labeled_xyzi.width = labeled_xyzi.points.size(); labeled_xyzi.height = 1; labeled_xyzi.is_dense = true;
    sensor_msgs::PointCloud2::Ptr labeled_msg(new sensor_msgs::PointCloud2);
    pcl::toROSMsg(labeled_xyzi, *labeled_msg);
    labeled_msg->header = pointcloud_header;
    pub_cloud_labeled.publish(std::move(labeled_msg));
  }

  t_merge = ms(tp, std::chrono::steady_clock::now()); tp = std::chrono::steady_clock::now();
  // ---- 融合标签：逐点投影 + mask 判定 + 簇多数票（聚类定型后、建框前）----
  // 同步配对帧收推理结果，置信度过滤 + mask 面积自适应腐蚀（对照参考节点处理）
  std::vector<fusion::ClusterLabel> cluster_labels;
  std::vector<Detection> detections;
  bool fusion_active = false;  // 本帧配对成功（false=降级：不跟踪全压柱）
#ifdef LIDAR_YOLO_INFER
  if (fusion_image_fresh)
  {
    detections = yolo_future.get();
    detections.erase(std::remove_if(detections.begin(), detections.end(),
                                    [](const Detection& d) { return d.conf < FUSION_CONF_THRESH; }),
                     detections.end());
    for (auto& det : detections)
      erodeMask(det, fusion_image.cols, fusion_image.rows, FUSION_EROSION_FACTOR);
    cluster_labels = image_fusion_.labelClusters(cloud_clusters, detections, fusion_image.size());
    fusion_active = true;
  }
#else
  (void)fusion_image;
  (void)fusion_image_fresh;
  (void)yolo_future;
#endif

  t_yolo_wait = ms(tp, std::chrono::steady_clock::now()); tp = std::chrono::steady_clock::now();
  // Convex hull objects
  auto convex_clusters = obstacle_detector->computeConvexHulls(cloud_clusters);
  t_label = ms(tp, std::chrono::steady_clock::now()); tp = std::chrono::steady_clock::now();

  // Publish ground cloud and obstacle cloud
  publishClouds(cloud_ground, cloud_nonground, pointcloud_header);
  // Publish Obstacles（fusion_active 决定门控/降级语义）
  publishDetectedObjects(std::move(cloud_clusters), std::move(convex_clusters), pointcloud_header, stamp_us,
                         cluster_labels, fusion_active, detections, fusion_image);
  t_publish = ms(tp, std::chrono::steady_clock::now());
  t_total = ms(start_time, std::chrono::steady_clock::now());

  // 每秒打印一次全步骤耗时
  ROS_INFO_THROTTLE(1.0,
      "TIMING | convert=%.1f filter=%.1f ground=%.1f refine=%.1f freespace=%.1f "
      "cluster=%.1f merge=%.1f yolo_wait=%.1f hull=%.1f publish=%.1f TOTAL=%.1f ms",
      t_convert, t_filter, t_ground, t_refine, t_freespace,
      t_cluster, t_merge, t_yolo_wait, t_label, t_publish, t_total);

  // Time the whole process
  const auto end_time = std::chrono::steady_clock::now();
  const auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
  ROS_INFO_THROTTLE(1.0, "The obstacle_detector_node found %d obstacles in %.3f second", int(last_num_boxes_), float(elapsed_time.count()/1000.0));
}

void ObstacleDetectorNode::publishClouds(const pcl::PointCloud<PointT>::Ptr& cloud_ground, const pcl::PointCloud<PointT>::Ptr& cloud_nonground, const std_msgs::Header& header)
{
  // 以标准 PointXYZI 发布：消除 PointXYZILID 的 8 字节尾部对齐填充
  //（部分 rviz 渲染路径对 point_step > 字段实际长度的点云报 size 类错误），
  // 同时 rviz 的 Intensity 着色可直接使用
  pcl::PointCloud<pcl::PointXYZI> ground_xyzi, nonground_xyzi;
  ground_xyzi.points.reserve(cloud_ground->size());
  nonground_xyzi.points.reserve(cloud_nonground->size());
  for (const auto& p : cloud_ground->points)
  {
    pcl::PointXYZI q; q.x = p.x; q.y = p.y; q.z = p.z; q.intensity = p.intensity;
    ground_xyzi.points.push_back(q);
  }
  for (const auto& p : cloud_nonground->points)
  {
    pcl::PointXYZI q; q.x = p.x; q.y = p.y; q.z = p.z; q.intensity = p.intensity;
    nonground_xyzi.points.push_back(q);
  }
  ground_xyzi.width = ground_xyzi.points.size(); ground_xyzi.height = 1; ground_xyzi.is_dense = true;
  nonground_xyzi.width = nonground_xyzi.points.size(); nonground_xyzi.height = 1; nonground_xyzi.is_dense = true;

  sensor_msgs::PointCloud2::Ptr ground_cloud(new sensor_msgs::PointCloud2);
  pcl::toROSMsg(ground_xyzi, *ground_cloud);
  ground_cloud->header = header;

  sensor_msgs::PointCloud2::Ptr obstacle_cloud(new sensor_msgs::PointCloud2);
  pcl::toROSMsg(nonground_xyzi, *obstacle_cloud);
  obstacle_cloud->header = header;

  pub_cloud_ground.publish(std::move(ground_cloud));
  pub_cloud_clusters.publish(std::move(obstacle_cloud));
}

visualization_msgs::Marker ObstacleDetectorNode::transformMarker(const Box& box, const std_msgs::Header& header, const geometry_msgs::Pose& pose_transformed)
{
  visualization_msgs::Marker marker_bbox;
  marker_bbox.header = header;
  marker_bbox.pose = pose_transformed;
  marker_bbox.type = visualization_msgs::Marker::LINE_STRIP;
  marker_bbox.id = box.id;
  geometry_msgs::Point pos1, pos2, pos3, pos4, pos5, pos6, pos7, pos8;
  pos1.x = box.dimension(0) / 2;
  pos1.y = box.dimension(1) / 2;
  pos1.z = box.dimension(2) / 2;

  pos2.x = box.dimension(0) / 2;
  pos2.y = box.dimension(1) / 2;
  pos2.z = -box.dimension(2) / 2;

  pos3.x = box.dimension(0) / 2;
  pos3.y = -box.dimension(1) / 2;
  pos3.z = -box.dimension(2) / 2;

  pos4.x = box.dimension(0) / 2;
  pos4.y = -box.dimension(1) / 2;
  pos4.z = box.dimension(2) / 2;

  pos5.x = -box.dimension(0) / 2;
  pos5.y = -box.dimension(1) / 2;
  pos5.z = box.dimension(2) / 2;

  pos6.x = -box.dimension(0) / 2;
  pos6.y = -box.dimension(1) / 2;
  pos6.z = -box.dimension(2) / 2;

  pos7.x = -box.dimension(0) / 2;
  pos7.y = box.dimension(1) / 2;
  pos7.z = -box.dimension(2) / 2;

  pos8.x = -box.dimension(0) / 2;
  pos8.y = box.dimension(1) / 2;
  pos8.z = box.dimension(2) / 2;
  marker_bbox.points.push_back(pos1);
  marker_bbox.points.push_back(pos2);
  marker_bbox.points.push_back(pos3);
  marker_bbox.points.push_back(pos4);
  marker_bbox.points.push_back(pos5);
  marker_bbox.points.push_back(pos6);
  marker_bbox.points.push_back(pos7);
  marker_bbox.points.push_back(pos8);
  marker_bbox.points.push_back(pos1);
  marker_bbox.points.push_back(pos4);
  marker_bbox.points.push_back(pos3);
  marker_bbox.points.push_back(pos6);
  marker_bbox.points.push_back(pos5);
  marker_bbox.points.push_back(pos8);
  marker_bbox.points.push_back(pos7);
  marker_bbox.points.push_back(pos2);
  marker_bbox.color.r = 1.0;
  marker_bbox.color.g = 0.0;
  marker_bbox.color.b = 0.0;
  marker_bbox.scale.x = 0.1;
  marker_bbox.color.a = 1.0;
  marker_bbox.lifetime.fromSec(0.1);
  return std::move(marker_bbox);
}

/* jsk_recognition_msgs::BoundingBox ObstacleDetectorNode::transformJskBbox(const Box& box, const std_msgs::Header& header, const geometry_msgs::Pose& pose_transformed)
{
  jsk_recognition_msgs::BoundingBox jsk_bbox;
  jsk_bbox.header = header;
  jsk_bbox.pose = pose_transformed;
  jsk_bbox.dimensions.x = box.dimension(0);
  jsk_bbox.dimensions.y = box.dimension(1);
  jsk_bbox.dimensions.z = box.dimension(2);
  jsk_bbox.value = 1.0f;
  jsk_bbox.label = box.id;

  return std::move(jsk_bbox);
} */

lidar_obstacle_detector::DetectedObject ObstacleDetectorNode::transformObject(const Box& box, const std_msgs::Header& header, const geometry_msgs::Pose& pose_transformed)
{
  lidar_obstacle_detector::DetectedObject autoware_object;
  autoware_object.header = header;
  autoware_object.id = box.id;
  autoware_object.label = box.label;   // 融合类别（未融合为 unknown）
  autoware_object.score = box.score;   // YOLO 置信度（未融合为 1.0）
  autoware_object.pose = pose_transformed;
  autoware_object.pose_reliable = true;
  autoware_object.dimensions.x = box.dimension(0);
  autoware_object.dimensions.y = box.dimension(1);
  autoware_object.dimensions.z = box.dimension(2);
  // 速度输出（传感器系）：object_tracker 库的 UKF 估计，航迹确认后才有意义
  autoware_object.velocity.linear.x = box.velocity(0);
  autoware_object.velocity.linear.y = box.velocity(1);
  autoware_object.velocity.linear.z = box.velocity(2);
  autoware_object.valid = true;
  autoware_object.convex_hull.polygon.points = box.convex_hull;
  return std::move(autoware_object);
}
/* autoware_msgs::DetectedObject ObstacleDetectorNode::transformAutowareObject(const Box& box, const std_msgs::Header& header, const geometry_msgs::Pose& pose_transformed)
{
  autoware_msgs::DetectedObject autoware_object;
  autoware_object.header = header;
  autoware_object.id = box.id;
  autoware_object.label = "unknown";
  autoware_object.score = 1.0f;
  autoware_object.pose = pose_transformed;
  autoware_object.pose_reliable = true;
  autoware_object.dimensions.x = box.dimension(0);
  autoware_object.dimensions.y = box.dimension(1);
  autoware_object.dimensions.z = box.dimension(2);
  autoware_object.valid = true;

  return std::move(autoware_object);
} */

void ObstacleDetectorNode::publishDetectedObjects(std::vector<pcl::PointCloud<PointT>::Ptr>&& cloud_clusters, std::vector<pcl::PointCloud<PointT>::Ptr>&& convex_clusters, const std_msgs::Header& header, const int64_t stamp_us,
                                                  const std::vector<fusion::ClusterLabel>& cluster_labels, const bool fusion_active,
                                                  const std::vector<Detection>& detections, const cv::Mat& debug_image)
{
#ifndef LIDAR_YOLO_INFER
  (void)detections; (void)debug_image;
#endif
  auto tp_pub = std::chrono::steady_clock::now();
  auto ms_pub = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  (void)tp_pub; (void)ms_pub;
  auto start_pub = std::chrono::steady_clock::now();
  // 门控语义（常开，无开关）：
  //   fusion_active=true  → 只有带跟踪类别的簇建框进跟踪，其余压 pillar
  //   fusion_active=false（相机缺失/推理不可用）→ 不执行跟踪、不建框、全部压 pillar
  const bool run_tracking = USE_TRACKING && fusion_active;
  static bool warn_degraded = false;
  if (!fusion_active && !warn_degraded)
  {
    ROS_WARN("Image fusion degraded (no synced image pair): tracking disabled, all obstacles -> pillars");
    warn_degraded = true;
  }
  else if (fusion_active)
  {
    warn_degraded = false;
  }

  std::vector<pcl::PointCloud<PointT>::Ptr> pillar_clusters;  // 无 label 簇（压 2.5D 柱）
  // 未开跟踪时：ID 按本帧序号从 1 重新分配（不跨帧累加）；
  // 开启跟踪时：检测框 ID 仅作占位，输出 ID 由 object_tracker 库按航迹分配
  int frame_seq = 1;
  for (size_t i = 0; i < cloud_clusters.size(); ++i)
  {
    auto& cluster = cloud_clusters[i];
    auto& convex_cluster = convex_clusters[i];

    // 融合门控：带跟踪类别的簇建框进跟踪，其余压 pillar。
    // 类别唯一来源是 mask 投影投票（min_vote 占比）——不靠跟踪赋予标签
    fusion::ClusterLabel fl = i < cluster_labels.size() ? cluster_labels[i] : fusion::ClusterLabel{};
    if (!fl.tracked)
    {
      pillar_clusters.push_back(cluster);
      continue;
    }

    // Create Bounding Box（box_method：LSHAPE / PCA / AABB，参考上游 2.0）
    Box box;
    if (BOX_METHOD == "LSHAPE")
      box = obstacle_detector->lshapeBoundingBox(cluster, obstacle_id_);
    else if (BOX_METHOD == "PCA")
      box = obstacle_detector->pcaBoundingBox(cluster, obstacle_id_);
    else
      box = obstacle_detector->axisAlignedBoundingBox(cluster, obstacle_id_);

    // 结构降级二次判据（参考上游 2.0）：聚类阶段的 AABB 预过滤对斜向目标会漏
    // （PCA 主轴长度可达 AABB 跨度的 √2 倍），此处按最终框尺寸把关
    if (MAX_OBJECT_SIZE > 0.0f && (box.dimension[0] > MAX_OBJECT_SIZE || box.dimension[1] > MAX_OBJECT_SIZE))
    {
      pillar_clusters.push_back(cluster);  // 结构障碍同样进柱层（信息不丢）
      continue;  // 视为结构：不建框、不跟踪、不发布
    }

    // 为 Box 赋值凸包（参考 byssZi/multi_object_tracker）：
    // computeConvexHulls 的 2D 凸包顶点本身就是逆时针绕序，按序一圈填入，
    // 起点在末尾再补一次形成闭环；不再混入包围盒 8 顶点（那会让可视化连线交叉）
    std::vector<geometry_msgs::Point32> convex_hull_points;
    convex_hull_points.reserve(convex_cluster->points.size() + 1);
    for (const auto& point : convex_cluster->points)
    {
        geometry_msgs::Point32 convex_point;
        convex_point.x = point.x;
        convex_point.y = point.y;
        convex_point.z = box.position[2]-box.dimension[2]/2;  // 障碍物底面
        convex_hull_points.push_back(convex_point);
    }
    if (!convex_hull_points.empty())
        convex_hull_points.push_back(convex_hull_points.front());  // 起点再补一次，闭环

    // 通过新的构造函数创建 Box，并赋值 convex_hull
    box = Box(run_tracking ? static_cast<int>(obstacle_id_++) : frame_seq++,
              box.position, box.dimension, box.quaternion, convex_hull_points);

    // 融合类别：mask 投票命中的簇带 YOLO 类别与置信度
    if (fl.class_id >= 0)
    {
      box.label = fusion::ImageFusion::className(fl.class_id);
      box.score = fl.conf;
    }

    curr_boxes_.emplace_back(box);
  }
  // 多目标跟踪（object_tracker 库，源码原样移植）：本帧检测框入库 → 输出已确认航迹的框；
  // 未开跟踪时沿用检测框（ID 为帧内序号）
  static double s_boxfit = 0, s_track = 0, s_pillar = 0, s_camview = 0;
  tp_pub = std::chrono::steady_clock::now();
  if (run_tracking)
    curr_boxes_ = runTracking(curr_boxes_, stamp_us);

  s_boxfit = ms_pub(start_pub, std::chrono::steady_clock::now());
  start_pub = std::chrono::steady_clock::now();
  // 无 label 障碍压 2.5D 柱（对齐 SS47816 上游：被跟踪框 footprint 覆盖的柱清除）
  pub_pillars_markers.publish(pillar_map_.buildMarkers(pillar_clusters, curr_boxes_, header, ROI_MIN_POINT, ROI_MAX_POINT));
  s_pillar = ms_pub(start_pub, std::chrono::steady_clock::now());
  start_pub = std::chrono::steady_clock::now();

  // 相机画面（跟踪完成后叠加绘制）：
  // 分割 mask 50% 随机色叠加 → 3D 框投影（青蓝 12 棱线 + 类别#ID）
  // 降级帧也发底图（无叠加），保证画面连续不冻结
#ifdef LIDAR_YOLO_INFER
  if (pub_debug_image.getNumSubscribers() > 0 && !debug_image.empty())
  {
    cv::Mat dbg = debug_image.clone();
    if (fusion_active)
    {
      // mask 叠加（CPU 批量，只扫各检测 bbox 区域）
      {
        static unsigned seed = 0; ++seed;
        const int W = dbg.cols, H = dbg.rows;
        for (size_t di = 0; di < detections.size(); ++di)
        {
          const auto& det = detections[di];
          if (det.maskMatrix.size() != (size_t)W * H) continue;
          const int cb = (seed * 73 + 41 * di) % 200 + 40;
          const int cg = (seed * 137 + 89 * di) % 200 + 40;
          const int cr = (seed * 211 + 127 * di) % 200 + 40;
          const int x0 = std::max(0, (int)det.bbox[0]);
          const int y0 = std::max(0, (int)det.bbox[1]);
          const int x1 = std::min(W - 1, (int)det.bbox[2]);
          const int y1 = std::min(H - 1, (int)det.bbox[3]);
          const float* mptr = det.maskMatrix.data();
          for (int y = y0; y <= y1; ++y)
          {
            uchar* row = dbg.ptr<uchar>(y);
            const float* mrow = mptr + (size_t)y * W;
            for (int x = x0; x <= x1; ++x)
            {
              if (mrow[x] > 0.5f)
              {
                row[x * 3]     = (uchar)(row[x * 3]     * 0.5f + cb * 0.5f);
                row[x * 3 + 1] = (uchar)(row[x * 3 + 1] * 0.5f + cg * 0.5f);
                row[x * 3 + 2] = (uchar)(row[x * 3 + 2] * 0.5f + cr * 0.5f);
              }
            }
          }
        }
      }
      image_fusion_.drawBoxes(dbg, curr_boxes_);              // 3D 框投影
    }
    else
    {
      cv::putText(dbg, "DEGRADED: no fresh image", cv::Point(30, 60),
                  cv::FONT_HERSHEY_PLAIN, 2.0, cv::Scalar(0, 0, 255), 2);
    }
    std_msgs::Header img_header = header;
    img_header.frame_id = "camera_optical_frame";
    pub_debug_image.publish(cv_bridge::CvImage(img_header, sensor_msgs::image_encodings::BGR8, dbg).toImageMsg());
  }
  s_camview = ms_pub(start_pub, std::chrono::steady_clock::now());
  ROS_INFO_THROTTLE(1.0, "PUBLISH | boxfit=%.1f pillar=%.1f camview=%.1f ms",
                    s_boxfit, s_pillar, s_camview);
#endif

  // Lookup for frame transform between the lidar frame and the target frame
  auto bbox_header = header;
  bbox_header.frame_id = bbox_target_frame_;
  // Construct Bounding Boxes from the clusters
  visualization_msgs::MarkerArray jsk_bboxes;
  visualization_msgs::MarkerArray id_array;    // 目标 ID 文本（独立话题）
  visualization_msgs::MarkerArray hull_array;  // 底面凸包（独立话题）
  lidar_obstacle_detector::DetectedObjectArray autoware_objects;
  autoware_objects.header = bbox_header;
  autoware_objects.vech_st.veh_x = veh_x;
  autoware_objects.vech_st.veh_y = veh_y;
  autoware_objects.vech_st.veh_z = veh_z;
  autoware_objects.vech_st.veh_Course = veh_course;
  //jsk_recognition_msgs::BoundingBoxArray jsk_bboxes;
  //jsk_bboxes.header = bbox_header;
  //autoware_msgs::DetectedObjectArray autoware_objects;
  //autoware_objects.header = bbox_header;

  // Transform boxes from lidar frame to base_link frame, and convert to jsk and autoware msg formats
  for (auto& box : curr_boxes_)
  {
    geometry_msgs::Pose pose;
    pose.position.x = box.position(0);
    pose.position.y = box.position(1);
    pose.position.z = box.position(2);
    pose.orientation.w = box.quaternion.w();
    pose.orientation.x = box.quaternion.x();
    pose.orientation.y = box.quaternion.y();
    pose.orientation.z = box.quaternion.z();

    jsk_bboxes.markers.emplace_back(transformMarker(box, bbox_header, pose));

    // ===== ID 文本与底面凸包：独立话题（参考 byssZi/multi_object_tracker 可视化风格）=====
    // ID：TEXT_VIEW_FACING 白字，marker.id = 目标 id
    {
      visualization_msgs::Marker id_marker;
      id_marker.header = bbox_header;
      id_marker.type = visualization_msgs::Marker::TEXT_VIEW_FACING;
      id_marker.action = visualization_msgs::Marker::ADD;
      id_marker.id = box.id;
      id_marker.text = "ID:" + std::to_string(box.id);
      id_marker.pose.position.x = box.position(0);
      id_marker.pose.position.y = box.position(1);
      id_marker.pose.position.z = box.position(2) + box.dimension(2) / 2 + 0.3f;
      id_marker.pose.orientation.w = 1.0;
      id_marker.scale.z = 0.8f;
      id_marker.color.r = 1.0f; id_marker.color.g = 1.0f; id_marker.color.b = 1.0f; id_marker.color.a = 1.0f;
      id_marker.lifetime.fromSec(0.2);
      id_array.markers.push_back(std::move(id_marker));
    }

    // 凸包：底面闭合 LINE_STRIP 黄线（convex_hull 赋值时已补起点闭环，按序连线即可）
    if (box.convex_hull.size() >= 3)
    {
      visualization_msgs::Marker hull;
      hull.header = bbox_header;
      hull.type = visualization_msgs::Marker::LINE_STRIP;
      hull.action = visualization_msgs::Marker::ADD;
      hull.id = box.id;
      hull.pose.orientation.w = 1.0;
      for (const auto& p : box.convex_hull)
      {
        geometry_msgs::Point gp;
        gp.x = p.x; gp.y = p.y; gp.z = p.z;
        hull.points.push_back(gp);
      }
      hull.scale.x = 0.1;
      hull.color.r = 1.0f; hull.color.g = 1.0f; hull.color.b = 0.0f; hull.color.a = 1.0f;
      hull.lifetime.fromSec(0.2);
      hull_array.markers.push_back(std::move(hull));
    }

    //jsk_bboxes.boxes.emplace_back(transformJskBbox(box, bbox_header, pose_transformed));
    autoware_objects.objects.emplace_back(transformObject(box, bbox_header, pose));
    //autoware_objects.objects.emplace_back(transformAutowareObject(box, bbox_header, pose_transformed));
  }
  pub_marker_bboxes.publish(std::move(jsk_bboxes));
  pub_boxes_id.publish(std::move(id_array));
  pub_boxes_hull.publish(std::move(hull_array));
  //pub_jsk_bboxes.publish(std::move(jsk_bboxes));
  pub_objects.publish(std::move(autoware_objects));
  //pub_autoware_objects.publish(std::move(autoware_objects));

  // 记录本帧输出：已确认航迹的框留给下帧 track 引导聚合
  last_num_boxes_ = curr_boxes_.size();
  if (run_tracking) last_tracked_boxes_ = curr_boxes_;
  curr_boxes_.clear();
}

// 多目标跟踪：object_tracker 库（源码原样移植）。
// 检测框 → 库 → 已确认航迹的输出框；库内部用墙上时钟算 UKF 帧间隔、不做速度外推，
// 这里只额外处理 bag 循环造成的时间回卷（重建跟踪器，航迹与 ID 全部清零），
// 以及零检测帧的航迹老化（库在空检测列表上直接返回，见 tracking::advanceTracksNoDetection）
std::vector<Box> ObstacleDetectorNode::runTracking(const std::vector<Box>& detections, const int64_t stamp_us)
{
  if (tracker_ && stamp_us < tracker_stamp_us_) tracker_.reset();
  tracker_stamp_us_ = stamp_us;
  if (!tracker_)
    tracker_.reset(new ObjectTracker(TRACK_DISTANCE_THRESHOLD, TRACK_MAX_MISSED, TRACK_MIN_BIRTH));

  if (detections.empty())
  {
    // 零检测帧只推进老化；未达上限的航迹照常延续输出（同库的未匹配帧：凸包留空）
    tracking::advanceTracksNoDetection(tracker_->tracks_, tracking::effectiveMaxMissed(TRACK_MAX_MISSED),
                                       tracking::effectiveMinBirth(TRACK_MIN_BIRTH));
  }
  else
  {
    std::vector<Bndbox> lib_detections;
    lib_detections.reserve(detections.size());
    for (const auto& box : detections) lib_detections.push_back(tracking::toDetection(box));
    tracker_->ProcessMeasurement(lib_detections);
  }
  return tracking::trackedBoxes(tracker_->tracks_, detections, TRACK_DISTANCE_THRESHOLD);
}

// 计算Box的8个顶点
} // namespace lidar_obstacle_detector

int main(int argc, char** argv)
{
  ros::init(argc, argv, "obstacle_detector_node");
  // 压掉 PCL 的 PCL_WARN 级输出（如消息字段缺 label/id 的匹配提示），错误级别仍保留
  pcl::console::setVerbosityLevel(pcl::console::L_ERROR);
  lidar_obstacle_detector::ObstacleDetectorNode obstacle_detector_node;
  ros::spin();
  return 0;
}