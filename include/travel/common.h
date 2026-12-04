#ifndef TRAVEL_COMMON_H
#define TRAVEL_COMMON_H
//
// TRAVEL 公共工具（github.com/url-kaist/TRAVEL 的 common.h）：语义标签常量 + 按标签统计/保存的评价
// 辅助函数。点类型 PointXYZILID 的定义独立在 lidar_obstacle_detector/point_types.h（全流水线共用）

#include <map>
#include <string>
#include <vector>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "lidar_obstacle_detector/point_types.h"

#define SENSOR_HEIGHT 1.73

#define UNLABELED 0
#define OUTLIER 1
#define NUM_ALL_CLASSES 34
#define ROAD 40
#define PARKING 44
#define SIDEWALKR 48
#define OTHER_GROUND 49
#define BUILDING 50
#define FENSE 51
#define LANE_MARKING 60
#define VEGETATION 70
#define TERRAIN 72

#define TRUEPOSITIVE 3
#define TRUENEGATIVE 2
#define FALSEPOSITIVE 1
#define FALSENEGATIVE 0

extern int NUM_ZEROS;
extern double VEGETATION_THR;
extern std::vector<int> outlier_classes;
extern std::vector<int> ground_classes;
extern std::vector<int> ground_classes_except_terrain;
extern std::vector<int> traversable_ground_classes;

void PointXYZILID2XYZI(pcl::PointCloud<PointXYZILID>& src,
                       pcl::PointCloud<pcl::PointXYZI>::Ptr dst);

int count_num_ground(const pcl::PointCloud<PointXYZILID>& pc);

int count_num_ground_without_vegetation(const pcl::PointCloud<PointXYZILID>& pc);

std::map<int, int> set_initial_gt_counts(std::vector<int>& gt_classes);

std::map<int, int> count_num_each_class(const pcl::PointCloud<PointXYZILID>& pc);

int count_num_outliers(const pcl::PointCloud<PointXYZILID>& pc);

void discern_ground(const pcl::PointCloud<PointXYZILID>& src, pcl::PointCloud<PointXYZILID>& ground, pcl::PointCloud<PointXYZILID>& non_ground);

void discern_ground_without_vegetation(const pcl::PointCloud<PointXYZILID>& src, pcl::PointCloud<PointXYZILID>& ground, pcl::PointCloud<PointXYZILID>& non_ground);

void calculate_precision_recall(const pcl::PointCloud<PointXYZILID>& pc_curr,
                                pcl::PointCloud<PointXYZILID>& ground_estimated,
                                double & precision,
                                double& recall,
                                bool consider_outliers=true);

void calculate_precision_recall_without_vegetation(const pcl::PointCloud<PointXYZILID>& pc_curr,
                                                   pcl::PointCloud<PointXYZILID>& ground_estimated,
                                                   double & precision,
                                                   double& recall,
                                                   bool consider_outliers=true);

void save_all_labels(const pcl::PointCloud<PointXYZILID>& pc, std::string ABS_DIR, std::string seq, int count);

void save_all_accuracy(const pcl::PointCloud<PointXYZILID>& pc_curr,
                      pcl::PointCloud<PointXYZILID>& ground_estimated, std::string acc_filename,
                      double& accuracy, std::map<int, int>&pc_curr_gt_counts, std::map<int, int>&g_est_gt_counts);

void pc2pcdfile(const pcl::PointCloud<PointXYZILID>& TP, const pcl::PointCloud<PointXYZILID>& FP,
                const pcl::PointCloud<PointXYZILID>& FN, const pcl::PointCloud<PointXYZILID>& TN,
                std::string pcd_filename);

#endif  // TRAVEL_COMMON_H
