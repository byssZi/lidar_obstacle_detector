/**
 * @file        objecttracker.h
 * @brief       多目标跟踪器头文件
 * @details     实现多传感器（激光雷达LIDAR、毫米波雷达RADAR、摄像头CAMERA）
 *              融合的多目标跟踪系统。核心功能包括：
 *              - 基于匈牙利算法的检测-跟踪数据关联
 *              - 基于UKF的运动状态估计（位置、速度、航向）
 *              - 基于线性KF的目标尺寸估计（长、宽、高）
 *              - 目标生命周期管理（创建、匹配、丢失删除）
 *              - ID分配与回收
 *
 *              系统架构：
 *              检测输入 → 数据关联 → UKF运动更新/尺寸KF更新 → 目标管理 → 跟踪输出
 * @author      Cui
 * @date        2026/07/17
 * @version     v1.00
 */
#ifndef OBJECTTRACKER_H
#define OBJECTTRACKER_H

/* ========== 标准库头文件 ========== */
#include <vector>
#include <string>
#include <iostream>
#include <chrono>
#include <algorithm>
#include <mutex>

/* ========== 第三方库头文件 ========== */
#include "Eigen/Dense"

/* ========== 项目头文件 ========== */
#include "ukf.h"
#include "Hungarian.h"
#include "IDManager.h"
#include "tools.h"
// 目标尺寸卡尔曼滤波器（后添加功能）
#include "size_kf.h"

using namespace std;
using Eigen::MatrixXd;
using Eigen::VectorXd;

/**
 * @struct  Bndbox
 * @brief   目标检测包围盒结构体
 * @details 封装来自感知模块的单个目标检测结果，包含位置、尺寸、速度、
 *          置信度、类别和传感器来源等完整信息。
 */
struct Bndbox {
    /* ===== 空间信息 ===== */
    /// 目标中心X坐标（世界坐标系，米）
    float x;
    /// 目标中心Y坐标（世界坐标系，米）
    float y;
    /// 目标中心Z坐标（世界坐标系，米）
    float z;
    /// 包围盒宽度（米）
    float width;
    /// 包围盒长度（米）
    float length;
    /// 包围盒高度（米）
    float height;
    /// 包围盒旋转角（弧度）
    float rotation;

    /* ===== 运动信息 ===== */
    /// 目标在X方向的速度分量（m/s）
    float vx;
    /// 目标在Y方向的速度分量（m/s）
    float vy;

    /* ===== 分类信息 ===== */
    /// 检测置信度分数 [0, 1]
    float score;
    /// 检测标签编号（与object_type对应）
    int label;

    /**
     * @enum  ObjectType
     * @brief 目标类别枚举
     */
    enum ObjectType {
        /// 行人
        PERSON,
        /// 小汽车
        CAR,
        /// 卡车
        TRUCK,
        /// 公交车
        BUS,
        /// 自行车
        BYCICLE,
        /// 摩托车
        MOTOCYCLE,
        /// 其他类型
        OTHER,
        /// 未分类
        NONE
    /// 目标类别
    } object_type;

    /**
     * @enum  Sensor
     * @brief 传感器来源枚举
     */
    enum Sensor {
        /// 激光雷达
        LIDAR,
        /// 毫米波雷达
        RADAR,
        /// 摄像头
        CAMERA
    /// 检测来源传感器
    } sensor;

    /** @brief 默认构造函数 */
    Bndbox() {}

    /** @brief 带参构造函数：使用初始化列表设置所有成员 */
    Bndbox(float x_, float y_, float z_, float length_, float width_, float height_,
           float rotation_, float vx_, float vy_, float score_, int label_,
           ObjectType object_type_, Sensor sensor_)
        : x(x_), y(y_), z(z_), width(width_), length(length_), height(height_),
          rotation(rotation_), vx(vx_), vy(vy_), score(score_), label(label_),
          object_type(object_type_), sensor(sensor_) {}
};

/**
 * @struct  Track
 * @brief   跟踪目标结构体
 * @details 封装一个被跟踪目标的完整状态，包括运动估计（UKF）、尺寸估计（SizeKF）、
 *          匹配状态、生命周期计数和评估历史数据。
 */
struct Track {
    /// 当前估计的目标包围盒（含位置、尺寸、速度等）
    Bndbox Box;
    /// 无迹卡尔曼滤波器（运动状态估计）
    UKF ukf;
    /// 目标唯一标识符
    int id;
    /// 连续未匹配到检测的帧数（达到阈值则删除目标）
    int missed_count;
    /// 连续匹配到检测的帧数（达到阈值则发布目标）
    int birth_count;
    /// 目标是否已发布（可对外输出）
    bool is_pub;
    /// 是否曾被激光雷达匹配到
    bool lidar_associated;
    /// 是否曾被毫米波雷达匹配到
    bool radar_associated;
    /// 是否曾被摄像头匹配到
    bool camera_associated;
    /// 当前是否为警告状态（RMSE超阈值时置true）
    bool is_warning;
    /// 估计值历史（用于计算RMSE，最多保留10帧）
    vector<VectorXd> estimations;
    /// 真实值历史（用于计算RMSE，最多保留10帧）
    vector<VectorXd> ground_truth;
    /// 目标尺寸卡尔曼滤波器（后添加功能）
    SizeKF sizekf;
};

/**
 * @class   ObjectTracker
 * @brief   多目标跟踪器
 * @details 多传感器融合的多目标跟踪管理类，是整个跟踪系统的核心。
 *          主要工作流程：
 *          1. 接收检测结果列表 ProcessMeasurement()
 *          2. 计算检测与现有跟踪目标之间的代价矩阵
 *          3. 使用匈牙利算法进行最优数据关联 AssociateDetectionsToTracks()
 *          4. 对匹配的检测-跟踪对执行传感器更新（LIDAR/RADAR/CAMERA）
 *          5. 为未匹配的检测创建新跟踪目标 CreateNewTracks()
 *          6. 移除长时间未匹配的死目标 RemoveDeadTracks()
 *
 *          调用关系总览（ProcessMeasurement 单帧内部执行顺序）：
 *
 *          ProcessMeasurement(detections)        <-- 每帧唯一入口（空列表直接返回）
 *            |-- [1] AssociateDetectionsToTracks 数据关联：中心点归一化距离代价矩阵
 *            |         经 HungarianAlgorithm::Solve 全局最优指派
 *            |-- [2] TrackLidarUpdate / TrackRadarUpdate / TrackCameraUpdate
 *            |         匹配对按传感器类型执行 UKF运动更新（激光/相机另刷新SizeKF尺寸）
 *            |-- [3] 发布判定：birth_count 达阈值置 is_pub，未匹配计 missed
 *            |-- [4] CreateNewTracks  为未匹配检测建新航迹（IDManager发号）
 *            `-- [5] RemoveDeadTracks 删除 missed_count 超限航迹（回收ID）
 */
class ObjectTracker {
public:
    /**
     * @brief   带参构造函数（全部参数带默认值，无参声明时按默认参数构建）
     * @param   distance_threshold  关联距离阈值（默认1.0米，范围[0.1, 3.0]）
     * @param   max_missed_count    最大丢失帧数（默认4帧，范围[2, 10]）
     * @param   min_birth_count     最小确认帧数（默认2帧，范围[1, 5]）
     * @note    缺省参数或参数超出合法范围时，均使用ObjectTracker的默认参数值
     */
    ObjectTracker(float distance_threshold = kDefaultDistanceThreshold,
                  int max_missed_count = kDefaultMaxMissedCount,
                  int min_birth_count = kDefaultMinBirthCount);

    /** @brief 析构函数 */
    ~ObjectTracker();

    /**
     * @brief   处理一帧检测结果（主入口函数）
     * @param   detections  当前帧的检测结果列表
     * @note    完整执行：数据关联 → 状态更新 → 新目标创建 → 死目标删除
     */
    void ProcessMeasurement(const vector<Bndbox>& detections);

    /// 当前跟踪目标列表（匹配池）
    vector<Track> tracks_;

private:
    /* ===== 距离阈值常量 ===== */
    // [GJB_8114 R-1-8-5] 修改：数字类型后缀改为大写字母F
    /// 默认关联距离阈值（米）
    static constexpr float kDefaultDistanceThreshold = 1.0F;
    /// 最小关联距离阈值（米）
    static constexpr float kMinDistanceThreshold = 0.1F;
    /// 最大关联距离阈值（米）
    static constexpr float kMaxDistanceThreshold = 3.0F;

    /* ===== 丢失帧数常量 ===== */
    /// 默认最大丢失帧数
    static constexpr int kDefaultMaxMissedCount = 4;
    /// 最小允许的最大丢失帧数
    static constexpr int kMinMaxMissedCount = 2;
    /// 最大允许的最大丢失帧数
    static constexpr int kMaxMaxMissedCount = 10;

    /* ===== 确认帧数常量 ===== */
    /// 默认最小确认帧数
    static constexpr int kDefaultMinBirthCount = 2;
    /// 最小允许的最小确认帧数
    static constexpr int kMinMinBirthCount = 1;
    /// 最大允许的最小确认帧数
    static constexpr int kMaxMinBirthCount = 5;

    /* ===== 成员变量 ===== */
    /// ID分配与回收管理器
    IDManager id_manager_;
    /// 数据关联的距离阈值
    float distance_threshold_;
    /// 目标被判定为丢失的最大连续未匹配帧数
    int max_missed_count_;
    /// 新目标被确认为有效的连续匹配帧数
    int min_birth_count_;
    /// 工具类实例（RMSE计算等）
    Tools tools;

    /* ===== 核心方法 ===== */

    /**
     * @brief   数据关联：为每个检测找到匹配的跟踪目标
     * @param   detections  当前帧检测结果
     * @param   assignments 输出：assignments[det_idx] = track_idx 或 -1（未匹配）
     * @param   tracks      当前跟踪目标池
     * @note    使用匈牙利算法求解，代价矩阵基于中心点归一化距离
     */
    void AssociateDetectionsToTracks(const vector<Bndbox>& detections,
                                     vector<int>& assignments,
                                     vector<Track>& tracks);

    /**
     * @brief   为所有未匹配的检测创建新的跟踪目标
     * @param   unmatched_detections  未匹配的检测结果列表
     * @param   tracks                跟踪目标池（新目标追加到末尾）
     * @note    新目标使用检测值初始化UKF和SizeKF，并分配唯一ID
     */
    void CreateNewTracks(const vector<Bndbox>& unmatched_detections,
                         vector<Track>& tracks);

    /**
     * @brief   移除长时间未匹配的死亡目标
     * @param   tracks  跟踪目标池（死目标从池中移除）
     * @note    missed_count >= max_missed_count_ 时判定为目标丢失，回收其ID
     */
    void RemoveDeadTracks(vector<Track>& tracks);

    /**
     * @brief   计算RMSE（均方根误差）
     * @param   estimations  估计值历史
     * @param   ground_truth 真实值历史
     * @return  VectorXd  各维度的RMSE值
     */
    VectorXd CalculateRMSE(const vector<VectorXd>& estimations,
                           const vector<VectorXd>& ground_truth);

    /* ===== 传感器更新方法 ===== */

    /**
     * @brief   使用激光雷达检测更新跟踪目标
     * @param   track      待更新的跟踪目标（引用传递，原地修改）
     * @param   detection  激光雷达检测结果
     * @note    更新UKF运动状态和SizeKF尺寸状态，位置用UKF估计，尺寸用检测值更新
     */
    void TrackLidarUpdate(Track& track, const Bndbox& detection);

    /**
     * @brief   使用毫米波雷达检测更新跟踪目标
     * @param   track      待更新的跟踪目标（引用传递，原地修改）
     * @param   detection  毫米波雷达检测结果
     * @note    毫米波雷达可直接测量径向速度，位置用UKF估计，速度用检测值更新
     */
    void TrackRadarUpdate(Track& track, const Bndbox& detection);

    /**
     * @brief   使用摄像头检测更新跟踪目标
     * @param   track      待更新的跟踪目标（引用传递，原地修改）
     * @param   detection  摄像头检测结果
     * @note    摄像头可直接识别目标类别（object_type），位置用UKF估计
     */
    void TrackCameraUpdate(Track& track, const Bndbox& detection);
};

#endif
