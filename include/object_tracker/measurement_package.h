/**
 * @file        measurement_package.h
 * @brief       传感器测量数据包结构体定义
 * @details     定义了统一的测量数据包格式，用于封装来自不同传感器
 *              （激光雷达LIDAR、毫米波雷达RADAR、摄像头CAMERA）的原始测量数据，
 *              作为UKF（无迹卡尔曼滤波）ProcessMeasurement的输入。
 * @author      Cui
 * @date        2026/07/17
 * @version     v1.00
 */
#ifndef MEASUREMENT_PACKAGE_H_
#define MEASUREMENT_PACKAGE_H_

#include "Eigen/Dense"

/**
 * @struct  MeasurementPackage
 * @brief   传感器测量数据包
 * @details 封装单次传感器测量的完整信息，包括时间戳、传感器类型和原始测量值。
 *          不同传感器类型的测量向量维度如下：
 *          - LASER:  2维 [px, py]（笛卡尔坐标）
 *          - RADAR:  3维 [rho, phi, rho_dot]（极坐标：距离、角度、径向速度）
 *          - CAMERA: 2维 [px, py]（笛卡尔坐标）
 */
class MeasurementPackage {
public:
    /// 测量时间戳（微秒）
    long timestamp_;

    /**
     * @enum  SensorType
     * @brief 传感器类型枚举
     */
    enum SensorType {
        /// 激光雷达传感器
        LASER,
        /// 毫米波雷达传感器
        RADAR,
        /// 摄像头传感器
        CAMERA
    /// 当前测量的传感器类型
    } sensor_type_;

    /// 原始测量值向量（维度取决于传感器类型）
    Eigen::VectorXd raw_measurements_;
};

#endif /* MEASUREMENT_PACKAGE_H_ */
