/**
 * @file        ukf.h
 * @brief       无迹卡尔曼滤波器（UKF, Unscented Kalman Filter）头文件
 * @details     实现了用于多目标跟踪的UKF滤波器。UKF通过无迹变换（Unscented Transform）
 *              在状态空间中选择一组确定性采样点（Sigma Points），将这些点通过非线性
 *              函数传播后重构高斯分布，相比EKF（扩展卡尔曼滤波）具有更高的精度。
 *
 *              状态向量 x_ = [px, py, v, yaw, yaw_rate]（5维）：
 *              - px, py:     目标在X-Y平面上的位置
 *              - v:          目标合速度
 *              - yaw:        偏航角（运动方向）
 *              - yaw_rate:   偏航角变化率
 *
 *              支持三种传感器更新：
 *              - 激光雷达（LIDAR）: 2维测量 [px, py]
 *              - 毫米波雷达（RADAR）: 3维测量 [rho, phi, rho_dot]
 *              - 摄像头（CAMERA）: 2维测量 [px, py]
 * @author      Cui
 * @date        2026/07/17
 * @version     v1.00
 */
#ifndef UKF_H
#define UKF_H

#include "measurement_package.h"
#include "Eigen/Dense"
#include <vector>
#include <string>
#include <fstream>

using Eigen::MatrixXd;
using Eigen::VectorXd;

/**
 * @class   UKF
 * @brief   无迹卡尔曼滤波器
 * @details 使用CTRV（恒定转弯率和速度）运动模型的无迹卡尔曼滤波器。
 *          核心流程：接收测量 → 初始化/预测 → 根据传感器类型更新 → 输出状态。
 *
 *          无迹变换使用 2n_aug+1 = 15 个Sigma点（n_aug=7为增广状态维度）。
 *          lambda = 3 - n_aug = -4 为散布参数。
 */
class UKF {
public:
    /* ========== 标志位与开关 ========== */

    /// 滤波器是否已初始化（首次测量时置true）
    bool is_initialized_;
    /// 是否启用激光雷达测量更新（false时忽略，初始化除外）
    bool use_laser_;
    /// 是否启用毫米波雷达测量更新（false时忽略，初始化除外）
    bool use_radar_;
    /// 是否启用摄像头测量更新（false时忽略，初始化除外）
    bool use_camera_;

    /* ========== 状态与协方差 ========== */

    /// 状态向量 [px, py, v, yaw, yaw_rate]（5维），单位SI和rad
    VectorXd x_;
    /// 状态协方差矩阵（5×5）
    MatrixXd P_;
    /// 预测的Sigma点矩阵（5×15），每列为一个Sigma点
    MatrixXd Xsig_pred_;

    /* ========== 时间戳 ========== */

    /// 状态对应的时间戳（微秒）
    long long time_us_;
    /// 上一次测量的时间戳（微秒），用于计算dt
    long previous_timestamp_;

    /* ========== 过程噪声参数（m/s² 和 rad/s²）========== */

    /// 纵向加速度过程噪声标准差（m/s²）
    double std_a_;
    /// 偏航角加速度过程噪声标准差（rad/s²）
    double std_yawdd_;

    /* ========== 激光雷达测量噪声标准差（米）========== */

    /// 激光雷达X方向测量噪声标准差（m）
    double std_laspx_;
    /// 激光雷达Y方向测量噪声标准差（m）
    double std_laspy_;

    /* ========== 毫米波雷达测量噪声标准差 ========== */

    /// 毫米波雷达距离测量噪声标准差（m）
    double std_radr_;
    /// 毫米波雷达角度测量噪声标准差（rad）
    double std_radphi_;
    /// 毫米波雷达径向速度测量噪声标准差（m/s）
    double std_radrd_;

    /* ========== 摄像头测量噪声标准差（米）========== */

    /// 摄像头X方向测量噪声标准差（m）
    double std_camx_;
    /// 摄像头Y方向测量噪声标准差（m）
    double std_camy_;

    /* ========== Sigma点相关 ========== */

    /// Sigma点权重向量（2n_aug+1 = 15维）
    VectorXd weights_;
    /// 状态向量维度（=5）
    int n_x_;
    /// 增广状态向量维度（=7，加入过程噪声ν_a和ν_yawdd）
    int n_aug_;
    /// Sigma点散布参数（= 3 - n_aug = -4）
    double lambda_;

    /* ========== 性能评估 ========== */

    /// 归一化新息平方（Normalized Innovation Squared），用于滤波器一致性检验
    double NIS_;

    /* ========== 构造与析构 ========== */

    /** @brief 构造函数：初始化所有参数和矩阵 */
    UKF();

    /** @brief 虚析构函数 */
    virtual ~UKF();

    /* ========== 核心方法 ========== */

    /**
     * @brief   处理一次传感器测量（滤波主入口）
     * @param   meas_package 传感器测量数据包
     * @note    首次测量时初始化状态和协方差，后续测量执行预测→更新流程
     */
    void ProcessMeasurement(MeasurementPackage meas_package);

    /**
     * @brief   预测步骤
     * @param   delta_t 距离上一次测量的时间间隔（秒）
     * @note    使用CTRV过程模型，生成增广Sigma点 → 非线性传播 → 计算预测状态和协方差
     */
    void Prediction(double delta_t);

    /**
     * @brief   使用激光雷达测量更新状态（线性测量模型）
     * @param   meas_package 激光雷达测量数据包 [px, py]
     */
    void UpdateLidar(MeasurementPackage meas_package);

    /**
     * @brief   使用毫米波雷达测量更新状态（非线性测量模型）
     * @param   meas_package 毫米波雷达测量数据包 [rho, phi, rho_dot]
     */
    void UpdateRadar(MeasurementPackage meas_package);

    /**
     * @brief   使用摄像头测量更新状态（线性测量模型）
     * @param   meas_package 摄像头测量数据包 [px, py]
     */
    void UpdateCamera(MeasurementPackage meas_package);
};

#endif /* UKF_H */
