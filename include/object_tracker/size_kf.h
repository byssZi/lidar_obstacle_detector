/**
 * @file        size_kf.h
 * @brief       目标尺寸卡尔曼滤波器头文件
 * @details     实现针对目标三维尺寸（长length、宽width、高height）的线性卡尔曼滤波器。
 *              该滤波器独立于UKF运行，专门用于稳定估计目标包围盒的尺寸信息，
 *              对每个尺寸维度使用恒值模型（状态转移矩阵F=I），通过传感器测量值
 *              不断修正尺寸估计结果。
 * @author      Cui
 * @date        2026/07/17
 * @version     v1.00
 */
#ifndef SIZE_KF_H
#define SIZE_KF_H

#include <Eigen/Dense>
#include <iostream>

/**
 * @class   SizeKF
 * @brief   目标尺寸卡尔曼滤波器
 * @details 三状态线性卡尔曼滤波器，状态向量 x_ = [l, w, h]（长度、宽度、高度）。
 *          采用恒值过程模型（F = I），假设目标尺寸在跟踪过程中保持不变，
 *          通过卡尔曼增益在预测值和测量值之间进行最优加权融合。
 *
 *          滤波流程：
 *          1. 初始化：首次测量直接赋值
 *          2. 预测：x = F * x, P = F * P * F^T + Q
 *          3. 更新：计算卡尔曼增益K，融合测量值 z = [l_meas, w_meas, h_meas]
 */
class SizeKF
{
public:
    /** @brief 构造函数：初始化状态、协方差、过程噪声和测量噪声矩阵 */
    SizeKF();

    /** @brief 析构函数 */
    ~SizeKF();

    /**
     * @brief   对外唯一接口：处理一次尺寸测量
     * @param   l_meas  长度测量值（米）
     * @param   w_meas  宽度测量值（米）
     * @param   h_meas  高度测量值（米）
     * @note    首次调用自动初始化，后续调用执行预测→更新循环
     */
    void process(double l_meas, double w_meas, double h_meas);

    /// 状态向量 [length, width, height]
    Eigen::Vector3d x_;

private:
    /**
     * @brief   使用首次测量值初始化滤波器状态
     * @param   length  初始长度
     * @param   width   初始宽度
     * @param   height  初始高度
     */
    void init(double length, double width, double height);

    /** @brief 预测步骤：状态预测 + 协方差预测 */
    void predict();

    /**
     * @brief   更新步骤：计算卡尔曼增益并融合测量值
     * @param   l_meas  长度测量值
     * @param   w_meas  宽度测量值
     * @param   h_meas  高度测量值
     */
    void update(double l_meas, double w_meas, double h_meas);

private:
    /// 滤波器是否已完成初始化
    bool is_initialized_;

    /// 状态协方差矩阵（3×3）
    Eigen::Matrix3d P_;
    /// 状态转移矩阵（恒等矩阵I，恒值模型）
    Eigen::Matrix3d F_;
    /// 观测矩阵（恒等矩阵I，直接测量状态）
    Eigen::Matrix3d H_;
    /// 过程噪声协方差矩阵（反映模型不确定性）
    Eigen::Matrix3d Q_;
    /// 测量噪声协方差矩阵（反映传感器噪声水平）
    Eigen::Matrix3d R_;
};

#endif /* SIZE_KF_H */
