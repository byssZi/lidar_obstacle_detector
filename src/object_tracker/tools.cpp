/**
 * @file        tools.cpp
 * @brief       工具函数类实现
 * @details     实现Tools类中的RMSE（均方根误差）计算函数。
 *              RMSE = sqrt(mean((estimation - ground_truth)^2))
 *              用于评估跟踪滤波器估计值与真实值之间的偏差程度。
 * @author      Cui
 * @date        2026/07/17
 * @version     v1.00
 */
#include <iostream>
#include "object_tracker/tools.h"

using Eigen::VectorXd;
using Eigen::MatrixXd;
using std::vector;

/** @brief 默认构造函数 */
Tools::Tools() {}

/** @brief 析构函数 */
Tools::~Tools() {}

/**
 * @brief   计算均方根误差（RMSE: Root Mean Square Error）
 * @param   estimations  估计值向量序列（每个VectorXd为一个状态估计）
 * @param   ground_truth 真实值向量序列（与estimations一一对应）
 * @return  VectorXd     各状态维度的RMSE值
 *
 * @note    计算步骤：
 *          1. 输入校验：estimations非空且长度与ground_truth一致
 *          2. 逐对计算残差平方和：sum((est_i - gt_i)²)
 *          3. 求均值：mean = squared_sum / N
 *          4. 开平方：rmse = sqrt(mean)
 *
 *          使用场景：在TrackLidarUpdate/TrackRadarUpdate/TrackCameraUpdate中
 *          评估最近N帧的跟踪精度，RMSE超过阈值（1.0）时设置is_warning标志。
 */
VectorXd Tools::CalculateRMSE(const vector<VectorXd>& estimations,
                              const vector<VectorXd>& ground_truth) {
    // 初始化RMSE结果向量（维度与估计值相同）
    VectorXd rmse(estimations[0].size());
    rmse.fill(0.0);

    // ===== 输入有效性校验 =====
    // 校验1：估计值序列不能为空
    if (estimations.size() == 0) {
        cout << "Error: estimations vector is empty" << endl;
        return rmse;
    }
    // 校验2：估计值与真实值序列长度必须一致
    if (estimations.size() != ground_truth.size()) {
        cout << "Error: estimations and ground_truth vectors are not the same size" << endl;
        return rmse;
    }

    // ===== 累积残差平方和 =====
    // [GJB_8114 R-1-11-2] 修改：变量声明时显式初始化为Zero，避免隐含依赖系统缺省值
    VectorXd squared_sum = VectorXd::Zero(estimations[0].size());
    for (int i = 0; i < estimations.size(); ++i) {
        // 计算残差：res = estimation - ground_truth
        VectorXd res = estimations[i] - ground_truth[i];
        // 逐元素平方后累加：squared_sum += res²
        squared_sum = squared_sum.array() + res.array().pow(2);
    }

    // ===== 计算均值 =====
    // mean = squared_sum / N（每个维度独立除以样本数）
    VectorXd mean = squared_sum.array() / estimations.size();

    // ===== 开平方得到RMSE =====
    // rmse = sqrt(mean)（每个维度独立开平方）
    rmse = mean.array().sqrt();

    return rmse;
}
