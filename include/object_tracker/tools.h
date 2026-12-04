/**
 * @file        tools.h
 * @brief       工具函数类头文件
 * @details     提供多目标跟踪中的辅助计算功能，包括RMSE（均方根误差）计算，
 *              用于评估跟踪滤波器估计值与真实值之间的偏差。
 * @author      Cui
 * @date        2026/07/17
 * @version     v1.00
 */
#ifndef TOOLS_H_
#define TOOLS_H_

#include <vector>
#include "Eigen/Dense"

using Eigen::MatrixXd;
using Eigen::VectorXd;
using namespace std;

/**
 * @class   Tools
 * @brief   工具类
 * @details 封装跟踪系统中常用的辅助计算函数。
 *          当前提供RMSE（均方根误差）计算功能。
 */
class Tools {
public:
    /** @brief 构造函数 */
    Tools();

    /** @brief 虚析构函数 */
    virtual ~Tools();

    /**
     * @brief   计算均方根误差（RMSE, Root Mean Square Error）
     * @param   estimations 估计值向量序列（每个元素为一个状态估计向量）
     * @param   ground_truth 真实值向量序列（与estimations一一对应）
     * @return  VectorXd RMSE向量，每个维度独立计算
     * @note    用于评估跟踪滤波器的估计精度，RMSE越小表示跟踪越准确
     */
    VectorXd CalculateRMSE(const vector<VectorXd>& estimations,
                           const vector<VectorXd>& ground_truth);
};

#endif /* TOOLS_H_ */
