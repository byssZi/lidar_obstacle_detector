/**
 * @file        size_kf.cpp
 * @brief       目标尺寸卡尔曼滤波器实现
 * @details     实现SizeKF类的全部成员函数。该滤波器基于线性卡尔曼滤波，
 *              使用恒值过程模型（状态转移矩阵F=I）对目标三维尺寸进行稳定估计。
 *
 *              卡尔曼滤波核心公式：
 *              预测：x_pred = F * x（恒值模型，状态不变）
 *                   P_pred = F * P * F^T + Q（协方差传播 + 过程噪声）
 *              更新：y = z - H * x_pred（测量残差/新息）
 *                   S = H * P_pred * H^T + R（新息协方差）
 *                   K = P_pred * H^T * S^{-1}（卡尔曼增益）
 *                   x = x_pred + K * y（状态更新）
 *                   P = (I - K * H) * P_pred（协方差更新）
 *
 *              噪声参数调节原则：
 *              - Q大（过程噪声大）：更相信测量值，响应更快
 *              - R大（测量噪声大）：更相信模型预测，平滑性更好
 *
 * @author      Cui
 * @date        2026/07/17
 * @version     v1.00
 */
#include "object_tracker/size_kf.h"

/**
 * @brief   构造函数：初始化卡尔曼滤波器所有矩阵和参数
 * @note    设置初始状态 x_ = 0，协方差 P_ = 0.5*I（适中的初始不确定性），
 *          状态转移矩阵 F_ = I（恒值模型，假设目标尺寸不变），
 *          观测矩阵 H_ = I（直接测量三个尺寸），
 *          过程噪声 Q_ 和测量噪声 R_ 根据经验设定。
 */
SizeKF::SizeKF()
{
    // ===== 初始化标志 =====
    is_initialized_ = false;

    // ===== 初始化状态向量 x_ = [0, 0, 0] =====
    x_.setZero();

    // ===== 初始化协方差矩阵 P_ = 0.5 * I =====
    // 0.5表示对初始状态有中等程度的确定性
    P_.setIdentity();
    P_ *= 0.5;

    // ===== 状态转移矩阵 F_ = I（恒值模型：假设目标尺寸不变）=====
    F_.setIdentity();

    // ===== 观测矩阵 H_ = I（直接测量每个尺寸维度）=====
    H_.setIdentity();

    // ===== 过程噪声 Q：反映模型预测的不确定性 =====
    // 过程噪声标准差：预测模型越准确，Q应设得越小
    // 长度过程噪声标准差（米）
    double std_l_process = 0.05;
    // 宽度过程噪声标准差（米）
    double std_w_process = 0.05;
    // 高度过程噪声标准差（米）
    double std_h_process = 0.05;

    Q_.setZero();
    // 长度方向的过程噪声方差
    Q_(0, 0) = std_l_process * std_l_process;
    // 宽度方向的过程噪声方差
    Q_(1, 1) = std_w_process * std_w_process;
    // 高度方向的过程噪声方差
    Q_(2, 2) = std_h_process * std_h_process;

    // ===== 测量噪声 R：反映传感器测量精度 =====
    // 测量噪声标准差：传感器精度越高（R越小），卡尔曼增益越大，滤波更相信测量值
    // 长度测量噪声标准差（米）
    double std_l_meas = 0.2;
    // 宽度测量噪声标准差（米）
    double std_w_meas = 0.2;
    // 高度测量噪声标准差（米）
    double std_h_meas = 0.2;

    R_.setZero();
    // 长度测量噪声方差
    R_(0, 0) = std_l_meas * std_l_meas;
    // 宽度测量噪声方差
    R_(1, 1) = std_w_meas * std_w_meas;
    // 高度测量噪声方差
    R_(2, 2) = std_h_meas * std_h_meas;
}

/** @brief 析构函数 */
SizeKF::~SizeKF()
{
}

/**
 * @brief   使用首次测量值初始化滤波器
 * @param   length  初始长度
 * @param   width   初始宽度
 * @param   height  初始高度
 * @note    将状态向量 x_ 直接设置为首次测量值，无需卡尔曼更新
 */
void SizeKF::init(double length, double width, double height)
{
    x_ << length, width, height;
    is_initialized_ = true;
}

/**
 * @brief   处理一次尺寸测量（对外唯一接口）
 * @param   l_meas  长度测量值（米）
 * @param   w_meas  宽度测量值（米）
 * @param   h_meas  高度测量值（米）
 * @note    首次调用自动执行初始化，后续调用执行标准KF预测→更新循环
 */
void SizeKF::process(double l_meas, double w_meas, double h_meas)
{
    // ===== 首次测量：直接初始化 =====
    if (!is_initialized_)
    {
        init(l_meas, w_meas, h_meas);
        return;
    }

    // ===== 卡尔曼滤波标准流程 =====
    // 步骤1：预测（状态预测 + 协方差预测）
    predict();

    // 步骤2：更新（计算卡尔曼增益 + 融合测量值）
    update(l_meas, w_meas, h_meas);

    return;
}

/**
 * @brief   预测步骤
 * @note    状态预测：x = F * x（恒值模型，状态保持不变）
 *          协方差预测：P = F * P * F^T + Q（传播不确定性并加入过程噪声）
 */
void SizeKF::predict()
{
    // [GJB_8114 R-1-2-2] 修改：if语句添加大括号
    if (!is_initialized_) { return; }

    // 状态预测：x_pred = F * x（恒值模型下 x 不变，但形式上仍需计算）
    x_ = F_ * x_;

    // 协方差预测：P_pred = F * P * F^T + Q
    // 过程噪声Q反映模型的不确定性——目标尺寸在现实中可能缓慢变化
    P_ = F_ * P_ * F_.transpose() + Q_;
}

/**
 * @brief   更新步骤
 * @param   l_meas  长度测量值
 * @param   w_meas  宽度测量值
 * @param   h_meas  高度测量值
 * @note    标准卡尔曼滤波更新：计算卡尔曼增益K，融合预测值和测量值。
 *          K = P * H^T * (H * P * H^T + R)^{-1}
 *          x = x + K * (z - H * x)
 *          P = (I - K * H) * P
 */
void SizeKF::update(double l_meas, double w_meas, double h_meas)
{
    // [GJB_8114 R-1-11-1/R-1-11-2] 修改：变量声明时直接初始化，避免未赋值使用和隐含依赖系统缺省值
    // 构造测量向量 z = [l_meas, w_meas, h_meas]
    Eigen::Vector3d z(l_meas, w_meas, h_meas);

    // 计算测量残差（新息）：y = z - H * x_pred
    // 表示测量值与预测值之间的差异
    Eigen::Vector3d y = z - H_ * x_;

    // 计算新息协方差：S = H * P * H^T + R
    // 表示测量残差的不确定性
    Eigen::Matrix3d S = H_ * P_ * H_.transpose() + R_;

    // 计算卡尔曼增益：K = P * H^T * S^{-1}
    // K决定了在更新时更相信预测还是更相信测量：
    // - K大（R小）：更相信测量值，响应更快但可能不稳定
    // - K小（R大）：更相信模型预测，平滑性更好但可能滞后
    Eigen::Matrix3d K = P_ * H_.transpose() * S.inverse();

    // 状态更新：x = x_pred + K * y
    // 用卡尔曼增益加权融合预测值和测量残差
    x_ = x_ + K * y;

    // 协方差更新：P = (I - K * H) * P_pred（Joseph形式保证对称正定）
    Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
    P_ = (I - K * H_) * P_;
}
