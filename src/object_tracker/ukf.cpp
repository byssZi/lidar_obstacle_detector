/**
 * @file        ukf.cpp
 * @brief       无迹卡尔曼滤波器（UKF, Unscented Kalman Filter）实现
 * @details     实现了基于CTRV（恒定转弯率和速度）运动模型的UKF。
 *
 *              UKF相对于EKF的优势：
 *              - 不需要计算Jacobian矩阵，避免了线性化误差
 *              - 通过无迹变换（UT）精确传播均值和协方差
 *              - 对强非线性系统（如雷达测量模型）的估计精度更高
 *
 *              算法流程：
 *              1. 初始化：首次测量直接设置状态和协方差
 *              2. 预测：生成增广Sigma点 → CTRV模型传播 → 计算预测状态和协方差
 *              3. 更新：根据传感器类型选择不同的测量模型更新
 *
 *              状态向量（5维）：x_ = [px, py, v, yaw, yaw_rate]
 *              增广状态（7维）：[px, py, v, yaw, yaw_rate, ν_a, ν_yawdd]
 *              其中ν_a和ν_yawdd为过程噪声分量
 *
 * @author      Cui
 * @date        2026/07/17
 * @version     v1.00
 */
#include "object_tracker/ukf.h"
#include "Eigen/Dense"
#include <iostream>

using namespace std;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using std::vector;

// =========================================================================
// UKF构造函数 - 初始化所有滤波参数
// =========================================================================

/**
 * @brief   UKF构造函数：初始化滤波器所有参数、矩阵和向量
 * @note    设置默认参数值，包括：
 *          - 标志位：is_initialized_=false, 三种传感器均启用
 *          - 过程噪声：std_a_（纵向加速度噪声）, std_yawdd_（偏航角加速度噪声）
 *          - 测量噪声：各传感器的测量噪声标准差（经验值，可调）
 *          - Sigma点参数：n_x_=5, n_aug_=7, lambda_=3-n_aug_=-4
 *          - 权重：weights_(0) = λ/(λ+n_aug), 其余权重 = 0.5/(λ+n_aug)
 */
UKF::UKF() {

    // ===== 初始化标志：首次测量用于初始化状态和协方差 =====
    is_initialized_ = false;

    // ===== 传感器启用标志（false时忽略该传感器测量，初始化除外）=====
    // 启用激光雷达
    use_laser_ = true;
    // 启用毫米波雷达
    use_radar_ = true;
    // 启用摄像头
    use_camera_ = true;

    // ===== 预分配状态向量内存（5维）=====
    x_ = VectorXd(5);

    // ===== 预分配协方差矩阵内存（5×5）=====
    P_ = MatrixXd(5, 5);

    // ===== 过程噪声标准差 =====
    // 纵向加速度过程噪声标准差（m/s²）
    std_a_ = 1.0;
    // 偏航角加速度过程噪声标准差（rad/s²，约30°/s²）
    std_yawdd_ = M_PI / 6.0;

    // ===== 激光雷达测量噪声标准差（米）=====
    // 激光雷达X方向测量噪声（m）
    std_laspx_ = 0.15;
    // 激光雷达Y方向测量噪声（m）
    std_laspy_ = 0.15;

    // ===== 毫米波雷达测量噪声标准差 =====
    // 毫米波雷达距离测量噪声标准差（m）
    std_radr_ = 0.3;
    // 毫米波雷达角度测量噪声标准差（rad）
    std_radphi_ = 0.03;
    // 毫米波雷达径向速度测量噪声标准差（m/s）
    std_radrd_ = 0.3;

    // ===== 摄像头测量噪声标准差（米）=====
    // 摄像头X方向测量噪声（m）
    std_camx_ = 0.2;
    // 摄像头Y方向测量噪声（m）
    std_camy_ = 0.2;

    // ===== Sigma点维度参数 =====
    // 状态向量维度
    n_x_ = 5;
    // 增广状态向量维度（5个状态 + 2个过程噪声）
    n_aug_ = 7;
    // Sigma点散布参数（= -4）
    lambda_ = 3 - n_aug_;

    // ===== 初始化状态向量 x_ = 0 =====
    x_ = VectorXd(n_x_);
    x_.fill(0.0);

    // ===== 初始化协方差矩阵 P_ = 0 =====
    P_ = MatrixXd(n_x_, n_x_);
    P_.fill(0.0);

    // ===== 计算Sigma点权重 =====
    // 权重总数：2 * n_aug + 1 = 15 个
    weights_ = VectorXd(2 * n_aug_ + 1);

    // 第一个Sigma点（均值点）的权重
    weights_(0) = lambda_ / (lambda_ + n_aug_);

    // 其余14个Sigma点的权重（等权重）
    double w = 0.5 / (lambda_ + n_aug_);
    for (int i = 1; i < (2 * n_aug_ + 1); ++i) {
        weights_(i) = w;
    }

    /**
     * TODO: 完成初始化。参见 ukf.h 了解其他成员属性。
     * Hint: 上方初始化的一些值可能需要调整...
     */
}

/** @brief 析构函数 */
UKF::~UKF() {}

// =========================================================================
// ProcessMeasurement - 滤波主入口
// =========================================================================

/**
 * @brief   处理一次传感器测量（UKF滤波主入口）
 * @param   meas_package 传感器测量数据包（含类型、时间戳、原始测量值）
 * @note    处理逻辑：
 *          - 首次测量：根据传感器类型初始化状态x_和协方差P_，然后返回
 *          - 后续测量：计算时间间隔dt → 调用Prediction(dt) → 根据传感器类型调用对应Update
 *
 *          不同传感器的初始化方式：
 *          - RADAR（雷达）：从极坐标转换为笛卡尔坐标，速度由径向速度推算
 *          - LASER（激光雷达）：直接使用位置测量，速度设为0
 *          - CAMERA（摄像头）：直接使用位置测量，速度设为0
 */
void UKF::ProcessMeasurement(MeasurementPackage meas_package) {

    // ===== 首次测量：仅用于初始化状态向量、协方差矩阵和时间戳 =====
    if (!is_initialized_) {

        // ---------- 雷达初始化 ----------
        if (meas_package.sensor_type_ == MeasurementPackage::RADAR) {

            // 从测量数据包中提取极坐标值
            // 径向距离
            double rho = meas_package.raw_measurements_[0];
            // 方位角
            double phi = meas_package.raw_measurements_[1];
            // 径向速度
            double rho_dot = meas_package.raw_measurements_[2];

            // 计算笛卡尔坐标系下的速度分量
            double vx = rho_dot * cos(phi);
            double vy = rho_dot * sin(phi);

            // 计算合速度：v = sqrt(vx² + vy²)
            double v = sqrt(vx * vx + vy * vy);

            // 设置初始状态向量 [px, py, v, yaw, yaw_rate]
            // px：从极坐标转换为笛卡尔X
            x_ << rho * cos(phi),
                  // py：从极坐标转换为笛卡尔Y
                  rho * sin(phi),
                  // v：合速度
                  v,
                  // yaw：偏航角初始为0（未知）
                  0,
                  // yaw_rate：偏航角变化率初始为0（未知）
                  0;

            // 设置初始协方差矩阵（对角阵，反映初始状态的不确定性）
            // px方差：0.05m²（位置较确定）
            P_(0, 0) = 0.05;
            // py方差：0.05m²
            P_(1, 1) = 0.05;
            // v方差：0.1(m/s)²（速度较不确定）
            P_(2, 2) = 0.1;
            // yaw方差：1.0rad²（航向未知）
            P_(3, 3) = 1.0;
            // yaw_rate方差：1.0(rad/s)²
            P_(4, 4) = 1.0;

            //cout << "radar measurement: ";

        // ---------- 激光雷达初始化 ----------
        } else if (meas_package.sensor_type_ == MeasurementPackage::LASER) {

            // 激光雷达仅测量位置，速度不可观测，初始化为0
            // px
            x_ << meas_package.raw_measurements_[0],
                  // py
                  meas_package.raw_measurements_[1],
                  // v：速度未知，初始为0
                  0,
                  // yaw：偏航角未知
                  0,
                  // yaw_rate：偏航角变化率未知
                  0;

            // px方差
            P_(0, 0) = 0.05;
            // py方差
            P_(1, 1) = 0.05;
            // v方差：速度完全未知
            P_(2, 2) = 1.0;
            // yaw方差：航向完全未知
            P_(3, 3) = 1.0;
            // yaw_rate方差
            P_(4, 4) = 1.0;

            //cout << "lidar measurement: ";

        // ---------- 摄像头初始化 ----------
        } else if (meas_package.sensor_type_ == MeasurementPackage::CAMERA) {

            // 摄像头与激光雷达类似，仅测量位置
            // px
            x_ << meas_package.raw_measurements_[0],
                  // py
                  meas_package.raw_measurements_[1],
                  // v
                  0,
                  // yaw
                  0,
                  // yaw_rate
                  0;

            P_(0, 0) = 0.05;
            P_(1, 1) = 0.05;
            P_(2, 2) = 1.0;
            P_(3, 3) = 1.0;
            P_(4, 4) = 1.0;

            //cout << "camera measurement: ";

        } else {
            // 错误处理：无效的传感器类型
            cout << "Error: invalid meas_package.sensor_type_ during initialization" << endl;
            return;
        }

        // 记录首次测量的时间戳
        previous_timestamp_ = meas_package.timestamp_;

        // 设置初始化完成标志
        is_initialized_ = true;
        //cout << "px = " << x_(0) << ", py = " << x_(1) << endl;
        //cout << "UKF initialized" << endl;

        return;
    }

    // ===== 非首次测量：执行标准UKF预测→更新流程 =====

    /*****************************************************************************
     *  预测阶段（Prediction）
     ****************************************************************************/

    // 计算当前测量与上一次测量的时间间隔（秒）
    // 注意：时间戳单位为微秒，需除以1,000,000转换为秒
    double dt = abs(meas_package.timestamp_ - previous_timestamp_) / 1000000.0;
    previous_timestamp_ = meas_package.timestamp_;

    // 执行CTRV模型预测
    Prediction(dt);

    /*****************************************************************************
     *  更新阶段（Update）：根据传感器类型选择对应的测量更新方法
     ****************************************************************************/

    // [GJB_8114 R-1-2-4] 修改：添加括号显式说明逻辑表达式优先级顺序

    // 优先级：雷达 > 激光雷达 > 摄像头（按传感器精度排列）
    if ((use_radar_) && (meas_package.sensor_type_ == MeasurementPackage::RADAR)) {
        // 使用毫米波雷达测量更新（非线性测量模型，3维观测）
        UpdateRadar(meas_package);
        //cout << "radar update processed" << endl;

    } else if ((use_laser_) && (meas_package.sensor_type_ == MeasurementPackage::LASER)) {
        // 使用激光雷达测量更新（线性测量模型，2维观测）
        UpdateLidar(meas_package);
        //cout << "lidar update processed" << endl;

    } else if ((use_camera_) && (meas_package.sensor_type_ == MeasurementPackage::CAMERA)) {
        // 使用摄像头测量更新（线性测量模型，2维观测）
        UpdateCamera(meas_package);
        //cout << "camera update processed" << endl;

    } else if ((!use_radar_) && (!use_laser_) && (!use_camera_)) {
        // 警告：所有传感器均被禁用，未执行任何更新
        cout << "WARNING: both use_laser_ and use_rader_ and use_camera_ are false, no update performed" << endl;

    } else if (!use_radar_) {
        cout << "WARNING: ignored radar measurement" << endl;

    } else if (!use_laser_) {
        cout << "WARNING: ignored lidar measurement" << endl;

    } else if (!use_camera_) {
        cout << "WARNING: ignored camera measurement" << endl;

    } else {
        // 错误：测量类型与当前启用的传感器类型不匹配
        cout << "ERROR: invalid meas_package.sensor_type_ during update" << endl;
    }

    //cout << "state vector:\n" << x_ << endl;
    //cout << "state covariance matrix:\n" << P_ << "\n" << endl;
}

// =========================================================================
// Prediction - CTRV模型预测
// =========================================================================

/**
 * @brief   预测步骤：生成Sigma点 → CTRV模型传播 → 计算预测状态和协方差
 * @param   delta_t 距离上一次测量的时间间隔（秒）
 *
 * @note    UKF预测的标准流程：
 *          1. 构造增广状态向量 x_aug（状态+过程噪声）
 *          2. 构造增广协方差矩阵 P_aug（P + Q）
 *          3. 对P_aug做Cholesky分解得到平方根矩阵
 *          4. 使用无迹变换生成2n_aug+1=15个Sigma点
 *          5. 将每个Sigma点通过CTRV过程模型 f(x, ν) 传播
 *          6. 根据传播后的Sigma点加权计算预测状态均值和协方差
 *
 *          CTRV（恒定转弯率和速度）过程模型：
 *          - 当偏航角速度|ψ̇|>0时：曲线运动模型
 *          - 当偏航角速度|ψ̇|≈0时：近似匀速直线运动模型（避免除零）
 */
void UKF::Prediction(double delta_t) {

    // ===== 步骤1：构造增广状态向量（7维）=====
    VectorXd x_aug(n_aug_);
    // 前5维：原始状态 [px, py, v, yaw, yaw_rate]
    x_aug.head(n_x_) = x_;
    // 第6维：纵向加速度噪声 ν_a = 0（均值为零）
    x_aug(n_x_) = 0;
    // 第7维：偏航角加速度噪声 ν_yawdd = 0（均值为零）
    x_aug(n_x_ + 1) = 0;

    // ===== 步骤2：构造增广协方差矩阵（7×7）=====
    MatrixXd P_aug = MatrixXd(n_aug_, n_aug_);
    P_aug.fill(0.0);

    // 左上角（5×5）：原始状态协方差 P
    P_aug.topLeftCorner(n_x_, n_x_) = P_;

    // 右下角（2×2）：过程噪声协方差 Q
    // 纵向加速度噪声方差
    P_aug(n_aug_ - 2, n_aug_ - 2) = std_a_ * std_a_;
    // 偏航角加速度噪声方差
    P_aug(n_aug_ - 1, n_aug_ - 1) = std_yawdd_ * std_yawdd_;

    // ===== 步骤3：Cholesky分解求平方根矩阵 A（P_aug = A * A^T）=====
    MatrixXd P_aug_sqrt = P_aug.llt().matrixL();

    // ===== 步骤4：生成增广Sigma点矩阵（7×15）=====
    MatrixXd Xsig_aug = MatrixXd(n_aug_, 2 * n_aug_ + 1);
    // 第0个Sigma点 = 均值点
    Xsig_aug.col(0) = x_aug;
    // 缩放系数
    double c1 = sqrt(lambda_ + n_aug_);
    for (int i = 0; i < n_aug_; ++i) {
        // 正方向Sigma点：x_aug + c1 * A_col(i)
        Xsig_aug.col(i + 1) = x_aug + c1 * P_aug_sqrt.col(i);
        // 负方向Sigma点：x_aug - c1 * A_col(i)
        Xsig_aug.col(i + 1 + n_aug_) = x_aug - c1 * P_aug_sqrt.col(i);
    }

    // ===== 步骤5：创建Sigma点预测矩阵（5×15）=====
    Xsig_pred_ = MatrixXd(n_x_, 2 * n_aug_ + 1);

    // ===== 步骤6：将每个增广Sigma点通过CTRV过程模型 f(x, ν) 传播 =====
    // dt²（在CTRV模型中频繁使用）
    double delta_t2 = delta_t * delta_t;
    for (int i = 0; i < (2 * n_aug_ + 1); ++i) {

        // 提取当前Sigma点的各状态分量
        double p_x = Xsig_aug(0, i);
        double p_y = Xsig_aug(1, i);
        double v = Xsig_aug(2, i);
        // 偏航角（yaw）
        double psi = Xsig_aug(3, i);
        // 偏航角速度（yaw rate）
        double psi_dot = Xsig_aug(4, i);
        // 纵向加速度噪声
        double v_a = Xsig_aug(5, i);
        // 偏航角加速度噪声
        double v_yawdd = Xsig_aug(6, i);

        // 预测当前Sigma点在状态空间中的位置
        VectorXd pred(5);

        // ----- 处理偏航角速度 ≈ 0 的特殊情况（避免除零）-----
        if (fabs(psi_dot) < 0.0001) {
            // 近似匀速直线运动模型：|ψ̇| → 0
            //
            // px(t+dt) = px(t) + v・cos(ψ)・dt + 0.5・dt²・cos(ψ)・ν_a
            // py(t+dt) = py(t) + v・sin(ψ)・dt + 0.5・dt²・sin(ψ)・ν_a
            // 注：sin(ψ+ψ̇dt)/ψ̇ → sin(ψ)/ψ̇ + dt・cos(ψ)（当 ψ̇→0 时）
            pred(0) = p_x + v * cos(psi) * delta_t + 0.5 * delta_t2 * cos(psi) * v_a;
            pred(1) = p_y + v * sin(psi) * delta_t + 0.5 * delta_t2 * sin(psi) * v_a;
        } else {
            // 标准CTRV曲线运动模型：
            //
            // px(t+dt) = px(t) + (v/ψ̇)・[sin(ψ+ψ̇dt) - sin(ψ)] + 0.5・dt²・cos(ψ)・ν_a
            // py(t+dt) = py(t) + (v/ψ̇)・[-cos(ψ+ψ̇dt) + cos(ψ)] + 0.5・dt²・sin(ψ)・ν_a
            pred(0) = p_x + (v / psi_dot) * (sin(psi + psi_dot * delta_t) - sin(psi))
                      + 0.5 * delta_t2 * cos(psi) * v_a;
            pred(1) = p_y + (v / psi_dot) * (-cos(psi + psi_dot * delta_t) + cos(psi))
                      + 0.5 * delta_t2 * sin(psi) * v_a;
        }

        // 速度和偏航角（均含噪声影响，在CTRV模型中均适用）：
        // v(t+dt) = v(t) + dt・ν_a
        // ψ(t+dt) = ψ(t) + ψ̇・dt + 0.5・dt²・ν_yawdd
        // ψ̇(t+dt) = ψ̇(t) + dt・ν_yawdd
        pred(2) = v + delta_t * v_a;
        pred(3) = psi + psi_dot * delta_t + 0.5 * delta_t2 * v_yawdd;
        pred(4) = psi_dot + delta_t * v_yawdd;

        // 将预测的Sigma点写入预测矩阵的对应列
        Xsig_pred_.col(i) = pred;
    }

    // ===== 步骤7：根据传播后的Sigma点加权计算预测状态均值 =====
    x_.fill(0.0);
    for (int i = 0; i < (2 * n_aug_ + 1); ++i) {
        x_ += weights_(i) * Xsig_pred_.col(i);
    }

    // ===== 步骤8：根据传播后的Sigma点加权计算预测状态协方差 =====
    P_.fill(0.0);
    for (int i = 0; i < (2 * n_aug_ + 1); ++i) {
        // 计算当前Sigma点与均值之间的偏差
        VectorXd x_diff = Xsig_pred_.col(i) - x_;

        // 角度归一化：将偏航角偏差限制在 [-π, π] 范围内
        x_diff(3) = fmod(x_diff(3), 2.0 * M_PI);
        if (x_diff(3) > M_PI) {
            x_diff(3) -= 2.0 * M_PI;
        } else if (x_diff(3) < -M_PI) {
            x_diff(3) += 2.0 * M_PI;
        } else {
            /* 角度偏差已在合法范围内，无需调整 */
        }

        // 加权累加：P += w_i * (x_diff)(x_diff)^T
        P_ += weights_(i) * x_diff * x_diff.transpose();
    }
}

// =========================================================================
// UpdateLidar - 激光雷达测量更新（线性模型）
// =========================================================================

/**
 * @brief   使用激光雷达测量更新状态和协方差（线性测量模型）
 * @param   meas_package 激光雷达测量数据包 [px, py]
 *
 * @note    激光雷达测量模型是线性的：z = H * x + w
 *          其中 H 仅提取位置分量 [px, py]
 *
 *          更新流程（标准UKF更新）：
 *          1. 将Sigma点映射到测量空间
 *          2. 计算预测测量均值 z_pred
 *          3. 计算测量协方差 S（含测量噪声R）
 *          4. 计算互相关矩阵 Tc
 *          5. 计算卡尔曼增益 K = Tc * S^{-1}
 *          6. 更新状态 x = x_pred + K*(z_meas - z_pred)
 *          7. 更新协方差 P = P_pred - K*S*K^T
 */
void UKF::UpdateLidar(MeasurementPackage meas_package) {
    /**
     * TODO: 完善此函数！使用激光雷达数据更新目标的位置估计。
     * 修改状态向量 x_ 和协方差 P_。同时需要计算激光雷达的 NIS 值。
     */

    // ===== 定义测量空间维度 =====
    // 激光雷达测量：2维 [px, py]
    int n_z = 2;

    // ===== 步骤1：在测量空间中创建Sigma点矩阵 =====
    MatrixXd Zsig = MatrixXd(n_z, 2 * n_aug_ + 1);

    // 将预测的Sigma点映射到测量空间（激光雷达直接测量位置，无需非线性变换）
    for (int i = 0; i < (2 * n_aug_ + 1); ++i) {
        // px：提取位置X
        Zsig.col(i) << Xsig_pred_(0, i),
                       // py：提取位置Y
                       Xsig_pred_(1, i);
    }

    // ===== 步骤2：计算预测测量均值 =====
    VectorXd z_pred = VectorXd(n_z);
    z_pred.fill(0.0);
    for (int i = 0; i < (2 * n_aug_ + 1); ++i) {
        z_pred += weights_(i) * Zsig.col(i);
    }

    // ===== 步骤3：计算测量协方差矩阵 S =====
    MatrixXd S = MatrixXd(n_z, n_z);
    S.fill(0.0);
    for (int i = 0; i < (2 * n_aug_ + 1); ++i) {
        // 测量偏差：z_diff = Zsig_i - z_pred
        VectorXd z_diff = Zsig.col(i) - z_pred;
        S += weights_(i) * z_diff * z_diff.transpose();
    }

    // ===== 添加测量噪声矩阵 R 到 S =====
    MatrixXd R(n_z, n_z);
    R.fill(0.0);
    // X方向测量噪声方差
    R(0, 0) = std_laspx_ * std_laspx_;
    // Y方向测量噪声方差
    R(1, 1) = std_laspy_ * std_laspy_;
    // S = S + R
    S += R;

    // ===== 步骤4：计算互相关矩阵 Tc（状态-测量）=====
    MatrixXd Tc = MatrixXd(n_x_, n_z);
    Tc.fill(0.0);
    for (int i = 0; i < (2 * n_aug_ + 1); ++i) {
        // 状态偏差：x_diff = Xsig_i - x_pred
        VectorXd x_diff = Xsig_pred_.col(i) - x_;

        // 角度归一化
        x_diff(3) = fmod(x_diff(3), 2.0 * M_PI);
        if (x_diff(3) > M_PI) {
            x_diff(3) -= 2.0 * M_PI;
        } else if (x_diff(3) < -M_PI) {
            x_diff(3) += 2.0 * M_PI;
        } else {
            /* 角度偏差已在合法范围内 */
        }

        // 测量偏差
        VectorXd z_diff = Zsig.col(i) - z_pred;

        // 加权累加互相关矩阵
        Tc += weights_(i) * x_diff * z_diff.transpose();
    }

    // ===== 步骤5：计算卡尔曼增益 K =====
    // S的逆矩阵
    MatrixXd Sinv = S.inverse();
    // K = Tc * S^{-1}
    MatrixXd K = Tc * Sinv;

    // ===== 步骤6：更新状态均值和协方差 =====

    // 提取实际测量值
    VectorXd z_k1(n_z);
    // 测量px
    z_k1 << meas_package.raw_measurements_[0],
            // 测量py
            meas_package.raw_measurements_[1];

    // 测量残差（新息）：z_k1_diff = z_meas - z_pred
    VectorXd z_k1_diff = z_k1 - z_pred;

    // 计算NIS（归一化新息平方）值，用于滤波器一致性检验
    NIS_ = z_k1_diff.transpose() * Sinv * z_k1_diff;

    // 状态更新：x = x_pred + K * (z_meas - z_pred)
    x_ += K * z_k1_diff;

    // 角度归一化：确保偏航角在 [-π, π] 范围内
    x_(3) = fmod(x_(3), 2.0 * M_PI);
    if (x_(3) > M_PI) {
        x_(3) -= 2.0 * M_PI;
    } else if (x_(3) < -M_PI) {
        x_(3) += 2.0 * M_PI;
    } else {
        /* 偏航角已在合法范围内 */
    }

    // 协方差更新：P = P_pred - K * S * K^T
    P_ -= K * S * K.transpose();
}

// =========================================================================
// UpdateRadar - 毫米波雷达测量更新（非线性模型）
// =========================================================================

/**
 * @brief   使用毫米波雷达测量更新状态和协方差（非线性测量模型）
 * @param   meas_package 毫米波雷达测量数据包 [rho, phi, rho_dot]
 *
 * @note    毫米波雷达的测量模型是强非线性的（笛卡尔→极坐标转换）：
 *          rho = sqrt(px² + py²)
 *          phi = atan2(py, px)
 *          rho_dot = (px・vx + py・vy) / rho = v・(px・cos(yaw) + py・sin(yaw)) / rho
 *
 *          UKF通过Sigma点来处理这种非线性，无需线性化。
 *          角度值在所有步骤中都需归一化到 [-π, π]。
 */
void UKF::UpdateRadar(MeasurementPackage meas_package) {
    /**
     * TODO: 完善此函数！使用雷达数据更新目标的位置估计。
     * 修改状态向量 x_ 和协方差 P_。同时需要计算雷达的 NIS 值。
     */

    // ===== 定义测量空间维度 =====
    // 雷达测量：3维 [rho, phi, rho_dot]
    int n_z = 3;

    // ===== 步骤1：在测量空间中创建Sigma点矩阵 =====
    MatrixXd Zsig = MatrixXd(n_z, 2 * n_aug_ + 1);

    // 将预测的Sigma点映射到雷达测量空间（非线性变换：笛卡尔→极坐标）
    for (int i = 0; i < (2 * n_aug_ + 1); ++i) {
        double p_x = Xsig_pred_(0, i);
        double p_y = Xsig_pred_(1, i);
        double v = Xsig_pred_(2, i);
        double yaw = Xsig_pred_(3, i);
        // double yawd = Xsig_pred_(4, i); // 偏航角速度在此测量模型中不使用

        // 径向距离：rho = sqrt(px² + py²)
        double rho = sqrt(p_x * p_x + p_y * p_y);

        // 方位角：phi = atan2(py, px)
        double phi = atan2(p_y, p_x);

        // 角度归一化：将方位角限制在 [-π, π]
        phi = fmod(phi, 2.0 * M_PI);
        if (phi > M_PI) {
            phi -= 2.0 * M_PI;
        } else if (phi < -M_PI) {
            phi += 2.0 * M_PI;
        } else {
            /* 角度已在合法范围内 */
        }

        // 径向速度：rho_dot = v * (px*cos(yaw) + py*sin(yaw)) / rho
        // 物理含义：目标速度在径向方向上的投影
        double rho_dot = v * (p_x * cos(yaw) + p_y * sin(yaw)) / rho;

        // 写入测量Sigma点矩阵
        Zsig.col(i) << rho, phi, rho_dot;
    }

    // ===== 步骤2：计算预测测量均值 =====
    VectorXd z_pred = VectorXd(n_z);
    z_pred.fill(0.0);
    for (int i = 0; i < (2 * n_aug_ + 1); ++i) {
        z_pred += weights_(i) * Zsig.col(i);
    }

    // ===== 步骤3：计算测量协方差矩阵 S =====
    MatrixXd S = MatrixXd(n_z, n_z);
    S.fill(0.0);
    for (int i = 0; i < (2 * n_aug_ + 1); ++i) {
        // 测量偏差
        VectorXd z_diff = Zsig.col(i) - z_pred;

        // 角度偏差归一化（phi维度）
        z_diff(1) = fmod(z_diff(1), 2.0 * M_PI);
        if (z_diff(1) > M_PI) {
            z_diff(1) -= 2.0 * M_PI;
        } else if (z_diff(1) < -M_PI) {
            z_diff(1) += 2.0 * M_PI;
        } else {
            /* 角度偏差已在合法范围内 */
        }

        S += weights_(i) * z_diff * z_diff.transpose();
    }

    // ===== 添加测量噪声矩阵 R 到 S =====
    MatrixXd R(n_z, n_z);
    R.fill(0.0);
    // 距离测量噪声方差
    R(0, 0) = std_radr_ * std_radr_;
    // 方位角测量噪声方差
    R(1, 1) = std_radphi_ * std_radphi_;
    // 径向速度测量噪声方差
    R(2, 2) = std_radrd_ * std_radrd_;
    S += R;

    // ===== 步骤4：计算互相关矩阵 Tc =====
    MatrixXd Tc = MatrixXd(n_x_, n_z);
    Tc.fill(0.0);
    for (int i = 0; i < (2 * n_aug_ + 1); ++i) {
        // 状态偏差
        VectorXd x_diff = Xsig_pred_.col(i) - x_;

        // 角度归一化
        x_diff(3) = fmod(x_diff(3), 2.0 * M_PI);
        if (x_diff(3) > M_PI) {
            x_diff(3) -= 2.0 * M_PI;
        } else if (x_diff(3) < -M_PI) {
            x_diff(3) += 2.0 * M_PI;
        } else {
            /* 角度偏差已在合法范围内 */
        }

        // 测量偏差
        VectorXd z_diff = Zsig.col(i) - z_pred;

        // 角度偏差归一化
        z_diff(1) = fmod(z_diff(1), 2.0 * M_PI);
        if (z_diff(1) > M_PI) {
            z_diff(1) -= 2.0 * M_PI;
        } else if (z_diff(1) < -M_PI) {
            z_diff(1) += 2.0 * M_PI;
        } else {
            /* 角度偏差已在合法范围内 */
        }

        // 加权累加
        Tc += weights_(i) * x_diff * z_diff.transpose();
    }

    // ===== 步骤5：计算卡尔曼增益 K =====
    MatrixXd Sinv = S.inverse();
    MatrixXd K = Tc * Sinv;

    // ===== 步骤6：更新状态均值和协方差 =====

    // 提取实际雷达测量值
    VectorXd z_k1(n_z);
    // 测量rho（径向距离）
    z_k1 << meas_package.raw_measurements_[0],
            // 测量phi（方位角）
            meas_package.raw_measurements_[1],
            // 测量rho_dot（径向速度）
            meas_package.raw_measurements_[2];

    // 测量残差（新息）
    VectorXd z_k1_diff = z_k1 - z_pred;

    // 角度残差归一化
    z_k1_diff(1) = fmod(z_k1_diff(1), 2.0 * M_PI);
    if (z_k1_diff(1) > M_PI) {
        z_k1_diff(1) -= 2.0 * M_PI;
    } else if (z_k1_diff(1) < -M_PI) {
        z_k1_diff(1) += 2.0 * M_PI;
    } else {
        /* 角度残差已在合法范围内 */
    }

    // 计算NIS值（用于滤波器一致性检验）
    NIS_ = z_k1_diff.transpose() * Sinv * z_k1_diff;

    // 状态更新：x = x_pred + K * (z_meas - z_pred)
    x_ += K * z_k1_diff;

    // 角度归一化
    x_(3) = fmod(x_(3), 2.0 * M_PI);
    if (x_(3) > M_PI) {
        x_(3) -= 2.0 * M_PI;
    } else if (x_(3) < -M_PI) {
        x_(3) += 2.0 * M_PI;
    } else {
        /* 偏航角已在合法范围内 */
    }

    // 协方差更新
    P_ -= K * S * K.transpose();
}

// =========================================================================
// UpdateCamera - 摄像头测量更新（线性模型）
// =========================================================================

/**
 * @brief   使用摄像头测量更新状态和协方差（线性测量模型）
 * @param   meas_package 摄像头测量数据包 [px, py]
 *
 * @note    与UpdateLidar类似，摄像头的测量模型也是线性的，
 *          仅输出目标在图像平面中的位置 [px, py]。
 *          区别在于使用了不同的测量噪声参数（std_camx_/std_camy_）。
 */
void UKF::UpdateCamera(MeasurementPackage meas_package) {
    /**
     * TODO: 完善此函数！使用摄像头数据更新目标的位置估计。
     * 修改状态向量 x_ 和协方差 P_。同时需要计算摄像头的 NIS 值。
     */

    // ===== 定义测量空间维度 =====
    // 摄像头测量：2维 [px, py]
    int n_z = 2;

    // ===== 步骤1：在测量空间中创建Sigma点矩阵 =====
    MatrixXd Zsig = MatrixXd(n_z, 2 * n_aug_ + 1);

    // 将预测的Sigma点映射到测量空间（摄像头测量位置，线性映射）
    for (int i = 0; i < (2 * n_aug_ + 1); ++i) {
        // px：提取位置X
        Zsig.col(i) << Xsig_pred_(0, i),
                       // py：提取位置Y
                       Xsig_pred_(1, i);
    }

    // ===== 步骤2：计算预测测量均值 =====
    VectorXd z_pred = VectorXd(n_z);
    z_pred.fill(0.0);
    for (int i = 0; i < (2 * n_aug_ + 1); ++i) {
        z_pred += weights_(i) * Zsig.col(i);
    }

    // ===== 步骤3：计算测量协方差矩阵 S =====
    MatrixXd S = MatrixXd(n_z, n_z);
    S.fill(0.0);
    for (int i = 0; i < (2 * n_aug_ + 1); ++i) {
        VectorXd z_diff = Zsig.col(i) - z_pred;
        S += weights_(i) * z_diff * z_diff.transpose();
    }

    // ===== 添加测量噪声矩阵 R 到 S =====
    MatrixXd R(n_z, n_z);
    R.fill(0.0);
    // X方向测量噪声方差
    R(0, 0) = std_camx_ * std_camx_;
    // Y方向测量噪声方差
    R(1, 1) = std_camy_ * std_camy_;
    S += R;

    // ===== 步骤4：计算互相关矩阵 Tc =====
    MatrixXd Tc = MatrixXd(n_x_, n_z);
    Tc.fill(0.0);
    for (int i = 0; i < (2 * n_aug_ + 1); ++i) {
        // 状态偏差
        VectorXd x_diff = Xsig_pred_.col(i) - x_;

        // 角度归一化
        x_diff(3) = fmod(x_diff(3), 2.0 * M_PI);
        if (x_diff(3) > M_PI) {
            x_diff(3) -= 2.0 * M_PI;
        } else if (x_diff(3) < -M_PI) {
            x_diff(3) += 2.0 * M_PI;
        } else {
            /* 角度偏差已在合法范围内 */
        }

        // 测量偏差
        VectorXd z_diff = Zsig.col(i) - z_pred;

        // 加权累加
        Tc += weights_(i) * x_diff * z_diff.transpose();
    }

    // ===== 步骤5：计算卡尔曼增益 K =====
    MatrixXd Sinv = S.inverse();
    MatrixXd K = Tc * Sinv;

    // ===== 步骤6：更新状态均值和协方差 =====

    // 提取实际测量值
    VectorXd z_k1(n_z);
    // 测量px
    z_k1 << meas_package.raw_measurements_[0],
            // 测量py
            meas_package.raw_measurements_[1];

    // 测量残差（新息）
    VectorXd z_k1_diff = z_k1 - z_pred;

    // 计算NIS值
    NIS_ = z_k1_diff.transpose() * Sinv * z_k1_diff;

    // 状态更新：x = x_pred + K * (z_meas - z_pred)
    x_ += K * z_k1_diff;

    // 角度归一化
    x_(3) = fmod(x_(3), 2.0 * M_PI);
    if (x_(3) > M_PI) {
        x_(3) -= 2.0 * M_PI;
    } else if (x_(3) < -M_PI) {
        x_(3) += 2.0 * M_PI;
    } else {
        /* 偏航角已在合法范围内 */
    }

    // 协方差更新：P = P_pred - K * S * K^T
    P_ -= K * S * K.transpose();
}
