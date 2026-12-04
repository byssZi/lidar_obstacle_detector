/**
 * @file        objecttracker.cpp
 * @brief       多目标跟踪器核心实现
 * @details     实现ObjectTracker类的全部成员函数，是多传感器多目标跟踪系统的核心。
 *              主要包含以下功能模块：
 *              - 构造函数：参数验证与范围限制（clamping）
 *              - ProcessMeasurement：每帧检测数据的主处理入口
 *              - AssociateDetectionsToTracks：基于匈牙利算法的数据关联
 *              - CreateNewTracks：为新检测创建跟踪目标
 *              - RemoveDeadTracks：删除长时间未匹配的死亡目标
 *              - TrackLidarUpdate/TrackRadarUpdate/TrackCameraUpdate：三种传感器更新
 *              - CalculateRMSE：跟踪精度评估
 *
 *              系统数据流：
 *              detections → 代价矩阵 → 匈牙利算法匹配 → 传感器更新 → 目标管理 → tracks
 *
 * @author      Cui
 * @date        2026/07/17
 * @version     v1.00
 */
#include "object_tracker/objecttracker.h"

// =========================================================================
// 静态常量成员的外部定义（C++11/14要求在类外定义以获取地址）
// =========================================================================

// 距离阈值常量
constexpr float ObjectTracker::kMinDistanceThreshold;
constexpr float ObjectTracker::kMaxDistanceThreshold;
constexpr float ObjectTracker::kDefaultDistanceThreshold;

// 最大丢失帧数常量
constexpr int ObjectTracker::kMinMaxMissedCount;
constexpr int ObjectTracker::kMaxMaxMissedCount;
constexpr int ObjectTracker::kDefaultMaxMissedCount;

// 最小确认帧数常量
constexpr int ObjectTracker::kMinMinBirthCount;
constexpr int ObjectTracker::kMaxMinBirthCount;
constexpr int ObjectTracker::kDefaultMinBirthCount;

// =========================================================================
// 构造函数 - 参数验证与范围限制
// =========================================================================

/**
 * @brief   带参构造函数：设置跟踪器参数并进行范围验证
 * @param   distance_threshold  关联距离阈值（合法范围：[0.1, 3.0]米）
 * @param   max_missed_count    最大丢失帧数（合法范围：[2, 10]帧）
 * @param   min_birth_count     最小确认帧数（合法范围：[1, 5]帧）
 * @note    当参数超出合法范围时，使用std::max/std::min进行clamping，
 *          并向stderr输出警告信息。参数含义：
 *          - distance_threshold：关联时允许的最大归一化距离
 *          - max_missed_count：目标连续丢失超过此帧数将被删除
 *          - min_birth_count：新目标连续匹配超过此帧数才正式发布
 */
ObjectTracker::ObjectTracker(float distance_threshold,
                             int max_missed_count,
                             int min_birth_count) {

    // ===== 验证 distance_threshold：超出范围时回退为默认值 =====
    // [GJB_8114 R-1-2-4] 修改：添加括号显式说明逻辑表达式优先级顺序
    if ((distance_threshold < kMinDistanceThreshold) || (distance_threshold > kMaxDistanceThreshold)) {
        std::cerr << "ObjectTracker: distance_threshold out of range ["
                  << kMinDistanceThreshold << ", " << kMaxDistanceThreshold
                  << "], using default " << kDefaultDistanceThreshold << "\n";
        distance_threshold_ = kDefaultDistanceThreshold;
    } else {
        distance_threshold_ = distance_threshold;
    }

    // ===== 验证 max_missed_count：超出范围时回退为默认值 =====
    if ((max_missed_count < kMinMaxMissedCount) || (max_missed_count > kMaxMaxMissedCount)) {
        std::cerr << "ObjectTracker: max_missed_count out of range ["
                  << kMinMaxMissedCount << ", " << kMaxMaxMissedCount
                  << "], using default " << kDefaultMaxMissedCount << "\n";
        max_missed_count_ = kDefaultMaxMissedCount;
    } else {
        max_missed_count_ = max_missed_count;
    }

    // ===== 验证 min_birth_count：超出范围时回退为默认值 =====
    if ((min_birth_count < kMinMinBirthCount) || (min_birth_count > kMaxMinBirthCount)) {
        std::cerr << "ObjectTracker: min_birth_count out of range ["
                  << kMinMinBirthCount << ", " << kMaxMinBirthCount
                  << "], using default " << kDefaultMinBirthCount << "\n";
        min_birth_count_ = kDefaultMinBirthCount;
    } else {
        min_birth_count_ = min_birth_count;
    }
}

/** @brief 析构函数 */
ObjectTracker::~ObjectTracker() {}

// =========================================================================
// ProcessMeasurement - 每帧检测的主处理入口
// =========================================================================

/**
 * @brief   处理一帧检测结果（主入口函数）
 * @param   detections  当前帧的所有检测结果
 * @note    完整处理流程（按顺序执行）：
 *          1. 数据关联：将检测与已有跟踪目标匹配（匈牙利算法）
 *          2. 传感器更新：对匹配成功的检测-跟踪对执行UKF/SizeKF更新
 *          3. 检测未匹配的跟踪目标：增加missed_count（可能触发删除）
 *          4. 创建新跟踪目标：为未匹配的检测创建新Track
 *          5. 删除死目标：移除missed_count超过阈值的Track
 */
void ObjectTracker::ProcessMeasurement(const vector<Bndbox>& detections) {

    // ===== 创建跟踪目标池的工作副本 =====
    vector<Track> tracks(tracks_);

    // track_matched[i] = true 表示第i个跟踪目标已与某个检测匹配
    std::vector<bool> track_matched(tracks.size(), false);

    // 当前帧的检测结果列表
    vector<Bndbox> all_detections = detections;

    // ===== 步骤1：数据关联 =====
    // assignments[i] 存储第i个检测匹配到的track索引，-1表示未匹配
    vector<int> assignments(all_detections.size(), -1);
    // 无检测，直接返回
    if (assignments.empty()) { return; }

    AssociateDetectionsToTracks(all_detections, assignments, tracks);

    // 分类统计容器
    // 已匹配的检测
    std::vector<Bndbox> matched_detections;
    // 未匹配的检测
    std::vector<Bndbox> unmatched_detections;
    // 未匹配的跟踪目标
    std::vector<Track> unmatched_tracks;

    // ===== 步骤2：遍历检测结果，对匹配的进行传感器更新 =====
    for (int i = 0; i < static_cast<int>(assignments.size()); ++i) {
        if ((assignments[i] >= 0) && (assignments[i] < track_matched.size())) {
            // ----- 检测i成功匹配到跟踪目标assignments[i] -----
            matched_detections.push_back(all_detections[i]);
            // 标记该track为已匹配
            track_matched[assignments[i]] = true;

            // [GJB_8114 R-1-4-6] 修改：switch添加default分支
            // 根据传感器类型执行对应的更新策略
            switch (all_detections[i].sensor) {
                case Bndbox::LIDAR: {
                    // 激光雷达：可测量位置(x,y,z)和尺寸，速度由UKF估计
                    TrackLidarUpdate(tracks[assignments[i]], all_detections[i]);
                    break;
                }
                case Bndbox::RADAR: {
                    // 毫米波雷达：可测量位置(x,y)和径向速度，UKF融合
                    TrackRadarUpdate(tracks[assignments[i]], all_detections[i]);
                    break;
                }
                case Bndbox::CAMERA: {
                    // 摄像头：可测量位置(x,y)和目标类别，位置由UKF估计
                    TrackCameraUpdate(tracks[assignments[i]], all_detections[i]);
                    break;
                }
                default: {
                    // 未识别的传感器类型，不做更新
                    break;
                }
            }
        } else {
            // ----- 检测i未能匹配到任何跟踪目标 -----
            unmatched_detections.push_back(all_detections[i]);
        }
    }

    // ===== 步骤3：检查哪些跟踪目标未匹配到检测结果 =====
    if (tracks.size() > 0) {
        for (int i = 0; i < static_cast<int>(tracks.size()); ++i) {
            // 发布逻辑：birth_count达到阈值且未发布的，标记为已发布
            if (tracks[i].birth_count >= min_birth_count_) {
                tracks[i].is_pub = true;
                tracks[i].birth_count = 0;
            }

            // 匹配状态处理
            if (!track_matched[i]) {
                // track_matched[i] = false：该跟踪目标未匹配到检测
                unmatched_tracks.push_back(tracks[i]);
                // 丢失计数+1
                tracks[i].missed_count++;
            } else {
                // 该跟踪目标匹配到检测
                // 确认计数+1
                tracks[i].birth_count++;
            }
        }
    }

    // ===== 输出当前帧的统计信息（用于调试和监控）=====
    std::cout << "detections num = " << all_detections.size() << std::endl;
    std::cout << "tracks num = " << tracks.size() << std::endl;
    std::cout << "matched_detections_tracks num = " << matched_detections.size() << std::endl;
    std::cout << "unmatched_detections num = " << unmatched_detections.size() << std::endl;
    std::cout << "unmatched_tracks num = " << unmatched_tracks.size() << std::endl;

    // ===== 步骤4：为未匹配的检测创建新的跟踪目标 =====
    CreateNewTracks(unmatched_detections, tracks);

    // ===== 步骤5：移除长时间未匹配的死亡目标 =====
    RemoveDeadTracks(tracks);

    // ===== 将工作副本写回成员变量 =====
    tracks_.assign(tracks.begin(), tracks.end());
}

// =========================================================================
// AssociateDetectionsToTracks - 数据关联
// =========================================================================

/**
 * @brief   数据关联：将检测结果与已有跟踪目标进行匹配
 * @param   detections  当前帧的检测结果列表（输入）
 * @param   assignments 输出：assignments[det_idx] = track_idx，-1表示未匹配
 * @param   tracks      当前跟踪目标池
 *
 * @note    关联策略：
 *          1. 计算 N×M 代价矩阵（N=tracks, M=detections）
 *          2. 代价 = 中心点归一化距离：(中心距离) / min(包围盒最大维度)
 *             归一化消除了目标尺度差异对距离度量公平性的影响
 *          3. 调用匈牙利算法求解最小代价匹配
 *          4. 仅保留代价低于distance_threshold_的匹配（硬阈值过滤）
 *
 *          当tracks或detections为空时，直接返回（不做关联）。
 */
void ObjectTracker::AssociateDetectionsToTracks(const vector<Bndbox>& detections,
                                                vector<int>& assignments,
                                                vector<Track>& tracks) {
    size_t num_tracks = tracks.size();
    size_t num_detections = detections.size();

    // 边界情况：无track或无detection时无需进行关联
    if ((static_cast<int>(num_tracks) == 0) || (static_cast<int>(num_detections) == 0)) {
        return;
    }

    // ===== 步骤1：计算代价矩阵 =====
    // cost_matrix[i][j] = 第i个track与第j个detection之间的关联代价
    vector<vector<double>> cost_matrix(num_tracks, vector<double>(num_detections, 0.0));

    for (size_t i = 0; i < num_tracks; ++i) {
        for (size_t j = 0; j < num_detections; ++j) {
            // 计算track中心与detection中心之间的3D距离
            const float dx = tracks[i].Box.x - detections[j].x;
            const float dy = tracks[i].Box.y - detections[j].y;
            const float dz = tracks[i].Box.z - detections[j].z;
            // 欧几里德距离
            const float dis = sqrt(dx * dx + dy * dy + dz * dz);

            // 取track和detection的最大包围盒维度（长/宽/高）
            const float a_max_dim = std::max(tracks[i].Box.length,
                                             std::max(tracks[i].Box.width,
                                                      tracks[i].Box.height));
            const float b_max_dim = std::max(detections[j].length,
                                             std::max(detections[j].width,
                                                      detections[j].height));

            // 归一化代价：中心距离 / 最小包围盒维度
            // 此归一化消除了大目标（如卡车）与小目标（如行人）之间的尺度差异影响
            const float ctr_dis = dis / std::min(a_max_dim, b_max_dim);
            cost_matrix[i][j] = ctr_dis;
        }
    }

    // ===== 步骤2：使用匈牙利算法求解最优匹配 =====
    HungarianAlgorithm hungarian;
    // Hungarian输出：assignment[track_idx] = det_idx
    vector<int> assignment;
    double cost = hungarian.Solve(cost_matrix, assignment);

    // ===== 步骤3：应用距离阈值过滤不合理的匹配 =====
    // 将匈牙利算法的输出转换为 assignments[det_idx] = track_idx 格式
    for (int i = 0; i < static_cast<int>(assignment.size()); ++i) {
        // 匹配代价必须小于距离阈值，否则视为无效匹配
        if ((assignment[i] >= 0) && (cost_matrix[i][assignment[i]] < distance_threshold_)) {
            // 反向映射：检测→跟踪
            assignments[assignment[i]] = i;
        }
    }
}

// =========================================================================
// CreateNewTracks - 为新检测创建跟踪目标
// =========================================================================

/**
 * @brief   为所有未匹配的检测结果创建新的跟踪目标
 * @param   unmatched_detections  未匹配的检测结果列表
 * @param   tracks                跟踪目标池（新目标追加到末尾）
 *
 * @note    新Track的初始化流程：
 *          1. 分配唯一ID（通过IDManager）
 *          2. 初始化UKF（首次测量直接设置状态）
 *          3. 初始化SizeKF（首次测量直接设置尺寸）
 *          4. 设置初始生命周期状态：missed_count=0, birth_count=0, is_pub=false
 *          5. 设置传感器关联标志（根据检测的传感器来源）
 *          6. 记录地面真值和估计值用于RMSE评估
 *
 *          三种传感器的初始化方式：
 *          - LIDAR：x_=[x,y,0,0,0]，位置用测量值，速度未知
 *          - RADAR：x_=[rho*cos(phi), rho*sin(phi), v, 0, 0]
 *          - CAMERA：x_=[x,y,0,0,0]，位置用测量值，类别用检测值
 */
void ObjectTracker::CreateNewTracks(const vector<Bndbox>& unmatched_detections,
                                    vector<Track>& tracks) {
    // 无未匹配检测，无需创建新目标
    if (unmatched_detections.empty()) { return; }

    for (const auto& detection : unmatched_detections) {
        Track new_track;

        // ----- 初始化UKF和SizeKF -----
        new_track.ukf = UKF();

        // ----- 分配唯一目标ID -----
        new_track.id = id_manager_.allocateID();

        // ----- 初始化生命周期计数 -----
        // 初始无丢失
        new_track.missed_count = 0;
        // 出生帧计为第1次命中
        new_track.birth_count = 1;

        // ----- 初始化目标状态 -----
        // 使用检测值初始化包围盒
        new_track.Box = detection;
        // 初始不发布（待birth_count确认）
        new_track.is_pub = false;
        // 初始不告警
        new_track.is_warning = false;

        // ----- 初始化尺寸卡尔曼滤波器（后添加功能）-----
        new_track.sizekf.process(detection.length, detection.width, detection.height);

        // ----- 构造测量数据包 -----
        MeasurementPackage meas_package;

        // 获取当前时间戳（微秒级精度）
        auto now = std::chrono::high_resolution_clock::now();
        auto duration = now.time_since_epoch();
        meas_package.timestamp_ =
            std::chrono::duration_cast<std::chrono::microseconds>(duration).count();

        // ----- 根据传感器类型执行初始化 -----
        switch (detection.sensor) {
            case Bndbox::LIDAR: {
                // 激光雷达初始化：设置传感器关联标志
                new_track.lidar_associated = true;
                new_track.radar_associated = false;
                new_track.camera_associated = false;

                // 构造2维激光测量 [x, y]
                meas_package.sensor_type_ = MeasurementPackage::LASER;
                meas_package.raw_measurements_ = VectorXd(2);
                meas_package.raw_measurements_ << detection.x, detection.y;

                // UKF初始化：首次测量用于设置初始状态
                new_track.ukf.ProcessMeasurement(meas_package);
                break;
            }
            case Bndbox::RADAR: {
                // 毫米波雷达初始化
                new_track.lidar_associated = false;
                new_track.radar_associated = true;
                new_track.camera_associated = false;

                // 将笛卡尔坐标转换为极坐标（雷达原始测量格式）
                double rho, phi, rho_dot;
                rho = sqrt(detection.x * detection.x + detection.y * detection.y);
                phi = atan2(detection.y, detection.x);
                // 径向速度：速度在径向方向上的投影
                rho_dot = (detection.x * detection.vx + detection.y * detection.vy) / rho;

                // 构造3维雷达测量 [rho, phi, rho_dot]
                meas_package.sensor_type_ = MeasurementPackage::RADAR;
                meas_package.raw_measurements_ = VectorXd(3);
                meas_package.raw_measurements_ << rho, phi, rho_dot;

                new_track.ukf.ProcessMeasurement(meas_package);
                break;
            }
            case Bndbox::CAMERA: {
                // 摄像头初始化
                new_track.lidar_associated = false;
                new_track.radar_associated = false;
                new_track.camera_associated = true;

                // 构造2维摄像头测量 [x, y]
                meas_package.sensor_type_ = MeasurementPackage::CAMERA;
                meas_package.raw_measurements_ = VectorXd(2);
                meas_package.raw_measurements_ << detection.x, detection.y;

                new_track.ukf.ProcessMeasurement(meas_package);
                break;
            }
            default: {
                // 未知传感器类型，不执行初始化
                break;
            }
        }

        // ----- 记录地面真值（用于RMSE评估）-----
        VectorXd gt_values(4);
        // 地面真值X
        gt_values(0) = detection.x;
        // 地面真值Y
        gt_values(1) = detection.y;
        // 注：gt_values(2)和gt_values(3)未被赋值，保留了VectorXd构造函数分配的未定义值
        new_track.ground_truth.push_back(gt_values);

        // ----- 记录估计值（用于RMSE评估）-----
        VectorXd estimate(4);
        // UKF估计的X位置
        double p_x = new_track.ukf.x_(0);
        // UKF估计的Y位置
        double p_y = new_track.ukf.x_(1);
        estimate(0) = p_x;
        estimate(1) = p_y;
        new_track.estimations.push_back(estimate);

        // ----- 将新Track加入跟踪目标池 -----
        tracks.push_back(new_track);
    }
}

// =========================================================================
// RemoveDeadTracks - 删除死亡目标
// =========================================================================

/**
 * @brief   移除长时间未匹配的死亡目标
 * @param   tracks  跟踪目标池（原地修改，死目标被移除）
 * @note    判定条件：missed_count >= max_missed_count_
 *          删除策略：从后往前删除（保证vector下标安全），同时回收目标ID
 */
void ObjectTracker::RemoveDeadTracks(vector<Track>& tracks) {
    if (tracks.empty()) { return; }

    // 待删除的目标索引列表
    std::vector<int> to_delete;

    // ===== 收集所有需删除的目标索引 =====
    for (int i = 0; i < static_cast<int>(tracks.size()); ++i) {
        if (tracks[i].missed_count >= max_missed_count_) {
            // 回收目标ID（放入回收池，可供新目标复用）
            id_manager_.recycleID(tracks[i].id);
            to_delete.push_back(i);
        }
    }

    // ===== 从后往前删除，保证vector下标安全性 =====
    // 逆向删除确保前面的索引在删除操作中保持不变
    for (int i = (static_cast<int>(to_delete.size()) - 1); i >= 0; --i) {
        int index = to_delete[i];
        tracks.erase(tracks.begin() + index);
    }
}

// =========================================================================
// CalculateRMSE - 均方根误差计算
// =========================================================================

/**
 * @brief   计算RMSE（均方根误差）
 * @param   estimations  估计值序列
 * @param   ground_truth 真实值序列
 * @return  VectorXd     各维度的RMSE值
 * @note    委托给Tools::CalculateRMSE实现，统一使用同一评估标准
 */
VectorXd ObjectTracker::CalculateRMSE(const vector<VectorXd>& estimations,
                                      const vector<VectorXd>& ground_truth) {
    return tools.CalculateRMSE(estimations, ground_truth);
}

// =========================================================================
// TrackLidarUpdate - 激光雷达传感器更新
// =========================================================================

/**
 * @brief   使用激光雷达检测结果更新跟踪目标的状态
 * @param   track      待更新的跟踪目标（引用传递，原地修改）
 * @param   detection  当前帧与该目标匹配的激光雷达检测结果
 *
 * @note    激光雷达更新策略（多传感器融合）：
 *          - UKF位置估计：使用激光测量[x,y]更新UKF状态
 *          - SizeKF尺寸估计：使用检测尺寸[l,w,h]更新尺寸KF
 *          - 位置输出：使用UKF滤波后的位置（运动平滑）
 *          - 尺寸输出：使用SizeKF滤波后的尺寸（尺寸平滑）
 *          - 旋转角：直接使用检测值（UKF不建模旋转）
 *          - 速度：若雷达未关联过 → 使用UKF估计；若雷达关联过 → 保留雷达速度
 *          - 类别：若摄像头未关联过 → 使用检测类别；若摄像头关联过 → 保留摄像头类别
 */
void ObjectTracker::TrackLidarUpdate(Track& track, const Bndbox& detection) {

    // ===== 构造激光雷达测量数据包 =====
    MeasurementPackage meas_package;
    meas_package.sensor_type_ = MeasurementPackage::LASER;
    meas_package.raw_measurements_ = VectorXd(2);
    meas_package.raw_measurements_ << detection.x, detection.y;

    // 获取当前时间戳
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    meas_package.timestamp_ =
        std::chrono::duration_cast<std::chrono::microseconds>(duration).count();

    // ===== UKF运动状态更新 =====
    // 后添加功能
    track.ukf.ProcessMeasurement(meas_package);

    // ===== 重置生命周期状态 =====
    // 匹配成功，重置丢失计数
    track.missed_count = 0;
    // 标记已被激光雷达匹配
    track.lidar_associated = true;

    // ===== 提取UKF估计的运动状态 =====
    // 位置X（滤波后）
    double p_x = track.ukf.x_(0);
    // 位置Y（滤波后）
    double p_y = track.ukf.x_(1);
    // 偏航角（从UKF状态获取）
    double yaw = track.ukf.x_(3);
    // 合速度（从UKF状态获取）
    double v = track.ukf.x_(2);

    // 将UKF估计的速度从极坐标转换为笛卡尔分量
    // X方向速度分量
    double v_x = cos(yaw) * v;
    // Y方向速度分量
    double v_y = sin(yaw) * v;

    // ===== 记录地面真值（用于RMSE计算）=====
    VectorXd gt_values(4);
    gt_values(0) = detection.x;
    gt_values(1) = detection.y;
    track.ground_truth.push_back(gt_values);

    // ===== 记录估计值（用于RMSE计算）=====
    VectorXd estimate(4);
    estimate(0) = p_x;
    estimate(1) = p_y;
    track.estimations.push_back(estimate);

    // ===== 维护评估历史窗口（最多保留10帧）=====
    if (track.estimations.size() > 10) {
        // 移除最旧帧
        track.estimations.erase(track.estimations.begin());
    }
    if (track.ground_truth.size() > 10) {
        // 移除最旧帧
        track.ground_truth.erase(track.ground_truth.begin());
    }

    // ===== 计算RMSE并判断警告状态 =====
    VectorXd RMSE = CalculateRMSE(track.estimations, track.ground_truth);
    if ((RMSE(0) < 1.0) && (RMSE(1) < 1.0)) {
        // RMSE低于1.0米，跟踪正常
        track.is_warning = false;
    } else {
        // RMSE超过1.0米，触发警告
        track.is_warning = true;
    }

    // ===== 更新目标包围盒 =====
    // 位置X：UKF估计（滤波平滑）
    track.Box.x = p_x;
    // 位置Y：UKF估计（滤波平滑）
    track.Box.y = p_y;
    // 位置Z：检测值（无滤波）
    track.Box.z = detection.z;

    // SizeKF尺寸滤波更新（后添加功能）
    track.sizekf.process(detection.length, detection.width, detection.height);
    // 滤波后的尺寸估计
    Eigen::Vector3d size = track.sizekf.x_;
    // 宽度：SizeKF估计
    track.Box.width = size(1);
    // 长度：SizeKF估计
    track.Box.length = size(0);
    // 高度：SizeKF估计
    track.Box.height = size(2);
    // 旋转角：直接使用检测值
    track.Box.rotation = detection.rotation;

    // ===== 多传感器融合：速度和类别的来源选择 =====
    if (!track.radar_associated) {
        // 毫米波雷达从未匹配过此目标 → 使用UKF估计的速度
        track.Box.vx = v_x;
        track.Box.vy = v_y;
    } else if (!track.camera_associated) {
        // 有雷达速度但摄像头从未匹配过 → 使用检测的目标类别
        track.Box.object_type = detection.object_type;
    } else {
        // 已有雷达速度+摄像头类别 → 无需更新（保留最可靠来源）
        /* 无需操作：保持雷达速度和摄像头类别 */
    }

    // 标记当前更新来源为激光雷达
    track.Box.sensor = Bndbox::LIDAR;
}

// =========================================================================
// TrackRadarUpdate - 毫米波雷达传感器更新
// =========================================================================

/**
 * @brief   使用毫米波雷达检测结果更新跟踪目标的状态
 * @param   track      待更新的跟踪目标
 * @param   detection  当前帧与该目标匹配的毫米波雷达检测结果
 *
 * @note    毫米波雷达更新策略：
 *          - UKF运动估计：使用雷达测量[rho, phi, rho_dot]更新UKF（非线性测量模型）
 *          - 速度输出：直接使用雷达检测的速度（雷达速度精度高）
 *          - 位置输出：使用UKF滤波后的位置
 *          - 雷达可精确测量径向速度，因此速度输出优先使用雷达检测值
 */
void ObjectTracker::TrackRadarUpdate(Track& track, const Bndbox& detection) {

    // ===== 构造毫米波雷达测量数据包（笛卡尔→极坐标转换）=====
    MeasurementPackage meas_package;
    meas_package.sensor_type_ = MeasurementPackage::RADAR;
    meas_package.raw_measurements_ = VectorXd(3);

    // 将检测的笛卡尔坐标转换为雷达极坐标测量
    double rho, phi, rho_dot;
    rho = sqrt(detection.x * detection.x + detection.y * detection.y);
    phi = atan2(detection.y, detection.x);
    rho_dot = (detection.x * detection.vx + detection.y * detection.vy) / rho;
    meas_package.raw_measurements_ << rho, phi, rho_dot;

    // 获取当前时间戳
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    meas_package.timestamp_ =
        std::chrono::duration_cast<std::chrono::microseconds>(duration).count();

    // ===== UKF运动状态更新（雷达非线性测量模型）=====
    track.ukf.ProcessMeasurement(meas_package);

    // ===== 重置生命周期状态 =====
    // 匹配成功，重置丢失计数
    track.missed_count = 0;
    // 标记已被毫米波雷达匹配
    track.radar_associated = true;

    // ===== 提取UKF估计的运动状态 =====
    double p_x = track.ukf.x_(0);
    double p_y = track.ukf.x_(1);
    double yaw = track.ukf.x_(3);
    double v = track.ukf.x_(2);
    double v_x = cos(yaw) * v;
    double v_y = sin(yaw) * v;

    // ===== 记录评估数据 =====
    VectorXd gt_values(4);
    gt_values(0) = detection.x;
    gt_values(1) = detection.y;
    track.ground_truth.push_back(gt_values);

    VectorXd estimate(4);
    estimate(0) = p_x;
    estimate(1) = p_y;
    track.estimations.push_back(estimate);

    // ===== 维护评估历史窗口 =====
    if (track.estimations.size() > 10) {
        track.estimations.erase(track.estimations.begin());
    }
    if (track.ground_truth.size() > 10) {
        track.ground_truth.erase(track.ground_truth.begin());
    }

    // ===== 计算RMSE并判断警告状态 =====
    VectorXd RMSE = CalculateRMSE(track.estimations, track.ground_truth);
    if ((RMSE(0) < 1.0) && (RMSE(1) < 1.0)) {
        track.is_warning = false;
    } else {
        track.is_warning = true;
    }

    // ===== 更新目标包围盒 =====
    // 位置X：UKF估计
    track.Box.x = p_x;
    // 位置Y：UKF估计
    track.Box.y = p_y;
    // 速度X：雷达检测值（精度高）
    track.Box.vx = detection.vx;
    // 速度Y：雷达检测值（精度高）
    track.Box.vy = detection.vy;

    // ===== 多传感器融合：位置和类别的来源选择 =====
    if (!track.lidar_associated) {
        // 激光雷达从未匹配过 → 使用检测值更新Z、尺寸和旋转角
        track.Box.z = detection.z;
        track.sizekf.process(detection.length, detection.width, detection.height);
        Eigen::Vector3d size = track.sizekf.x_;
        track.Box.width = size(1);
        track.Box.length = size(0);
        track.Box.height = size(2);
        track.Box.rotation = detection.rotation;
    } else if (!track.camera_associated) {
        // 有激光雷达数据但摄像头从未匹配过 → 使用检测的目标类别
        track.Box.object_type = detection.object_type;
    } else {
        /* 无需操作 */
    }

    // 标记当前更新来源为毫米波雷达
    track.Box.sensor = Bndbox::RADAR;
}

// =========================================================================
// TrackCameraUpdate - 摄像头传感器更新
// =========================================================================

/**
 * @brief   使用摄像头检测结果更新跟踪目标的状态
 * @param   track      待更新的跟踪目标
 * @param   detection  当前帧与该目标匹配的摄像头检测结果
 *
 * @note    摄像头更新策略：
 *          - UKF位置估计：使用摄像头测量[x,y]更新UKF状态
 *          - 类别输出：直接使用摄像头的目标类别检测结果（摄像头分类精度高）
 *          - 位置输出：使用UKF滤波后的位置
 *          - 摄像头无法测量速度，速度来源取决于其他传感器是否已关联
 */
void ObjectTracker::TrackCameraUpdate(Track& track, const Bndbox& detection) {

    // ===== 构造摄像头测量数据包 =====
    MeasurementPackage meas_package;
    meas_package.sensor_type_ = MeasurementPackage::CAMERA;
    meas_package.raw_measurements_ = VectorXd(2);
    meas_package.raw_measurements_ << detection.x, detection.y;

    // 获取当前时间戳
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    meas_package.timestamp_ =
        std::chrono::duration_cast<std::chrono::microseconds>(duration).count();

    // ===== UKF运动状态更新 =====
    track.ukf.ProcessMeasurement(meas_package);

    // ===== 重置生命周期状态 =====
    // 匹配成功，重置丢失计数
    track.missed_count = 0;
    // 标记已被摄像头匹配
    track.camera_associated = true;

    // ===== 提取UKF估计的运动状态 =====
    double p_x = track.ukf.x_(0);
    double p_y = track.ukf.x_(1);
    double yaw = track.ukf.x_(3);
    double v = track.ukf.x_(2);
    double v_x = cos(yaw) * v;
    double v_y = sin(yaw) * v;

    // ===== 记录评估数据 =====
    VectorXd gt_values(4);
    gt_values(0) = detection.x;
    gt_values(1) = detection.y;
    track.ground_truth.push_back(gt_values);

    VectorXd estimate(4);
    estimate(0) = p_x;
    estimate(1) = p_y;
    track.estimations.push_back(estimate);

    // ===== 维护评估历史窗口 =====
    if (track.estimations.size() > 10) {
        track.estimations.erase(track.estimations.begin());
    }
    if (track.ground_truth.size() > 10) {
        track.ground_truth.erase(track.ground_truth.begin());
    }

    // ===== 计算RMSE并判断警告状态 =====
    VectorXd RMSE = CalculateRMSE(track.estimations, track.ground_truth);
    if ((RMSE(0) < 1.0) && (RMSE(1) < 1.0)) {
        track.is_warning = false;
    } else {
        track.is_warning = true;
    }

    // ===== 更新目标包围盒 =====
    // 位置X：UKF估计
    track.Box.x = p_x;
    // 位置Y：UKF估计
    track.Box.y = p_y;
    // 类别：摄像头检测值（精度高）
    track.Box.object_type = detection.object_type;

    // ===== 多传感器融合：Z、尺寸、旋转和速度的来源选择 =====
    if (!track.lidar_associated) {
        // 激光雷达从未匹配过 → 使用检测值更新Z、尺寸和旋转角
        track.Box.z = detection.z;
        track.sizekf.process(detection.length, detection.width, detection.height);
        Eigen::Vector3d size = track.sizekf.x_;
        track.Box.width = size(1);
        track.Box.length = size(0);
        track.Box.height = size(2);
        track.Box.rotation = detection.rotation;
    } else if (!track.radar_associated) {
        // 有激光雷达数据但雷达从未匹配过 → 使用UKF估计的速度
        track.Box.vx = v_x;
        track.Box.vy = v_y;
    } else {
        /* 无需操作：已有雷达速度和激光雷达尺寸 */
    }

    // 标记当前更新来源为摄像头
    track.Box.sensor = Bndbox::CAMERA;
}
