#pragma once

#include <string>
#include <vector>
#include <Eigen/Geometry>
#include <geometry_msgs/Point32.h>
struct Box
{
 public:
    int id;
    Eigen::Vector3f position;
    Eigen::Vector3f dimension;
    Eigen::Quaternionf quaternion;
    Eigen::Vector3f velocity = Eigen::Vector3f::Zero();  // UKF 估计的目标速度（传感器系；未确认航迹为 0）
    std::string label = "unknown";  // 类别名（图像融合赋予；未融合时 unknown）
    float score = 1.0f;             // 置信度（YOLO conf；未融合时 1.0）
    
    // 添加字段用于存储凸包点
    std::vector<geometry_msgs::Point32> convex_hull;

    // 默认构造函数
    Box();

    // 带位置和尺寸的构造函数，默认四元数为单位四元数
    Box(int id, Eigen::Vector3f position, Eigen::Vector3f dimension);

    // 带四元数的完整构造函数
    Box(int id, Eigen::Vector3f position, Eigen::Vector3f dimension, Eigen::Quaternionf quaternion);

    // 新的构造函数，带凸包信息
    Box(int id, Eigen::Vector3f position, Eigen::Vector3f dimension, Eigen::Quaternionf quaternion,
        const std::vector<geometry_msgs::Point32>& convex_hull);
};
