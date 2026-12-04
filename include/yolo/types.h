// 检测结果结构（对照 yolo_pointcloud_detect/types.h 完整移植：
// 含分割 mask 系数/全图 maskMatrix/紧致 mask_u8，供 mask 级融合使用）
#ifndef LIDAR_YOLO_TYPES_H
#define LIDAR_YOLO_TYPES_H

#include <vector>
#include <opencv2/core.hpp>

struct Detection
{
    // x1, y1, x2, y2
    float bbox[4]{};
    float conf = 0.0f;
    int classId = -1;
    float mask[32]{};  // mask coefficient
    std::vector<float> maskMatrix;  // 2D mask after mask coefficient multiply proto, and scale to original image
    cv::Rect mask_roi;  // Original-image coordinates of the compact mask.
    cv::Mat mask_u8;  // CV_8UC1, 0 or 255; exactly mask_roi.size().
};

#endif  // LIDAR_YOLO_TYPES_H
