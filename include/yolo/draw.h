// mask 图像叠加接口（对照 yolo_pointcloud_detect/draw.h 移植）
#ifndef LIDAR_YOLO_DRAW_H
#define LIDAR_YOLO_DRAW_H

#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <vector>

// 在 img 上以 50% 随机色叠加 mask（mask>0.5 的像素）
void draw_mask(cv::Mat& img, const std::vector<float>& mask);

#endif  // LIDAR_YOLO_DRAW_H
