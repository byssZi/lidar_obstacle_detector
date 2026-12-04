// CUDA 预处理接口（移植自 yolo_pointcloud_detect/preprocess.h）
#ifndef LIDAR_YOLO_PREPROCESS_H
#define LIDAR_YOLO_PREPROCESS_H

#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>

void preprocess(const cv::Mat& srcImg, float* dstDevData, const int dstHeight, const int dstWidth, cudaStream_t stream);
/*
srcImg:     source image for inference
dstDevData: data after preprocess (resize / bgr to rgb / hwc to chw / normalize)
dstHeight:  CNN input height
dstWidth:   CNN input width
*/

#endif  // LIDAR_YOLO_PREPROCESS_H
