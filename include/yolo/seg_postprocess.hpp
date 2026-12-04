// mask 包含判定（对照 yolo_pointcloud_detect/seg_postprocess.hpp 的 maskContains 完整移植）
// Header-only so the TensorRT projector does not need the Ascend CPU library.
// A present compact mask takes precedence over the legacy full-image mask.
#ifndef LIDAR_YOLO_SEG_POSTPROCESS_HPP
#define LIDAR_YOLO_SEG_POSTPROCESS_HPP

#include "yolo/types.h"

#include <cmath>
#include <cstddef>
#include <limits>

inline bool maskContains(const Detection& detection, int x, int y,
                         int image_width, int image_height) {
    if (image_width <= 0 || image_height <= 0 || x < 0 || y < 0 ||
        x >= image_width || y >= image_height) return false;
    if (!detection.mask_u8.empty()) {
        const cv::Rect& roi = detection.mask_roi;
        if (detection.mask_u8.type() != CV_8UC1 || roi.x < 0 || roi.y < 0 ||
            roi.x >= image_width || roi.y >= image_height ||
            roi.width <= 0 || roi.height <= 0 ||
            roi.width > image_width - roi.x || roi.height > image_height - roi.y ||
            detection.mask_u8.cols != roi.width || detection.mask_u8.rows != roi.height ||
            x < roi.x || y < roi.y || x - roi.x >= roi.width || y - roi.y >= roi.height)
            return false;
        return detection.mask_u8.ptr<unsigned char>(y - roi.y)[x - roi.x] != 0;
    }
    const std::size_t width = static_cast<std::size_t>(image_width);
    const std::size_t height = static_cast<std::size_t>(image_height);
    if (width > std::numeric_limits<std::size_t>::max() / height ||
        detection.maskMatrix.size() != width * height) return false;
    const float value = detection.maskMatrix[static_cast<std::size_t>(y) * width + x];
    return std::isfinite(value) && value > 0.5f;
}


namespace yolo_cpu {

struct Letterbox {
    int image_width, image_height;
    int input_width, input_height;
    int resized_width, resized_height;
    int pad_x, pad_y;
};

// 要求非空 CV_8UC3 BGR 图与 3*input_width*input_height float 缓冲。
// 双线性缩放、整数截断尺寸、padding 128、RGB 通道序（对照参考工程实现）
Letterbox preprocess(const cv::Mat& bgr, float* nchw,
                     int input_width = 640, int input_height = 640);

// 通道优先 FP32 [116,candidates] 与 [32,height,width]（80 类概率 + 32 mask 系数）。
// 类内 NMS；输出为裁剪到原图坐标系的 xyxy；mask 为紧致 mask_u8（maskMatrix 留空）
std::vector<Detection> decode(const float* detection, int attributes, int candidates,
                              const float* proto, int channels, int height, int width,
                              const Letterbox& letterbox, float conf = 0.25f,
                              float iou = 0.45f, int max_detections = 1000);

// 面积自适应奇数核腐蚀紧致 mask；factor 非正/非有限则不腐蚀
void erodeMasks(std::vector<Detection>& detections, float factor);
// 紧致 mask 原位叠加（是否画检测框可选）
void draw(cv::Mat& image, const std::vector<Detection>& detections,
          bool draw_bbox = true);

}  // namespace yolo_cpu

#endif  // LIDAR_YOLO_SEG_POSTPROCESS_HPP
