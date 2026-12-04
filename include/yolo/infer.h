// YOLO11-seg 检测器双后端（对照 yolo_pointcloud_detect/infer.h 完整移植）：
//   YOLO_USE_ASCEND → 昇腾 ACL（310P，om 模型，CPU letterbox + NPU 执行 + CPU decode）
//   默认           → TensorRT（含 process_mask 全图 maskMatrix 生成）
// 两分支接口同形：YoloDetector(model_path, aux_path) + inference(Mat) → vector<Detection>
#ifndef LIDAR_YOLO_INFER_H
#define LIDAR_YOLO_INFER_H

#include <opencv2/opencv.hpp>
#include <memory>
#include "types.h"
#include "config.h"

struct InferenceTimings {
    double preprocess_ms=0, h2d_ms=0, npu_ms=0, d2h_ms=0, postprocess_ms=0;
};

#ifdef YOLO_USE_ASCEND

class YoloDetector {
public:
    YoloDetector(const std::string& omFile, const std::string& unusedOnnxFile);
    ~YoloDetector();
    std::vector<Detection> inference(cv::Mat& img);
    static void draw_image(cv::Mat& img, std::vector<Detection>& result, bool drawBbox=true);
    const InferenceTimings& timings() const { return timings_; }
    void dumpLastTensors(const std::string& prefix) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    InferenceTimings timings_;
};

#else

#include "public.h"

using namespace nvinfer1;

class YoloDetector
{
public:
    YoloDetector(const std::string& trtFile, const std::string& onnxFile);
    ~YoloDetector();
    std::vector<Detection> inference(cv::Mat& img);
    static void draw_image(cv::Mat& img, const std::vector<Detection>& inferResult, bool drawBbox=true);
    const InferenceTimings& timings() const { return timings_; }

private:
    void get_engine();
    #if NV_TENSORRT_MAJOR >= 10
        static void process_mask(
            float* protoDevice, nvinfer1::Dims protoOutDims, std::vector<Detection>& vDetections,
            int kInputH, int kInputW, cv::Mat& img, cudaStream_t stream
        );
    #else
        static void process_mask(
            float* protoDevice, Dims32 protoOutDims, std::vector<Detection>& vDetections,
            int kInputH, int kInputW, cv::Mat& img, cudaStream_t stream
        );
    #endif

private:
    InferenceTimings timings_;
    Logger              gLogger;
    std::string         trtFile_;
    std::string         onnxFile_;
    std::vector<void*>  bindings_;

    ICudaEngine *       engine = nullptr;
    IRuntime *          runtime = nullptr;
    IExecutionContext * context = nullptr;

    cudaStream_t        stream;

    float *             outputData;
    std::vector<void *> vBufferD;
    float *             transposeDevide;
    float *             decodeDevice;

    int                 OUTPUT_CANDIDATES;  // 8400
    #if NV_TENSORRT_MAJOR >= 10
        nvinfer1::Dims      protoOutDims;  // proto shape [1 32 160 160]
    #else
        Dims32              protoOutDims;  // proto shape [1 32 160 160]
    #endif
};

#endif  // YOLO_USE_ASCEND

#endif  // LIDAR_YOLO_INFER_H
