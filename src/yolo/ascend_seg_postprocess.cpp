#include "yolo/seg_postprocess.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <stdexcept>

namespace yolo_cpu {
namespace {

constexpr int kClasses = 80;
constexpr int kMaskChannels = 32;
constexpr int kAttributes = 4 + kClasses + kMaskChannels;

void validateLetterbox(const Letterbox& box) {
    if (box.image_width <= 0 || box.image_height <= 0 ||
        box.input_width <= 0 || box.input_height <= 0 ||
        box.resized_width <= 0 || box.resized_height <= 0 ||
        box.resized_width > box.input_width || box.resized_height > box.input_height ||
        box.pad_x != (box.input_width - box.resized_width) / 2 ||
        box.pad_y != (box.input_height - box.resized_height) / 2)
        throw std::invalid_argument("Invalid letterbox dimensions or padding");
}

double clamp(double value, double upper) {
    return std::max(0.0, std::min(value, upper));
}

struct Candidate {
    int index;
    int label;
    float confidence;
    std::array<double, 4> network_box;
    std::array<double, 4> image_box;
    std::array<float, kMaskChannels> coefficients;
};

double boxIou(const Candidate& a, const Candidate& b) {
    const auto& aa = a.network_box;
    const auto& bb = b.network_box;
    const double width = std::max(0.0, std::min(aa[2], bb[2]) - std::max(aa[0], bb[0]));
    const double height = std::max(0.0, std::min(aa[3], bb[3]) - std::max(aa[1], bb[1]));
    const double intersection = width * height;
    if (intersection == 0.0) return 0.0;
    const double area_a = (aa[2] - aa[0]) * (aa[3] - aa[1]);
    const double area_b = (bb[2] - bb[0]) * (bb[3] - bb[1]);
    return intersection / (area_a + area_b - intersection);
}

struct Sample {
    int first;
    int second;
    float fraction;
};

Sample sampleCoordinate(int pixel, int image_size, int resized_size,
                        int padding, int input_size, int proto_size) {
    // Compose the two resize transforms using pixel centers, retaining the
    // actual integer letterbox padding instead of rounding a prototype crop.
    const double network_center = (pixel + 0.5) * resized_size / image_size + padding;
    const double coordinate = clamp(network_center * proto_size / input_size - 0.5,
                                    proto_size - 1.0);
    const int first = static_cast<int>(std::floor(coordinate));
    return {first, std::min(first + 1, proto_size - 1),
            static_cast<float>(coordinate - first)};
}

cv::Rect imageRoi(const std::array<double, 4>& box) {
    const int left = static_cast<int>(std::floor(box[0]));
    const int top = static_cast<int>(std::floor(box[1]));
    const int right = static_cast<int>(std::ceil(box[2]));
    const int bottom = static_cast<int>(std::ceil(box[3]));
    return cv::Rect(left, top, right - left, bottom - top);
}

bool validCompactMask(const Detection& detection) {
    return !detection.mask_u8.empty() && detection.mask_u8.type() == CV_8UC1 &&
           detection.mask_u8.dims == 2 && detection.mask_roi.width > 0 &&
           detection.mask_roi.height > 0 &&
           detection.mask_u8.cols == detection.mask_roi.width &&
           detection.mask_u8.rows == detection.mask_roi.height;
}

cv::Scalar classColor(int label) {
    static const cv::Scalar palette[] = {
        {70, 150, 235}, {80, 190, 90}, {225, 140, 65},
        {170, 100, 215}, {65, 200, 220}, {200, 180, 70}
    };
    const int index = (label % 6 + 6) % 6;
    return palette[index];
}

}  // namespace

Letterbox preprocess(const cv::Mat& bgr, float* nchw,
                     int input_width, int input_height) {
    if (bgr.empty() || bgr.dims != 2 || bgr.type() != CV_8UC3 || nchw == nullptr ||
        input_width <= 0 || input_height <= 0 || input_width > INT_MAX / input_height / 3)
        throw std::invalid_argument("Preprocessing requires a BGR uint8 image and valid NCHW buffer dimensions");

    Letterbox box{bgr.cols, bgr.rows, input_width, input_height, 0, 0, 0, 0};
    // Integer products preserve exact ratios while performing the intended
    // truncation; floating division can turn a square 640x640 resize into 639x640.
    const std::int64_t scaled_height = static_cast<std::int64_t>(input_width) * bgr.rows;
    const std::int64_t scaled_width = static_cast<std::int64_t>(input_height) * bgr.cols;
    if (scaled_height < scaled_width) {
        box.resized_width = input_width;
        box.resized_height = static_cast<int>(scaled_height / bgr.cols);
    } else {
        box.resized_width = static_cast<int>(scaled_width / bgr.rows);
        box.resized_height = input_height;
    }
    box.pad_x = (input_width - box.resized_width) / 2;
    box.pad_y = (input_height - box.resized_height) / 2;
    validateLetterbox(box);

    cv::Mat resized;
    if (bgr.cols == box.resized_width && bgr.rows == box.resized_height) resized = bgr;
    else cv::resize(bgr, resized, cv::Size(box.resized_width, box.resized_height),
                    0.0, 0.0, cv::INTER_LINEAR);

    const std::size_t plane = static_cast<std::size_t>(input_width) * input_height;
    std::fill(nchw, nchw + plane * 3, 128.0f / 255.0f);
    constexpr float normalization = 1.0f / 255.0f;
    for (int y = 0; y < resized.rows; ++y) {
        const cv::Vec3b* pixels = resized.ptr<cv::Vec3b>(y);
        const std::size_t offset = static_cast<std::size_t>(y + box.pad_y) * input_width + box.pad_x;
        for (int x = 0; x < resized.cols; ++x) {
            nchw[offset + x] = pixels[x][2] * normalization;
            nchw[plane + offset + x] = pixels[x][1] * normalization;
            nchw[2 * plane + offset + x] = pixels[x][0] * normalization;
        }
    }
    return box;
}

std::vector<Detection> decode(const float* detection, int attributes, int candidates,
                              const float* proto, int channels, int height, int width,
                              const Letterbox& box, float conf, float iou,
                              int max_detections) {
    validateLetterbox(box);
    if (attributes != kAttributes || channels != kMaskChannels || candidates < 0 ||
        candidates > INT_MAX / kAttributes || height <= 0 || width <= 0 ||
        height > INT_MAX / width / kMaskChannels)
        throw std::invalid_argument("Expected channel-first 116xN detections and 32xHxW prototypes");
    if (!std::isfinite(conf) || conf < 0.0f || conf > 1.0f ||
        !std::isfinite(iou) || iou < 0.0f || iou > 1.0f || max_detections < 0)
        throw std::invalid_argument("Invalid confidence, IoU, or detection limit");
    if (candidates == 0 || max_detections == 0) return {};
    if (detection == nullptr || proto == nullptr)
        throw std::invalid_argument("Detection and prototype buffers must not be null");

    std::vector<Candidate> proposals;
    proposals.reserve(static_cast<std::size_t>(candidates));
    for (int index = 0; index < candidates; ++index) {
        Candidate candidate{};
        candidate.index = index;
        bool valid = true;
        for (int label = 0; label < kClasses; ++label) {
            const float score = detection[(4 + label) * candidates + index];
            if (!std::isfinite(score) || score < 0.0f || score > 1.0f) {
                valid = false;
                break;
            }
            if (score > candidate.confidence) {
                candidate.confidence = score;
                candidate.label = label;
            }
        }
        if (!valid || candidate.confidence < conf) continue;
        const float cx = detection[index];
        const float cy = detection[candidates + index];
        const float bw = detection[2 * candidates + index];
        const float bh = detection[3 * candidates + index];
        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(bw) ||
            !std::isfinite(bh) || bw <= 0.0f || bh <= 0.0f) continue;

        candidate.network_box = {{cx - 0.5 * bw, cy - 0.5 * bh,
                                   cx + 0.5 * bw, cy + 0.5 * bh}};
        candidate.image_box = {{
            clamp((candidate.network_box[0] - box.pad_x) * box.image_width / box.resized_width, box.image_width),
            clamp((candidate.network_box[1] - box.pad_y) * box.image_height / box.resized_height, box.image_height),
            clamp((candidate.network_box[2] - box.pad_x) * box.image_width / box.resized_width, box.image_width),
            clamp((candidate.network_box[3] - box.pad_y) * box.image_height / box.resized_height, box.image_height)
        }};
        if (candidate.image_box[0] >= candidate.image_box[2] ||
            candidate.image_box[1] >= candidate.image_box[3]) continue;
        for (int channel = 0; channel < kMaskChannels; ++channel) {
            const float value = detection[(4 + kClasses + channel) * candidates + index];
            if (!std::isfinite(value)) { valid = false; break; }
            candidate.coefficients[channel] = value;
        }
        if (valid) proposals.push_back(candidate);
    }

    std::sort(proposals.begin(), proposals.end(), [](const Candidate& a, const Candidate& b) {
        if (a.confidence != b.confidence) return a.confidence > b.confidence;
        return a.index < b.index;
    });
    std::vector<std::size_t> kept;
    kept.reserve(std::min(proposals.size(), static_cast<std::size_t>(max_detections)));
    for (std::size_t i = 0; i < proposals.size(); ++i) {
        bool suppressed = false;
        for (std::size_t previous : kept) {
            if (proposals[i].label == proposals[previous].label &&
                boxIou(proposals[i], proposals[previous]) > iou) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            kept.push_back(i);
            if (kept.size() == static_cast<std::size_t>(max_detections)) break;
        }
    }
    if (kept.empty()) return {};

    const int plane = height * width;
    for (int i = 0; i < kMaskChannels * plane; ++i) {
        if (!std::isfinite(proto[i]))
            throw std::invalid_argument("Prototype tensor contains a nonfinite value");
    }
    const cv::Mat prototypes(kMaskChannels, plane, CV_32FC1, const_cast<float*>(proto));
    cv::Mat probabilities(1, plane, CV_32FC1); // Reused; never an original-image float mask.
    std::vector<Detection> result;
    result.reserve(kept.size());
    for (std::size_t index : kept) {
        const Candidate& candidate = proposals[index];
        Detection output{};
        output.conf = candidate.confidence;
        output.classId = candidate.label;
        for (int i = 0; i < 4; ++i) output.bbox[i] = static_cast<float>(candidate.image_box[i]);
        std::copy(candidate.coefficients.begin(), candidate.coefficients.end(), output.mask);
        const cv::Mat coefficients(1, kMaskChannels, CV_32FC1, output.mask);
        cv::gemm(coefficients, prototypes, 1.0, cv::noArray(), 0.0, probabilities);

        const auto& network = candidate.network_box;
        const double left = network[0] * width / box.input_width;
        const double top = network[1] * height / box.input_height;
        const double right = network[2] * width / box.input_width;
        const double bottom = network[3] * height / box.input_height;
        float* values = probabilities.ptr<float>();
        for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
            float& value = values[y * width + x];
            if (!std::isfinite(value))
                throw std::invalid_argument("Mask coefficient/prototype multiplication overflowed");
            if (x < left || x >= right || y < top || y >= bottom) value = 0.0f;
            else if (value >= 0.0f) value = 1.0f / (1.0f + std::exp(-value));
            else {
                const float exponential = std::exp(value);
                value = exponential / (1.0f + exponential);
            }
        }

        output.mask_roi = imageRoi(candidate.image_box);
        output.mask_u8.create(output.mask_roi.height, output.mask_roi.width, CV_8UC1);
        std::vector<Sample> samples(static_cast<std::size_t>(output.mask_roi.width));
        for (int x = 0; x < output.mask_roi.width; ++x)
            samples[x] = sampleCoordinate(x + output.mask_roi.x, box.image_width,
                box.resized_width, box.pad_x, box.input_width, width);
        for (int y = 0; y < output.mask_roi.height; ++y) {
            const Sample sy = sampleCoordinate(y + output.mask_roi.y, box.image_height,
                box.resized_height, box.pad_y, box.input_height, height);
            const float* first_row = values + sy.first * width;
            const float* second_row = values + sy.second * width;
            unsigned char* mask = output.mask_u8.ptr<unsigned char>(y);
            for (int x = 0; x < output.mask_roi.width; ++x) {
                const Sample& sx = samples[x];
                const float upper = first_row[sx.first] * (1.0f - sx.fraction) + first_row[sx.second] * sx.fraction;
                const float lower = second_row[sx.first] * (1.0f - sx.fraction) + second_row[sx.second] * sx.fraction;
                const float probability = upper * (1.0f - sy.fraction) + lower * sy.fraction;
                mask[x] = probability > 0.5f ? 255 : 0;
            }
        }
        result.push_back(std::move(output));
    }
    return result;
}

void erodeMasks(std::vector<Detection>& detections, float factor) {
    if (!std::isfinite(factor) || factor <= 0.0f) return;
    for (Detection& detection : detections) {
        if (!validCompactMask(detection)) continue;
        const int area = cv::countNonZero(detection.mask_u8);
        if (area < 10) continue;
        const double estimate = std::sqrt(static_cast<double>(area)) / factor;
        int kernel_size = static_cast<int>(std::max(3.0, std::min(30.0, estimate)));
        if (kernel_size % 2 == 0) ++kernel_size;
        const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(kernel_size, kernel_size));
        cv::Mat eroded;
        cv::erode(detection.mask_u8, eroded, kernel, cv::Point(-1, -1), 1,
                  cv::BORDER_CONSTANT | cv::BORDER_ISOLATED, cv::Scalar(0));
        detection.mask_u8 = eroded;
    }
}

void draw(cv::Mat& image, const std::vector<Detection>& detections, bool draw_bbox) {
    if (image.empty()) return;
    if (image.dims != 2 || image.type() != CV_8UC3)
        throw std::invalid_argument("Drawing requires a BGR uint8 image");
    for (const Detection& detection : detections) {
        const cv::Scalar color = classColor(detection.classId);
        if (validCompactMask(detection)) {
            const cv::Rect& roi = detection.mask_roi;
            const std::int64_t left = std::max<std::int64_t>(0, roi.x);
            const std::int64_t top = std::max<std::int64_t>(0, roi.y);
            const std::int64_t right = std::min<std::int64_t>(image.cols, static_cast<std::int64_t>(roi.x) + roi.width);
            const std::int64_t bottom = std::min<std::int64_t>(image.rows, static_cast<std::int64_t>(roi.y) + roi.height);
            for (std::int64_t y = top; y < bottom; ++y) {
                cv::Vec3b* pixels = image.ptr<cv::Vec3b>(static_cast<int>(y));
                const unsigned char* mask = detection.mask_u8.ptr<unsigned char>(static_cast<int>(y - roi.y));
                for (std::int64_t x = left; x < right; ++x) if (mask[x - roi.x]) {
                    for (int c = 0; c < 3; ++c)
                        pixels[x][c] = cv::saturate_cast<unsigned char>(0.65 * pixels[x][c] + 0.35 * color[c]);
                }
            }
        }
        if (!draw_bbox || !std::isfinite(detection.conf)) continue;
        bool finite = true;
        for (float value : detection.bbox) if (!std::isfinite(value)) finite = false;
        if (!finite) continue;
        const std::array<double, 4> coordinates{{
            clamp(detection.bbox[0], image.cols), clamp(detection.bbox[1], image.rows),
            clamp(detection.bbox[2], image.cols), clamp(detection.bbox[3], image.rows)}};
        if (coordinates[0] >= coordinates[2] || coordinates[1] >= coordinates[3]) continue;
        const cv::Rect roi = imageRoi(coordinates);
        cv::rectangle(image, roi, color, 1, cv::LINE_8);
        if (image.cols >= 60 && image.rows >= 20) {
            const std::string label = cv::format("%d %.2f", detection.classId, detection.conf);
            int baseline = 0;
            const cv::Size size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.45, 1, &baseline);
            const int x = std::max(0, std::min(roi.x, image.cols - size.width));
            const int y = std::min(image.rows - 1, std::max(size.height, roi.y - 3));
            cv::putText(image, label, cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv::LINE_AA);
        }
    }
}

}  // namespace yolo_cpu
