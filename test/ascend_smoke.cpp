#include "yolo/infer.h"
#include <iostream>
#include <cstdlib>

int main(int argc,char** argv) {
    if (argc<3) { std::cerr << "Usage: ascend_smoke MODEL.om IMAGE [repeats=10] [tensor_dump_prefix]\n"; return 2; }
    try {
        cv::setNumThreads(1);
        auto image=cv::imread(argv[2]);
        if (image.empty()) throw std::runtime_error("Cannot read test image");
        YoloDetector detector(argv[1],"");
        const int repeats=argc>3?std::stoi(argv[3]):10;
        for (int i=0;i<repeats;++i) {
            auto detections=detector.inference(image);
            const auto& t=detector.timings();
            std::cout << "{\"iteration\":" << i << ",\"detections\":" << detections.size()
                      << ",\"preprocess_ms\":" << t.preprocess_ms << ",\"h2d_ms\":" << t.h2d_ms
                      << ",\"npu_ms\":" << t.npu_ms << ",\"d2h_ms\":" << t.d2h_ms
                      << ",\"postprocess_ms\":" << t.postprocess_ms << "}" << std::endl;
            if (i==repeats-1 && argc>4) {
                detector.dumpLastTensors(argv[4]);
                for (const auto& d:detections)
                    std::cout << "detection " << d.classId << " " << d.conf << " "
                              << d.bbox[0] << " " << d.bbox[1] << " " << d.bbox[2] << " " << d.bbox[3] << std::endl;
                YoloDetector::draw_image(image,detections);
                cv::imwrite(std::string(argv[4])+"_overlay.jpg",image);
            }
        }
    } catch (const std::exception& e) { std::cerr << e.what() << std::endl; return 1; }
    return 0;
}
