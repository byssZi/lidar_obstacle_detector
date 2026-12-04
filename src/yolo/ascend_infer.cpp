#include "yolo/infer.h"
#include "yolo/seg_postprocess.hpp"
#include <acl/acl.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <cstdlib>
#include <array>

namespace {
using Clock = std::chrono::steady_clock;
double milliseconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
void check(aclError result, const char* operation) {
    if (result != ACL_SUCCESS) {
        const char* detail = aclGetRecentErrMsg();
        throw std::runtime_error(std::string(operation)+" failed ("+std::to_string(result)+")"+
                                 (detail ? std::string(": ")+detail : ""));
    }
}
void dump(const std::string& file, const void* data, size_t bytes) {
    std::ofstream stream(file,std::ios::binary);
    stream.write(static_cast<const char*>(data),bytes);
    if (!stream) throw std::runtime_error("Cannot write tensor dump: "+file);
}
}

struct YoloDetector::Impl {
    struct Buffer { void* device=nullptr; void* host=nullptr; size_t bytes=0; aclDataBuffer* data=nullptr; };
    bool initialized=false, device_set=false, model_loaded=false, executed=false;
    int device_id=0;
    aclrtContext context=nullptr;
    uint32_t model_id=0;
    aclmdlDesc* description=nullptr;
    aclmdlDataset* inputs=nullptr;
    aclmdlDataset* outputs=nullptr;
    Buffer input;
    std::array<Buffer,2> output;
    size_t detection_index=0, prototype_index=1;

    void allocate(Buffer& buffer, size_t bytes, aclmdlDataset* dataset) {
        buffer.bytes=bytes;
        check(aclrtMalloc(&buffer.device,bytes,ACL_MEM_MALLOC_NORMAL_ONLY),"aclrtMalloc");
        check(aclrtMallocHost(&buffer.host,bytes),"aclrtMallocHost");
        buffer.data=aclCreateDataBuffer(buffer.device,bytes);
        if (!buffer.data) throw std::runtime_error("aclCreateDataBuffer returned null");
        check(aclmdlAddDatasetBuffer(dataset,buffer.data),"aclmdlAddDatasetBuffer");
    }

    void load(const std::string& path) {
        std::ifstream model(path,std::ios::binary);
        if (!model.good()) throw std::runtime_error("OM model is not readable: "+path);
        if (const char* env=std::getenv("ASCEND_DEVICE_ID")) {
            char* end=nullptr;
            long value=std::strtol(env,&end,10);
            if (end==env || *end || value<0 || value>255) throw std::invalid_argument("Invalid ASCEND_DEVICE_ID");
            device_id=static_cast<int>(value);
        }
        check(aclInit(nullptr),"aclInit"); initialized=true;
        check(aclrtSetDevice(device_id),"aclrtSetDevice"); device_set=true;
        check(aclrtCreateContext(&context,device_id),"aclrtCreateContext");
        aclrtRunMode mode;
        check(aclrtGetRunMode(&mode),"aclrtGetRunMode");
        if (mode!=ACL_HOST) throw std::runtime_error("This backend expects host-side Ascend PCIe execution");
        check(aclmdlLoadFromFile(path.c_str(),&model_id),"aclmdlLoadFromFile"); model_loaded=true;
        description=aclmdlCreateDesc();
        if (!description) throw std::runtime_error("aclmdlCreateDesc returned null");
        check(aclmdlGetDesc(description,model_id),"aclmdlGetDesc");
        if (aclmdlGetNumInputs(description)!=1 || aclmdlGetNumOutputs(description)!=2)
            throw std::runtime_error("Expected one YOLO input and two segmentation outputs");
        aclmdlIODims dims{};
        check(aclmdlGetInputDims(description,0,&dims),"aclmdlGetInputDims");
        const size_t input_bytes=3*kInputH*kInputW*sizeof(float);
        if (dims.dimCount!=4 || dims.dims[0]!=1 || dims.dims[1]!=3 || dims.dims[2]!=kInputH || dims.dims[3]!=kInputW ||
            aclmdlGetInputDataType(description,0)!=ACL_FLOAT || aclmdlGetInputSizeByIndex(description,0)!=input_bytes)
            throw std::runtime_error("Expected FP32 NCHW input [1,3,640,640]");
        inputs=aclmdlCreateDataset(); outputs=aclmdlCreateDataset();
        if (!inputs || !outputs) throw std::runtime_error("aclmdlCreateDataset returned null");
        allocate(input,input_bytes,inputs);
        bool found_detection=false, found_prototype=false;
        for (size_t i=0;i<output.size();++i) {
            check(aclmdlGetOutputDims(description,i,&dims),"aclmdlGetOutputDims");
            size_t count=1;
            for (size_t d=0;d<dims.dimCount;++d) {
                if (dims.dims[d]<=0) throw std::runtime_error("Dynamic/invalid output dimensions are unsupported");
                count*=static_cast<size_t>(dims.dims[d]);
            }
            if (aclmdlGetOutputDataType(description,i)!=ACL_FLOAT || aclmdlGetOutputSizeByIndex(description,i)!=count*sizeof(float))
                throw std::runtime_error("Expected contiguous FP32 OM outputs; convert with --output_type=FP32");
            if (dims.dimCount==3 && dims.dims[0]==1 && dims.dims[1]==116 && dims.dims[2]==8400) {
                detection_index=i; found_detection=true;
            } else if (dims.dimCount==4 && dims.dims[0]==1 && dims.dims[1]==32 && dims.dims[2]==160 && dims.dims[3]==160) {
                prototype_index=i; found_prototype=true;
            } else throw std::runtime_error("Unsupported YOLO output shape");
            allocate(output[i],count*sizeof(float),outputs);
            std::cout << "Ascend output " << i << " " << aclmdlGetOutputNameByIndex(description,i) << ":";
            for (size_t d=0;d<dims.dimCount;++d) std::cout << " " << dims.dims[d];
            std::cout << std::endl;
        }
        if (!found_detection || !found_prototype) throw std::runtime_error("Missing detection/prototype output");
        std::cout << "Ascend 310P OM loaded; device=" << device_id << ", persistent input/output buffers ready" << std::endl;
    }

    static void release(Buffer& b) {
        if (b.data) aclDestroyDataBuffer(b.data);
        if (b.device) aclrtFree(b.device);
        if (b.host) aclrtFreeHost(b.host);
    }
    ~Impl() {
        if (context) aclrtSetCurrentContext(context);
        release(input);
        for (auto& b:output) release(b);
        if (inputs) aclmdlDestroyDataset(inputs);
        if (outputs) aclmdlDestroyDataset(outputs);
        if (description) aclmdlDestroyDesc(description);
        if (model_loaded) aclmdlUnload(model_id);
        if (context) aclrtDestroyContext(context);
        if (device_set) aclrtResetDevice(device_id);
        if (initialized) aclFinalize();
    }
};

YoloDetector::YoloDetector(const std::string& model, const std::string&) : impl_(new Impl) { impl_->load(model); }
YoloDetector::~YoloDetector() = default;

std::vector<Detection> YoloDetector::inference(cv::Mat& image) {
    if (image.empty()) return {};
    // ROS processing can run on a dedicated worker. ACL context binding is thread-local.
    check(aclrtSetCurrentContext(impl_->context),"aclrtSetCurrentContext");
    auto t0=Clock::now();
    auto letterbox=yolo_cpu::preprocess(image,static_cast<float*>(impl_->input.host),kInputW,kInputH);
    auto t1=Clock::now();
    check(aclrtMemcpy(impl_->input.device,impl_->input.bytes,impl_->input.host,impl_->input.bytes,ACL_MEMCPY_HOST_TO_DEVICE),"input H2D");
    auto t2=Clock::now();
    check(aclmdlExecute(impl_->model_id,impl_->inputs,impl_->outputs),"aclmdlExecute");
    auto t3=Clock::now();
    for (auto& b:impl_->output) check(aclrtMemcpy(b.host,b.bytes,b.device,b.bytes,ACL_MEMCPY_DEVICE_TO_HOST),"output D2H");
    auto t4=Clock::now();
    auto result=yolo_cpu::decode(static_cast<float*>(impl_->output[impl_->detection_index].host),116,8400,
                                static_cast<float*>(impl_->output[impl_->prototype_index].host),32,160,160,letterbox);
    auto t5=Clock::now();
    timings_={milliseconds(t0,t1),milliseconds(t1,t2),milliseconds(t2,t3),milliseconds(t3,t4),milliseconds(t4,t5)};
    impl_->executed=true;
    return result;
}

void YoloDetector::draw_image(cv::Mat& image, std::vector<Detection>& result, bool boxes) { yolo_cpu::draw(image,result,boxes); }

void YoloDetector::dumpLastTensors(const std::string& prefix) const {
    if (!impl_->executed) throw std::runtime_error("No inference output to dump");
    dump(prefix+"_input.bin",impl_->input.host,impl_->input.bytes);
    const auto& detection=impl_->output[impl_->detection_index];
    const auto& prototype=impl_->output[impl_->prototype_index];
    dump(prefix+"_output0.bin",detection.host,detection.bytes);
    dump(prefix+"_output1.bin",prototype.host,prototype.bytes);
}
