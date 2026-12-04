#pragma once

// 共用参数读取：yaml 里同一功能的参数只写一次，由多种算法共用（见 cfg/*.yaml）。
// 写法有两种——
//   标量： max_range: 80.0                                → 所有算法取同一个值
//   分项： max_range: {default: 60.0, tgs_aos: 100.0}     → 写到的算法取各自的值，其余算法取 default
// algo 为分项字典里的键名；写成字典却既没写该键也没写 default 时回退 default_value 并告警

#include <string>

#include <ros/node_handle.h>
#include <xmlrpcpp/XmlRpcValue.h>

namespace lidar_obstacle_detector
{
namespace params
{

double asNumber(const XmlRpc::XmlRpcValue& v, const std::string& name);

template <typename T>
T scalar(const XmlRpc::XmlRpcValue& v, const std::string& name);

// 模板实现在 src/lidar_obstacle_detector/param_utils.cpp，对 int / float / double 显式实例化（全工程只用这三种）；
// 其它类型需在 .cpp 追加一行实例化
template <typename T>
T getFor(const ros::NodeHandle& nh, const std::string& key, const std::string& algo, const T& default_value);

}  // namespace params
}  // namespace lidar_obstacle_detector
