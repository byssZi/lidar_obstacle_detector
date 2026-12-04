#include "lidar_obstacle_detector/param_utils.h"

#include <cmath>
#include <stdexcept>
#include <type_traits>

#include <ros/console.h>

namespace lidar_obstacle_detector
{
namespace params
{

double asNumber(const XmlRpc::XmlRpcValue& v, const std::string& name)
{
  if (v.getType() == XmlRpc::XmlRpcValue::TypeInt) return static_cast<int>(v);
  if (v.getType() == XmlRpc::XmlRpcValue::TypeDouble) return static_cast<double>(v);
  throw std::runtime_error("param " + name + " should be a number");
}

template <typename T>
T scalar(const XmlRpc::XmlRpcValue& v, const std::string& name)
{
  const double x = asNumber(v, name);
  return std::is_integral<T>::value ? static_cast<T>(std::llround(x)) : static_cast<T>(x);
}

template <typename T>
T getFor(const ros::NodeHandle& nh, const std::string& key, const std::string& algo, const T& default_value)
{
  XmlRpc::XmlRpcValue v;
  if (!nh.getParam(key, v)) return default_value;
  if (v.getType() == XmlRpc::XmlRpcValue::TypeStruct)
  {
    if (v.hasMember(algo)) return scalar<T>(v[algo], key + "/" + algo);
    if (v.hasMember("default")) return scalar<T>(v["default"], key + "/default");  // 其余算法共用的值
    ROS_WARN("param %s is written per algorithm but has no entry for '%s' or 'default', using default", key.c_str(), algo.c_str());
    return default_value;
  }
  return scalar<T>(v, key);
}

// 全工程只用 int / float / double 三种实参，在这里显式实例化；换类型时追加一行
template int getFor<int>(const ros::NodeHandle& nh, const std::string& key, const std::string& algo, const int& default_value);
template float getFor<float>(const ros::NodeHandle& nh, const std::string& key, const std::string& algo, const float& default_value);
template double getFor<double>(const ros::NodeHandle& nh, const std::string& key, const std::string& algo, const double& default_value);

}  // namespace params
}  // namespace lidar_obstacle_detector
