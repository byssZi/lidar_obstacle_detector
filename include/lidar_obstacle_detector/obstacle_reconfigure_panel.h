#ifndef LIDAR_OBSTACLE_DETECTOR_OBSTACLE_RECONFIGURE_PANEL_H
#define LIDAR_OBSTACLE_DETECTOR_OBSTACLE_RECONFIGURE_PANEL_H

#include <map>
#include <mutex>
#include <string>
#include <vector>

#include <QComboBox>
#include <QDoubleSpinBox>
#include <QWidget>

#include <dynamic_reconfigure/Config.h>
#include <dynamic_reconfigure/Reconfigure.h>
#include <ros/ros.h>
#include <rviz/panel.h>

namespace lidar_obstacle_detector {

// 内嵌 rviz 的动态参数面板：以 rviz 控件（Panel 插件）形式存在，
// 替代独立 rqt_reconfigure 窗口（WSLg 下多窗口易抢焦点/点击无响应）。
// 只暴露 rqt 中保留的 16 个参数：点云位姿 6 + ROI 6 + 算法并行选择 4，
// 名称/范围与 cfg/obstacle_detector.cfg 完全一致；
// 直接经 dynamic_reconfigure 的 set/get_parameters 服务 + parameter_updates 话题交互，
// 不依赖生成的 _Config 类型。
class ObstacleReconfigurePanel : public rviz::Panel {
  Q_OBJECT

 public:
  explicit ObstacleReconfigurePanel(QWidget* parent = nullptr);

 private slots:
  void applyPendingConfig();  // parameter_updates 回调 → 控件（Qt 主线程执行）
  void refreshFromServer();   // 主动拉取一次当前配置
  void tryInitialSync();      // 启动后轮询，直至首次同步成功

 private:
  struct DoubleParam {
    const char* name;   // dynamic_reconfigure 参数名
    const char* label;  // 界面标签
    double def;         // 默认值（同步前显示）
    double min;
    double max;
    double step;
  };
  struct EnumParam {
    const char* name;
    const char* label;
    const char* def;
    std::vector<const char*> values;
  };

  QWidget* makeDoubleGroup(const QString& title, const std::vector<DoubleParam>& params);
  QWidget* makeEnumGroup(const QString& title, const std::vector<EnumParam>& params);
  void sendDouble(const std::string& name, double value);
  void sendEnum(const std::string& name, const std::string& value);
  void configToWidgets(const dynamic_reconfigure::Config& config);

  void updateCallback(const dynamic_reconfigure::ConfigConstPtr& config);

  ros::ServiceClient set_client_;  // .../set_parameters（空请求 = 回读当前配置）
  ros::Subscriber update_sub_;     // .../parameter_updates（latched）
  static constexpr const char* kServerName = "obstacle_detector_node";

  dynamic_reconfigure::Config pending_config_;  // ROS 回调线程 → Qt 线程 的中转
  std::mutex pending_mutex_;
  bool pending_valid_ = false;
  bool updating_widgets_ = false;  // 服务器→控件刷新期间抑制控件→服务器回写
  bool synced_ = false;            // 首次从服务器取到配置前，禁止控件下发

  std::map<std::string, QDoubleSpinBox*> double_widgets_;
  std::map<std::string, QComboBox*> enum_widgets_;
};

}  // namespace lidar_obstacle_detector

#endif  // LIDAR_OBSTACLE_DETECTOR_OBSTACLE_RECONFIGURE_PANEL_H
