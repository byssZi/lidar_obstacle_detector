#include "lidar_obstacle_detector/obstacle_reconfigure_panel.h"

#include <QGridLayout>
#include <QGroupBox>
#include <QLabel>
#include <QPushButton>
#include <QScrollArea>
#include <QTimer>
#include <QVBoxLayout>

namespace lidar_obstacle_detector {

ObstacleReconfigurePanel::ObstacleReconfigurePanel(QWidget* parent) : rviz::Panel(parent) {
  // ---- 参数表（名称/默认值/范围与 cfg/obstacle_detector.cfg 一致）----
  const std::vector<DoubleParam> pose_params = {
      {"rotate_x", "平移 X [m]", 0.0, -10, 10, 0.05},
      {"rotate_y", "平移 Y [m]", 0.0, -10, 10, 0.05},
      {"rotate_z", "平移 Z [m]", 0.0, -10, 10, 0.05},
      {"rotate_roll", "旋转 roll [rad]", 0.0, -3.14, 3.14, 0.01},
      {"rotate_pitch", "旋转 pitch [rad]", 0.0, -3.14, 3.14, 0.01},
      {"rotate_yaw", "旋转 yaw [rad]", 0.0, -3.14, 3.14, 0.01},
  };
  const std::vector<DoubleParam> roi_params = {
      {"roi_min_x", "min X [m]", -30, -100, 0, 1},
      {"roi_max_x", "max X [m]", 70, 0, 100, 1},
      {"roi_min_y", "min Y [m]", -30, -100, 0, 1},
      {"roi_max_y", "max Y [m]", 30, 0, 100, 1},
      {"roi_min_z", "min Z [m]", -4.3, -8, 0, 0.1},
      {"roi_max_z", "max Z [m]", 1.5, 0, 5, 0.1},
  };
  const std::vector<EnumParam> enum_params = {
      {"ground_segment", "地面分割", "UNION", {"UNION", "TRAVEL", "FUGSEG", "RGPF"}},
      {"cluster_method", "聚类方法", "AOS", {"AOS", "EUCLIDEAN", "ADAPTIVE"}},
      {"box_method", "包围盒方法", "LSHAPE", {"LSHAPE", "PCA", "AABB"}},
  };

  // ---- 与检测节点的 dynamic_reconfigure 服务/话题对接 ----
  ros::NodeHandle nh;
  set_client_ = nh.serviceClient<dynamic_reconfigure::Reconfigure>(std::string(kServerName) + "/set_parameters");
  // latched：节点一经 setCallback 就保有最新配置，订阅即得
  update_sub_ = nh.subscribe(std::string(kServerName) + "/parameter_updates", 1,
                             &ObstacleReconfigurePanel::updateCallback, this);

  // ---- UI ----
  auto* scroll = new QScrollArea;
  scroll->setWidgetResizable(true);
  auto* body = new QWidget;
  auto* layout = new QVBoxLayout(body);
  layout->addWidget(makeDoubleGroup("点云位姿（平移/旋转）", pose_params));
  layout->addWidget(makeDoubleGroup("ROI 感兴趣区域", roi_params));
  layout->addWidget(makeEnumGroup("算法并行选择", enum_params));
  auto* refresh_button = new QPushButton("读取当前值", body);
  connect(refresh_button, &QPushButton::clicked, this, &ObstacleReconfigurePanel::refreshFromServer);
  layout->addWidget(refresh_button);
  layout->addStretch(1);
  body->setLayout(layout);
  scroll->setWidget(body);

  auto* top = new QVBoxLayout(this);
  top->setContentsMargins(2, 2, 2, 2);
  top->addWidget(scroll);
  setLayout(top);

  // ---- 启动轮询：检测节点可能晚于 rviz 起来，直至首次拿到配置为止 ----
  auto* sync_timer = new QTimer(this);
  sync_timer->setInterval(1000);
  connect(sync_timer, &QTimer::timeout, this, &ObstacleReconfigurePanel::tryInitialSync);
  sync_timer->start();
}

QWidget* ObstacleReconfigurePanel::makeDoubleGroup(const QString& title,
                                                  const std::vector<DoubleParam>& params) {
  auto* group = new QGroupBox(title, this);
  auto* grid = new QGridLayout(group);
  grid->setColumnStretch(0, 1);
  int row = 0;
  for (const auto& param : params) {
    auto* label = new QLabel(param.label, group);
    auto* spin = new QDoubleSpinBox(group);
    spin->setRange(param.min, param.max);
    spin->setSingleStep(param.step);
    spin->setDecimals(2);
    spin->setValue(param.def);
    spin->setMinimumWidth(86);
    const std::string name = param.name;
    connect(spin, static_cast<void (QDoubleSpinBox::*)(double)>(&QDoubleSpinBox::valueChanged),
            this, [this, name](double value) { sendDouble(name, value); });
    grid->addWidget(label, row, 0);
    grid->addWidget(spin, row, 1);
    ++row;
    double_widgets_[name] = spin;
  }
  group->setLayout(grid);
  return group;
}

QWidget* ObstacleReconfigurePanel::makeEnumGroup(const QString& title,
                                                const std::vector<EnumParam>& params) {
  auto* group = new QGroupBox(title, this);
  auto* grid = new QGridLayout(group);
  grid->setColumnStretch(0, 1);
  int row = 0;
  for (const auto& param : params) {
    auto* label = new QLabel(param.label, group);
    auto* combo = new QComboBox(group);
    for (const char* value : param.values) combo->addItem(value);
    combo->setCurrentText(param.def);
    const std::string name = param.name;
    connect(combo, &QComboBox::currentTextChanged, this, [this, name](const QString& value) {
      sendEnum(name, value.toStdString());
    });
    grid->addWidget(label, row, 0);
    grid->addWidget(combo, row, 1);
    ++row;
    enum_widgets_[name] = combo;
  }
  group->setLayout(grid);
  return group;
}

void ObstacleReconfigurePanel::configToWidgets(const dynamic_reconfigure::Config& config) {
  updating_widgets_ = true;
  for (const auto& dp : config.doubles) {
    auto it = double_widgets_.find(dp.name);
    if (it != double_widgets_.end()) it->second->setValue(dp.value);
  }
  for (const auto& sp : config.strs) {
    auto it = enum_widgets_.find(sp.name);
    if (it != enum_widgets_.end()) it->second->setCurrentText(QString::fromStdString(sp.value));
  }
  updating_widgets_ = false;
}

void ObstacleReconfigurePanel::updateCallback(const dynamic_reconfigure::ConfigConstPtr& config) {
  {  // ROS 回调线程：仅存中转数据，再投递到 Qt 主线程刷控件
    std::lock_guard<std::mutex> lock(pending_mutex_);
    pending_config_ = *config;
    pending_valid_ = true;
  }
  QMetaObject::invokeMethod(this, "applyPendingConfig", Qt::QueuedConnection);
}

void ObstacleReconfigurePanel::applyPendingConfig() {
  dynamic_reconfigure::Config config;
  {
    std::lock_guard<std::mutex> lock(pending_mutex_);
    if (!pending_valid_) return;
    config = pending_config_;
    pending_valid_ = false;
  }
  configToWidgets(config);
  synced_ = true;
}

void ObstacleReconfigurePanel::refreshFromServer() {
  // dynamic_reconfigure 没有 get_parameters 服务：
  // 发空请求的 set_parameters，响应即完整当前配置且不改动任何参数
  dynamic_reconfigure::Reconfigure srv;
  if (set_client_.call(srv))
    configToWidgets(srv.response.config);
  else
    ROS_WARN("ObstacleReconfigurePanel: 配置服务器尚未就绪");
}

void ObstacleReconfigurePanel::tryInitialSync() {
  dynamic_reconfigure::Reconfigure srv;  // 空请求 = 纯回读
  if (!set_client_.call(srv)) return;    // 服务未就绪，下次轮询再试
  configToWidgets(srv.response.config);
  synced_ = true;
  if (auto* timer = qobject_cast<QTimer*>(sender())) timer->stop();  // 后续靠 parameter_updates 同步
}

void ObstacleReconfigurePanel::sendDouble(const std::string& name, double value) {
  if (updating_widgets_ || !synced_) return;
  dynamic_reconfigure::Reconfigure srv;
  dynamic_reconfigure::DoubleParameter param;
  param.name = name;
  param.value = value;
  srv.request.config.doubles.push_back(param);
  if (!set_client_.call(srv)) ROS_WARN_STREAM("ObstacleReconfigurePanel: 设置参数 " << name << " 失败");
}

void ObstacleReconfigurePanel::sendEnum(const std::string& name, const std::string& value) {
  if (updating_widgets_ || !synced_) return;
  dynamic_reconfigure::Reconfigure srv;
  dynamic_reconfigure::StrParameter param;
  param.name = name;
  param.value = value;
  srv.request.config.strs.push_back(param);
  if (!set_client_.call(srv)) ROS_WARN_STREAM("ObstacleReconfigurePanel: 设置参数 " << name << " 失败");
}

}  // namespace lidar_obstacle_detector

#include <pluginlib/class_list_macros.h>
PLUGINLIB_EXPORT_CLASS(lidar_obstacle_detector::ObstacleReconfigurePanel, rviz::Panel)
