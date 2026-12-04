# lidar_obstacle_detector

ROS（Noetic）下的 3D lidar 障碍物检测功能包：地面分割 → 障碍物聚类 → 建框 → 图像融合定类别 → 多目标跟踪，并输出无标签障碍的 2.5D pillar 和可行驶区域栅格。

主体框架改编自 [SS47816/lidar_obstacle_detector](https://github.com/SS47816/lidar_obstacle_detector)，集成的算法：
[FugSeg](https://github.com/Leo-YuLi/FugSeg)（T-ITS 2026）、[Patchwork++](https://github.com/url-kaist/patchwork-plusplus-ros)、
[TRAVEL](https://github.com/url-kaist/TRAVEL)（TGS 地面分割 + AOS 聚类）、object_tracker（多目标跟踪库，源码原样移植）、
YOLO11-seg（TensorRT / 昇腾推理）。

## 功能

| 环节 | 可选方法（默认项在前） | 说明 |
|---|---|---|
| 地面分割 | **UNION** / FUGSEG / RGPF / TRAVEL | UNION：FugSeg + Patchwork++ + TGS 三线程并行，地面点取并集；分割后统一做地面高度图精修 |
| 聚类 | **AOS** / EUCLIDEAN / ADAPTIVE | AOS 基于球面距离图像；ADAPTIVE 的搜索半径随距离增大 |
| 建框 | **LSHAPE** / PCA / AABB | 超过 `max_object_size` 的簇视为结构，不建框、不跟踪 |
| 图像融合 | YOLO11-seg + mask 投票 | 非地面点逐点投影到图像，落入分割 mask 判类别，簇内多数票；类别只来自投票 |
| 跟踪 | object_tracker | 匈牙利关联 + UKF（位置、速度）+ SizeKF（尺寸）；连续 `track_max_missed` 帧无检测即删除，连续命中 `track_min_birth` 帧才输出 |
| 可行驶区域 | 极角扫掠 OccupancyGrid | 非地面点作为障碍边界 |

只有可跟踪类别（默认 car / truck / bus / person）的簇进入跟踪，其余障碍压成 pillar。无相机或推理后端不可用时自动降级：不建框、不跟踪，全部障碍压成 pillar。

## 目录结构

```
include/                            src/
├── fugseg/               FugSeg    ├── fugseg/
├── patchwork_plusplus/   Patchwork++ ├── patchwork_plusplus/
├── travel/               TGS + AOS ├── travel/                 tgs.cpp · aos.cpp · common.cpp
├── free_space/           可行驶区域 ├── free_space/
├── object_tracker/       跟踪库    ├── object_tracker/         （源码原样移植）
├── yolo/                 YOLO 推理 ├── yolo/                   （.cpp + .cu）
└── lidar_obstacle_detector/  本工程代码
    obstacle_detector.h          点云流水线        → src/lidar_obstacle_detector/obstacle_detector.cpp
    image_fusion.h               图像融合          → image_fusion.cpp
    pillar_map.h                 pillar 层         → pillar_map.cpp
    box.h                        目标框            → box.cpp
    param_utils.h                共用参数读取      → param_utils.cpp
    point_types.h                点类型 PointXYZILID（纯类型定义，无 .cpp）
    obstacle_reconfigure_panel.h rviz 参数面板     → obstacle_reconfigure_panel.cpp
                                    src/obstacle_detector_node.cpp   ROS 节点
```

其他：`cfg/` 配置、`launch/`、`msg/`、`model/` 模型、`rviz/`、`test/`（昇腾推理冒烟测试）。

每个模块编成一个静态库。模板类的实现在 `.cpp` 里并对 `PointXYZILID` 显式实例化（全流水线只用这一种点类型）；换点类型时在对应 `.cpp` 末尾追加一行实例化。

## 编译

依赖见 `package.xml`：roscpp、pcl_ros、OpenCV、cv_bridge、image_transport、dynamic_reconfigure、tf2、rviz（Qt5）等。图像推理后端二选一，由 CMake 自动检测：CUDA + TensorRT（默认开启）或昇腾 CANN；两者都没有时节点仍可编译，运行时按降级语义工作。

```bash
catkin_make            # TensorRT 在非标准位置时加 -DTENSORRT_ROOT=<安装目录>
```

CMake 选项：`YOLO_TENSORRT`（默认 ON）、`TENSORRT_ROOT`、`CUDA_ARCH_BIN`（默认 120）、`ASCEND_ROOT`。

模型在 `model/yolo11s-seg.onnx`。`fusion.plan_path` 指向的 TensorRT 引擎文件存在则直接加载，否则由 onnx 构建并保存。

## 运行

```bash
source devel/setup.bash

# 80 线全景雷达（launch 默认）
roslaunch lidar_obstacle_detector run.launch

# 速腾 M1
roslaunch lidar_obstacle_detector run.launch \
  param_file:=$(rospack find lidar_obstacle_detector)/cfg/m1.yaml \
  lidar_topic:=/top/rslidar_points frame:=rslidar \
  rviz_config:=$(rospack find lidar_obstacle_detector)/rviz/obstacle_detector_m1.rviz
```

launch 会同时启动 rviz（含内嵌参数面板）。回放 bag 时另开终端 `rosbag play --clock <bag>`，并先执行 `rosparam set /use_sim_time true`；接实时雷达不需要。

| launch 参数 | 默认值 | 说明 |
|---|---|---|
| `param_file` | `cfg/rslidar.yaml` | 配置文件，另有 `cfg/m1.yaml`、`cfg/nuscenes.yaml` |
| `lidar_topic` | `/PCD_DATA0` | 输入点云话题（`sensor_msgs/PointCloud2`） |
| `frame` | `PCD_DATA0` | 输出消息的 `frame_id` |
| `rviz_config` | `rviz/obstacle_detector.rviz` | rviz 配置 |

图像话题由 yaml 的 `fusion.image_topic` 指定。各输出话题名可在 launch 里改。

| 输出话题 | 类型 | 内容 |
|---|---|---|
| `obstacle_detector/cloud_ground` | PointCloud2 | 地面点 |
| `obstacle_detector/cloud_clusters` | PointCloud2 | 非地面（障碍物）点 |
| `obstacle_detector/cloud_labeled` | PointCloud2 | 逐点实例标签云，簇序号存 `intensity` |
| `/autoware_tracker/cluster/objects` | `lidar_obstacle_detector/DetectedObjectArray` | 跟踪目标：ID、类别、置信度、位姿、尺寸、速度、凸包 |
| `obstacle_detector/jsk_bboxes` | MarkerArray | 目标 3D 框线 |
| `obstacle_detector/bounding_boxes_id` | MarkerArray | 目标 ID 文本 |
| `obstacle_detector/bounding_boxes_hull` | MarkerArray | 目标底面凸包（仅本帧匹配到检测的航迹） |
| `obstacle_detector/pillars_markers` | MarkerArray | 无标签障碍的 2.5D 柱 |
| `obstacle_detector/drivable_area` | OccupancyGrid | 可行驶区域（可行驶格 = 25） |
| `/fusion/camera_view` | Image | 融合调试图（检测 mask + 3D 框投影），有订阅者才发布 |

## 配置

**热调（rviz 面板或 dynamic_reconfigure）**：点云位姿 `rotate_x/y/z`、`rotate_roll/pitch/yaw`，ROI `roi_min/max_x/y/z`，算法选择 `ground_segment`、`cluster_method`、`box_method`。

**`cfg/*.yaml`（重启生效）**：三份配置结构相同，同一功能的参数只写一次；各算法取值不同时分项写，`default` 表示其余算法共用的值：

```yaml
max_range: 80.0                    # 所有算法同一个值
num_lpr: {tgs: 5, patchwork: 20}   # 分项
```

每个参数的含义见 yaml 内注释，分段如下：

| 段 | 内容 | 影响的算法 |
|---|---|---|
| `lidar:` | 雷达离地高度、处理范围、线束 / 视场、测距测角精度、噪声强度阈值 | 多种算法共用，见 yaml 注释 |
| `runtime:` | 占位点剔除、降采样尺寸、自车盒、地面精修开关、结构降级、跟踪参数 | 全部算法的输入 / 跟踪 |
| `ground_fit:` | 拟合迭代次数、LPR 个数、最少点数、种子阈值、内点距离阈值 | TGS、Patchwork++ |
| `fugseg:` `tgs:` `patchwork:` | 三种地面分割各自的专有参数 | 对应算法 |
| `cluster_size:` `aos:` `euclidean:` | 簇点数上下限、各聚类方法的专有参数 | AOS、欧氏 / 自适应欧氏 |
| `grid:` `free_space:` | 栅格分辨率、可行驶区域参数 | 可行驶区域、pillar |
| `fusion:` | 图像话题、模型路径、相机标定、置信度 / 投票阈值、可跟踪类别 | 图像融合 |
| `debug` | 调试打印开关 | Patchwork++、AOS、TGS |

换雷达时 `lidar.sensor_height`（雷达离地高度）必须按实际安装填写，FugSeg 与 Patchwork++ 共用这一项。
