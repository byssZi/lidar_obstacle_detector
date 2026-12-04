# lidar_obstacle_detector

一个ros下3D lidar障碍物检测功能包，包括多种地面分割方法（FugSeg,PatchWork++,Travel）以及障碍物聚类和基于 object_tracker 库的多目标跟踪</br>
主体框架改编自 https://github.com/SS47816/lidar_obstacle_detector </br>
PatchWork++实现来源自 https://github.com/url-kaist/patchwork-plusplus-ros </br>
Travel实现来源自 https://github.com/url-kaist/TRAVEL</br>
FugSeg实现来源自 https://github.com/Leo-YuLi/FugSeg（IEEE T-ITS 2026，MIT）</br>

## 2026 工程目录重组（每个模块 = `include/<模块>/*.h` + `src/<模块>/*.cpp`）

```
include/                                   src/
├── fugseg/              FugSeg 地面分割    ├── fugseg/
├── patchwork_plusplus/  Patchwork++        ├── patchwork_plusplus/
├── travel/              TRAVEL             ├── travel/        tgs.cpp · aos.cpp · common.cpp
│     tgs.h    地面分割 TGS
│     aos.h   障碍物聚类 AOS
│     common.h 公共工具（标签常量 + 评价辅助函数）
├── free_space/          可行驶区域栅格      ├── free_space/
├── object_tracker/      多目标跟踪库        ├── object_tracker/  （源码原样移植，零修改）
├── yolo/                YOLO11-seg 推理    ├── yolo/            （.cpp + .cu）
├── lidar_obstacle_detector/  本工程自己的代码  ├── lidar_obstacle_detector/  （与左侧 .h 一一对应）
│     obstacle_detector.h    点云流水线      │     obstacle_detector.cpp · image_fusion.cpp · pillar_map.cpp
│     image_fusion.h         图像-点云融合    │     box.cpp · param_utils.cpp
│     pillar_map.h           2.5D pillar 层  │     obstacle_reconfigure_panel.cpp   rviz 参数面板
│     box.h                  目标框结构体
│     param_utils.h          共用参数读取
│     point_types.h          全流水线点类型 PointXYZILID（纯类型定义，无对应 .cpp）
│     obstacle_reconfigure_panel.h          └── obstacle_detector_node.cpp   ROS 节点（顶层入口）
```
- 各模块（移植的 `patchwork_plusplus`、`travel`、`free_space`，与 `fugseg`、`object_tracker`，以及本工程自己的 `lidar_obstacle_detector`）各编成一个静态库，节点只链接这些库；`travel` / `patchwork_plusplus` 链接本工程库以使用共用参数读取
- 原先 `tgs.hpp / aos.hpp / patchworkplusplus.hpp / free_space_map.hpp` 以及本工程的 `obstacle_detector.hpp / image_fusion.hpp / pillar_map.hpp` 都是"声明 + 实现全写在头文件里"，现在声明在 `.h`、实现在 `.cpp`，并在 `.cpp` 末尾对 `PointXYZILID` 显式实例化（全流水线只用这一种点类型；若换点类型，在对应 `.cpp` 末尾追加一行实例化）
- `utils.hpp`（即 TRAVEL 的 `common.h`）一分为二：点类型 `PointXYZILID` → `lidar_obstacle_detector/point_types.h`（全流水线共用）；按标签统计 / 保存的评价函数 → `travel/common.{h,cpp}`（节点不调用，随 TRAVEL 一并保留）
- yolo 头文件从 `lidar_obstacle_detector/yolo/` 移到 `include/yolo/`，源码目录 `src/yolo_infer/` 改名 `src/yolo/`
- **关于"两个 object_tracker"**：`include/object_tracker/` 是跟踪库本体。原先 `lidar_obstacle_detector/object_tracker_bridge.hpp` 不是库，而是库与本工程 `Box` 之间的字段转换对接层（约 100 行）——该头文件已删除，转换逻辑并入 `src/obstacle_detector_node.cpp` 的 `namespace tracking`，库本身零修改
- 本工程模块的拆分细节：`obstacle_detector.hpp` 里只供内部使用的 `ground_map`（地面高度图）、`lshape_fit`（L 形拟合）辅助实现随之移入 `obstacle_detector.cpp`，不再出现在头文件里；成员模板 `ImageFusion::labelClusters`、`PillarMap::buildMarkers` 与函数模板 `params::getFor`（全工程只用 `int / float / double`）在各自 `.cpp` 末尾显式实例化

## 2026 配置文件重组（同功能参数只写一次）

`cfg/rslidar.yaml / m1.yaml / nuscenes.yaml` 三个文件结构相同，组织原则：**同一功能的参数只出现一次，注释里写明影响哪些算法**（详见下文"参数分布"）：
- 合并：雷达离地高度（原 Patchwork++ 根命名空间 `sensor_height` + `fugseg.sensor_height`）→ `lidar.sensor_height`；最大/最小处理距离（原 `lidar.max_range/min_range` + `max_r/min_r` + `fugseg.range_max/min` + `free_space.min_range`）→ `lidar.max_range/min_range`；TGS 与 Patchwork++ 同名的 5 个拟合参数 → `ground_fit:`；两种聚类的簇点数上下限 → `cluster_size:`；可行驶区域与 pillar 的栅格分辨率 → `grid.resolution`
- 标量或分项：`lidar.max_range: 80.0` 表示所有算法同一个值；各算法取值不同时分项写，`default` 表示其余算法共用的值，如 `max_range: {default: 60.0, tgs_aos: 100.0}`（读取实现在 `include/lidar_obstacle_detector/param_utils.h`）
- 取值相同才并成一个数；各算法各自调过参、取值不同的（如 TGS/Patchwork++ 的 `th_dist`、两种聚类的簇点数上限、M1 的地面估计距离）保持分项，不改变已调好的行为
- 删除：Patchwork++ 的 `mode`、`visualize`（代码不读）；`tgs.visualization`（实测是空操作）、Patchwork++ `verbose`、AOS `debug` 并为一个 `debug` 开关；FugSeg 自带的自车区域 `fugseg.ego_*`（自车回波统一由 `runtime.ego_min/max` 剔除，三种地面分割一视同仁）
- Patchwork++ 专有参数从根命名空间挪到 `patchwork:` 段

## 2026 跟踪库替换 + RANSAC → FugSeg

**多目标跟踪整体替换为 object_tracker 库**（源码原样移植自 `cbb/移植版`，位于 `include/object_tracker/`、`src/object_tracker/`；仅测试程序 `main.cpp` 未移植，库源码零修改）：
- 关联：归一化中心距离代价（中心距 / 两者较小最大边长）+ 匈牙利指派；状态估计 CTRV-UKF（位置 x/y 滤波），尺寸 SizeKF 滤波；`birth_count ≥ min_birth` 才发布，`missed_count ≥ max_missed` 删除。库在零检测帧上直接返回、不推进生命周期，这一步由节点侧 `tracking::advanceTracksNoDetection` 按同款流程代为推进（场景清空后航迹同样在 `max_missed` 帧内老化删除，否则会冻结在最后一帧一直输出）
- 对接层（`src/obstacle_detector_node.cpp` 中的 `namespace tracking`）：检测框 ↔ 库 `Bndbox`/`Track` 的字段映射（位置/速度取 UKF，尺寸取 SizeKF，高度/朝向/置信度取检测值；仅激光雷达输入时类别保持出生时的检测类别，库语义）
- 凸包是逐帧几何量，库不维护：本帧匹配到检测的航迹挂最近检测的凸包，未匹配的延续帧凸包留空
- 库内部用墙上时钟算 UKF 帧间隔，且每帧向 stdout 打印 5 行统计（原样保留）；bag 循环时间回卷时重建跟踪器、航迹与 ID 清零
- 旧实现（GIoU/中心距离关联、形状补全、朝向运动修正、3s 轨迹预测、`track_states_`，以及 `ukf.hpp / size_kf.hpp / hungarian.hpp / measurement_package.h`）全部删除，`Box::predicted_path` 字段随之删除
- 参数：`track_min_giou` 及旧跟踪专用参数废弃，新增 `runtime.track_distance_threshold`（默认 1.0，库合法范围 [0.1, 3.0]）；`track_max_missed` 合法范围 [2, 10]、`track_min_birth` 合法范围 [1, 5]，越界时库回退默认值（4 / 2）

**RANSAC 地面分割替换为 FugSeg**（源码位于 `include/fugseg/`、`src/fugseg/`，只编算法本体，KITTI 读取/文件遍历部分不移植）：
- 极坐标栅格 + 测量不确定度自适应坡度判据，单线程 CPU；论文用一套固定参数跨 11 款雷达（结构化/非结构化道路），换雷达只需填 `lidar:` 段的离地高度、距离范围、测量精度
- `ground_segment` 枚举 `RANSAC → FUGSEG`（面板/cfg 同步）；UNION 的三线程并行结构不变：FugSeg ∥ RGPF ∥ TRAVEL，地面点取并集
- 上游把 KITTI 的传感器参数写死在构造函数里，为参数化新增两个接口（算法本体未动）：`setSensorParams()`、`setEgoBoundary()`；自车回波统一由输入过滤的 `runtime.ego_min/max` 剔除，FugSeg 构造函数自带的自车区域用后者显式关闭
- 参数：专有参数在 `fugseg:` 段，传感器/处理范围等共用的在 `lidar:` 段（见 `cfg/*.yaml`）。**`lidar.sensor_height` 是唯一必须按实际填的参数**（FugSeg 与 Patchwork++ 共用一份）：种子判据为 `z ≤ seed_height − sensor_height`，填大了会一个地面种子都选不出；填小的代价只是种子起始半径外移（≈8.1×差值），近场由反向传播补回。各包实测近场地面：全景雷达 0003/0025 为 −2.3~−2.8 m、0060 末段 −1.6 m → 取 1.8；M1（zhenkong_loop）8~15 m 处 −1.8 m → 取 1.8（勿照搬 Patchwork++ 的 2.5）；nuScenes −1.47 m → 取 1.5
- `lidar.range_accuracy / hor_angle_accuracy / ver_angle_accuracy` 暂为上游 KITTI 默认值（0.02 m / 0.009° / 0.033°），有雷达手册可替换；其余（`angular_resolution 3°`、`bin_resolution 1 m`、`inlier_threshold 0.15 m`、`dslope_max 7°`、`gap_radial_max 10 m`）为论文固定值

> 以下为历史记录。其中 RANSAC 与旧版跟踪（GIoU 关联 / 形状补全 / 轨迹预测 / `track_cost_mode`、`size_filter_*` 等参数）已被上节的新实现替换，相关描述仅作留档。

## 2024 优化说明（参考 Patchwork++ / TRAVEL 官方实现）

### 新增：UNION 并行地面分割模式（默认）
- `ground_segment` 参数新增 `UNION` 选项并设为默认：RANSAC、RGPF（Patchwork++）、TRAVEL（TGS）三种地面分割**三线程并行执行**，地面点取**并集**（任一方法判为地面即算地面），单帧耗时应≈最慢一种算法而非三者之和
- 权衡：并集策略倾向"宁可多删地面"，可最大限度避免地面点漏进障碍物；但 RANSAC 的 `ground_threshold`（默认 0.3 m）偏松时可能把低矮障碍物吸进地面，**建议联调时在 rqt_reconfigure 中将 `ground_threshold` 调至 0.15~0.2**
- 三种算法仍可单独选择（RANSAC / RGPF / TRAVEL），随时动态切换

### 新增：TRAVEL AOS 障碍物聚类（默认）
- 新增 `cluster_method` 参数（`TRAVEL` / `EUCLIDEAN`），默认 `TRAVEL`
- AOS 基于球面距离图像做水平/垂直游程图聚类，按**实际点间距**合并，16 线雷达远距离稀疏点云不易碎裂成多簇，且速度接近 O(N)
- AOS 的调试打印由 `cfg/rslidar.yaml` 中 `/aos/debug`（默认 false）控制

### 性能优化
- Patchwork++ `estimate_plane` 改用 3×3 闭式特征分解（`SelfAdjointEigenSolver::computeDirect`），对齐官方 v1.4.1 优化（该函数每帧调用数百次）
- `estimate_ground` 改为常量引用传参，节点侧消除每帧两次整云拷贝
- 车顶点去除改为单遍 CropBox 负向过滤（原先为 CropBox + ExtractIndices 两遍）
- 编译开启 `-O3`

### Bug 修复
- `tgs.hpp` 主导节点搜索索引笔误：`[row][row]` → `[row][col]`（TRAVEL 地面分割在部分场景会选错起始节点）
- 空凸包时 `convex_hull_points[8]` 越界导致崩溃（<4 点的小簇）
- UKF 时间戳改用点云消息时间戳（原先用处理时刻墙钟时间，dt 混入处理抖动）
- Patchwork++ `noise_idxs_` 跨帧残留防御性清空

## 2025 A/B/C 全面升级（对齐上游 2.0）

**B 类算法升级**：
- **倾斜约束 RANSAC**（`/up2/ransac_max_slope`，默认 15°）：法向限制在 z 轴附近，墙面/车身不再被选为"地面"——UNION 里 RANSAC 的贡献变稳
- **地面高度图精修**（`/up2/ground_refine`，默认开）：1m BEV 地面高度图把贴近局部地面的非地面点捞回——修复被分割器**整块拒绝**的地面块（如某 Patchwork 块含车被整体丢弃）。实测 0025 场景每帧障碍物 26~53 → 4~11（大量"伪障碍"实为地面残余）
- **L 形拟合**（`box_method=LSHAPE` 新默认，Zhang IV 2017 closeness 准则，粗细两段角度搜索）：车辆类目标框更贴形；PCA/AABB 保留可切
- **距离自适应欧氏聚类**（`cluster_method=ADAPTIVE`）：搜索半径 = max(容差, 增益×距离)，补偿远距光束发散
- **3s 轨迹预测**：CTRV 模型外推（转向率由速度方向差分平滑），运动目标的预测路径以绿色折线并入 `jsk_bboxes` marker

**A 类跟踪升级**：
- **Heading from motion**：速度 >1m/s 且方向连续 2 帧一致的目标，朝向取运动方向（含 180° 前后歧义消解）——小目标朝向不再乱转
- **Shape completion**：尺寸记忆快涨(0.3)慢缩(0.05) + 部分可见补全（面朝传感器一侧固定、向远侧补到记忆尺寸，上限 16×4m）
- **Track 引导聚合**（`/up2/cluster_track_guided`，默认关）：confirmed track 预测范围内的碎片簇重新合并（长卡车分段问题）

**C 类**：自车盒参数化（`/up2/ego_min/ego_max`，替代硬编码 roof box）

实测（rosbag-0025）：LSHAPE/PCA/ADAPTIVE 组合均 100% track 存活、帧耗时 17ms（更快）。

## 2025 对齐上游 2.0 的优化（SS47816/lidar_obstacle_detector）

**Bug 修复（上游 v1→v2 同款问题）**：
- `filterCloud` 顺序改为 **ROI → 自车盒剔除 → voxel**（原顺序对将被裁掉的远处点做降采样，白算）
- `pcaBoundingBox` 不再**原地改写输入簇**（原实现把簇的 z 压到质心平面）

**结构降级（消灭伪速度）**：聚类阶段按 AABB 预过滤 + 成框阶段按最终框尺寸二次把关（斜向目标 PCA 主轴可达 AABB 的 √2 倍）。超过 `max_object_size`（默认 15m，0=禁用）的簇视为**结构**：不建框、不跟踪、不发布——墙体/卡车群的分段漂移不再产生 6~11m/s 的伪速度目标；点仍保留在 `cloud_clusters` 中。

**跟踪关联完全对齐上游 2.0**（替换原二值连接矩阵方案）：
- 连续**代价矩阵** + **代价版匈牙利**（最短增广路+行列势，最优分配）
- 默认 **BEV 旋转框 GIoU 代价**（旋转框角点 → Sutherland-Hodgman 求交 → 凸包），备选中心距离；`track_max_distance` 硬门限 + `track_min_giou` 门限
- track 用 UKF 速度把上帧框**外推到当前帧**再算代价（快速目标）
- **时间回卷检测**：bag 循环回卷时整体重建跟踪，ID 全部回收
- 删除 `displacement_threshold`/`iou_threshold`/`association_gate` 旧参数，新增 `track_cost_mode`(GIOU/CENTER)、`track_max_distance`(5m)、`track_min_giou`(-0.2)

**速度补偿到世界系**（上游 tracking_frame 语义）：`/odomData` 位置差分得自车速度，目标速度 = R(course)·v_radar + v_ego 输出到 `velocity.linear`（odom 世界系）；无里程计时退化为雷达系。

实测（rosbag-0025）：GIoU/CENTER 均 100% track 存活、边长>15m 目标 0 个、耗时 17~26ms 持平。

## 2024 跟踪优化（参考 byssZi/object_tracker）

移植自 [byssZi/object_tracker](https://github.com/byssZi/object_tracker) 的三项设计：

1. **SizeKF 长宽高卡尔曼滤波**（`include/lidar_obstacle_detector/size_kf.hpp`）：每个 track 一个常量模型 KF 独立滤波 l/w/h，输出框尺寸不再逐帧跳动
2. **Track 生命周期**：`missed_count` 连续未匹配容忍（默认 4 帧，短暂遮挡不丢 ID）；`birth_count` 确认机制（默认连续 2 帧匹配后才输出滤波尺寸，抑制误检）
3. **关联判据对齐**：`compareBoxes` 从"位移+三维尺寸相似+中心包含"三重严苛条件简化为 object_tracker 的**归一化中心距离门限**（`cost = 中心距/min(两框最大边)`）

新增动态参数（rqt_reconfigure 可热调）：`track_max_missed`、`track_min_birth`、`size_filter_process_std`（越小越平滑）、`size_filter_meas_std`（越小越信测量）。

实测（rosbag-0060，44s 循环）：
- 存活≥5帧的 track 占比 **3% → 18~24%**；最长连续跟踪 281 帧（35s 全程）
- 长寿命目标尺寸时间波动（std）：原始检测 **l±4.8m/w±0.6m/h±0.6m** → 默认滤波后 **l±0.21m/w±0.19m/h±0.27m**（长度波动压缩 23 倍）

## 2024 地面分割互补调参（按实车几何校准）

**基础几何纠正**（从 rosbag 实测：雷达离地高度 **3.44m**，工程车/卡车级安装）：
- `roi_min_z: -2.5 → -4.3`：原值会把绝大部分真实地面（z≈-3.4）裁掉，ground 召回仅 6.6%
- `roi_max_z: 1 → 1.5`：给高障碍更多余量
- Patchwork++ `sensor_height: 1.723 → 3.44`：影响 RNR 噪声条件与种子选择

**互补定位**（UNION 并集策略下"谁主张谁保守"）：
- **RANSAC** `ground_threshold: 0.3 → 0.2`——只拿捏平的主平面。并集下它的票最危险（松阈值会吸收低矮障碍），收紧
- **Patchwork++** 保持官方精度参数（th_dist 0.125 / uprightness 0.707）——承担结构化道路主力（校准高度后单家 ground 召回 ~29k 点）
- **TGS** `th_normal: 0.940 → 0.92`（倾角上限 20°→23°）——承担陡峭但可通行地形（坡道/路缘/起伏）的召回，LCC 连通性检查防误并入

实测（rosbag-0060，144k 点/帧）：单家 ground 召回 RANSAC 7k / TGS 18k / RGPF 29k，UNION 21k~33k（原配置仅 9k）；耗时 21~31ms 基本持平。

## 2024 点云类型对齐官方 TRAVEL（PointXYZILID）

- 全流水线点类型从 `pcl::PointXYZ` 切换为官方 TRAVEL 同款 **`PointXYZILID`**（`x,y,z + intensity + uint16 label + uint16 id`，见 `include/lidar_obstacle_detector/point_types.h`）
- 恢复官方行为：
  - **TGS**：低矮障碍物点的 `intensity` 写入**离地高度**；新增 `getObstaclePC()/getOutlierPC()` 访问器
  - **AOS**：输出点写入簇实例 `id`（保留 `intensity/label`）；`segmentObjects` 恢复 `vert_angles` 参数并在构造时支持 `/lidar/vert_angles` 真实垂直角表（RS-16 等非均匀光束分布雷达可填，长度=vert_scan 生效）
  - **Patchwork++**：RNR 恢复官方三条件（含 intensity），`RNR_intensity_thr` 按 rslidar 0~255 量程设为 50（官方默认 0.2 是 0~1 量程）
- 新增输出话题 `obstacle_detector/cloud_labeled`：AOS 聚类后的逐点实例标签云（对应官方 `travel/segmented_pc`）
- 发布的 `cloud_ground/cloud_clusters` 现携带 `intensity` 字段（rviz 可按强度着色）；`label/id` 仅在 `cloud_labeled` 与逐簇点云中有意义

## 参数分布（2026 重组：同功能参数只写一次）

**rviz 内嵌参数面板 / dynamic_reconfigure 热调**——只保留"现场标定 + 算法选择"：
- 点云标定：`rotate_x/y/z`、`rotate_roll/pitch/yaw`（6）
- ROI：`roi_min/max_x/y/z`（6）
- 算法选择：`ground_segment`（UNION/TRAVEL/FUGSEG/RGPF）、`cluster_method`（AOS/EUCLIDEAN/ADAPTIVE）、`box_method`（LSHAPE/PCA/AABB）

**`cfg/*.yaml`（重启生效）**——全部数值类，按功能分节；每个参数的含义与"影响哪些算法"见 yaml 内注释：

| 段 | 内容 | 影响的算法 |
|---|---|---|
| `lidar:` | `sensor_height` | FugSeg、Patchwork++ |
| | `max_range` / `min_range`（可分项：`tgs_aos` / `fugseg` / `patchwork` / `free_space`） | TGS、AOS、FugSeg、Patchwork++、可行驶区域 |
| | `vert_scan` `horz_scan` `min/max_vert_angle`（`vert_angles` 可选） | AOS |
| | `range_accuracy` `hor/ver_angle_accuracy` | FugSeg |
| | `intensity_noise_thr` | Patchwork++（RNR） |
| `runtime:` | `remove_placeholder` `voxel_grid_size` `ego_min/max` | 全部算法的输入 |
| | `ground_refine`(+`threshold`) | FugSeg / TGS / Patchwork++ / UNION 的公共后处理 |
| | `max_object_size` | 成框、跟踪、pillar |
| | `use_tracking` `track_max_missed` `track_min_birth` `track_distance_threshold` | object_tracker 跟踪 |
| `ground_fit:` | `num_iter` `num_lpr` `num_min_pts` `th_seeds` `th_dist`（可分项：`tgs` / `patchwork`） | TGS、Patchwork++ |
| `fugseg:` | `seed_height` `angular_resolution` `bin_resolution` `inlier_threshold` `dslope_max` `gap_radial_max` | FugSeg |
| `tgs:` | `resolution` `th_outlier` `th_normal` `th_weight` `th_lcc_normal` `th_lcc_planar` `th_obstacle` `refine_mode` | TGS |
| `patchwork:` | `th_seeds_v` `th_dist_v` `uprightness_thr` `adaptive_seed_selection_margin` `RNR_ver_angle_thr` `enable_RNR/RVPF/TGR` `czm/*` | Patchwork++ |
| `cluster_size:` | `min` / `max`（可分项：`aos` / `euclidean`） | AOS、欧氏/自适应欧氏 |
| `aos:` | `downsample` `th_horz_merg` `th_vert_merg` `vert/horz_scan_size` `horz_skip_size` `horz_extension_size` | AOS |
| `euclidean:` | `threshold` `range_gain` `track_guided` | 欧氏/自适应欧氏 |
| `grid:` | `resolution` | 可行驶区域栅格、pillar 栅格 |
| `free_space:` | `enabled` `length` `point_num` `min_height` `azimuth_min/max` `max_range` `outlier_radius/count` | 可行驶区域 |
| `fusion:` | 话题、模型路径、相机内参/畸变/外参、`conf_thresh` `min_vote` `track_labels` `max_image_age` `erosion_factor` | 图像融合（YOLO + mask 投票） |
| `debug` | 调试打印/缓存开关 | Patchwork++、AOS、TGS |

## Step1
```bash
catkin_make
source devel/setup.bash
```
## Step2
在`launch\run.launch`里修改你的lidar话题名称
|参数名称|功能描述|备注|
|---|---|---|
|lidar_points_topic|lidar的话题名称| - |
|cloud_ground_topic|发布的地面点云话题名称| - |
|cloud_clusters_topic|发布的障碍物点云话题名称| - |
|jsk_bboxes_topic|障碍物boudingbox可视化话题名称| - |
|autoware_objects_topic|障碍物话题名称| - |
|bbox_target_frame|发布消息的frame_id| - |

## Step3
运行下述命令启动节点
```bash
roslaunch lidar_obstacle_detector run.launch
```
在rqt_reconfig界面可以动态调整除PatchWork++与Travel外的参数，PatchWork++与Travel的参数调整在`cfg\rslidar.yaml`下