// TRAVEL 障碍物聚类 AOS 实现（github.com/url-kaist/TRAVEL）。
// 类模板 ObjectCluster<T> 的成员定义；文件末尾对 PointXYZILID 显式实例化
#include "travel/aos.h"

#include <algorithm>
#include <iostream>
#include <list>
#include <numeric>
#include <random>
#include <chrono>
#include <forward_list>
#include <boost/optional.hpp>

#include <pcl/io/pcd_io.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/crop_box.h>

#include <pcl/common/eigen.h>

#include "lidar_obstacle_detector/point_types.h"

using namespace std;

namespace travel {

    template <typename T>
    ObjectCluster<T>::ObjectCluster(ros::NodeHandle *nh) : node_handle_(*nh)
    {
        empty_ = {};
        // Init ROS related
        ROS_INFO("Inititalizing ObjectCluster...");

        // 与其他算法共用的参数：处理范围 lidar:min_range/max_range、簇点数上下限 cluster_size:*、
        // 调试开关 debug（各参数含义与影响范围见 cfg/*.yaml）
        MIN_RANGE = lidar_obstacle_detector::params::getFor<float>(node_handle_, "/lidar/min_range", "tgs_aos", 0.0f);
        MAX_RANGE = lidar_obstacle_detector::params::getFor<float>(node_handle_, "/lidar/max_range", "tgs_aos", 30.0f);
        node_handle_.param<int>   ("/lidar/vert_scan"     , VERT_SCAN, 64);
        node_handle_.param<int>   ("/lidar/horz_scan"     , HORZ_SCAN, 1800);
        node_handle_.param<float> ("/lidar/min_vert_angle", MIN_VERT_ANGLE, -30.0);
        node_handle_.param<float> ("/lidar/max_vert_angle", MAX_VERT_ANGLE, 50.0);

        node_handle_.param<int>  ("/aos/downsample"           , DOWNSAMPLE, 2);
        node_handle_.param<float>("/aos/th_horz_merg"         , HORZ_MERGE_THRES, 0.3);
        node_handle_.param<float>("/aos/th_vert_merg"         , VERT_MERGE_THRES, 1.0);
        node_handle_.param<int>  ("/aos/vert_scan_size"       , VERT_SCAN_SIZE, 4);
        node_handle_.param<int>  ("/aos/horz_scan_size"       , HORZ_SCAN_SIZE, 4);
        node_handle_.param<int>  ("/aos/horz_skip_size"       , HORZ_SKIP_SIZE, 4);
        node_handle_.param<int>  ("/aos/horz_extension_size"  , HORZ_EXTENSION_SIZE, 3);

        MIN_CLUSTER_SIZE = lidar_obstacle_detector::params::getFor<int>(node_handle_, "/cluster_size/min", "aos", 4);
        MAX_CLUSTER_SIZE = lidar_obstacle_detector::params::getFor<int>(node_handle_, "/cluster_size/max", "aos", 100);
        node_handle_.param<bool> ("/debug"           , DEBUG, false);

        float resolution = (float) (MAX_VERT_ANGLE - MIN_VERT_ANGLE) / (float)(VERT_SCAN-1);

        for(int i = 0; i < VERT_SCAN; i++)
            vert_angles_.push_back(MIN_VERT_ANGLE + i*resolution);

        // 对应官方能力：支持注入雷达真实垂直角表（如 RS-16 的非均匀光束分布）。
        // /lidar/vert_angles 长度等于 vert_scan 时替代上面的均匀角表
        std::vector<float> vert_angle_table;
        node_handle_.param<std::vector<float>>("/lidar/vert_angles", vert_angle_table, std::vector<float>());
        if (static_cast<int>(vert_angle_table.size()) == VERT_SCAN) {
            vert_angles_ = vert_angle_table;
            ROS_INFO("Using custom vertical angle table (%d entries)", VERT_SCAN);
        }

        range_mat_.resize(VERT_SCAN, vector<Point>(HORZ_SCAN));

        valid_cnt_.resize(VERT_SCAN, 0);
        nodes_.resize(VERT_SCAN, vector<AOSNode>());

        ROS_INFO("vert scan: %d", VERT_SCAN);
        ROS_INFO("horz scan: %d", HORZ_SCAN);
        ROS_INFO("min range: %f", MIN_RANGE);
        ROS_INFO("max range: %f", MAX_RANGE);
        ROS_INFO("horz merge thres: %f", HORZ_MERGE_THRES);
        ROS_INFO("vert merge thres: %f", VERT_MERGE_THRES);
        ROS_INFO("vert scan size: %d", VERT_SCAN_SIZE);
        ROS_INFO("horz skip size: %d", HORZ_SKIP_SIZE);
        ROS_INFO("horz scan size: %d", HORZ_SCAN_SIZE);
        ROS_INFO("horz extension size: %d", HORZ_EXTENSION_SIZE);
        ROS_INFO("downsample: %d", DOWNSAMPLE);
        ROS_INFO("Max vertical angle : %f", MAX_VERT_ANGLE);
        ROS_INFO("Min vertical angle : %f", MIN_VERT_ANGLE);
        ROS_INFO("Vertical resolution: %f", resolution);
        ROS_INFO("max_cluster_size: %d", MAX_CLUSTER_SIZE);
        ROS_INFO("min_cluster_size: %d", MIN_CLUSTER_SIZE);

    }

    template <typename T>
    boost::shared_ptr<pcl::PointCloud<T>> ObjectCluster<T>::segmentObjects(boost::shared_ptr<pcl::PointCloud<T>> cloud_in,
                                                                           vector<float> *vert_angles)
    {
        // 0. reset
        // 对应官方签名：可按调用覆盖垂直角表（空指针则沿用构造时的表）
        if (vert_angles != nullptr && !vert_angles->empty()) {
            vert_angles_ = *vert_angles;
        }
        max_label_ = 1;
        clusters_.clear();
        clusters_.push_back(empty_);
        clusters_.push_back(empty_);
        std::fill(valid_cnt_.begin(), valid_cnt_.end(), 0);
        std::for_each(range_mat_.begin(), range_mat_.end(), [](vector<Point>& inner_vec) {
            std::fill(inner_vec.begin(), inner_vec.end(), Point());
        });
        // 1. do spherical projection
        auto start = chrono::steady_clock::now();
        sphericalProjection(cloud_in);
        auto end = chrono::steady_clock::now();
        // cloud_out->points.resize(cloud_in->points.size());
        if (DEBUG) printf("Creating range map: %ld ms\n", chrono::duration_cast<chrono::milliseconds>(end-start).count());

        // 2. begin clustering
        start = chrono::steady_clock::now();
        for (int channel = 0; channel < VERT_SCAN; channel++) {
            auto horz_start = chrono::steady_clock::now();
            horizontalUpdate(channel);
            auto horz_end = chrono::steady_clock::now();
            auto vert_start = chrono::steady_clock::now();
            verticalUpdate(channel);
            auto vert_end = chrono::steady_clock::now();
            // printf("Channel %d: pt count: %d, node count: %d, horz: %ld ms, vert: %ld ms\n", channel, 
            //     valid_cnt_[channel], nodes_[channel].size(),
            //     chrono::duration_cast<chrono::milliseconds>(horz_end-horz_start).count(),
            //     chrono::duration_cast<chrono::milliseconds>(vert_end-vert_start).count());
        }
        end = chrono::steady_clock::now();
        if (DEBUG) printf("Processing clustering: %ld ms\n", chrono::duration_cast<chrono::milliseconds>(end-start).count());

        // 3. post-processing (clusters -> labels)
        start = chrono::steady_clock::now();
        boost::shared_ptr<pcl::PointCloud<T>> cloud_out = boost::make_shared<pcl::PointCloud<T>>();
        labelPointcloud(cloud_in, cloud_out);
        end = chrono::steady_clock::now();
        if (DEBUG) printf("Post-processing: %ld ms\n", chrono::duration_cast<chrono::milliseconds>(end-start).count());
        return cloud_out;
    }

    template <typename T>
    std::vector<boost::shared_ptr<pcl::PointCloud<T>>> ObjectCluster<T>::getClusterClouds() const
    {
        std::vector<boost::shared_ptr<pcl::PointCloud<T>>> cluster_clouds;
        for (size_t i = 0; i < clusters_.size(); i++) {
            const int point_size = static_cast<int>(std::distance(clusters_[i].begin(), clusters_[i].end()));
            if (point_size < MIN_CLUSTER_SIZE || point_size > MAX_CLUSTER_SIZE) continue;

            boost::shared_ptr<pcl::PointCloud<T>> cluster = boost::make_shared<pcl::PointCloud<T>>();
            cluster->points.reserve(point_size);
            const uint16_t cluster_id = static_cast<uint16_t>(cluster_clouds.size() + 1);
            for (auto &p : clusters_[i]) {
                if (!p->valid) continue;
                T pt;
                pt.x = p->x;
                pt.y = p->y;
                pt.z = p->z;
                pt.intensity = 0.0f;
                pt.label = 0;
                pt.id = cluster_id;  // 逐簇实例编号（供下游按 id 区分目标）
                cluster->points.push_back(pt);
            }
            cluster->width = static_cast<uint32_t>(cluster->points.size());
            cluster->height = 1;
            cluster->is_dense = true;
            cluster_clouds.push_back(cluster);
        }
        return cluster_clouds;
    }

    template <typename T>
    void ObjectCluster<T>::sphericalProjection(boost::shared_ptr<pcl::PointCloud<T>> cloud_in)
    {
        boost::shared_ptr<pcl::PointCloud<T>> valid_cloud = boost::make_shared<pcl::PointCloud<T>>();
        valid_cloud->points.reserve(cloud_in->points.size());
        int ring_idx = -1, row_idx = -1, col_idx = -1;
        float range;
        Point point;
        int range_chcker = 0;
        int valid_checker = 0;
        int count_range, count_downsample, count_out_of_row, count_out_of_col, count_out_of_mat;
        count_range = count_downsample = count_out_of_row = count_out_of_col = count_out_of_mat = 0;
        int count_pass = 0;
        for (size_t i = 0; i < cloud_in->points.size(); i++) {

            range = getRange(cloud_in->points[i]);
            if (range < MIN_RANGE || range > MAX_RANGE){
                count_range++;
                continue;
            }
            row_idx = getRowIdx(cloud_in->points[i]);
            if (row_idx % DOWNSAMPLE != 0) {
                count_downsample++;
                continue;
            }
            if (row_idx < 0 || row_idx >= VERT_SCAN) {
                count_out_of_row++;
                continue;
            }
            col_idx = getColIdx(cloud_in->points[i]);
            if (col_idx < 0 || col_idx >= HORZ_SCAN) {
                count_out_of_col++;
                continue;
            }
            if (range_mat_[row_idx][col_idx].valid){
                count_out_of_mat ++;
                continue;
            } else {
                count_pass++;
                point.x = cloud_in->points[i].x;
                point.y = cloud_in->points[i].y;
                point.z = cloud_in->points[i].z;
                point.valid = true;
                point.idx = valid_cloud->points.size();
                valid_cloud->points.push_back(cloud_in->points[i]);
                range_mat_[row_idx][col_idx] = point;
                assert(range_mat_[row_idx][col_idx].valid == true);
                valid_cnt_[row_idx]++;
            }
        }
        if (DEBUG) printf("Input cloud size: %d\n", (int)cloud_in->points.size());
        if (DEBUG) printf("Projected cloud size: %d\n", (int)valid_cloud->points.size());
        *cloud_in = *valid_cloud;
    }

    template <typename T>
    void ObjectCluster<T>::labelPointcloud(boost::shared_ptr<pcl::PointCloud<T>> cloud_in,
                                           boost::shared_ptr<pcl::PointCloud<T>> cloud_out)
    {
        num_clusters_ = 0;
        uint pt_cnt = 0;
        uint max = 2000;
        cloud_out->points.reserve(cloud_in->points.size());

        // generate random number
        std::vector<size_t> valid_indices;
        for (size_t i = 0; i < clusters_.size(); i++) {
            if (std::distance(clusters_[i].begin(), clusters_[i].end()) > 0) {
                valid_indices.push_back(i);
                num_clusters_++;
            }
        }
        std::list<uint16_t> l(num_clusters_);
        std::iota(l.begin(), l.end(), 1);
        std::vector<std::list<uint16_t>::iterator> v(l.size());
        std::iota(v.begin(), v.end(), l.begin());
        std::shuffle(v.begin(), v.end(), std::mt19937{std::random_device{}()}); 

        for (size_t i = 0; i < valid_indices.size(); i++) {
            uint16_t label = *v[i];
            size_t idx = valid_indices[i];
            int point_size = std::distance(clusters_[idx].begin(), clusters_[idx].end());             
            if (MIN_CLUSTER_SIZE && MAX_CLUSTER_SIZE) {
                if (point_size < MIN_CLUSTER_SIZE || point_size > MAX_CLUSTER_SIZE)
                    continue;
            }

            for (auto &p : clusters_[idx]) {
                if (p->valid) {
                    assert(cloud_in->points[p->idx].x == p->x);
                    assert(cloud_in->points[p->idx].y == p->y);
                    assert(cloud_in->points[p->idx].z == p->z);
                    // 恢复官方行为：输出点保留 intensity/label，并写入簇实例 id
                    T point = cloud_in->points[p->idx];
                    point.intensity = cloud_in->points[p->idx].intensity;
                    point.label = cloud_in->points[p->idx].label;
                    point.id = static_cast<uint16_t>(label);
                    cloud_out->points.emplace_back(point);
                    pt_cnt++;
                } else {
                    ROS_ERROR("point invalid");
                }
            }
        }
        // assert(cloud_in->points.size() == cloud_out->points.size());
        if (DEBUG) printf("# of cluster: %d, point: %d\n", num_clusters_, pt_cnt);
    }

    template <typename T>
    void ObjectCluster<T>::horizontalUpdate(int channel)
    {
        nodes_[channel].clear();
        // no point in the channel
        if (valid_cnt_[channel] <= 0){
            return;
        } 

        int first_valid_idx = -1;
        int last_valid_idx = -1;
        int start_pos = -1;
        int pre_pos = -1;
        int end_pos = -1;

        AOSNode node;
        bool first_node = false;
        for(int j = 0; j < HORZ_SCAN; j++) {
            if (!range_mat_[channel][j].valid) 
                continue;
            if (!first_node) {
                first_node = true;
                // update index
                first_valid_idx = j;
                start_pos = j;
                pre_pos = j;
                // update label
                max_label_++;
                clusters_.push_back(empty_);
                range_mat_[channel][j].label = max_label_;
                // push a new node
                node.start = start_pos;
                node.end = j;
                node.label = range_mat_[channel][j].label;
                nodes_[channel].push_back(node);
                clusters_[node.label].insert_after(clusters_[node.label].cbefore_begin(), &range_mat_[channel][j]);
            } else {
                auto &cur_pt = range_mat_[channel][j];
                auto &pre_pt = range_mat_[channel][pre_pos]; 
                if (pointDistance(cur_pt, pre_pt) < HORZ_MERGE_THRES) {
                    // update existing node
                    pre_pos = j; 
                    cur_pt.label = pre_pt.label;
                    nodes_[channel].back().end = j;
                } else { 
                    // update index
                    start_pos = j;
                    pre_pos = j;
                    // update label
                    max_label_++;
                    clusters_.push_back(empty_);
                    cur_pt.label = max_label_;
                    // push new node
                    node.start = start_pos;
                    node.end = j;
                    node.label = range_mat_[channel][j].label;
                    nodes_[channel].push_back(node);
                    assert(range_mat_[channel][j].label == cur_pt.label);
                }
                clusters_[cur_pt.label].insert_after(clusters_[cur_pt.label].cbefore_begin(), &range_mat_[channel][j]);
            }
        }
        last_valid_idx = pre_pos;

        // merge last and first points
        if (nodes_[channel].size() > 2) {
            auto &p_0 = range_mat_[channel][first_valid_idx];
            auto &p_l = range_mat_[channel][last_valid_idx];
            if (pointDistance(p_0, p_l) < HORZ_MERGE_THRES) {
                if (p_0.label == 0) 
                    printf("Ring merge to label 0\n");
                if (p_0.label != p_l.label) {
                    nodes_[channel].back().label = p_0.label;
                    mergeClusters(p_l.label, p_0.label);
                }
            }
        }

        // merge skipped nodes due to occlusion
        if (nodes_[channel].size() > 2) {
            uint16_t cur_label = 0, target_label = 0;
            for (size_t i = 0; i < nodes_[channel].size()-1; i++){
                for (size_t j = i+1; j < nodes_[channel].size(); j++) {
                    auto &node_i = nodes_[channel][i];
                    auto &node_j = nodes_[channel][j];

                    if (node_i.label == node_j.label)
                        continue;

                    int end_idx = node_i.end;
                    int start_idx = node_j.start;
                    float dist = pointDistance(range_mat_[channel][end_idx], range_mat_[channel][start_idx]);
                    if (dist < HORZ_MERGE_THRES) {
                        if (node_i.label > node_j.label) {
                            target_label = node_j.label;
                            cur_label = node_i.label;
                            node_i.label = target_label;
                        } else {
                            target_label = node_i.label;
                            cur_label = node_j.label;
                            node_j.label = target_label;
                        }
                        mergeClusters(cur_label, target_label);
                        // if (DEBUG)
                        //     printf("merge two labels despite occlusion: %d %d\n", cur_label, target_label);
                    }
                    if (j-i >= HORZ_SKIP_SIZE)
                        break; 
                }
            }
        }   
    }

    template <typename T>
    void ObjectCluster<T>::verticalUpdate(int channel)
    {
        // Iterate each point of this channel to update the labels.
        int point_size = valid_cnt_[channel];
        // Current scan line is emtpy, do nothing.
        if(point_size == 0) return;
        // Skip first scan line
        if(channel == 0) return;

        int prev_channel = channel - 1;

        for(int n = 0; n < nodes_[channel].size(); n++) {

            auto &cur_node = nodes_[channel][n];

            for (int l = prev_channel; l >= channel - VERT_SCAN_SIZE; l -= 1) {

                if (l < 0) // out of range
                    break;

                if (valid_cnt_[l] == 0) {
                    // if (DEBUG)
                    //     printf("No valid points in the channel\n");
                    continue;
                }

                // binary search lower bound
                // lower_bnd inclusive
                int N = nodes_[l].size();
                int first = 0;
                int last = N - 1;
                int lower_bnd = 0;
                int mid = 0;

                while (first <= last) {
                    mid = (first + last) / 2;
                    auto &prev_node = nodes_[l][mid];
                    if (overlap(cur_node, prev_node) || cur_node.end < prev_node.start){
                        lower_bnd = mid;
                        last = mid - 1;
                    } else {
                        first = mid + 1;
                    }
                } 

                // binary search upper bound
                // exclusive but gives -1 if end of list
                first = 0;
                last = N - 1;
                mid = 0;
                int upper_bnd = 0;

                while (first <= last) {
                    mid = (first + last) / 2;
                    auto &prev_node = nodes_[l][mid];
                    if (overlap(cur_node, prev_node) || prev_node.end < cur_node.start) {
                        upper_bnd = mid;
                        first = mid + 1;
                    } else {
                        last = mid - 1;
                    }
                }
                upper_bnd = upper_bnd + 1;

                // loop through overlapped nodes
                for (size_t idx = lower_bnd; idx < upper_bnd; idx++) {

                    auto &ovl_node = nodes_[l][idx];

                    if (ovl_node.label == cur_node.label) {
                        // if (DEBUG)
                        //     printf("same label: %d, %d\n", ovl_node.label, cur_node.label);
                        continue;
                    }

                    // if (DEBUG)
                    //     printf("overlapped: %d, %d\n", ovl_node.start, ovl_node.end);

                    int iter_start_idx = -1;
                    int iter_end_idx = -1;

                    if (ovl_node.start <= cur_node.start && cur_node.end <= ovl_node.end) { 
                        // cur_node inside prev_node
                        iter_start_idx = cur_node.start;
                        iter_end_idx = cur_node.end;
                    } else if (cur_node.start <= ovl_node.start && ovl_node.end <= cur_node.end) {
                        // prev_node inside cur_node 
                        iter_start_idx = ovl_node.start;
                        iter_end_idx = ovl_node.end;
                    } else if (cur_node.start < ovl_node.start && cur_node.end >= ovl_node.start && cur_node.end <= ovl_node.end) {
                        // tail of cur_node with head of prev_node 
                        iter_start_idx = ovl_node.start;
                        iter_end_idx = cur_node.end;
                    } else if (ovl_node.start <= cur_node.start && cur_node.start <= ovl_node.end && cur_node.end > ovl_node.end) {
                        // head of cur_node with tail of prev_node
                        iter_start_idx = cur_node.start;
                        iter_end_idx = ovl_node.end;
                    } else {
                        // overlapped within search window size, use euclidean distance directly
                        if (ovl_node.end < cur_node.start) {
                            if (nodeDistance(cur_node, ovl_node, range_mat_[channel][cur_node.start], range_mat_[l][ovl_node.end])) {
                                // if (DEBUG) {
                                //     printf("Merge by euclidean distance: cur: %f;%f;%f, prev: %f;%f;%f\n",
                                //             range_mat_[channel][cur_node.start].x, range_mat_[channel][cur_node.start].y, range_mat_[channel][cur_node.start].z,
                                //             range_mat_[l][ovl_node.end].x, range_mat_[l][ovl_node.end].y, range_mat_[l][ovl_node.end].z);
                                // }
                            }
                        } else if (cur_node.end < ovl_node.start) {
                            if (nodeDistance(cur_node, ovl_node, range_mat_[channel][cur_node.end], range_mat_[l][ovl_node.start])) {
                                // if (DEBUG) {
                                //     printf("Merge by euclidean distance: cur: %f;%f;%f, prev: %f;%f;%f\n",
                                //             range_mat_[channel][cur_node.end].x, range_mat_[channel][cur_node.end].y, range_mat_[channel][cur_node.end].z,
                                //             range_mat_[l][ovl_node.start].x, range_mat_[l][ovl_node.start].y, range_mat_[l][ovl_node.start].z);
                                // }
                            }
                        }
                        continue;
                    }

                    // if (DEBUG)
                    //     printf("overlapping: %d %d\n", iter_start_idx, iter_end_idx);

                    // iterate through overlapping indices
                    uint16_t cur_label = 0, target_label = 0;                
                    bool merged = false;
                    int cur_start_left = iter_start_idx;
                    int cur_start_right = iter_start_idx;
                    int cur_end_left = iter_end_idx;
                    int cur_end_right = iter_end_idx;

                    while (1) {
                        if (cur_start_right > cur_end_left && cur_start_left < iter_start_idx - HORZ_SCAN_SIZE && cur_end_right > iter_end_idx + HORZ_SCAN_SIZE) // end of search
                            break;
                        if (mergeNodes(cur_node, ovl_node, channel, l, cur_start_left))
                            break;
                        if (cur_start_left != cur_end_left) { // more than one overlapping cur_node point 
                            if (mergeNodes(cur_node, ovl_node, channel, l, cur_end_left))
                                break;
                        }
                        if (cur_start_left != cur_start_right) { // not the first iteration
                            if (mergeNodes(cur_node, ovl_node, channel, l, cur_start_right))
                                break;
                        }
                        if (cur_end_left != cur_end_right) { // not the first iteration
                            if (mergeNodes(cur_node, ovl_node, channel, l, cur_end_right))
                                break;
                        }
                        cur_start_left--;
                        cur_start_right++;
                        cur_end_left--;
                        cur_end_right++;
                    }
                }
            }
        }
    }

    template <typename T>
    bool ObjectCluster<T>::overlap(AOSNode &first_node, AOSNode &second_node)
    {
        int new_start = first_node.start - HORZ_EXTENSION_SIZE;
        int new_end = first_node.end + HORZ_EXTENSION_SIZE;
        if (new_start <= second_node.start && second_node.start <= new_end) 
            return true;
        else if (new_start <= second_node.end && second_node.end <= new_end)
            return true;
        else if (second_node.start <= new_start && new_end <= second_node.end)
            return true;
        return false;
    }

    template <typename T>
    bool ObjectCluster<T>::mergeNodes(AOSNode &first_node, AOSNode &second_node, int cur_channel, int prev_channel, int query_idx)
    {
        if (query_idx >= first_node.start && query_idx <= first_node.end) {
            if (range_mat_[cur_channel][query_idx].valid) {
                int left_idx = query_idx;
                int right_idx = query_idx;
                while (1) {
                    if (left_idx <= query_idx - HORZ_SCAN_SIZE && right_idx >= query_idx + HORZ_SCAN_SIZE)
                        break;

                    if (left_idx >= second_node.start && left_idx <= second_node.end && range_mat_[prev_channel][left_idx].valid) {
                        if (nodeDistance(first_node, second_node, range_mat_[cur_channel][query_idx], range_mat_[prev_channel][left_idx])) {
                            // if (DEBUG)
                            //     printf("query: %d, left_idx: %d\n", query_idx, left_idx); 
                            return true;
                        }
                    } 

                    if (right_idx <= second_node.end && right_idx >= second_node.start && range_mat_[prev_channel][right_idx].valid) {
                        if (nodeDistance(first_node, second_node, range_mat_[cur_channel][query_idx], range_mat_[prev_channel][right_idx])) {
                            // if (DEBUG)
                            //     printf("query: %d, right_idx: %d\n", query_idx, right_idx); 
                            return true;
                        }
                    }
                    left_idx--;
                    right_idx++;
                }
            }
        }
        return false;
    }

    template <typename T>
    float ObjectCluster<T>::pointDistance(Point pt1, Point pt2)
    {
        return sqrt((pt1.x - pt2.x)*(pt1.x-pt2.x) + (pt1.y-pt2.y)*(pt1.y-pt2.y));
    }

    template <typename T>
    bool ObjectCluster<T>::nodeDistance(AOSNode &first_node, AOSNode &second_node, Point &first_point, Point &second_point)
    {
        uint16_t cur_label, target_label = 0;

        if (first_node.label == second_node.label)
            return false;

        if (pointDistance(first_point, second_point) < VERT_MERGE_THRES) {
            // if (DEBUG) {
            //     printf("cur: %f;%f;%f, prev: %f;%f;%f distance: %f\n", first_point.x, first_point.y, first_point.z, second_point.x, second_point.y, second_point.z, pointDistance(first_point, second_point));
            //     printf("Two nodes merged: %d, %d\n", first_node.label, second_node.label);
            // }

            if (first_node.label > second_node.label) {
                cur_label = first_node.label;
                target_label = second_node.label;
                first_node.label = target_label;
            } else {
                cur_label = second_node.label;
                target_label = first_node.label;
                second_node.label = target_label;
            }
            mergeClusters(cur_label, target_label);
            return true;
        }
        return false;
    }

    template <typename T>
    float ObjectCluster<T>::getRange(T pt)
    {
        return sqrt(pt.x*pt.x+pt.y*pt.y+pt.z*pt.z);
    }

    template <typename T>
    int ObjectCluster<T>::getRowIdx(T pt)
    {
        float angle = atan2(pt.z, sqrt(pt.x*pt.x+pt.y*pt.y))*180/M_PI;
        auto iter_geq = std::lower_bound(vert_angles_.begin(), vert_angles_.end(), angle);
        int row_idx;

        if (iter_geq == vert_angles_.begin()) {
            row_idx = 0;
        } else if (iter_geq == vert_angles_.end()) {
            row_idx = vert_angles_.size() - 1;  // 超出表上界：钳到末行（原实现对 end() 解引用是未定义行为）
        } else {
            float a = *(iter_geq - 1);
            float b = *(iter_geq);
            if (fabs(angle-a) < fabs(angle-b)){
                row_idx = iter_geq - vert_angles_.begin() - 1;
            } else {
                row_idx = iter_geq - vert_angles_.begin();
            }
        }
        return row_idx;
    }

    template <typename T>
    int ObjectCluster<T>::getRowIdx(T pt, vector<float> vert_angles)
    {
        float angle = atan2(pt.z, sqrt(pt.x*pt.x+pt.y*pt.y))*180/M_PI;
        auto iter_geq = std::lower_bound(vert_angles.begin(), vert_angles.end(), angle);
        int row_idx;

        if (iter_geq == vert_angles.begin()) {
            row_idx = 0;
        } else if (iter_geq == vert_angles.end()) {
            row_idx = vert_angles.size() - 1;
        } else {
            float a = *(iter_geq - 1);
            float b = *(iter_geq);
            if (fabs(angle-a) < fabs(angle-b)){
                row_idx = iter_geq - vert_angles.begin() - 1;
            } else {
                row_idx = iter_geq - vert_angles.begin();
            }
        }
        return row_idx;
    }

    template <typename T>
    int ObjectCluster<T>::getColIdx(T pt)
    {
        float horizonAngle = atan2(pt.x, pt.y) * 180 / M_PI;
        static float ang_res_x = 360.0/float(HORZ_SCAN);
        int col_idx = -round((horizonAngle-90.0)/ang_res_x) + HORZ_SCAN/2;
        if (col_idx >= HORZ_SCAN)
            col_idx -= HORZ_SCAN;
        return col_idx;
    }

    template <typename T>
    int ObjectCluster<T>::getNumClusters()
    {
        return num_clusters_;
    }

    template <typename T>
    void ObjectCluster<T>::mergeClusters(uint16_t cur_label, uint16_t target_label)
    {
        if(cur_label == 0 || target_label == 0){
            printf("Error merging runs cur_label:%u target_label:%u", cur_label, target_label);
        }
        for(auto &p : clusters_[cur_label]){
            p->label = target_label;
        }
        clusters_[target_label].insert_after(clusters_[target_label].cbefore_begin(), clusters_[cur_label].begin(),clusters_[cur_label].end() );
        clusters_[cur_label].clear();
    }

}  // namespace travel

// 本工程全流水线只用 PointXYZILID 一种点类型：显式实例化，实现留在 .cpp（节点链接 travel 库即可）
template class travel::ObjectCluster<::PointXYZILID>;
