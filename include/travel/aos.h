#ifndef TRAVEL_OSEG_H
#define TRAVEL_OSEG_H
//
// Created by Minho Oh & Euigon Jung on 1/31/22.
// We really appreciate Hyungtae Lim and Prof. Hyun Myung! :)
//
// TRAVEL 障碍物聚类 AOS（github.com/url-kaist/TRAVEL）：球面距离图像 + 水平/垂直游程图聚类。
// 类模板声明；实现见 src/travel/aos.cpp（对 PointXYZILID 显式实例化）

#include <vector>
#include <forward_list>

#include <ros/ros.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/common/io.h>

#include "lidar_obstacle_detector/param_utils.h"  // 共用参数（标量/按算法分项）读取

namespace travel {

    class AOSNode {
        public:
            // 对齐官方 main 修复：零初始化，避免未初始化成员泄漏栈垃圾
            uint start = 0;
            uint end = 0;
            int label;

            AOSNode() : label(-1) {}
    };

    class Point {
        public:
        // 对齐官方 main 修复：零初始化，保证相同输入跨运行结果一致
            float x = 0.0f, y = 0.0f, z = 0.0f;
            uint idx = 0;
            bool valid = false;
            int label = 0;
    };

    template <typename T>
    class ObjectCluster {
        private:
            ros::NodeHandle node_handle_;
            uint16_t max_label_;
            std::vector<std::forward_list<Point*>> clusters_;
            std::forward_list<Point*> empty_;
            std::vector<int> valid_cnt_;
            std::vector<std::vector<AOSNode>> nodes_;
            std::vector<float> vert_angles_;
            std::vector<std::vector<Point>> range_mat_;
            std::vector<std::vector<Point>> emptyrange_mat_;

            // parameters
            int VERT_SCAN;
            int HORZ_SCAN;
            float MIN_RANGE;
            float MAX_RANGE;
            float HORZ_MERGE_THRES;
            float VERT_MERGE_THRES;
            int VERT_SCAN_SIZE;
            int HORZ_SCAN_SIZE;
            int HORZ_SKIP_SIZE;
            int HORZ_EXTENSION_SIZE;
            int DOWNSAMPLE;
            float MIN_VERT_ANGLE;
            float MAX_VERT_ANGLE;
            int MIN_CLUSTER_SIZE;
            int MAX_CLUSTER_SIZE;
            bool DEBUG;
       
            int num_clusters_ = 0;
            // test
            // std::vector<std::vector<std::vector<std::pair<float, float>>>> point_angle_;

        public:
            ObjectCluster(ros::NodeHandle *nh);

            ~ObjectCluster() {}

            boost::shared_ptr<pcl::PointCloud<T>> segmentObjects(boost::shared_ptr<pcl::PointCloud<T>> cloud_in,
                                                                std::vector<float> *vert_angles = nullptr);

            // @brief Extract per-cluster point clouds from the internal clustering result.
            //        Clusters smaller than MIN_CLUSTER_SIZE or larger than MAX_CLUSTER_SIZE are skipped,
            //        mirroring the size filter in labelPointcloud().
            // @return vector of cluster clouds (width = size, height = 1, is_dense = true)
            std::vector<boost::shared_ptr<pcl::PointCloud<T>>> getClusterClouds() const;

        private:
            void sphericalProjection(boost::shared_ptr<pcl::PointCloud<T>> cloud_in);
            void labelPointcloud(boost::shared_ptr<pcl::PointCloud<T>> cloud_in,
                                boost::shared_ptr<pcl::PointCloud<T>> cloud_out);
            void horizontalUpdate(int channel);
            void verticalUpdate(int channel);
            bool overlap(AOSNode &first_node, AOSNode &second_node);
            bool mergeNodes(AOSNode &first_node, AOSNode &second_node, int cur_channel, int prev_channel, int query_idx);
            float pointDistance(Point pt1, Point pt2);
            bool nodeDistance(AOSNode &first_node, AOSNode &second_node, Point &first_point, Point &second_point);
            float getRange(T pt);
            int getRowIdx(T pt);
            int getRowIdx(T pt, std::vector<float> vert_angles);
            int getColIdx(T pt);
            int getNumClusters();
            void mergeClusters(uint16_t cur_label, uint16_t target_label);
    };
}

#endif
