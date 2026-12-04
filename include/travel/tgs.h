#ifndef TRAVEL_GSEG_H
#define TRAVEL_GSEG_H
//
// Created by Minho Oh & Euigon Jung on 1/31/22.
// We really appreciate Hyungtae Lim and Prof. Hyun Myung! :)
//
// TRAVEL 地面分割 TGS（github.com/url-kaist/TRAVEL）：三角格网 + 节点级 PCA 地形建模 +
// 可通行图搜索（BFS）+ TGF 级地形精修。类模板声明；实现见 src/travel/tgs.cpp
//（对 PointXYZILID 显式实例化，节点直接链接 travel 库）

#include <vector>

#include <ros/ros.h>
#include <Eigen/Dense>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "lidar_obstacle_detector/param_utils.h"  // 共用参数（标量/按算法分项）读取

namespace travel {

    #define PTCLOUD_SIZE 132000
    #define NODEWISE_PTCLOUDSIZE 5000

    #define UNKNOWN 1
    #define NONGROUND 2
    #define GROUND 3

    template <typename PointType>
    bool point_z_cmp(PointType a, PointType b);

    struct TriGridIdx {
        int row, col, tri;
    };

    struct TriGridEdge {
        std::pair<TriGridIdx, TriGridIdx> Pair;
        bool is_traversable;
    };

    template <typename PointType>
    struct TriGridNode {
        int node_type;
        pcl::PointCloud<PointType> ptCloud;

        bool is_curr_data;
        
        // planar model
        Eigen::Vector3f normal;
        Eigen::Vector3f mean_pt;
        double d;

        Eigen::Vector3f singular_values;
        Eigen::Matrix3f eigen_vectors;
        double weight;

        double th_dist_d;
        double th_outlier_d;

        // graph_searching
        bool need_recheck;
        bool is_visited;
        bool is_rejection;
        int check_life;
        int depth;
    };

    struct TriGridCorner {
        double x, y;
        std::vector<double> zs;
        std::vector<double> weights;
    };

    template <typename PointType>
    using GridNode = std::vector<TriGridNode<PointType>>;

    template <typename PointType>
    using TriGridField = std::vector<std::vector<GridNode<PointType>>>;

    template <typename PointType>
    class TravelGroundSeg{
    private:
        
        ros::NodeHandle node_handle_;

        bool REFINE_MODE_;
        bool VIZ_MDOE_;
        
        double MAX_RANGE_;
        double MIN_RANGE_;
        double TGF_RESOLUTION_;

        int NUM_ITER_;
        int NUM_LRP_;
        int NUM_MIN_POINTS_;
        
        double TH_SEEDS_;
        double TH_DIST_;
        double TH_OUTLIER_;
        
        double TH_NORMAL_;
        double TH_WEIGHT_;
        double TH_LCC_NORMAL_SIMILARITY_;
        double TH_LCC_PLANAR_MODEL_DIST_;
        double TH_OBSTACLE_HEIGHT_;

        TriGridField<PointType> trigrid_field_;
        std::vector<TriGridEdge> trigrid_edges_;
        std::vector<std::vector<TriGridCorner>> trigrid_corners_;
        std::vector<std::vector<TriGridCorner>> trigrid_centers_;

        pcl::PointCloud<PointType> empty_cloud_;
        TriGridNode<PointType>  empty_trigrid_node_;
        GridNode<PointType> empty_grid_nodes_;
        TriGridCorner empty_trigrid_corner_;
        TriGridCorner empty_trigrid_center_;

        pcl::PointCloud<PointType> ptCloud_tgfwise_ground_;
        pcl::PointCloud<PointType> ptCloud_tgfwise_nonground_;
        pcl::PointCloud<PointType> ptCloud_tgfwise_outliers_;
        pcl::PointCloud<PointType> ptCloud_tgfwise_obstacle_;
        pcl::PointCloud<PointType> ptCloud_nodewise_ground_;
        pcl::PointCloud<PointType> ptCloud_nodewise_nonground_;
        pcl::PointCloud<PointType> ptCloud_nodewise_outliers_;
        pcl::PointCloud<PointType> ptCloud_nodewise_obstacle_;

        pcl::PointCloud<PointType> ptCloud_nodewise_nonground_tmp;
        pcl::PointCloud<PointType> ptCloud_nodewise_ground_tmp;
        pcl::PointCloud<PointType> ptCloud_nodewise_obstacle_tmp;

    public:
        TravelGroundSeg(ros::NodeHandle *nh);

        // Converted inputs to Eigen::Vector3d so that we can feed Open3D vectors in
        std::pair<pcl::PointCloud<PointType>, pcl::PointCloud<PointType>> estimateGround(const pcl::PointCloud<PointType>& cloud_in);

        TriGridIdx getTriGridIdx(const float& x_in, const float& y_in);

        TriGridNode<PointType> getTriGridNode(const float& x_in, const float& y_in);

        TriGridNode<PointType> getTriGridNode(const TriGridIdx& tgf_idx);

        bool is_traversable(const float& x_in, const float& y_in);

        pcl::PointCloud<PointType> getObstaclePC();

    private:
        double tgf_max_x, tgf_max_y, tgf_min_x, tgf_min_y;
        double rows_, cols_;

        void initTriGridField(TriGridField<PointType>& tgf_in);
        void initTriGridCorners(std::vector<std::vector<TriGridCorner>>& trigrid_corners_in,
                                std::vector<std::vector<TriGridCorner>>& trigrid_centers_in);
        void clearTriGridField(TriGridField<PointType> &tgf_in);
        void clearTriGridCorners(std::vector<std::vector<TriGridCorner>>& trigrid_corners_in,
                                std::vector<std::vector<TriGridCorner>>& trigrid_centers_in);
        double xy_2Dradius(double x, double y);
        bool filterPoint(const PointType &pt_in);
        void embedCloudToTriGridField(const pcl::PointCloud<PointType>& cloud_in, TriGridField<PointType>& tgf_out);
        void extractInitialSeeds(const pcl::PointCloud<PointType>& p_sorted, pcl::PointCloud<PointType>& init_seeds);
        void estimatePlanarModel(const pcl::PointCloud<PointType>& ground_in, TriGridNode<PointType>& node_out);
        void modelPCAbasedTerrain(TriGridNode<PointType>& node_in);
        double calcNodeWeight(const TriGridNode<PointType>& node_in);
        void modelNodeWiseTerrain(TriGridField<PointType>& tgf_in);
        void findDominantNode(const TriGridField<PointType>& tgf_in, TriGridIdx& node_idx_out);
        void searchNeighborNodes(const TriGridIdx &cur_idx, std::vector<TriGridIdx> &neighbor_idxs);
        void searchAdjacentNodes(const TriGridIdx &cur_idx, std::vector<TriGridIdx> &adjacent_idxs);
        bool LocalConvecityConcavity(const TriGridField<PointType> &tgf, const TriGridIdx &cur_node_idx, const TriGridIdx &neighbor_idx,
                                    double & thr_local_normal, double & thr_local_dist);
        void BreadthFirstTraversableGraphSearch(TriGridField<PointType>& tgf_in);
        double getCornerWeight(const TriGridNode<PointType>& node_in, const pcl::PointXYZ &tgt_corner);
        void setTGFCornersCenters(const TriGridField<PointType>& tgf_in,
                                std::vector<std::vector<TriGridCorner>>& trigrid_corners_out,
                                std::vector<std::vector<TriGridCorner>>& trigrid_centers_out);
        TriGridCorner getMeanCorner(const TriGridCorner &corners_in);
        void updateTGFCornersCenters(std::vector<std::vector<TriGridCorner>>& trigrid_corners_out,
                                    std::vector<std::vector<TriGridCorner>>& trigrid_centers_out);
        Eigen::Vector3f convertCornerToEigen(TriGridCorner &corner_in);
        void revertTraversableNodes(std::vector<std::vector<TriGridCorner>>& trigrid_corners_in,
                                    std::vector<std::vector<TriGridCorner>>& trigrid_centers_in,
                                    TriGridField<PointType>& tgf_out);
        void fitTGFWiseTraversableTerrainModel(TriGridField<PointType>& tgf,
                                            std::vector<std::vector<TriGridCorner>>& trigrid_corners,
                                            std::vector<std::vector<TriGridCorner>>& trigrid_centers);
        void segmentNodeGround(const TriGridNode<PointType>& node_in,
                                pcl::PointCloud<PointType>& node_ground_out,
                                pcl::PointCloud<PointType>& node_nonground_out,
                                pcl::PointCloud<PointType>& node_obstacle_out,
                                pcl::PointCloud<PointType>& node_outlier_out);
        void segmentTGFGround(const TriGridField<PointType>& tgf_in,
                        pcl::PointCloud<PointType>& ground_cloud_out,
                        pcl::PointCloud<PointType>& nonground_cloud_out,
                        pcl::PointCloud<PointType>& obstacle_cloud_out,
                        pcl::PointCloud<PointType>& outlier_cloud_out);
        void segmentTGFGround_developing(const TriGridField<PointType>& tgf_in,
                        pcl::PointCloud<PointType>& ground_cloud_out,
                        pcl::PointCloud<PointType>& nonground_cloud_out,
                        pcl::PointCloud<PointType>& obstacle_cloud_out,
                        pcl::PointCloud<PointType>& outlier_cloud_out);
    };
}

#endif
