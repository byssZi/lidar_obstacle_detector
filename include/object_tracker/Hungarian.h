/**
 * @file        Hungarian.h
 * @brief       匈牙利算法（Hungarian Algorithm）头文件
 * @details     实现了解决指派问题（Assignment Problem）的匈牙利算法（又称Munkres算法）。
 *              该算法可在O(n³)时间复杂度内求解二分图的最优匹配问题，广泛应用于
 *              多目标跟踪中的数据关联（Data Association）阶段。
 * @author      Cui
 * @date        2026/07/17
 * @version     v1.00
 */
#ifndef HUNGARIAN_H
#define HUNGARIAN_H

#include <iostream>
#include <vector>

using namespace std;

/**
 * @class   HungarianAlgorithm
 * @brief   匈牙利算法求解器
 * @details 封装了匈牙利算法（Munkres/Kuhn-Munkres算法）的完整实现，
 *          通过多步骤迭代求解代价矩阵的最优指派方案。
 *          算法步骤：step1 → step2a → step2b → step3 → step4 → step5（循环至收敛）
 */
class HungarianAlgorithm
{
public:
    /** @brief 默认构造函数 */
    HungarianAlgorithm();

    /** @brief 析构函数 */
    ~HungarianAlgorithm();

    /**
     * @brief   求解指派问题的对外接口
     * @param   DistMatrix  输入：M×N 代价矩阵（元素必须非负）
     * @param   Assignment  输出：长度为 M 的指派向量，Assignment[i]=j 表示第 i 行指派给第 j 列
     * @return  double      最优指派的总代价（cost）
     * @note    代价矩阵按列优先（MATLAB风格）存储：distMatrixIn[i + nRows * j]
     */
    double Solve(vector<vector<double>>& DistMatrix, vector<int>& Assignment);

private:
    /**
     * @brief   求解指派问题最优解的核心函数（Munkres算法实现）
     * @param   assignment  输出指派结果
     * @param   cost        输出最优总代价
     * @param   distMatrixIn 输入代价矩阵（列优先存储）
     * @param   nOfRows     矩阵行数（通常为track数量）
     * @param   nOfColumns  矩阵列数（通常为detection数量）
     */
    void assignmentoptimal(int* assignment, double* cost, double* distMatrix, int nOfRows, int nOfColumns);

    /** @brief 根据星标矩阵构造最终的指派向量 */
    void buildassignmentvector(int* assignment, bool* starMatrix, int nOfRows, int nOfColumns);

    /** @brief 根据星标矩阵计算指派方案的总代价 */
    void computeassignmentcost(int* assignment, double* cost, double* distMatrix, int nOfRows);

    /** @brief 步骤2a：用最少的行线覆盖所有含星标零的列 */
    void step2a(int* assignment, double* distMatrix, bool* starMatrix, bool* newStarMatrix,
                bool* primeMatrix, bool* coveredColumns, bool* coveredRows,
                int nOfRows, int nOfColumns, int minDim);

    /** @brief 步骤2b：检查覆盖列数是否等于minDim，是则算法终止，否则进入步骤3 */
    void step2b(int* assignment, double* distMatrix, bool* starMatrix, bool* newStarMatrix,
                bool* primeMatrix, bool* coveredColumns, bool* coveredRows,
                int nOfRows, int nOfColumns, int minDim);

    /** @brief 步骤3：寻找未被覆盖的零元素并做素标（prime），根据情况跳转到步骤4或步骤5 */
    void step3(int* assignment, double* distMatrix, bool* starMatrix, bool* newStarMatrix,
               bool* primeMatrix, bool* coveredColumns, bool* coveredRows,
               int nOfRows, int nOfColumns, int minDim);

    /** @brief 步骤4：构造交替路径序列，更新星标矩阵，清除素标和行覆盖 */
    void step4(int* assignment, double* distMatrix, bool* starMatrix, bool* newStarMatrix,
               bool* primeMatrix, bool* coveredColumns, bool* coveredRows,
               int nOfRows, int nOfColumns, int minDim, int row, int col);

    /** @brief 步骤5：找到未被覆盖元素中的最小值 h，调整代价矩阵后返回步骤3 */
    void step5(int* assignment, double* distMatrix, bool* starMatrix, bool* newStarMatrix,
               bool* primeMatrix, bool* coveredColumns, bool* coveredRows,
               int nOfRows, int nOfColumns, int minDim);
};

#endif
