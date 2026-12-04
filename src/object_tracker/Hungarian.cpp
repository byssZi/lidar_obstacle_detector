/**
 * @file        Hungarian.cpp
 * @brief       匈牙利算法（Hungarian Algorithm / Munkres Algorithm）实现
 * @details     实现了求解指派问题（Assignment Problem）的匈牙利算法。
 *              在N×M代价矩阵上寻找最小代价的一对一匹配方案，时间复杂度O(n³)。
 *
 *              算法核心思想：
 *              1. 行/列归约：每行减去行最小值（或每列减去列最小值），保证非负
 *              2. 星标零（Starred Zero）：标记独立零元素（每行每列最多一个）
 *              3. 素标零（Primed Zero）：在未被覆盖的区域标记候选零
 *              4. 交替路径：当无法覆盖所有行/列时，通过交替路径重新分配匹配
 *              5. 矩阵调整：找到未覆盖区域最小值，调整矩阵后继续迭代
 *
 *              本实现参考了MATLAB中的匈牙利算法C++实现，使用列优先存储
 *              （MATLAB风格）：索引公式为 distMatrix[row + nOfRows * col]。
 *
 *              在多目标跟踪中的应用场景：将检测结果和跟踪目标之间的关联问题
 *              建模为指派问题，使用匈牙利算法求解最优匹配方案。
 *
 * @author      Cui
 * @date        2026/07/17
 * @version     v1.00
 */
#include <stdlib.h>
// 提供 DBL_MAX（double类型的最大值）
#include <cfloat>
// 提供 fabs()（浮点绝对值）
#include <cmath>
#include "object_tracker/Hungarian.h"

/** @brief 默认构造函数 */
HungarianAlgorithm::HungarianAlgorithm() {}

/** @brief 析构函数 */
HungarianAlgorithm::~HungarianAlgorithm() {}

// =========================================================================
// Solve - 匈牙利算法求解的统一对外接口
// =========================================================================

/**
 * @brief   求解指派问题的统一包装函数
 * @param   DistMatrix  输入：M×N代价矩阵（元素必须非负）
 * @param   Assignment  输出：长度为M的指派向量，Assignment[i]=j
 * @return  double      最优指派的总代价
 * @note    对输入矩阵进行校验（inf/nan检查、空矩阵检查），
 *          将矩阵转换为列优先存储格式后调用核心求解函数。
 */
double HungarianAlgorithm::Solve(vector<vector<double>>& DistMatrix,
                                 vector<int>& Assignment)
{
    // ===== 输入校验：检查代价矩阵是否包含 inf 或 nan 值 =====
    bool has_invalid_value = false;
    for (const auto& row : DistMatrix) {
        for (const auto& value : row) {
            if (std::isinf(value) || std::isnan(value)) {
                has_invalid_value = true;
            }
        }
    }

    if (has_invalid_value) {
        std::cout << "Cost matrix contains inf or nan values. Exiting." << std::endl;
        // 返回-1表示求解失败
        return -1;
    }

    // ===== 矩阵维度检查 =====
    unsigned int nRows = DistMatrix.size();
    unsigned int nCols = DistMatrix[0].size();
    if (DistMatrix.size() == 0) { return -1; }

    // ===== 分配列优先存储的代价矩阵和工作数组 =====
    double* distMatrixIn = new double[nRows * nCols];
    int* assignment = new int[nRows];
    double cost = 0.0;

    // ===== 将二维矩阵转换为一维列优先（MATLAB风格）存储 =====
    // 列优先存储：元素 [i][j] 存储在 distMatrixIn[i + nRows * j]
    // 示例：矩阵 [1 2; 3 4] 存储为 [1, 3, 2, 4]（非行优先 [1, 2, 3, 4]）
    for (unsigned int i = 0; i < nRows; i++) {
        for (unsigned int j = 0; j < nCols; j++) {
            distMatrixIn[i + nRows * j] = DistMatrix[i][j];
        }
    }

    // ===== 调用核心求解函数（Munkres算法实现）=====
    assignmentoptimal(assignment, &cost, distMatrixIn, nRows, nCols);

    // ===== 将求解结果复制到输出参数 =====
    Assignment.clear();
    for (unsigned int r = 0; r < nRows; r++) {
        Assignment.push_back(assignment[r]);
    }

    // ===== 释放动态分配的内存 =====
    delete[] distMatrixIn;
    delete[] assignment;
    return cost;
}

// =========================================================================
// assignmentoptimal - Munkres算法的核心实现
// =========================================================================

/**
 * @brief   使用Munkres算法求解指派问题最优解（核心实现）
 * @param   assignment  输出指派结果数组（assignment[row] = col）
 * @param   cost        输出最优总代价
 * @param   distMatrixIn 输入代价矩阵（列优先存储，元素必须非负）
 * @param   nOfRows     矩阵行数（通常为track数量）
 * @param   nOfColumns  矩阵列数（通常为detection数量）
 *
 * @note    算法主流程（6大步骤）：
 *          Step 0: 初始化，分配星标/素标/覆盖等辅助矩阵
 *          Step 1: 行归约（行数≤列数时）或列归约（行数>列数时）
 *          Step 2a: 对每列中第一个星标零所在列设置覆盖
 *          Step 2b: 若覆盖列数==minDim则算法完成，否则进入Step 3
 *          Step 3: 寻找未覆盖零 → 素标 → 根据行内是否有星标零跳转Step 4/5
 *          Step 4: 构造交替路径，重排星标零，回到Step 2a
 *          Step 5: 找到未覆盖区域最小值h，调整代价矩阵，回到Step 3
 */
void HungarianAlgorithm::assignmentoptimal(int* assignment, double* cost,
                                           double* distMatrixIn,
                                           int nOfRows, int nOfColumns)
{
    // [GJB_8114 R-1-11-2] 修改：指针变量显式初始化为nullptr，避免隐含依赖系统缺省值
    double* distMatrix = nullptr;
    double* distMatrixTemp = nullptr;
    double* distMatrixEnd = nullptr;
    double* columnEnd = nullptr;
    double value = 0.0;
    double minValue = 0.0;

    // 列覆盖标记（true=该列被覆盖）
    bool* coveredColumns = nullptr;
    // 行覆盖标记（true=该行被覆盖）
    bool* coveredRows = nullptr;
    // 星标零矩阵（true=该位置有星标零）
    bool* starMatrix = nullptr;
    // 新星标零矩阵（步骤4中的临时矩阵）
    bool* newStarMatrix = nullptr;
    // 素标零矩阵（true=该位置有素标零）
    bool* primeMatrix = nullptr;

    // 矩阵元素总数 = nOfRows * nOfColumns
    int nOfElements;
    // minDim = min(nOfRows, nOfColumns)
    int minDim;
    int row, col;

    /* ===== 步骤0：初始化 ===== */
    *cost = 0;
    for (row = 0; row < nOfRows; row++) {
        // -1表示未指派
        assignment[row] = -1;
    }

    /* ===== 创建代价矩阵的工作副本 ===== */
    /* 同时检查矩阵所有元素是否非负 */
    nOfElements = nOfRows * nOfColumns;

    // 使用 calloc 分配并初始化为零（确保所有元素从0开始）
    distMatrix = (double*)calloc(nOfElements, sizeof(double));
    // 指向末尾的指针（用于遍历边界）
    distMatrixEnd = distMatrix + nOfElements;

    // 复制输入矩阵到工作副本
    for (row = 0; row < nOfElements; row++) {
        value = distMatrixIn[row];
        if (value < 0) {
            cerr << "All matrix elements have to be non-negative." << endl;
        }
        distMatrix[row] = value;
    }

    /* ===== 分配辅助矩阵内存（全部使用calloc初始化为0/false）===== */
    coveredColumns = (bool*)calloc(nOfColumns, sizeof(bool));
    coveredRows = (bool*)calloc(nOfRows, sizeof(bool));
    starMatrix = (bool*)calloc(nOfElements, sizeof(bool));
    primeMatrix = (bool*)calloc(nOfElements, sizeof(bool));
    // 步骤4中使用
    newStarMatrix = (bool*)calloc(nOfElements, sizeof(bool));

    /* ===== 步骤1：行归约或列归约 ===== */
    if (nOfRows <= nOfColumns) {
        // ---------- 情况A：行数 ≤ 列数，进行行归约 ----------
        minDim = nOfRows;

        for (row = 0; row < nOfRows; row++) {
            /* ----- 找到当前行的最小值 ----- */
            // 起始索引 = 行首
            size_t idx = row;
            minValue = distMatrix[idx];
            // 跳到下一行（列优先存储）
            idx += nOfRows;
            // 基于索引的while循环遍历该行所有列
            while (idx < static_cast<size_t>(nOfElements)) {
                value = distMatrix[idx];
                if (value < minValue) {
                    minValue = value;
                }
                // 每次增加nOfRows跳转到下一个列
                idx += nOfRows;
            }

            /* ----- 从该行每个元素中减去行最小值 ----- */
            idx = row;
            while (idx < static_cast<size_t>(nOfElements)) {
                distMatrix[idx] -= minValue;
                idx += nOfRows;
            }
        }

        /* ===== 步骤1和2a：找到每列的第一个零并做星标 ===== */
        for (row = 0; row < nOfRows; row++) {
            for (col = 0; col < nOfColumns; col++) {
                // 检查元素是否为零（考虑浮点精度）
                if (fabs(distMatrix[row + nOfRows * col]) < DBL_EPSILON) {
                    // 仅在该列尚未被覆盖（该列无星标零）时设置星标
                    if (!coveredColumns[col]) {
                        starMatrix[row + nOfRows * col] = true;
                        coveredColumns[col] = true;
                        // 每行只设置一个星标零
                        break;
                    }
                }
            }
        }
    } else {
        // ---------- 情况B：行数 > 列数，进行列归约 ----------
        minDim = nOfColumns;

        for (col = 0; col < nOfColumns; col++) {
            /* ----- 找到当前列的最小值 ----- */
            int r = 0;
            minValue = distMatrix[r + nOfRows * col];
            r = 1;
            // 遍历该列所有行
            while (r < nOfRows) {
                value = distMatrix[r + nOfRows * col];
                if (value < minValue) {
                    minValue = value;
                }
                ++r;
            }

            /* ----- 从该列每个元素中减去列最小值 ----- */
            r = 0;
            while (r < nOfRows) {
                distMatrix[r + nOfRows * col] -= minValue;
                ++r;
            }
        }

        /* ===== 步骤1和2a：找到每行的第一个零并做星标 ===== */
        for (col = 0; col < nOfColumns; col++) {
            for (row = 0; row < nOfRows; row++) {
                if (fabs(distMatrix[row + nOfRows * col]) < DBL_EPSILON) {
                    if (!coveredRows[row]) {
                        starMatrix[row + nOfRows * col] = true;
                        coveredColumns[col] = true;
                        coveredRows[row] = true;
                        break;
                    }
                }
            }
        }
        // 清除行覆盖标记（步骤2a中临时使用）
        for (row = 0; row < nOfRows; row++) {
            coveredRows[row] = false;
        }
    }

    /* ===== 进入步骤2b（检查终止条件，否则继续迭代）===== */
    step2b(assignment, distMatrix, starMatrix, newStarMatrix, primeMatrix,
           coveredColumns, coveredRows, nOfRows, nOfColumns, minDim);

    /* ===== 计算最终代价并移除无效指派 ===== */
    computeassignmentcost(assignment, cost, distMatrixIn, nOfRows);

    /* ===== 释放所有动态分配的内存 ===== */
    free(distMatrix);
    free(coveredColumns);
    free(coveredRows);
    free(starMatrix);
    free(primeMatrix);
    free(newStarMatrix);

    return;
}

// =========================================================================
// buildassignmentvector - 根据星标矩阵构造指派向量
// =========================================================================

/**
 * @brief   根据星标零矩阵构造最终的指派方案向量
 * @param   assignment  输出：assignment[row] = col（该行指派的列号，从0开始）
 * @param   starMatrix  星标零矩阵
 * @param   nOfRows     矩阵行数
 * @param   nOfColumns  矩阵列数
 */
void HungarianAlgorithm::buildassignmentvector(int* assignment, bool* starMatrix,
                                               int nOfRows, int nOfColumns)
{
    int row, col;

    for (row = 0; row < nOfRows; row++) {
        for (col = 0; col < nOfColumns; col++) {
            // 找到该行中星标零所在的列
            if (starMatrix[row + nOfRows * col]) {
                // C++风格：列号从0开始
                assignment[row] = col;
                // 每行只有一个星标零
                break;
            }
        }
    }
}

// =========================================================================
// computeassignmentcost - 计算指派方案的总代价
// =========================================================================

/**
 * @brief   根据原始代价矩阵计算当前指派方案的总代价
 * @param   assignment  指派方案
 * @param   cost        输出总代价
 * @param   distMatrix  原始代价矩阵（列优先存储）
 * @param   nOfRows     行数
 * @note    使用原始（未归约的）代价矩阵计算真实代价
 */
void HungarianAlgorithm::computeassignmentcost(int* assignment, double* cost,
                                               double* distMatrix, int nOfRows)
{
    int row, col;

    for (row = 0; row < nOfRows; row++) {
        col = assignment[row];
        // 仅计算有效指派（col >= 0）的代价
        if (col >= 0) {
            *cost += distMatrix[row + nOfRows * col];
        }
    }
}

// =========================================================================
// step2a - 用最少的列线覆盖所有含星标零的列
// =========================================================================

/**
 * @brief   步骤2a：覆盖所有含有星标零的列
 * @note    对每一列检查是否包含星标零，若是则标记该列为已覆盖。
 *          完成后进入步骤2b检查算法是否终止。
 */
void HungarianAlgorithm::step2a(int* assignment, double* distMatrix,
                                bool* starMatrix, bool* newStarMatrix,
                                bool* primeMatrix, bool* coveredColumns,
                                bool* coveredRows,
                                int nOfRows, int nOfColumns, int minDim)
{
    // [GJB_8114 R-1-11-2] 修改：指针变量显式初始化为nullptr，避免隐含依赖系统缺省值
    bool* starMatrixTemp = nullptr;
    bool* columnEnd = nullptr;
    int col;

    /* ===== 扫描每一列，若该列含有星标零则覆盖该列 ===== */
    for (col = 0; col < nOfColumns; col++) {
        int r = 0;
        // 基于索引的while循环遍历该列的所有行
        while (r < nOfRows) {
            if (starMatrix[r + nOfRows * col]) {
                // 标记该列为已覆盖
                coveredColumns[col] = true;
                // 找到一个星标零即可
                break;
            }
            ++r;
        }
    }

    /* ===== 进入步骤2b：检查覆盖列数是否等于minDim ===== */
    step2b(assignment, distMatrix, starMatrix, newStarMatrix, primeMatrix,
           coveredColumns, coveredRows, nOfRows, nOfColumns, minDim);
}

// =========================================================================
// step2b - 检查算法终止条件
// =========================================================================

/**
 * @brief   步骤2b：检查是否所有列（或行）都已被覆盖
 * @note    若覆盖列数 == minDim，则算法成功终止，构造最终指派方案；
 *          否则进入步骤3继续迭代寻找更多匹配。
 */
void HungarianAlgorithm::step2b(int* assignment, double* distMatrix,
                                bool* starMatrix, bool* newStarMatrix,
                                bool* primeMatrix, bool* coveredColumns,
                                bool* coveredRows,
                                int nOfRows, int nOfColumns, int minDim)
{
    int col, nOfCoveredColumns;

    /* ===== 统计被覆盖的列数 ===== */
    nOfCoveredColumns = 0;
    for (col = 0; col < nOfColumns; col++) {
        if (coveredColumns[col]) {
            nOfCoveredColumns++;
        }
    }

    if (nOfCoveredColumns == minDim) {
        /* ===== 算法结束：覆盖数达到minDim，星标零数量已最大化 ===== */
        buildassignmentvector(assignment, starMatrix, nOfRows, nOfColumns);
    } else {
        /* ===== 继续迭代：进入步骤3寻找更多可匹配的零元素 ===== */
        step3(assignment, distMatrix, starMatrix, newStarMatrix, primeMatrix,
              coveredColumns, coveredRows, nOfRows, nOfColumns, minDim);
    }
}

// =========================================================================
// step3 - 寻找未被覆盖的零元素并做素标
// =========================================================================

/**
 * @brief   步骤3：在未被覆盖的区域中寻找零元素
 * @note    核心逻辑：
 *          1. 在未被覆盖的行和列中寻找零元素
 *          2. 对找到的零元素做素标（Prime）
 *          3. 若该行已有星标零 → 覆盖该行、取消覆盖该星标零所在列、继续搜索
 *          4. 若该行无星标零 → 进入步骤4（交替路径）
 *          5. 若未覆盖区域无零元素 → 进入步骤5（调整代价矩阵）
 */
void HungarianAlgorithm::step3(int* assignment, double* distMatrix,
                               bool* starMatrix, bool* newStarMatrix,
                               bool* primeMatrix, bool* coveredColumns,
                               bool* coveredRows,
                               int nOfRows, int nOfColumns, int minDim)
{
    // 是否找到未覆盖的零元素
    bool zerosFound;
    int row, col, starCol;

    zerosFound = true;
    while (zerosFound) {
        zerosFound = false;

        // 扫描未被覆盖的列
        for (col = 0; col < nOfColumns; col++) {
            if (!coveredColumns[col]) {
                // 扫描未被覆盖的行
                for (row = 0; row < nOfRows; row++) {
                    // 条件：行未被覆盖 且 当前元素为零（考虑浮点精度）
                    if ((!(coveredRows[row])) &&
                        ((fabs(distMatrix[row + (nOfRows * col)])) < DBL_EPSILON)) {
                        /* ----- 找到未覆盖的零元素，做素标（Prime）----- */
                        primeMatrix[row + nOfRows * col] = true;

                        /* ----- 在当前行中查找是否有星标零 ----- */
                        for (starCol = 0; starCol < nOfColumns; starCol++) {
                            if (starMatrix[row + nOfRows * starCol]) {
                                // 找到了该行的星标零
                                break;
                            }
                        }

                        if (starCol == nOfColumns) {
                            /* 该行没有星标零 → 进入步骤4（交替路径增广）*/
                            step4(assignment, distMatrix, starMatrix,
                                  newStarMatrix, primeMatrix,
                                  coveredColumns, coveredRows,
                                  nOfRows, nOfColumns, minDim, row, col);
                            return;
                        } else {
                            /* 该行已有星标零 → 覆盖该行，取消覆盖该星标零所在列 */
                            coveredRows[row] = true;
                            coveredColumns[starCol] = false;
                            zerosFound = true;
                            // 继续扫描新的列
                            break;
                        }
                    }
                }
            }
        }
    }

    /* ===== 未覆盖区域无零元素 → 进入步骤5（调整代价矩阵）===== */
    step5(assignment, distMatrix, starMatrix, newStarMatrix, primeMatrix,
          coveredColumns, coveredRows, nOfRows, nOfColumns, minDim);
}

// =========================================================================
// step4 - 交替路径法重新分配匹配关系
// =========================================================================

/**
 * @brief   步骤4：通过交替路径（Alternating Path）重新分配星标零
 * @param   row  当前素标零所在行
 * @param   col  当前素标零所在列
 * @note    交替路径规则：
 *          - 从素标零开始，寻找同列的星标零，取消星标
 *          - 再寻找同行（原星标零行）的素标零，设置星标
 *          - 重复直到找不到更多星标零为止
 *          最终效果：在不减少匹配数的前提下，可能增加一个匹配。
 *
 *          操作序列（伪代码）：
 *          1. 将当前素标零变为星标
 *          2. 在同行找素标零 → 在素标零同列找星标零 → 取消星标 → 回到2
 *          3. 清除所有素标、清除行覆盖
 *          4. 返回步骤2a
 */
void HungarianAlgorithm::step4(int* assignment, double* distMatrix,
                               bool* starMatrix, bool* newStarMatrix,
                               bool* primeMatrix, bool* coveredColumns,
                               bool* coveredRows,
                               int nOfRows, int nOfColumns, int minDim,
                               int row, int col)
{
    int n, starRow, starCol, primeRow, primeCol;
    int nOfElements = nOfRows * nOfColumns;

    /* ----- 生成星标矩阵的临时副本 ----- */
    for (n = 0; n < nOfElements; n++) {
        newStarMatrix[n] = starMatrix[n];
    }
    /* ----- 将当前素标零升级为星标 ----- */
    newStarMatrix[row + nOfRows * col] = true;

    /* ----- 在当前列中寻找已有的星标零 ----- */
    starCol = col;
    for (starRow = 0; starRow < nOfRows; starRow++) {
        if (starMatrix[starRow + nOfRows * starCol]) {
            break;
        }
    }

    /* ----- 交替路径主循环：取消星标、升级素标、寻找下一个星标零 ----- */
    while (starRow < nOfRows) {
        /* 取消当前星标零 */
        newStarMatrix[starRow + nOfRows * starCol] = false;

        /* 在当前行（原星标零所在行）中寻找素标零 */
        primeRow = starRow;
        for (primeCol = 0; primeCol < nOfColumns; primeCol++) {
            if (primeMatrix[primeRow + nOfRows * primeCol]) {
                break;
            }
        }
        /* 将找到的素标零升级为星标 */
        newStarMatrix[primeRow + nOfRows * primeCol] = true;

        /* 在素标零的同列中寻找下一个星标零 */
        starCol = primeCol;
        for (starRow = 0; starRow < nOfRows; starRow++) {
            if (starMatrix[starRow + nOfRows * starCol]) {
                break;
            }
        }
    }

    /* ===== 用临时星标矩阵替换原始星标矩阵 ===== */
    /* ===== 同时清除所有素标、清除所有行覆盖 ===== */
    for (n = 0; n < nOfElements; n++) {
        // 清除所有素标
        primeMatrix[n] = false;
        // 更新星标矩阵
        starMatrix[n] = newStarMatrix[n];
    }
    for (n = 0; n < nOfRows; n++) {
        // 清除行覆盖
        coveredRows[n] = false;
    }

    /* ===== 返回步骤2a ===== */
    step2a(assignment, distMatrix, starMatrix, newStarMatrix, primeMatrix,
           coveredColumns, coveredRows, nOfRows, nOfColumns, minDim);
}

// =========================================================================
// step5 - 调整代价矩阵以创建新的零元素
// =========================================================================

/**
 * @brief   步骤5：调整代价矩阵，在未覆盖区域中创造新的零元素
 * @note    操作：
 *          1. 找到所有未覆盖元素中的最小值 h
 *          2. 将所有被覆盖行中的元素 +h
 *          3. 将所有未覆盖列中的元素 -h
 *          效果：保持已覆盖的零元素为零，在未覆盖区域中创造新的零元素，
 *                同时保持矩阵元素非负。完成后返回步骤3。
 */
void HungarianAlgorithm::step5(int* assignment, double* distMatrix,
                               bool* starMatrix, bool* newStarMatrix,
                               bool* primeMatrix, bool* coveredColumns,
                               bool* coveredRows,
                               int nOfRows, int nOfColumns, int minDim)
{
    double h, value;
    int row, col;

    /* ===== 找到未覆盖区域（未覆盖行 ∩ 未覆盖列）中的最小值 h ===== */
    h = DBL_MAX;
    for (row = 0; row < nOfRows; row++) {
        if (!coveredRows[row]) {
            for (col = 0; col < nOfColumns; col++) {
                if (!coveredColumns[col]) {
                    value = distMatrix[row + nOfRows * col];
                    if (value < h) {
                        h = value;
                    }
                }
            }
        }
    }

    /* ===== 将所有被覆盖行中的每个元素加上 h ===== */
    for (row = 0; row < nOfRows; row++) {
        if (coveredRows[row]) {
            for (col = 0; col < nOfColumns; col++) {
                distMatrix[row + nOfRows * col] += h;
            }
        }
    }

    /* ===== 将所有未覆盖列中的每个元素减去 h ===== */
    for (col = 0; col < nOfColumns; col++) {
        if (!coveredColumns[col]) {
            for (row = 0; row < nOfRows; row++) {
                distMatrix[row + nOfRows * col] -= h;
            }
        }
    }

    /* ===== 返回步骤3（继续寻找零元素）===== */
    step3(assignment, distMatrix, starMatrix, newStarMatrix, primeMatrix,
          coveredColumns, coveredRows, nOfRows, nOfColumns, minDim);
}
