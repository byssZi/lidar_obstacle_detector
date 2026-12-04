/**
 * @file        IDManager.h
 * @brief       目标ID管理器头文件
 * @details     实现多目标跟踪中的目标ID分配与回收机制。
 *              使用自增ID分配新目标，使用优先队列回收已失效目标的ID，
 *              通过哈希集合追踪当前活跃ID，确保ID唯一性。
 * @author      Cui
 * @date        2026/07/17
 * @version     v1.00
 */
#ifndef IDMANAGER_H
#define IDMANAGER_H

#include <unordered_set>
#include <queue>

/**
 * @class   IDManager
 * @brief   目标ID管理器
 * @details 管理多目标跟踪系统中目标标识符的分配与回收：
 *          - 分配新ID：优先从回收池中复用，否则自增分配
 *          - 回收ID：目标丢失时将其ID放入回收池以供复用
 *          - 追踪活跃ID：维护当前所有有效目标的ID集合
 */
class IDManager {
public:
    /** @brief 构造函数：初始化 next_id 为 1 */
    IDManager();

    /** @brief 析构函数 */
    ~IDManager();

    /**
     * @brief   分配一个新的目标ID
     * @return  int 新分配的目标ID
     * @note    优先从回收池中获取已回收的ID，回收池为空时分配自增ID
     */
    int allocateID(void);

    /**
     * @brief   回收一个不再使用的目标ID
     * @param   id  待回收的目标ID
     * @note    仅当该ID当前处于活跃状态时才执行回收操作
     */
    void recycleID(int id);

private:
    /// 下一个可分配的自增ID（从1开始）
    int next_id;
    /// 当前活跃（已分配且未回收）的ID集合
    std::unordered_set<int> active_ids;
    /// 已回收、等待复用的ID队列
    std::queue<int> recycled_ids;
};

#endif
