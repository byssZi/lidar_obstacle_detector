/**
 * @file        IDManager.cpp
 * @brief       目标ID管理器实现
 * @details     实现IDManager类的成员函数。ID分配策略：优先从回收池中复用已回收的ID，
 *              回收池为空时才分配自增ID。回收时检查ID是否处于活跃状态，防止重复回收。
 * @author      Cui
 * @date        2026/07/17
 * @version     v1.00
 */
#include "object_tracker/IDManager.h"

/**
 * @brief   构造函数：初始化自增ID起始值
 * @note    next_id从1开始分配，ID=0保留不使用
 */
IDManager::IDManager() : next_id(1) {}

/** @brief 析构函数 */
IDManager::~IDManager() {}

/**
 * @brief   分配一个新的目标ID
 * @return  int  新分配的唯一ID
 * @note    优先从回收池（recycled_ids队列）中复用已回收的ID；
 *          回收池为空时则使用自增ID（next_id++），确保ID唯一性。
 *          分配后将该ID加入活跃ID集合（active_ids）进行追踪。
 */
int IDManager::allocateID(void) {
    int id;
    // 优先从回收池中获取已回收的ID，实现ID复用
    if (!recycled_ids.empty()) {
        // 取队首的已回收ID
        id = recycled_ids.front();
        // 从回收池中移除
        recycled_ids.pop();
    } else {
        // 回收池为空，使用自增ID
        id = next_id;
        next_id++;
    }
    // 将ID标记为活跃状态
    active_ids.insert(id);
    return id;
}

/**
 * @brief   回收一个不再使用的目标ID
 * @param   id  待回收的目标ID
 * @note    仅当该ID当前在活跃集合中时才执行回收（erase返回值>0表示存在），
 *          防止重复回收或回收未分配的ID。回收后的ID放入队列等待复用。
 */
void IDManager::recycleID(int id) {
    // 从活跃集合中移除，若存在（返回值>0）则将ID加入回收池
    if (active_ids.erase(id) > 0) {
        recycled_ids.push(id);
    }
}
