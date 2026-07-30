#pragma once
#include "mcts_types.hpp"

// Segregated freelist allocator (thread-local, per exact size) for the
// UntriedMove[] arrays created by IEvaluator::expand() — the engine's most
// frequent malloc/free pair (one per EVERY expanded node, so almost one per
// MCTS simulation in a continuous run). IEvaluator::expand() has no
// reference to the caller's MctsTree (backend-agnostic interface, see
// evaluator.hpp), so the allocator here is an independent thread_local
// utility instead of an MctsTree method — still correct because every
// MctsTree/evaluator lives on a single thread by design (no synchronization
// between workers, see mcts_tree.hpp), so a thread_local freelist is
// already isolated without needing a lock.
//
// Buckets by EXACT size (not by rounded class): chess has a limited and
// concentrated branching factor (typically 20-45, never above 218 in any
// reachable position), so exact reuse is effective without wasting memory
// to internal fragmentation.
namespace untried_pool {

constexpr int MAX_POOLED_CAPACITY = 220;  // > 218 (theoretical limit of legal moves)

// capacity is silently clamped to >=1, the same convention used by the
// existing callers (malloc(max(1, n) * sizeof(UntriedMove))).
UntriedMove* alloc(int capacity);
void release(UntriedMove* p, int capacity);

}  // namespace untried_pool
