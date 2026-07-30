#include "untried_pool.hpp"
#include <cstdlib>

namespace untried_pool {

namespace {
// Intrusive freelist: the "next" pointer is written INSIDE the freed block
// itself (in its first 8 bytes), not in a separate data structure — no
// auxiliary allocation/management for the freelist. thread_local over a raw
// array of pointers (trivial type, no constructor/destructor): a
// thread_local of non-trivial objects (e.g. std::array<std::vector<...>>)
// was deliberately avoided after empirically isolating a reproducible heap
// corruption on this toolchain (MinGW UCRT64) when many std::threads are
// created/destroyed within the same run — consistent with the UCRT64/MinGW64
// runtime issues already noted in CMakeLists.txt for std::filesystem. An
// array of pointers has no non-trivial destructor, so it isn't subject to
// the same teardown issue.
struct FreeNode {
    FreeNode* next;
};
thread_local FreeNode* free_heads[MAX_POOLED_CAPACITY] = {};

static_assert(sizeof(UntriedMove) >= sizeof(FreeNode),
              "UntriedMove must be able to hold a FreeNode::next pointer when recycled");
}  // namespace

UntriedMove* alloc(int capacity) {
    if (capacity < 1) capacity = 1;
    if (capacity < MAX_POOLED_CAPACITY && free_heads[capacity] != nullptr) {
        FreeNode* n = free_heads[capacity];
        free_heads[capacity] = n->next;
        return reinterpret_cast<UntriedMove*>(n);
    }
    return static_cast<UntriedMove*>(malloc(static_cast<size_t>(capacity) * sizeof(UntriedMove)));
}

void release(UntriedMove* p, int capacity) {
    if (!p) return;
    if (capacity < 1) capacity = 1;
    if (capacity < MAX_POOLED_CAPACITY) {
        FreeNode* n = reinterpret_cast<FreeNode*>(p);
        n->next = free_heads[capacity];
        free_heads[capacity] = n;
        return;
    }
    free(p);
}

}  // namespace untried_pool
