#include "mcts_tree.hpp"
#include "finite_bits.hpp"
#include "untried_pool.hpp"
#include <cstdlib>
#include <cmath>
#include <limits>
#include <new>
#include <type_traits>

// The pools hold nodes constructed in place and never destroyed one by one
// (they're simply overwritten on reuse), which is only valid for a
// trivially destructible node type.
static_assert(std::is_trivially_destructible_v<MCTSNode>,
              "MctsTree pools never run MCTSNode destructors");

MctsTree::MctsTree(uint64_t rng_seed) : rng_(rng_seed) {
    pool_a_.reset(std::allocator<MCTSNode>().allocate(POOL_SIZE));
    pool_b_.reset(std::allocator<MCTSNode>().allocate(POOL_SIZE));
    current_pool_ = pool_a_.get();
    tt_.resize(TT_SIZE);
}

void MctsTree::set_root_if_null(Move empty_move, int root_player) {
    if (root_ != nullptr) return;
    root_ = alloc_node(nullptr, empty_move, root_player, 1.0f, 0);
}

MCTSNode* MctsTree::alloc_node(MCTSNode* parent, Move move, int player, float prior, uint64_t key) {
    if (nodes_allocated_ >= POOL_SIZE) return nullptr;  // anti-overflow safety net

    // Constructed in place with the defaults: the slot is either raw memory
    // never used before or a node left over from an earlier move or game.
    MCTSNode* node = ::new (static_cast<void*>(&current_pool_[nodes_allocated_++])) MCTSNode{};
    node->parent = parent;
    node->move = move;
    node->player = player;
    node->prior = prior;
    node->key = key;
    return node;
}

void MctsTree::free_node_arrays(MCTSNode* node) {
    if (!node) return;
    if (node->untried) {
        // Returns to the thread-local freelist instead of a direct free():
        // expand() is the engine's hottest call (one per expanded node,
        // nearly one per simulation), and untried_pool reuses blocks of the
        // exact same size without calling generic malloc/free every time.
        untried_pool::release(node->untried, node->capacity_untried);
        node->untried = nullptr;
    }
    if (node->children) {
        for (int i = 0; i < node->num_children; i++) {
            if (node->children[i] != nullptr) free_node_arrays(node->children[i]);
        }
        free(node->children);
        node->children = nullptr;
    }
}

MCTSNode* MctsTree::copy_subtree(MCTSNode* old_node, MCTSNode* new_parent) {
    if (!old_node) return nullptr;

    MCTSNode* new_node = alloc_node(new_parent, old_node->move, old_node->player, old_node->prior, old_node->key);
    if (!new_node) {
        // Pool exhausted: this node (and its whole subtree) can't be copied.
        // Frees what old_node owns (untried + recursively the children)
        // BEFORE discarding it — otherwise those malloc'd arrays lose every
        // reference once the inactive pool gets reset next round, and the
        // memory would never be freed (leak).
        free_node_arrays(old_node);
        return nullptr;
    }

    new_node->N = old_node->N;
    new_node->W = old_node->W;
    new_node->Q = old_node->Q;
    new_node->repeat_penalty = old_node->repeat_penalty;
    new_node->expanded = old_node->expanded;
    new_node->dirichlet_applied = old_node->dirichlet_applied;
    new_node->cached_sqrt_n = old_node->cached_sqrt_n;
    // For the UCI engine: moves left and proven mates travel with the subtree
    new_node->m_net = old_node->m_net;
    new_node->m_sum = old_node->m_sum;
    new_node->m_n = old_node->m_n;
    new_node->proven = old_node->proven;
    new_node->mate_plies = old_node->mate_plies;

    new_node->untried = old_node->untried;
    new_node->num_untried = old_node->num_untried;
    new_node->capacity_untried = old_node->capacity_untried;
    old_node->untried = nullptr;

    new_node->capacity_children = old_node->capacity_children;

    if (old_node->num_children > 0) {
        new_node->children = static_cast<MCTSNode**>(malloc(new_node->capacity_children * sizeof(MCTSNode*)));
        int copied = 0;
        if (new_node->children) {
            for (int i = 0; i < old_node->num_children; i++) {
                // copy_subtree returns nullptr ONLY if the pool runs out, in
                // which case it has already recursively freed the discarded
                // subtree — here it's enough to omit it from the compacted array.
                MCTSNode* child = copy_subtree(old_node->children[i], new_node);
                if (child) new_node->children[copied++] = child;
            }
        } else {
            // malloc of the children array failed: recursively frees all the
            // children (otherwise they'd lose every reference) instead of
            // simply leaving them discarded.
            for (int i = 0; i < old_node->num_children; i++) free_node_arrays(old_node->children[i]);
        }
        // IMPORTANT: num_children reflects ONLY the successfully copied
        // children (compacted, no gaps) — this way every downstream
        // `for (i=0; i<num_children; i++) ... children[i]->...` loop never
        // runs into a null pointer.
        new_node->num_children = copied;
        free(old_node->children);
        old_node->children = nullptr;
    } else {
        new_node->num_children = 0;
    }

    return new_node;
}

void MctsTree::prepare_root(int root_player) {
    if (!root_) return;
    if (root_->player != root_player) {
        free_node_arrays(root_);
        root_ = nullptr;
        nodes_allocated_ = 0;
    }
}

void MctsTree::reset_for_new_game() {
    if (root_) {
        free_node_arrays(root_);
        root_ = nullptr;
    }
    nodes_allocated_ = 0;
    // The transposition table (tt_) is NOT cleared: entries are indexed by
    // Zobrist key (a function of the position alone, not the game/history),
    // so they stay valid even across different games with the same
    // evaluator/network — keeping them is correct and reduces the number of
    // repeated evaluations.
}

void MctsTree::advance_root(const Move& move) {
    if (!root_) return;

    MCTSNode* chosen = nullptr;
    for (int i = 0; i < root_->num_children; i++) {
        if (root_->children[i]->move == move) {
            chosen = root_->children[i];
            root_->children[i] = nullptr;
            break;
        }
    }

    free_node_arrays(root_);

    if (!chosen) {
        root_ = nullptr;
        nodes_allocated_ = 0;
        return;
    }

    MCTSNode* inactive = (current_pool_ == pool_a_.get()) ? pool_b_.get() : pool_a_.get();
    current_pool_ = inactive;
    nodes_allocated_ = 0;

    root_ = copy_subtree(chosen, nullptr);
}

bool MctsTree::tt_probe(uint64_t key, int root_perspective, float* out_value) const {
    if (key == 0) return false;
    const TTEntry& e = tt_[key & TT_MASK];
    if (e.active && e.key == key) {
        *out_value = (root_perspective == 1) ? e.value : -e.value;
        return true;
    }
    return false;
}

void MctsTree::tt_store(uint64_t key, float value, int root_perspective) {
    // A value that is not a finite number is never kept: the table outlives
    // the move and the game, so it would come back on every later visit.
    if (key == 0 || !finite_bits(value)) return;
    TTEntry& e = tt_[key & TT_MASK];
    e.key = key;
    e.value = (root_perspective == 1) ? value : -value;
    e.active = true;
}

namespace {
// Normal and Gamma (Marsaglia-Tsang) samples, from the tree's own
// std::mt19937 (libc's global rand() is not thread-safe).
float rand_uniform01(std::mt19937& rng) {
    return std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
}

float rand_normal(std::mt19937& rng) {
    float u1 = rand_uniform01(rng);
    float u2 = rand_uniform01(rng);
    if (u1 < 1e-6f) u1 = 1e-6f;
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * 3.14159265358979323846f * u2);
}

float rand_gamma(std::mt19937& rng, float alpha) {
    if (alpha < 1.0f) {
        float u = rand_uniform01(rng);
        if (u < 1e-6f) u = 1e-6f;
        return rand_gamma(rng, 1.0f + alpha) * std::pow(u, 1.0f / alpha);
    }
    float d = alpha - 1.0f / 3.0f;
    float c = 1.0f / std::sqrt(9.0f * d);
    while (true) {
        float x = rand_normal(rng);
        float v = 1.0f + c * x;
        while (v <= 0.0f) {
            x = rand_normal(rng);
            v = 1.0f + c * x;
        }
        v = v * v * v;
        float u = rand_uniform01(rng);
        float x2 = x * x;
        if (u < 1.0f - 0.0331f * x2 * x2) return d * v;
        if (std::log(u) < 0.5f * x2 + d * (1.0f - v + std::log(v))) return d * v;
    }
}
}  // namespace

void MctsTree::apply_dirichlet_noise_to_root(float alpha, float eps) {
    if (!root_ || alpha <= 0.0f) return;
    if (root_->dirichlet_applied) return;

    int total_moves = root_->num_untried + root_->num_children;
    if (total_moves == 0) return;

    std::vector<float> noise(total_moves);
    float sum_noise = 0.0f;
    for (int i = 0; i < total_moves; i++) {
        noise[i] = rand_gamma(rng_, alpha);
        sum_noise += noise[i];
    }

    // Dirichlet noise: with the arena's alpha 0.08 the samples are often below
    // the smallest normal float, and under -ffast-math noise/sum is compiled
    // as noise*(1/sum): with a denormal sum, 1/sum overflows to inf and the
    // weight times inf makes the prior NaN (weight 0) or inf (behavior_checks
    // 12). The weights are applied only when they can matter (eps > 0) and
    // the sum is a normal float; the samples are drawn either way, so the
    // random sequence is the same in both cases.
    if (eps > 0.0f && sum_noise >= std::numeric_limits<float>::min()) {
        int idx = 0;
        for (int i = 0; i < root_->num_untried; i++) {
            float n = noise[idx++] / sum_noise;
            root_->untried[i].prior = (1.0f - eps) * root_->untried[i].prior + eps * n;
        }
        for (int i = 0; i < root_->num_children; i++) {
            float n = noise[idx++] / sum_noise;
            root_->children[i]->prior = (1.0f - eps) * root_->children[i]->prior + eps * n;
        }
    }
    root_->dirichlet_applied = true;
}
