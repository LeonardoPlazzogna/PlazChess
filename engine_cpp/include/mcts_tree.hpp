#pragma once
#include <cstdint>
#include <vector>
#include <random>
#include "mcts_types.hpp"

// Port of: pooled memory management (init_agent_memory/alloc_node/
// free_node_arrays/copy_subtree/C_prepare_root/C_advance_root) and
// transposition table (init_tt/tt_probe/tt_store) from the C prototype.
//
// NOTE: the original's "repeat table" (direct hash with 8192 slots, zobrist
// key -> repetition count) has been removed: with a typical occupancy of
// 40-200 positions per game over just 8192 slots, the probability of at
// least one collision was far from negligible (~90% with ~200 positions,
// Birthday-paradox estimate), and a collision silently made the repetition
// penalty disappear for the affected move (repeat_table_lookup returned 0
// as if it had never repeated). The lookup now happens directly on the
// std::unordered_map<uint64_t,int> position_counts already owned by
// GameState (no collision possible), at zero performance cost: the penalty
// is applied once per real move, only on the root's children/untried moves
// (dozens, not thousands).
//
// ONE INSTANCE PER THREAD: no synchronization here, by design — every
// SelfPlayWorker owns its own MctsTree, and the only point of concurrency
// is InferenceEngine.
//
// Deliberate difference from the original: the Dirichlet RNG uses an
// instance-local std::mt19937 instead of libc's global rand(), which isn't
// thread-safe. Same sampling algorithm (Marsaglia-Tsang for Gamma),
// different uniform source — not bit-identical to the Python/C prototype,
// but statistically equivalent.
class MctsTree {
public:
    static constexpr int TT_SIZE = 1 << 20;
    static constexpr uint32_t TT_MASK = TT_SIZE - 1;
    static constexpr int POOL_SIZE = 1'000'000;

    explicit MctsTree(uint64_t rng_seed);
    ~MctsTree() = default;
    MctsTree(const MctsTree&) = delete;
    MctsTree& operator=(const MctsTree&) = delete;

    MCTSNode* root() const { return root_; }
    void set_root_if_null(Move empty_move, int root_player);

    MCTSNode* alloc_node(MCTSNode* parent, Move move, int player, float prior, uint64_t key);

    // If the root's player has changed (new game), discards the tree.
    // NOTE: this check ALONE isn't enough to detect a game change — if the
    // previous game ends with an even ply count (e.g. at the max_plies
    // limit, always even in the current configs), root_->player matches the
    // NEW game's (which always starts at +1) by construction, so the stale
    // tree would be silently reused on the fresh position. That's why
    // reset_for_new_game() must always be called explicitly at the start of
    // every game (see SelfPlayWorker/ArenaWorker); you can't rely solely on
    // this player-based check.
    void prepare_root(int root_player);

    // UNCONDITIONALLY discards the current tree (if any) — must be called
    // once at the start of every new game, before any choose_move. Needed
    // because prepare_root() alone doesn't detect a game change when the
    // stale root's player happens to match the new game's by coincidence
    // (see the note above).
    void reset_for_new_game();
    // Advances the root to the chosen move, carrying along the already
    // explored subtree (same double-pool mechanism as the original, to
    // avoid freeing/reallocating the whole tree on every move).
    void advance_root(const Move& move);

    // Transposition table: value stored in absolute White perspective,
    // converted to the requested perspective on read/write (same scheme as
    // tt_probe/tt_store).
    bool tt_probe(uint64_t key, int root_perspective, float* out_value) const;
    void tt_store(uint64_t key, float value, int root_perspective);

    // Dirichlet noise at the root (apply_dirichlet_noise_to_root).
    void apply_dirichlet_noise_to_root(float alpha, float eps);

    std::mt19937& rng() { return rng_; }

    // Reusable scratch space for batched search (see SearchScratch in
    // mcts_types.hpp): lives here because MctsTree is already a per-thread
    // instance reused across games, so the buffers' capacity persists
    // across choose_move calls and avoids reallocating heap on every move.
    SearchScratch& search_scratch() { return search_scratch_; }

private:
    struct TTEntry {
        uint64_t key = 0;
        float value = 0.0f;
        bool active = false;
    };

    MCTSNode* copy_subtree(MCTSNode* old_node, MCTSNode* new_parent);
    void free_node_arrays(MCTSNode* node);

    std::vector<MCTSNode> pool_a_, pool_b_;
    MCTSNode* current_pool_ = nullptr;
    int nodes_allocated_ = 0;

    MCTSNode* root_ = nullptr;

    std::vector<TTEntry> tt_;

    std::mt19937 rng_;

    SearchScratch search_scratch_;
};
