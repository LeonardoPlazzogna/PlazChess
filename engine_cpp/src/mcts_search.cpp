#include "mcts_search.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include "feature_config.hpp"

namespace mcts {

namespace {

// Aborted: expansion attempt failed due to node pool exhaustion (or the
// children array) during select_leaf — simulation to be discarded WITHOUT
// any statistical update (neither backup nor virtual loss), because "node"
// is neither a true terminal nor has it been re-evaluated: before this
// change it was returned as LeafType::Terminal with value=0.0, causing a
// false "draw" applied to the parent node (bug fixed during the rewrite —
// unreachable with the default POOL_SIZE of 1,000,000 and realistic
// n_simulations, but theoretically possible with a very high
// --n-simulations from the CLI).
enum class LeafType { Terminal, TT, NeedsEval, Aborted };

struct LeafInfo {
    LeafType type;
    MCTSNode* node;
    int pushes;
    float value;
};

// Forward declarations (defined further below in this anonymous namespace,
// but used by run_sims_batched which appears earlier in the file).
bool should_early_stop(MCTSNode* root, const SearchConfig& cfg);

// Port of C_terminal_value (already correct in the original: checkmate/
// stalemate take priority over the 50-move rule).
float terminal_value(const ChessPosition& pos, int root_perspective) {
    if (!pos.has_legal_moves()) {
        int cp = pos.current_player();  // +1 White to move, -1 Black to move
        if (pos.in_check(cp)) {
            int winner = -cp;
            return (winner == root_perspective) ? 1.0f : -1.0f;
        }
        return 0.0f;  // stalemate
    }
    return 0.0f;  // 50-move rule (the only other reason pos.done() can be true)
}

LeafInfo select_leaf(MctsTree& tree, ChessPosition& pos, IEvaluator& eval,
                      const SearchConfig& cfg, int root_perspective, bool /*explore*/,
                      MCTSNode** path, int* path_len) {
    MCTSNode* node = tree.root();
    int pushes = 0, depth = 0;
    *path_len = 0;
    path[(*path_len)++] = node;

    while (true) {
        depth++;

        if (pos.done())
            return LeafInfo{LeafType::Terminal, node, pushes, terminal_value(pos, root_perspective)};

        if (!node->expanded) eval.expand(node, pos);

        int allowed = allowed_children(node, cfg);

        if (node->num_untried > 0 && node->num_children < allowed) {
            UntriedMove u = node->untried[--node->num_untried];
            pos.push(u.move);
            pushes++;

            uint64_t child_key = pos.zkey();
            int next_player = -node->player;

            MCTSNode* child = tree.alloc_node(node, u.move, next_player, u.prior, child_key);
            if (!child) {
                node->num_untried++;
                pos.pop();
                pushes--;
                return LeafInfo{LeafType::Aborted, node, pushes, 0.0f};
            }
            child->repeat_penalty = u.repeat_penalty;

            if (node->num_children == node->capacity_children) {
                int new_cap = node->capacity_children == 0 ? 8 : node->capacity_children * 2;
                MCTSNode** tmp = static_cast<MCTSNode**>(realloc(node->children, new_cap * sizeof(MCTSNode*)));
                if (!tmp) {
                    node->num_untried++;
                    pos.pop();
                    pushes--;
                    return LeafInfo{LeafType::Aborted, node, pushes, 0.0f};
                }
                node->children = tmp;
                node->capacity_children = new_cap;
            }
            node->children[node->num_children++] = child;
            path[(*path_len)++] = child;

            if (pos.done())
                return LeafInfo{LeafType::Terminal, child, pushes, terminal_value(pos, root_perspective)};

            float tt_v;
            if (tree.tt_probe(child_key, root_perspective, &tt_v))
                return LeafInfo{LeafType::TT, child, pushes, tt_v};

            // Expand and evaluate in a single forward pass (if the backend supports it).
            float child_val = 0.0f;
            bool got_v = eval.expand_and_evaluate(child, pos, root_perspective, &child_val);
            if (got_v) {
                tree.tt_store(child_key, child_val, root_perspective);
                return LeafInfo{LeafType::TT, child, pushes, child_val};
            }
            return LeafInfo{LeafType::NeedsEval, child, pushes, 0.0f};
        }

        if (node->num_children == 0)
            return LeafInfo{LeafType::NeedsEval, node, pushes, 0.0f};

        MCTSNode* best = best_child(node, cfg);
        pos.push(best->move);
        pushes++;
        path[(*path_len)++] = best;
        node = best;

        if (depth >= cfg.max_depth) return LeafInfo{LeafType::NeedsEval, node, pushes, 0.0f};
    }
}

void simulate_once_pushpop(MctsTree& tree, ChessPosition& pos, IEvaluator& eval,
                            const SearchConfig& cfg, int root_perspective, bool explore) {
    // NOTE: in the C prototype this path used a fixed stack
    // array `MCTSNode* path[256]`, not synchronized with cfg.max_depth (an
    // overflow bug already identified during code review: with max_depth >=
    // ~255 the stack got corrupted). Here the buffer is sized on
    // cfg.max_depth, as run_sims_batched already correctly did.
    std::vector<MCTSNode*> path(static_cast<size_t>(cfg.max_depth) + 4);
    int path_len = 0;

    LeafInfo res = select_leaf(tree, pos, eval, cfg, root_perspective, explore, path.data(), &path_len);

    if (res.type != LeafType::Aborted) {
        float v = res.value;
        if (res.type == LeafType::NeedsEval) {
            v = eval.evaluate(pos, root_perspective);
            tree.tt_store(res.node->key, v, root_perspective);
        }
        backup(res.node, v, root_perspective);
    }

    for (int i = 0; i < res.pushes; i++) pos.pop();
}

// LeafRequest and SearchScratch are defined in mcts_types.hpp (so they can
// live as a reusable member of MctsTree, see run_sims_batched).

void apply_virtual_loss(MCTSNode** path, int path_len, int vl) {
    for (int i = 0; i < path_len; i++) {
        path[i]->N += vl;
        path[i]->W -= static_cast<float>(vl);
        path[i]->Q = path[i]->W / static_cast<float>(path[i]->N);
        path[i]->cached_sqrt_n = std::sqrt(static_cast<float>(path[i]->N));
        path[i]->virtual_loss += vl;
    }
}

void remove_virtual_loss(MCTSNode** path, int path_len, int vl, float v, int root_perspective) {
    for (int i = 0; i < path_len; i++) {
        MCTSNode* n = path[i];
        n->N -= vl;
        n->W += static_cast<float>(vl);
        n->virtual_loss -= vl;

        n->N += 1;
        n->W += (n->player == root_perspective) ? v : -v;
        n->Q = (n->N > 0) ? n->W / static_cast<float>(n->N) : 0.0f;
        n->cached_sqrt_n = std::sqrt(static_cast<float>(n->N));
    }
}

void run_sims_batched(MctsTree& tree, ChessPosition& pos, IEvaluator& eval,
                       const SearchConfig& cfg, int root_perspective, bool explore,
                       int batch_size, int sims_budget, int* actual_sims) {
    int sims_done = 0;

    // Buffers reused across calls (live in the MctsTree, one instance per
    // thread): at steady state these lines no longer allocate on the heap —
    // resize()/reserve() to a size already reached in a previous move are
    // no-ops on capacity. Only grows if batch_size or max_depth increase
    // relative to the historical peak (e.g. different cfg between cycles).
    SearchScratch& scratch = tree.search_scratch();
    std::vector<LeafRequest>& requests = scratch.requests;
    const size_t path_cap = static_cast<size_t>(cfg.max_depth) + 4;
    if (static_cast<int>(requests.size()) < batch_size) requests.resize(batch_size);
    for (auto& r : requests)
        if (r.path.size() < path_cap) r.path.resize(path_cap);

    std::vector<std::array<float, feature::FEATURE_SIZE>>& features_batch = scratch.features_batch;
    std::vector<int8_t>& leaf_stm = scratch.leaf_stm;
    features_batch.reserve(batch_size);
    leaf_stm.reserve(batch_size);

    while (sims_done < sims_budget) {
        int wave = std::min(batch_size, sims_budget - sims_done);
        int req_count = 0;
        features_batch.clear();
        leaf_stm.clear();

        for (int k = 0; k < wave; k++) {
            LeafInfo res = select_leaf(tree, pos, eval, cfg, root_perspective, explore,
                                        requests[req_count].path.data(), &requests[req_count].path_len);

            if (res.type == LeafType::Terminal || res.type == LeafType::TT) {
                backup(res.node, res.value, root_perspective);
            } else if (res.type == LeafType::NeedsEval) {
                // Features must be extracted NOW (position still at the
                // leaf), the batched evaluation happens after the pop —
                // same order as the original (C_extract_features first, pop
                // after).
                features_batch.push_back(eval.extract_features(pos));
                leaf_stm.push_back(static_cast<int8_t>(pos.current_player()));  // leaf's side to move
                requests[req_count].leaf_key = res.node->key;
                apply_virtual_loss(requests[req_count].path.data(), requests[req_count].path_len, 1);
                req_count++;
            }
            // Aborted: node pool exhausted during expansion — simulation
            // discarded without backup or virtual loss (see the note on LeafType).

            for (int p = 0; p < res.pushes; p++) pos.pop();
        }

        if (req_count > 0) {
            // values reused across waves (evaluate_many resizes it to
            // features_batch.size()): no new allocation per wave.
            std::vector<float>& values = scratch.values;
            eval.evaluate_many(features_batch, leaf_stm, root_perspective, &values);
            int n = std::min(req_count, static_cast<int>(values.size()));
            for (int i = 0; i < n; i++) {
                float v = values[i];
                tree.tt_store(requests[i].leaf_key, v, root_perspective);
                remove_virtual_loss(requests[i].path.data(), requests[i].path_len, 1, v, root_perspective);
            }
        }

        sims_done += wave;

        if (cfg.early_stop_enabled && should_early_stop(tree.root(), cfg)) break;
    }

    *actual_sims = sims_done;
}

MCTSNode* get_most_visited_child(MCTSNode* root) {
    if (!root || root->num_children == 0) return nullptr;
    MCTSNode* best = root->children[0];
    for (int i = 1; i < root->num_children; i++)
        if (root->children[i]->N > best->N) best = root->children[i];
    return best;
}

MCTSNode* sample_from_visits(MCTSNode* root, float tau, std::mt19937& rng) {
    if (!root || root->num_children == 0) return nullptr;
    if (tau <= 0.001f) return get_most_visited_child(root);

    float inv_tau = 1.0f / tau;
    std::vector<float> weights(root->num_children);
    float sum_weights = 0.0f;
    for (int i = 0; i < root->num_children; i++) {
        float n_val = static_cast<float>(root->children[i]->N > 0 ? root->children[i]->N : 1e-8f);
        weights[i] = std::pow(n_val, inv_tau);
        sum_weights += weights[i];
    }

    float r = std::uniform_real_distribution<float>(0.0f, 1.0f)(rng) * sum_weights;
    float acc = 0.0f;
    MCTSNode* chosen = root->children[root->num_children - 1];
    for (int i = 0; i < root->num_children; i++) {
        acc += weights[i];
        if (acc >= r) { chosen = root->children[i]; break; }
    }
    return chosen;
}

bool should_early_stop(MCTSNode* root, const SearchConfig& cfg) {
    if (!root || root->num_children == 0) return false;
    int total_visits = 0, max_visits = 0;
    for (int i = 0; i < root->num_children; i++) {
        int n = root->children[i]->N;
        total_visits += n;
        if (n > max_visits) max_visits = n;
    }
    if (total_visits >= cfg.early_stop_min_visits) {
        float ratio = static_cast<float>(max_visits) / static_cast<float>(total_visits > 0 ? total_visits : 1);
        if (ratio >= cfg.early_stop_best_ratio) return true;
    }
    return false;
}

// Port of check_instant_mate: looks for a move that delivers checkmate in
// one ply, iterating all legal moves of the current position (not the
// tree). It only REPORTS the move; advancing the root is choose_move's job.
bool check_instant_mate(ChessPosition& pos, int root_perspective, Move* out_move) {
    auto legal = pos.legal_moves();
    for (int i = 0; i < legal.count; i++) {
        Move m = index_to_move(legal.moves[i]);
        pos.push(m);
        bool done = pos.done();
        float val = done ? terminal_value(pos, root_perspective) : 0.0f;
        pos.pop();
        if (done && val > 0.5f) {
            *out_move = m;
            return true;
        }
    }
    return false;
}

}  // namespace

float calculate_puct(const MCTSNode* node, const MCTSNode* child, float c_puct) {
    float sqrt_N = node->cached_sqrt_n > 1.0f ? node->cached_sqrt_n : 1.0f;
    float u = c_puct * child->prior * (sqrt_N / (1.0f + child->N));
    return child->Q + u + child->repeat_penalty;
}

MCTSNode* best_child(MCTSNode* node, const SearchConfig& cfg) {
    // NOTE: the C prototype's best_child also accepted
    // is_root/env/explore but never used them in the function body — dead
    // parameters, omitted here.
    MCTSNode* best = nullptr;
    float best_score = -1e18f;
    for (int i = 0; i < node->num_children; i++) {
        float score = calculate_puct(node, node->children[i], cfg.c_puct);
        if (score > best_score) { best_score = score; best = node->children[i]; }
    }
    return best;
}

int allowed_children(const MCTSNode* node, const SearchConfig& cfg) {
    if (cfg.pw_c <= 0.0f) return 1000000000;
    int allowed = static_cast<int>(cfg.pw_c * std::pow(static_cast<float>(node->N), cfg.pw_alpha));
    return allowed > 1 ? allowed : 1;
}

void backup(MCTSNode* leaf, float v_leaf_from_root, int root_perspective) {
    MCTSNode* current = leaf;
    while (current != nullptr) {
        current->N += 1;
        if (current->player == root_perspective) {
            current->W += v_leaf_from_root;
        } else {
            current->W -= v_leaf_from_root;
        }
        current->Q = current->W / static_cast<float>(current->N);
        current->cached_sqrt_n = std::sqrt(static_cast<float>(current->N));
        current = current->parent;
    }
}

ChooseMoveResult choose_move(MctsTree& tree, ChessPosition& pos, IEvaluator& evaluator,
                              const SearchConfig& cfg, bool explore,
                              const std::unordered_map<uint64_t, int>* position_counts) {
    // Defensive guard: select_leaf() checks pos.done() before expanding a
    // node, but choose_move() used to expand the root unconditionally. With
    // the current callers (selfplay_worker.cpp/arena_worker.cpp, which
    // already stop the game with `if (pos.done()) break;` before every move
    // choice) this branch is never reached — the function still degraded
    // safely down to the "no move found" fallback below, just after wasting
    // an expansion round for nothing. Here that waste is avoided and
    // choose_move is aligned to the same invariant already respected by
    // select_leaf, for any future caller.
    if (pos.done()) {
        ChooseMoveResult r;
        r.instant_mate = false;
        r.stats = SearchStats{};
        return r;
    }

    int root_player = pos.current_player();

    Move mate_move;
    if (check_instant_mate(pos, root_player, &mate_move)) {
        tree.prepare_root(root_player);
        if (tree.root() == nullptr) tree.set_root_if_null(Move{}, root_player);
        tree.advance_root(mate_move);

        ChooseMoveResult r;
        r.move = mate_move;
        r.instant_mate = true;
        r.stats = SearchStats{0.0f, 0};
        r.root_policy_clean = {{mate_move, 1.0f}};  // one-hot, like moves from the opening book
        return r;
    }

    tree.prepare_root(root_player);
    if (tree.root() == nullptr) tree.set_root_if_null(Move{}, root_player);

    MCTSNode* root = tree.root();
    if (!root->expanded) evaluator.expand(root, pos);

    if (explore && cfg.repeat_penalty_at_root > 0.0f && position_counts != nullptr) {
        // Direct lookup on the real map (no intermediate fixed-slot hash
        // table: with that, two different zobrist keys could end up in the
        // same slot and silently make the repetition penalty disappear for
        // one of them — bug fixed during the rewrite). Low frequency (once per
        // real move, only over the root's children/untried moves), so the
        // cost of a find() per child is negligible compared to the savings
        // from a lossy table.
        auto repeat_count = [&](uint64_t zkey) -> int {
            auto it = position_counts->find(zkey);
            return (it != position_counts->end()) ? it->second : 0;
        };
        for (int i = 0; i < root->num_children; i++) {
            pos.push(root->children[i]->move);
            root->children[i]->repeat_penalty =
                (repeat_count(pos.zkey()) >= 2) ? -cfg.repeat_penalty_at_root : 0.0f;
            pos.pop();
        }
        for (int i = 0; i < root->num_untried; i++) {
            pos.push(root->untried[i].move);
            root->untried[i].repeat_penalty =
                (repeat_count(pos.zkey()) >= 2) ? -cfg.repeat_penalty_at_root : 0.0f;
            pos.pop();
        }
    }

    if (explore && cfg.root_dirichlet_alpha > 0.0f) {
        tree.apply_dirichlet_noise_to_root(cfg.root_dirichlet_alpha, cfg.root_dirichlet_eps);
    }

    // Defaults to 32, raised from 8 (the original's value, limited by the
    // cost of multiprocess IPC): in the thread/lock-free-queue architecture
    // the cost of a round-trip is much lower, so in theory it pays to group
    // more leaves per request to better fill the GPU's batches. NOT YET
    // VERIFIED end-to-end (only on an isolated micro-benchmark, and on a
    // rented shared GPU the results were inconsistent — see the note in
    // main.cpp::parse_search_config) — that's why it's configurable via CLI
    // (--leaf-batch-size) instead of a fixed constant, so the real
    // throughput (games/hour) can be compared at different values on the
    // training machine without recompiling. Must stay <= the max_batch_wave
    // of InferenceEngineEvaluator (see main.cpp) to avoid extra round-trips.
    int batch_size = cfg.leaf_batch_size;
    int actual_sims = 0;

    if (batch_size > 1 && evaluator.supports_batch()) {
        run_sims_batched(tree, pos, evaluator, cfg, root_player, explore, batch_size,
                          cfg.n_simulations, &actual_sims);
    } else {
        for (int i = 0; i < cfg.n_simulations; i++) {
            simulate_once_pushpop(tree, pos, evaluator, cfg, root_player, explore);
            actual_sims++;
            if (cfg.early_stop_enabled && ((i + 1) % cfg.early_stop_check_every == 0)) {
                if (should_early_stop(tree.root(), cfg)) break;
            }
        }
    }

    float tau = explore ? cfg.policy_temperature : 0.0f;
    MCTSNode* best_node = sample_from_visits(tree.root(), tau, tree.rng());
    if (!best_node) {
        // Same error case as the original ("No move found after MCTS
        // simulations") — shouldn't happen if the position isn't already
        // terminal at call time.
        ChooseMoveResult r;
        r.instant_mate = false;
        r.stats = SearchStats{};
        return r;
    }

    root = tree.root();
    float entropy = 0.0f;
    int total_root_visits = 0;
    for (int i = 0; i < root->num_children; i++) total_root_visits += root->children[i]->N;
    if (total_root_visits > 0) {
        for (int i = 0; i < root->num_children; i++) {
            float p = static_cast<float>(root->children[i]->N) / static_cast<float>(total_root_visits);
            if (p > 0.0f) entropy -= p * std::log(p);
        }
    }
    ChooseMoveResult result;
    result.move = best_node->move;
    result.stats = SearchStats{entropy, actual_sims};

    // "Clean" distribution (tau=1.0) BEFORE advance_root — see the comment
    // on ChooseMoveResult::root_policy_clean in mcts_search.hpp.
    result.root_policy_clean = get_root_policy(tree, 1.0f);

    tree.advance_root(best_node->move);
    return result;
}

std::vector<std::pair<Move, float>> get_root_policy(const MctsTree& tree, float tau) {
    std::vector<std::pair<Move, float>> result;
    MCTSNode* root = tree.root();
    if (!root || root->num_children == 0) return result;

    if (tau <= 0.001f) {
        MCTSNode* best = get_most_visited_child(root);
        for (int i = 0; i < root->num_children; i++) {
            MCTSNode* c = root->children[i];
            result.emplace_back(c->move, (c == best) ? 1.0f : 0.0f);
        }
        return result;
    }

    float inv_tau = 1.0f / tau;
    std::vector<float> weights(root->num_children);
    float sum_weights = 0.0f;
    for (int i = 0; i < root->num_children; i++) {
        float n_val = static_cast<float>(root->children[i]->N > 0 ? root->children[i]->N : 1e-12f);
        weights[i] = std::pow(n_val, inv_tau);
        sum_weights += weights[i];
    }
    for (int i = 0; i < root->num_children; i++) {
        float prob = (sum_weights > 0.0f) ? weights[i] / sum_weights : 1.0f / static_cast<float>(root->num_children);
        result.emplace_back(root->children[i]->move, prob);
    }
    return result;
}

}  // namespace mcts
