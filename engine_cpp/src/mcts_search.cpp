#include "mcts_search.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include "feature_config.hpp"
#include "finite_bits.hpp"
#include <cstdio>

namespace mcts {

namespace {

// Aborted: expansion attempt failed due to node pool exhaustion (or the
// children array) during select_leaf — simulation to be discarded WITHOUT
// any statistical update (neither backup nor virtual loss), because "node"
// is neither a true terminal nor has it been evaluated (reachable only with
// a very high --n-simulations: the default POOL_SIZE is 1,000,000).
enum class LeafType { Terminal, TT, NeedsEval, Aborted };

struct LeafInfo {
    LeafType type;
    MCTSNode* node;
    int pushes;
    float value;
    // For the UCI engine: plies to the end from the leaf (0 at the end of
    // the game, the network's moves-left head at an evaluated leaf), -1 when
    // unknown
    float m = -1.0f;
};

// For the UCI engine (SearchConfig::mate_solver). A checkmate on the board:
// the player who moved into this node has mated.
void mark_mate(MCTSNode* node, const ChessPosition& pos) {
    if (!pos.has_legal_moves() && pos.in_check(pos.current_player())) {
        node->proven = 1;
        node->mate_plies = 0;
    }
}

// A node's proof from its children (moves of the side to move here): one
// child that mates by force makes this node lost for the player who moved
// into it, in the fewest plies; every legal move expanded and every one of
// them mated by force makes it won, in the most plies (the defender delays).
void prove_from_children(MCTSNode* x) {
    int best_win = -1, longest_loss = 0;
    bool all_lose = x->expanded && x->num_untried == 0 && x->num_children > 0;
    for (int i = 0; i < x->num_children; i++) {
        const MCTSNode* c = x->children[i];
        if (c->proven == 1 && (best_win < 0 || c->mate_plies < best_win)) best_win = c->mate_plies;
        if (c->proven != -1) all_lose = false;
        else if (c->mate_plies > longest_loss) longest_loss = c->mate_plies;
    }
    if (best_win >= 0) {
        x->proven = -1;
        x->mate_plies = static_cast<int16_t>(best_win + 1);
    } else if (all_lose) {
        x->proven = 1;
        x->mate_plies = static_cast<int16_t>(longest_loss + 1);
    } else {
        x->proven = 0;
        x->mate_plies = 0;
    }
}

// After a mate found on the board: the proofs of its ancestors, up to the
// first that does not change.
void propagate_proof(MCTSNode* leaf) {
    for (MCTSNode* x = leaf->parent; x != nullptr; x = x->parent) {
        const int8_t was = x->proven;
        const int16_t was_plies = x->mate_plies;
        prove_from_children(x);
        if (x->proven == was && x->mate_plies == was_plies) break;
    }
}

// The search is over at the root: a mate proven for the side to move, or
// every move proven lost.
bool root_decided(const MCTSNode* root) {
    if (root == nullptr) return false;
    if (root->proven == 1) return true;
    for (int i = 0; i < root->num_children; i++)
        if (root->children[i]->proven == 1) return true;
    return false;
}

// Forward declarations (defined further below in this anonymous namespace,
// but used by run_sims_batched which appears earlier in the file).
bool should_early_stop(MCTSNode* root, const SearchConfig& cfg);

// Progressive widening: select_leaf admits a node's next child from the END
// of node->untried, and expand() fills untried in move generation order. The
// untried moves are sorted by ascending prior right after the expansion,
// and again at the root after the Dirichlet noise has changed the priors,
// so a node with few visits considers the moves the network rates highest.
// With pw_c=3 a node visited once has 3 children, four times 6. Stable:
// equal priors keep generation order.
void order_untried_by_prior(MCTSNode* node) {
    if (node == nullptr || node->num_untried < 2) return;
    std::stable_sort(node->untried, node->untried + node->num_untried,
                     [](const UntriedMove& a, const UntriedMove& b) { return a.prior < b.prior; });
}

// Value of a finished position: checkmate/stalemate take priority over the
// 50-move rule.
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

// A position already seen in the game or along this line: a draw inside the
// search (SearchConfig::repetition_draw). Checked right after each move of the
// descent, never at the root, and before the transposition table, whose key
// ignores the history. Once a repetition, always one (the history only grows),
// so the verdict stays valid when the tree is reused for the next move.
bool repetition_draw_here(const ChessPosition& pos, const SearchConfig& cfg) {
    return cfg.repetition_draw && pos.repetition_count() >= 1;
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
            return LeafInfo{LeafType::Terminal, node, pushes, terminal_value(pos, root_perspective), 0.0f};

        if (!node->expanded) {
            eval.expand(node, pos);
            order_untried_by_prior(node);
        }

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

            if (pos.done()) {
                mark_mate(child, pos);  // UCI engine: read only with mate_solver
                return LeafInfo{LeafType::Terminal, child, pushes, terminal_value(pos, root_perspective), 0.0f};
            }
            if (repetition_draw_here(pos, cfg))
                return LeafInfo{LeafType::Terminal, child, pushes, 0.0f};

            float tt_v;
            if (tree.tt_probe(child_key, root_perspective, &tt_v))
                return LeafInfo{LeafType::TT, child, pushes, tt_v};

            // Expand and evaluate in a single forward pass (if the backend supports it).
            float child_val = 0.0f;
            bool got_v = eval.expand_and_evaluate(child, pos, root_perspective, &child_val);
            order_untried_by_prior(child);
            if (got_v) {
                tree.tt_store(child_key, child_val, root_perspective);
                return LeafInfo{LeafType::TT, child, pushes, child_val, child->m_net};
            }
            return LeafInfo{LeafType::NeedsEval, child, pushes, 0.0f, child->m_net};
        }

        if (node->num_children == 0)
            return LeafInfo{LeafType::NeedsEval, node, pushes, 0.0f, node->m_net};

        MCTSNode* best = best_child(node, cfg);
        pos.push(best->move);
        pushes++;
        path[(*path_len)++] = best;
        node = best;

        if (repetition_draw_here(pos, cfg)) return LeafInfo{LeafType::Terminal, node, pushes, 0.0f};
        if (depth >= cfg.max_depth) return LeafInfo{LeafType::NeedsEval, node, pushes, 0.0f};
    }
}

void simulate_once_pushpop(MctsTree& tree, ChessPosition& pos, IEvaluator& eval,
                            const SearchConfig& cfg, int root_perspective, bool explore) {
    // The path buffer is sized on cfg.max_depth, as in run_sims_batched.
    std::vector<MCTSNode*> path(static_cast<size_t>(cfg.max_depth) + 4);
    int path_len = 0;

    LeafInfo res = select_leaf(tree, pos, eval, cfg, root_perspective, explore, path.data(), &path_len);

    if (res.type != LeafType::Aborted) {
        float v = res.value;
        if (res.type == LeafType::NeedsEval) {
            v = eval.evaluate(pos, root_perspective);
            tree.tt_store(res.node->key, v, root_perspective);
        }
        backup(res.node, v, root_perspective, res.m);
        if (cfg.mate_solver && res.type == LeafType::Terminal && res.node->proven != 0) propagate_proof(res.node);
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
        // Same convention as backup(): W is from the point of view of the
        // player who chose the move into n (see the note there).
        n->W += (n->player == root_perspective) ? -v : v;
        n->Q = (n->N > 0) ? n->W / static_cast<float>(n->N) : 0.0f;
        n->cached_sqrt_n = std::sqrt(static_cast<float>(n->N));
    }
}

void run_sims_batched(MctsTree& tree, ChessPosition& pos, IEvaluator& eval,
                       const SearchConfig& cfg, int root_perspective, bool explore,
                       int batch_size, int sims_budget, int* actual_sims) {
    int sims_done = 0;

    // Buffers reused across calls (live in the MctsTree, one instance per
    // thread): at steady state these lines do not allocate on the heap —
    // resize()/reserve() to a size already reached in a previous move are
    // no-ops on capacity. Only grows if batch_size or max_depth exceed the
    // largest seen so far (e.g. different cfg between cycles).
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
                backup(res.node, res.value, root_perspective, res.m);
                if (cfg.mate_solver && res.type == LeafType::Terminal && res.node->proven != 0)
                    propagate_proof(res.node);
            } else if (res.type == LeafType::NeedsEval) {
                // Features must be extracted NOW (position still at the
                // leaf), the batched evaluation happens after the pop.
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
        if (cfg.mate_solver && root_decided(tree.root())) break;  // UCI engine: a mate proven at the root
        if (cfg.between_waves && cfg.between_waves(sims_done)) break;  // UCI engine: "stop", time limit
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

// check_instant_mate: looks for a move that delivers checkmate in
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

namespace {
std::atomic<long long> g_unscored_nodes{0};
std::atomic<long long> g_partly_unscored_nodes{0};

// Prints a node and its children (stderr), for the first few nodes with
// children that have no finite score.
void describe_node(const char* what, long long k, const MCTSNode* node, const SearchConfig& cfg) {
    std::fprintf(stderr,
                 "[search] %s #%lld: node N=%d W=%g Q=%g sqrtN=%g vl=%d player=%d root=%d expanded=%d "
                 "dirichlet=%d children=%d untried=%d/%d prior=%g\n",
                 what, k + 1, node->N, node->W, node->Q, node->cached_sqrt_n, node->virtual_loss, node->player,
                 node->parent == nullptr ? 1 : 0, node->expanded ? 1 : 0, node->dirichlet_applied ? 1 : 0,
                 node->num_children, node->num_untried, node->capacity_untried, node->prior);
    for (int i = 0; i < node->num_children && i < 16; i++) {
        const MCTSNode* c = node->children[i];
        std::fprintf(stderr, "[search]   child %d: N=%d W=%g Q=%g prior=%g repeat=%g vl=%d expanded=%d score=%g\n", i,
                     c->N, c->W, c->Q, c->prior, c->repeat_penalty, c->virtual_loss, c->expanded ? 1 : 0,
                     calculate_puct(node, c, cfg.c_puct));
    }
}
}  // namespace

long long unscored_node_count() { return g_unscored_nodes.load(std::memory_order_relaxed); }
long long partly_unscored_node_count() { return g_partly_unscored_nodes.load(std::memory_order_relaxed); }

namespace {
// For the UCI engine. Plies to the end from a node: the average backed up
// through it, or the network's own estimate, or -1.
float plies_left(const MCTSNode* n) { return n->m_n > 0 ? n->m_sum / static_cast<float>(n->m_n) : n->m_net; }

// SearchConfig::moves_left_slope: among moves that clearly win, the one that
// ends sooner; among moves that clearly lose, the one that lasts longer
// (Lc0's moves-left utility).
float moves_left_utility(const MCTSNode* node, const MCTSNode* child, const SearchConfig& cfg) {
    if (cfg.moves_left_slope <= 0.0f || child->N == 0) return 0.0f;
    const float cm = plies_left(child), pm = plies_left(node);
    if (cm < 0.0f || pm < 0.0f) return 0.0f;
    const float q = child->Q, aq = std::fabs(q);
    if (aq < cfg.moves_left_threshold) return 0.0f;
    const float u = std::clamp(cfg.moves_left_slope * (cm - pm), -cfg.moves_left_cap, cfg.moves_left_cap);
    return (q > 0.0f ? -u : u) * (cfg.moves_left_a * aq + cfg.moves_left_b * aq * aq);
}
}  // namespace

MCTSNode* best_child(MCTSNode* node, const SearchConfig& cfg) {
    // For the UCI engine (SearchConfig::mate_solver): a child that mates by
    // force is taken at once, the shortest mate first; children mated by
    // force are passed over while any other is left.
    bool skip_lost = false;
    if (cfg.mate_solver) {
        MCTSNode* mate = nullptr;
        int lost = 0;
        for (int i = 0; i < node->num_children; i++) {
            MCTSNode* c = node->children[i];
            if (c->proven == 1 && (mate == nullptr || c->mate_plies < mate->mate_plies)) mate = c;
            lost += c->proven == -1;
        }
        if (mate != nullptr) return mate;
        skip_lost = lost > 0 && lost < node->num_children;
    }
    MCTSNode* best = nullptr;
    float best_score = -1e18f;
    int unscored = 0;
    for (int i = 0; i < node->num_children; i++) {
        if (skip_lost && node->children[i]->proven == -1) continue;
        float score = calculate_puct(node, node->children[i], cfg.c_puct) +
                      moves_left_utility(node, node->children[i], cfg);
        unscored += finite_bits(score) ? 0 : 1;
        if (score > best_score) { best_score = score; best = node->children[i]; }
    }
    // Only counted and described: a child without a finite score is never
    // chosen here, so its branch silently stops being searched.
    if (unscored > 0 && best != nullptr) {
        const long long k = g_partly_unscored_nodes.fetch_add(1, std::memory_order_relaxed);
        if (k < 3) describe_node("some children without a finite score", k, node, cfg);
    }
    // With every score NaN no child would be chosen. The callers only ask
    // when the node has children, so one is always returned: the most visited.
    if (best == nullptr && node->num_children > 0) {
        const long long k = g_unscored_nodes.fetch_add(1, std::memory_order_relaxed);
        if (k < 3) describe_node("no child with a finite score", k, node, cfg);
        best = node->children[0];
        for (int i = 1; i < node->num_children; i++)
            if (node->children[i]->N > best->N) best = node->children[i];
    }
    return best;
}

int allowed_children(const MCTSNode* node, const SearchConfig& cfg) {
    if (cfg.pw_c <= 0.0f) return 1000000000;
    int allowed = static_cast<int>(cfg.pw_c * std::pow(static_cast<float>(node->N), cfg.pw_alpha));
    return allowed > 1 ? allowed : 1;
}

void backup(MCTSNode* leaf, float v_leaf_from_root, int root_perspective) {
    backup(leaf, v_leaf_from_root, root_perspective, -1.0f);
}

// For the UCI engine: m_leaf, the plies to the end from the leaf (-1:
// unknown), is averaged into each ancestor plus its distance from the leaf;
// read only by the moves-left option (SearchConfig::moves_left_slope).
void backup(MCTSNode* leaf, float v_leaf_from_root, int root_perspective, float m_leaf) {
    if (m_leaf >= 0.0f) {
        float m = m_leaf;
        for (MCTSNode* x = leaf; x != nullptr; x = x->parent, m += 1.0f) {
            x->m_sum += m;
            x->m_n += 1;
        }
    }
    // Sign of the backed-up value: node->player is the side to move AT the
    // node, while best_child maximizes child->Q on behalf of the side to move
    // at the PARENT, i.e. the player who chooses the move into the child.
    // W/Q are therefore from that player's point of view (-node->player);
    // tools/search_sign_check.cpp checks it.
    MCTSNode* current = leaf;
    while (current != nullptr) {
        current->N += 1;
        if (current->player == root_perspective) {
            current->W -= v_leaf_from_root;
        } else {
            current->W += v_leaf_from_root;
        }
        current->Q = current->W / static_cast<float>(current->N);
        current->cached_sqrt_n = std::sqrt(static_cast<float>(current->N));
        current = current->parent;
    }
}

ChooseMoveResult choose_move(MctsTree& tree, ChessPosition& pos, IEvaluator& evaluator,
                              const SearchConfig& cfg, bool explore,
                              const std::unordered_map<uint64_t, int>* position_counts) {
    // Defensive guard: like select_leaf(), choose_move() does not expand a
    // finished position (the callers already stop the game when pos.done()).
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
        r.root_value = 1.0f;
        r.search_q = 1.0f;
        return r;
    }

    tree.prepare_root(root_player);
    if (tree.root() == nullptr) tree.set_root_if_null(Move{}, root_player);

    MCTSNode* root = tree.root();
    const int reused_visits = root->N;
    if (!root->expanded) {
        evaluator.expand(root, pos);
        order_untried_by_prior(root);
    }

    if (explore && cfg.repeat_penalty_at_root > 0.0f && position_counts != nullptr) {
        // Direct lookup in GameState's map of positions (no collisions), once
        // per real move, only over the root's children/untried moves.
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
        order_untried_by_prior(root);
    }

    // Leaves per wave (--leaf-batch-size, default 32). Must stay <= the
    // max_batch_wave of InferenceEngineEvaluator (see main.cpp) to avoid
    // extra round-trips.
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
            // UCI engine: the same hook as run_sims_batched, every 32 simulations
            if (cfg.mate_solver && root_decided(tree.root())) break;
            if (cfg.between_waves && (i + 1) % 32 == 0 && cfg.between_waves(actual_sims)) break;
        }
    }

    float tau = explore ? cfg.policy_temperature : 0.0f;
    MCTSNode* best_node = sample_from_visits(tree.root(), tau, tree.rng());
    // For the UCI engine (SearchConfig::mate_solver), when playing its best
    // move: the shortest proven mate; otherwise the most visited move not
    // proven lost; with every move proven lost, the one that lasts longest.
    if (cfg.mate_solver && tau <= 0.001f && best_node != nullptr) {
        MCTSNode* r = tree.root();
        MCTSNode *mate = nullptr, *alive = nullptr, *longest = nullptr;
        for (int i = 0; i < r->num_children; i++) {
            MCTSNode* c = r->children[i];
            if (c->proven == 1 && (mate == nullptr || c->mate_plies < mate->mate_plies)) mate = c;
            if (c->proven != -1 && (alive == nullptr || c->N > alive->N)) alive = c;
            if (c->proven == -1 && (longest == nullptr || c->mate_plies > longest->mate_plies)) longest = c;
        }
        best_node = mate != nullptr ? mate : alive != nullptr ? alive : longest != nullptr ? longest : best_node;
    }
    if (!best_node) {
        // No move found after the simulations: shouldn't happen if the
        // position isn't already terminal at call time.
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
    result.reused_visits = reused_visits;
    result.stats = SearchStats{entropy, actual_sims};

    // "Clean" distribution (tau=1.0) BEFORE advance_root — see the comment
    // on ChooseMoveResult::root_policy_clean in mcts_search.hpp.
    result.root_policy_clean = get_root_policy(tree, 1.0f);

    // W/Q of a node are from the point of view of the player who moved into
    // it (see backup): the root's from the opponent's, a child's from the
    // side to move's.
    const MCTSNode* top = get_most_visited_child(root);
    result.root_value = std::max(-root->Q, top != nullptr ? top->Q : -root->Q);
    result.search_q = top != nullptr ? top->Q : -root->Q;
    // UCI engine: a proven result is the value of the move played
    if (cfg.mate_solver && best_node->proven != 0) result.search_q = result.root_value = best_node->proven;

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
