cmake_minimum_required(VERSION 3.20)
project(chess_engine_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Optimization flags.
if(MSVC)
    add_compile_options(/O2 /fp:fast /GL /DNDEBUG /arch:AVX2)
    add_link_options(/LTCG)
else()
    add_compile_options(-O3 -ffast-math -march=native -funroll-loops -DNDEBUG -flto -fno-plt)
    add_link_options(-flto)
endif()

# ---------------------------------------------------------------------------
# "chess_core" library: pure chess engine.
# No dependency on LibTorch/CUDA — buildable and testable in isolation.
# ---------------------------------------------------------------------------
add_library(chess_core STATIC
    src/zobrist.cpp
    src/movegen.cpp
    src/chess_position.cpp
    src/engine_init.cpp
    src/game_rules.cpp
    src/opening_book.cpp
    src/san.cpp
    src/pgn.cpp
)
target_include_directories(chess_core PUBLIC include)

# ---------------------------------------------------------------------------
# "dataset_io" library: writes .npz (X/Z/PF/PD) compatible with
# train.py::ChessDataset — no dependency on numpy/Python, no dependency on
# the chess engine.
# ---------------------------------------------------------------------------
add_library(dataset_io STATIC
    src/crc32.cpp
    src/npy_format.cpp
    src/zip_writer.cpp
    src/dataset_writer.cpp
)
target_include_directories(dataset_io PUBLIC include)

# ---------------------------------------------------------------------------
# Validation tool: perft
# ---------------------------------------------------------------------------
add_executable(perft tools/perft.cpp)
target_link_libraries(perft PRIVATE chess_core)

# ---------------------------------------------------------------------------
# "mcts_core" library: MCTS algorithm, backend-agnostic via
# IEvaluator. MaterialEvaluator is included here only for validation/tests —
# InferenceEngineEvaluator (LibTorch) is the production alternative behind
# the same interface.
# ---------------------------------------------------------------------------
add_library(mcts_core STATIC
    src/encoder.cpp
    src/mcts_tree.cpp
    src/mcts_search.cpp
    src/evaluator_material.cpp
    src/policy_targets.cpp
    src/heuristic_tables.cpp
    src/heuristic_evaluator.cpp
    src/untried_pool.cpp
)
target_include_directories(mcts_core PUBLIC include)
target_link_libraries(mcts_core PUBLIC chess_core)

add_executable(mcts_selfcheck tools/mcts_selfcheck.cpp)
target_link_libraries(mcts_selfcheck PRIVATE mcts_core)

# Direction of the search: the side to move must prefer its own good moves.
add_executable(search_sign_check tools/search_sign_check.cpp)
target_link_libraries(search_sign_check PRIVATE mcts_core)

# ---------------------------------------------------------------------------
# "inference_core" library: InferenceEngine (dedicated thread + moodycamel
# lock-free queue), InferenceEngineEvaluator (bridge to IEvaluator/
# mcts_search) and FakeBackend (mock backend for concurrency tests).
# NO dependency on LibTorch: buildable and testable on any machine, with or
# without a GPU (real concurrency validation, not just structural).
# ---------------------------------------------------------------------------
add_library(inference_core STATIC
    src/inference_engine.cpp
    src/fake_backend.cpp
    src/inference_evaluator.cpp
)
target_include_directories(inference_core PUBLIC include third_party/concurrentqueue)
target_link_libraries(inference_core PUBLIC mcts_core)
find_package(Threads REQUIRED)
target_link_libraries(inference_core PUBLIC Threads::Threads)

add_executable(inference_engine_selfcheck tools/inference_engine_selfcheck.cpp)
target_link_libraries(inference_engine_selfcheck PRIVATE inference_core)

# ---------------------------------------------------------------------------
# LibTorch production backend — OFF by default because it requires LibTorch
# to be installed. On the training machine (CUDA 13.0 / PyTorch 2.9.1):
#
#   cmake -B build -DWITH_LIBTORCH=ON \
#         -DCMAKE_PREFIX_PATH=/path/to/libtorch \
#         -DCMAKE_BUILD_TYPE=Release
#
# LibTorch must be downloaded with the same CUDA tag as PyTorch (cu130),
# available at https://pytorch.org/get-started/locally/ (select "LibTorch",
# the same 2.9.1 version, the same cu130 CUDA tag already used by train.py)
# to avoid a driver/runtime mismatch between train.py and this executable on
# the same machine/GPU.
# ---------------------------------------------------------------------------
option(WITH_LIBTORCH "Build the LibTorch inference backend (requires LibTorch to be installed)" OFF)

# Inference optimization (freeze + optimize_for_inference) in the LibTorch
# backend. ON by default; can be disabled
# (-DWITH_INFER_OPT=OFF) for the NPS comparison of run_validation.sh or for
# debugging.
option(WITH_INFER_OPT "Apply freeze + optimize_for_inference to the LibTorch module" ON)

if(WITH_LIBTORCH)
    find_package(Torch REQUIRED)

    add_library(libtorch_backend STATIC src/libtorch_backend.cpp)
    target_include_directories(libtorch_backend PUBLIC include)
    target_link_libraries(libtorch_backend PUBLIC inference_core "${TORCH_LIBRARIES}")
    target_compile_features(libtorch_backend PUBLIC cxx_std_20)
    if(WITH_INFER_OPT)
        target_compile_definitions(libtorch_backend PRIVATE WITH_INFER_OPT)
    endif()

    # The -D_GLIBCXX_USE_CXX11_ABI flag is normally propagated by
    # find_package(Torch) via TORCH_CXX_FLAGS: make sure it's also applied to
    # this target to avoid an ABI mismatch.
    if(TORCH_CXX_FLAGS)
        set_property(TARGET libtorch_backend APPEND PROPERTY COMPILE_OPTIONS ${TORCH_CXX_FLAGS})
    endif()
endif()

# ---------------------------------------------------------------------------
# "selfplay_core" library: SelfPlayWorker, ArenaWorker, the UCI matches and
# the tablebases. Backend-agnostic via IEvaluator (MaterialEvaluator for
# tests, InferenceEngineEvaluator in production), writes the dataset via
# dataset_io.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Syzygy tablebases (endgame adjudication with <= N pieces in self-play). OFF
# by default: requires Fathom vendored in third_party/fathom/ (public
# domain, see third_party/fathom/README.md) and the .rtbw/.rtbz tables
# downloaded separately. Without WITH_SYZYGY, src/syzygy.cpp still compiles
# as an inert stub, so the rest of the engine is identical and buildable
# anywhere.
# ---------------------------------------------------------------------------
option(WITH_SYZYGY "Endgame adjudication via Syzygy tablebases (requires vendored Fathom)" OFF)

add_library(selfplay_core STATIC
    src/selfplay_worker.cpp
    src/arena_worker.cpp
    src/uci_engine.cpp
    src/uci_match.cpp
    src/syzygy.cpp
)
target_include_directories(selfplay_core PUBLIC include)
target_link_libraries(selfplay_core PUBLIC mcts_core dataset_io)

if(WITH_SYZYGY)
    # Fathom (tbprobe.c) is C: enable the C language and build it into the target.
    enable_language(C)
    target_sources(selfplay_core PRIVATE third_party/fathom/tbprobe.c)
    target_include_directories(selfplay_core PRIVATE third_party/fathom)
    # WITH_SYZYGY only on src/syzygy.cpp (PRIVATE): main/others use the stubs via the header.
    set_source_files_properties(src/syzygy.cpp PROPERTIES COMPILE_DEFINITIONS WITH_SYZYGY)
    find_package(Threads REQUIRED)
    target_link_libraries(selfplay_core PUBLIC Threads::Threads)

    # Diagnostics of the REAL probe on known endgames (tables only). Used by
    # run_validation.sh to validate the Syzygy chain on the target hardware.
    add_executable(syzygy_probe tools/syzygy_probe.cpp)
    target_link_libraries(syzygy_probe PRIVATE selfplay_core)
    # Positions only an underpromotion wins, from the tables (behavior check 22).
    add_executable(underpromotion_scan tools/underpromotion_scan.cpp)
    target_link_libraries(underpromotion_scan PRIVATE selfplay_core)
endif()

add_executable(selfplay_selfcheck tools/selfplay_selfcheck.cpp)
target_link_libraries(selfplay_selfcheck PRIVATE selfplay_core)

# Selfcheck of syzygy.cpp's pure functions (piece_count/probe_shape_ok/
# wdl_to_winner/fallback adjudicate) — needs neither tables nor WITH_SYZYGY.
add_executable(syzygy_selfcheck tools/syzygy_selfcheck.cpp)
target_link_libraries(syzygy_selfcheck PRIVATE selfplay_core)

# The MCTS tree is not reused across games: replays every move of every game
# on an independent ChessPosition, checking it's always legal.
add_executable(tree_reset_regression tools/tree_reset_regression.cpp)
target_link_libraries(tree_reset_regression PRIVATE selfplay_core)

add_executable(book_from_tsv tools/book_from_tsv.cpp)
target_link_libraries(book_from_tsv PRIVATE chess_core)

# What the data and the results MEAN: canonical frame, training targets vs
# inference, labels, arena attribution, opening book (see the file header).
add_executable(behavior_checks tools/behavior_checks.cpp)
target_link_libraries(behavior_checks PRIVATE selfplay_core inference_core)

# ---------------------------------------------------------------------------
# "selfplay_engine" executable: entry point of the pipeline,
# invoked by the Python conductor. heuristic/material backends always
# available (also useful in production for cycle 1); the "libtorch" backend
# requires WITH_LIBTORCH=ON (see above).
# ---------------------------------------------------------------------------
add_executable(selfplay_engine src/main.cpp)
target_link_libraries(selfplay_engine PRIVATE selfplay_core inference_core)

if(WITH_LIBTORCH)
    target_link_libraries(selfplay_engine PRIVATE libtorch_backend)
    target_compile_definitions(selfplay_engine PRIVATE WITH_LIBTORCH)
endif()

# ---------------------------------------------------------------------------
# Benchmarks: encode/mcts/engine run anywhere (no GPU); gpu requires
# WITH_LIBTORCH and a GPU.
# ---------------------------------------------------------------------------
add_executable(bench tools/bench.cpp)
target_link_libraries(bench PRIVATE selfplay_core inference_core)
if(WITH_LIBTORCH)
    target_link_libraries(bench PRIVATE libtorch_backend)
    target_compile_definitions(bench PRIVATE WITH_LIBTORCH)
endif()

# Numerical comparison LibTorch vs PyTorch (see tools/gen_parity_check_model.py)
# — only exists if WITH_LIBTORCH is enabled, since it wouldn't make sense otherwise.
if(WITH_LIBTORCH)
    add_executable(parity_check_libtorch tools/parity_check_libtorch.cpp)
    target_link_libraries(parity_check_libtorch PRIVATE libtorch_backend)
    # The same for a network with the promotion head, through the policy
    # gather (tests/test_promo_head.py).
    add_executable(promo_parity tools/promo_parity.cpp)
    target_link_libraries(promo_parity PRIVATE selfplay_core inference_core libtorch_backend)
endif()
