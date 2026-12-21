import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import subdsl
from analyze_semantics import (
    grounded_features,
    model_tokens,
    program_embedding,
    read_checkpoint,
    similarity_matrix,
    wl_features,
)
from semantic_graph import (
    KINDS,
    LAMBDA_PARAMETERS,
    STRUCTURAL_NODES,
    build_semantic_graphs,
    call_graph,
    role_vocabulary,
    self_calls,
    semantic_graph,
    symbol_vocabulary,
    topological_levels,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def graphs():
    return build_semantic_graphs()


def graph_of(source, primitives=frozenset()):
    function = ast.parse(source).body[0]
    return semantic_graph(function, set(primitives) | {function.name})


def signature(graph):
    return [(n.kind, n.symbol) for n in graph.nodes], sorted(graph.edges)


# --------------------------------------------------------------------------
# subdsl.SymbolExtractor
# --------------------------------------------------------------------------
@pytest.mark.parametrize("primitive, symbol", [
    ("difference", "for"),        # comprehension
    ("invert", "else"),           # conditional expression
    ("compose", "lambda"),
    ("order", "key"),             # keyword name
    ("maximum", "default"),
    ("mostcommon", "count"),      # attribute
    ("insert", "union"),
    ("rbind", "co_argcount"),
    ("hperiod", "issubset"),
    ("combine", "*"),             # unpacking
    ("crop", ":"),                # slice
    ("objects", "continue"),
    ("occurrences", "break"),
])
def test_extractor_emits_symbols_of_every_construct(primitive, symbol):
    assert symbol in subdsl.extract_functions()[primitive]["symbols"]


def test_extractor_has_no_unknown_symbol():
    results = subdsl.extract_functions()

    assert len(results) == 160
    assert all(not data["unknown_symbols"] for data in results.values())


def test_extractor_covers_every_symbol_of_the_graph(graphs):
    results = subdsl.extract_functions()

    for name, graph in graphs.items():
        # function parameters are not visited by the extractor, lambda
        # parameters are renamed by position in the graph
        leaves = {n.symbol for n in graph.nodes
                  if n.kind not in ("node", "param") and n.symbol not in LAMBDA_PARAMETERS}
        assert leaves <= set(results[name]["symbols"]), name


def test_subdsl_does_not_depend_on_the_working_directory(tmp_path):
    code = f"import sys; sys.path.insert(0, {str(ROOT)!r}); import subdsl; print(len(subdsl.extract_functions()))"
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path,
                            capture_output=True, text=True, check=True)

    assert result.stdout.strip() == "160"


# --------------------------------------------------------------------------
# Semantic graphs
# --------------------------------------------------------------------------
def test_every_primitive_has_a_graph_with_finite_labels(graphs):
    vocabulary = set(symbol_vocabulary())

    assert len(graphs) == 160

    for name, graph in graphs.items():
        assert graph.nodes[0].symbol == "FunctionDef"

        for node in graph.nodes:
            assert node.kind in KINDS
            assert node.symbol in vocabulary
            assert node.kind != "node" or node.symbol in STRUCTURAL_NODES

        # a tree (one parent per node) plus "next" edges between statements
        parents = [child for _, child, role in graph.edges if role != "next"]
        assert sorted(parents) == list(range(1, len(graph.nodes))), name


def test_graphs_distinguish_every_primitive(graphs):
    features = {name: tuple(sorted(wl_features(g).items())) for name, g in graphs.items()}

    assert len(set(features.values())) == 160


@pytest.mark.parametrize("a, b", [
    ("toivec", "tojvec"), ("rot90", "rot270"), ("uppermost", "leftmost"),
    ("inbox", "outbox"), ("hsplit", "vsplit"),
])
def test_graphs_separate_primitives_with_the_same_symbol_set(graphs, a, b):
    results = subdsl.extract_functions()

    assert results[a]["symbols"] == results[b]["symbols"]
    assert signature(graphs[a]) != signature(graphs[b])


def test_argument_order_is_kept():
    first = graph_of("def f(a, b):\n    return a - b\n")
    second = graph_of("def f(a, b):\n    return b - a\n")

    assert signature(first) != signature(second)
    assert ("param", "PARAM_0") in [(n.kind, n.symbol) for n in first.nodes]
    assert {role for _, _, role in first.edges} >= {"left", "right", "op", "param[0]", "param[1]"}


def test_lambda_parameters_are_renamed_by_position():
    first = graph_of("def f(g):\n    return lambda y, z: g(y, z)\n")
    second = graph_of("def f(g):\n    return lambda x, y: g(x, y)\n")

    assert signature(first) == signature(second)


def test_nested_lambdas_do_not_capture_names():
    nested = graph_of("def f(g):\n    return lambda y: map(lambda x: g(y, x), y)\n")
    renamed = graph_of("def f(g):\n    return lambda a: map(lambda b: g(a, b), a)\n")
    swapped = graph_of("def f(g):\n    return lambda a: map(lambda b: g(b, a), a)\n")

    assert signature(nested) == signature(renamed)
    assert signature(nested) != signature(swapped)


def test_attributes_are_not_primitives(graphs):
    kinds = {(n.kind, n.symbol) for n in graphs["dedupe"].nodes}

    assert ("attribute", "index") in kinds
    assert ("primitive", "index") not in kinds


def test_unsupported_construct_raises():
    with pytest.raises(ValueError, match="not in subdsl.SYMBOLS|unsupported"):
        graph_of("def f(a):\n    return 'text' if a else 7\n")


def test_statements_are_linked_in_order(graphs):
    graph = graphs["objects"]
    statements = [child for parent, child, role in graph.edges if parent == 0 and role == "body"]
    nexts = [(a, b) for a, b, role in graph.edges if role == "next"]

    assert len(statements) == 8
    assert set(zip(statements, statements[1:])) <= set(nexts)


def test_encode_gives_indices_for_a_gnn(graphs):
    symbols = {s: i for i, s in enumerate(symbol_vocabulary())}
    kinds = {k: i for i, k in enumerate(KINDS)}
    roles = {r: i for i, r in enumerate(role_vocabulary(graphs))}
    graph = graphs["mfilter"]
    encoded = graph.encode(symbols, kinds, roles)

    assert len(encoded["symbols"]) == len(encoded["kinds"]) == len(graph.nodes)
    assert len(encoded["edge_index"][0]) == len(encoded["edge_types"]) == 2 * len(graph.edges)
    assert max(max(row) for row in encoded["edge_index"]) < len(graph.nodes)


# --------------------------------------------------------------------------
# Call graph
# --------------------------------------------------------------------------
def test_call_graph_is_acyclic_except_power(graphs):
    calls = call_graph(graphs)
    levels = topological_levels(calls)
    level = {name: i for i, names in enumerate(levels) for name in names}

    assert self_calls(graphs) == ["power"]
    assert set(calls["mfilter"]) == {"merge", "sfilter"}
    assert sum(map(len, levels)) == 160

    for name, callees in calls.items():
        assert all(level[c] < level[name] for c in callees)


def test_topological_levels_detect_cycles():
    with pytest.raises(ValueError, match="cycle"):
        topological_levels({"a": ("b",), "b": ("a",)})


# --------------------------------------------------------------------------
# analyze_semantics.py
# --------------------------------------------------------------------------
def test_grounded_similarity(graphs):
    own, grounded = grounded_features(graphs)
    S = similarity_matrix(grounded)
    names = list(graphs)

    assert np.allclose(np.diag(S), 1.0) and np.allclose(S, S.T)
    # a callee's features are part of its caller's
    assert set(own["merge"]) <= set(grounded["mfilter"])
    assert not set(own["merge"]) <= set(own["mfilter"])
    assert S[names.index("mfilter"), names.index("merge")] > 0


@pytest.mark.skipif(not (ROOT / "dsl_model.pt").exists(), reason="no checkpoint")
def test_checkpoint_reader_and_program_encoder():
    state = read_checkpoint(ROOT / "dsl_model.pt")["model_state"]
    tokens = model_tokens(ROOT)
    index = {t: i for i, t in enumerate(tokens)}

    assert state["decoder.token_embed.weight"].shape[0] == len(tokens)

    a = program_embedding(state, "hconcat(I, vmirror(I))", index)
    b = program_embedding(state, "hconcat(vmirror(I), I)", index)
    c = program_embedding(state, "hconcat(I, hmirror(I))", index)

    # the current encoder does not see the order of arguments
    assert np.allclose(a, b, rtol=1e-5, atol=1e-6)
    assert not np.allclose(a, c, rtol=1e-3, atol=1e-4)
