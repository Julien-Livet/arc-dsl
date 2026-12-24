"""Semantic graphs of the DSL primitives (issue #9).

Each primitive of dsl.py becomes the graph of the canonical AST of its body,
as subdsl.py canonicalizes it (PARAM_i, LOCAL_i). Every node carries a kind
and a symbol taken from a finite vocabulary: a structural AST class name
(Call, BinOp, comprehension...) or a symbol of subdsl.SYMBOLS. Edges go from
parent to child and carry the role of the child (AST field, argument index),
so that the order of arguments is kept: `x - 1` and `1 - x`, or `(i, 0)` and
`(0, i)`, give different graphs, while the set of symbols does not tell them
apart.

A reference to another primitive is a node of kind "primitive": its meaning
is that primitive's own graph. The calls between primitives form an acyclic
graph (only `power` calls itself), so a model can compute the embedding of
the callees first, level by level (topological_levels), and use it for the
"primitive" nodes of the callers.

The module does not depend on torch: SemanticGraph.encode gives plain lists
of indices, ready for torch_geometric.

Findings and proposed use in the model: docs/issue-9-semantic-description.md
"""

import ast
from dataclasses import dataclass
from pathlib import Path

import subdsl
from subdsl import DSL_PATH, OPERATORS, SYMBOLS, canonicalize_function

# Index of a list element in an edge role: args[0] ... args[7]; any later
# element shares args[7].
MAX_INDEX = 7

# Statement lists: their elements get the role of the field (body, orelse)
# without an index, and consecutive statements are linked by a "next" edge.
STATEMENT_FIELDS = {"body", "orelse"}

# Lambda parameters are renamed by position, so that `lambda y, z: f(y, z)`
# and `lambda x, y: f(x, y)` give the same graph. The names stay in SYMBOLS.
# A name of LAMBDA_PARAMETERS that a lambda does not bind (none in dsl.py)
# keeps its name and could be confused with a renamed parameter.
LAMBDA_PARAMETERS = ("x", "y", "z", "a")

# AST classes that may appear as structural nodes. Anything else raises: the
# builder never drops a construct silently.
STRUCTURAL_NODES = (
    "Assign", "Attribute", "AugAssign", "BinOp", "BoolOp", "Break", "Call",
    "Compare", "Continue", "Dict", "Expr", "For", "FunctionDef",
    "GeneratorExp", "If", "IfExp", "Lambda", "List", "ListComp", "Return",
    "Set", "SetComp", "Slice", "Starred", "Subscript", "Tuple", "UnaryOp",
    "While", "arguments", "comprehension", "keyword",
)

KINDS = (
    "node",        # structural AST node (symbol = AST class name)
    "param",       # PARAM_i
    "local",       # LOCAL_i
    "primitive",   # reference to a primitive of dsl.py
    "name",        # builtin (len, max...) or lambda parameter
    "constant",    # 0, 1, True, None...
    "operator",    # +, ==, not in...
    "attribute",   # .count, .add... (not the primitive add)
    "keyword",     # key=, default=
)

_SKIPPED = (ast.expr_context,)


@dataclass(frozen=True)
class SemanticNode:
    kind: str
    symbol: str


@dataclass
class SemanticGraph:
    name: str
    nodes: list
    edges: list     # (parent, child, role)

    @property
    def callees(self):
        """Primitives referenced in the body, the primitive itself included."""
        return sorted({n.symbol for n in self.nodes if n.kind == "primitive"})

    def directed_edges(self, reverse=True):
        """Edges with, if reverse, a child -> parent copy of role '^role'."""
        edges = list(self.edges)

        if reverse:
            edges += [(child, parent, "^" + role) for parent, child, role in self.edges]

        return edges

    def encode(self, symbol_index, kind_index, role_index, reverse=True):
        """Plain lists for a GNN: node symbols, node kinds, edge_index [2, E],
        edge types. role_index must contain the '^role' entries if reverse."""
        edges = self.directed_edges(reverse)

        return {
            "symbols": [symbol_index[n.symbol] for n in self.nodes],
            "kinds": [kind_index[n.kind] for n in self.nodes],
            "edge_index": [[e[0] for e in edges], [e[1] for e in edges]],
            "edge_types": [role_index[e[2]] for e in edges],
        }


class _LambdaRenamer(ast.NodeTransformer):
    """Rename lambda parameters by position. A nested lambda continues the
    numbering of the enclosing ones, so that no name is captured."""

    def __init__(self):
        self.scopes = []

    def visit_Lambda(self, node):
        start = sum(len(scope) for scope in self.scopes)

        if start + len(node.args.args) > len(LAMBDA_PARAMETERS):
            raise ValueError("too many nested lambda parameters")

        mapping = {}

        for position, argument in enumerate(node.args.args, start):
            mapping[argument.arg] = LAMBDA_PARAMETERS[position]
            argument.arg = LAMBDA_PARAMETERS[position]

        self.scopes.append(mapping)
        node.body = self.visit(node.body)
        self.scopes.pop()

        return node

    def visit_Name(self, node):
        for mapping in reversed(self.scopes):
            if node.id in mapping:
                node.id = mapping[node.id]
                break

        return node


def _body(function_node):
    body = function_node.body

    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]

    return body


def _constant_symbol(value):
    if isinstance(value, bool) or value is None:
        return str(value)

    if isinstance(value, int):
        return str(value)

    if isinstance(value, float):
        return "float"

    raise ValueError(f"unsupported constant: {value!r}")


def semantic_graph(function_node, primitives):
    """Graph of one primitive. primitives: names of all the primitives."""
    canonical = _LambdaRenamer().visit(canonicalize_function(function_node))
    nodes, edges = [], []

    def add(kind, symbol, parent=None, role=None):
        if kind != "node" and symbol not in SYMBOLS:
            raise ValueError(f"{function_node.name}: symbol {symbol!r} not in subdsl.SYMBOLS")

        if kind == "node" and symbol not in STRUCTURAL_NODES:
            raise ValueError(f"{function_node.name}: unsupported construct {symbol}")

        index = len(nodes)
        nodes.append(SemanticNode(kind, symbol))

        if parent is not None:
            edges.append((parent, index, role))

        return index

    def name_kind(identifier):
        if identifier.startswith("PARAM_"):
            return "param"

        if identifier.startswith("LOCAL_"):
            return "local"

        if identifier in primitives:
            return "primitive"

        return "name"

    def visit_list(items, parent, field):
        previous = None

        for position, item in enumerate(items):
            if field in STATEMENT_FIELDS:
                role = field
            else:
                role = f"{field}[{min(position, MAX_INDEX)}]"

            index = visit(item, parent, role)

            if field in STATEMENT_FIELDS and previous is not None:
                edges.append((previous, index, "next"))

            previous = index

    def visit(node, parent, role):
        if isinstance(node, ast.Name):
            return add(name_kind(node.id), node.id, parent, role)

        if isinstance(node, ast.Constant):
            return add("constant", _constant_symbol(node.value), parent, role)

        if isinstance(node, ast.arg):
            return add("name", node.arg, parent, role)

        if type(node) in OPERATORS:
            return add("operator", OPERATORS[type(node)], parent, role)

        index = add("node", type(node).__name__, parent, role)

        if isinstance(node, ast.Attribute):
            visit(node.value, index, "value")
            add("attribute", node.attr, index, "attr")
            return index

        if isinstance(node, ast.keyword):
            add("keyword", node.arg, index, "arg")
            visit(node.value, index, "value")
            return index

        for field, value in ast.iter_fields(node):
            if isinstance(value, _SKIPPED) or value is None:
                continue

            if isinstance(value, ast.AST):
                visit(value, index, field)
            elif isinstance(value, list):
                visit_list([v for v in value if isinstance(v, ast.AST)], index, field)

        return index

    root = add("node", "FunctionDef")
    arguments = canonical.args

    for position, argument in enumerate(arguments.posonlyargs + arguments.args + arguments.kwonlyargs):
        add("param", argument.arg, root, f"param[{min(position, MAX_INDEX)}]")

    visit_list(_body(canonical), root, "body")

    return SemanticGraph(function_node.name, nodes, edges)


def build_semantic_graphs(path=DSL_PATH):
    """{name: SemanticGraph} for every primitive, in the order of dsl.py."""
    module = ast.parse(Path(path).read_text(encoding="utf-8"))
    functions = [n for n in module.body if isinstance(n, ast.FunctionDef)]
    primitives = {f.name for f in functions}

    return {f.name: semantic_graph(f, primitives) for f in functions}


def call_graph(graphs):
    """{name: callees}, without the primitive itself (power calls itself)."""
    return {name: tuple(c for c in g.callees if c != name) for name, g in graphs.items()}


def self_calls(graphs):
    return sorted(name for name, g in graphs.items() if name in g.callees)


def topological_levels(calls):
    """Levels of the call graph: level 0 calls no primitive, level k only
    calls primitives of lower levels. Raises ValueError on a cycle."""
    level, visiting = {}, set()

    def depth(name, path=()):
        if name in level:
            return level[name]

        if name in visiting:
            raise ValueError("cycle in the call graph: " + " -> ".join(path + (name,)))

        visiting.add(name)
        level[name] = 1 + max((depth(c, path + (name,)) for c in calls[name]), default=-1)
        visiting.discard(name)

        return level[name]

    for name in calls:
        depth(name)

    levels = [[] for _ in range(max(level.values(), default=-1) + 1)]

    for name in calls:   # keeps the order of dsl.py inside a level
        levels[level[name]].append(name)

    return levels


def symbol_vocabulary():
    """Every symbol a node can carry: structural nodes, then subdsl.SYMBOLS."""
    return list(STRUCTURAL_NODES) + sorted(SYMBOLS)


def role_vocabulary(graphs, reverse=True):
    roles = sorted({role for g in graphs.values() for _, _, role in g.edges})

    if reverse:
        roles += ["^" + role for role in roles]

    return roles


if __name__ == "__main__":
    graphs = build_semantic_graphs()
    calls = call_graph(graphs)
    levels = topological_levels(calls)
    sizes = sorted(len(g.nodes) for g in graphs.values())

    print(f"{len(graphs)} primitives, {sum(sizes)} nodes "
          f"(median {sizes[len(sizes) // 2]}, max {sizes[-1]}), "
          f"{len({n.symbol for g in graphs.values() for n in g.nodes})} distinct symbols, "
          f"{len(role_vocabulary(graphs, reverse=False))} edge roles")
    print(f"{sum(1 for c in calls.values() if c)} primitives call other primitives; "
          f"levels: {[len(level) for level in levels]}; self calls: {self_calls(graphs)}")
