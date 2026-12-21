import ast
from pathlib import Path

SYMBOLS = {
    " ", ",", ".", "return", "if", "else", "elif", ":",
    "isinstance", "enumerate", "for", "in", "type", "&", "|",
    "int", "float", "tuple", "and", "or", "not", "+", "-", "*",
    "//", "%", "[", "]", "(", ")", "==", "!=", "=",
    "index", "sorted", "key", "range", "<", ">", "<=", ">=",
    "len", "min", "max", "default", "union",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "set", "frozenset", "count", "{", "}", "next", "iter",
    "zip", "lambda", "__code__", "co_argcount", "_", "sum",
    "map", "continue", "while", "add", "abs", "list",
    "True", "False", "not in", "30", "42", "a", "x", "y", "z", "ix",
    "break", "None", "issubset",
    #"is", "is not",
}

for i in range(8):
    SYMBOLS.add(f"PARAM_{i}")

for i in range(32):
    SYMBOLS.add(f"LOCAL_{i}")

# dsl.py est lu à côté de ce fichier, quel que soit le répertoire courant.
DSL_PATH = Path(__file__).with_name("dsl.py")

source = DSL_PATH.read_text(encoding="utf-8")
module = ast.parse(source)

for node in module.body:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        continue

    SYMBOLS.add(node.name)

# Correspondance entre les nœuds AST et les symboles DSL.
OPERATORS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.BitAnd: "&",
    ast.BitOr: "|",
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.Gt: ">",
    ast.LtE: "<=",
    ast.GtE: ">=",
    ast.And: "and",
    ast.Or: "or",
    ast.Not: "not",
    ast.USub: "-",
    ast.In: "in",
    ast.NotIn: "not in",
    #ast.Is: "is",
    #ast.IsNot: "is not",
}


class VariableCanonicalizer(ast.NodeTransformer):

    def __init__(self, function_node):
        self.param_map = {}
        self.local_map = {}

        # Paramètres de la fonction
        args = function_node.args

        parameters = (
            args.posonlyargs
            + args.args
            + args.kwonlyargs
        )

        for i, arg in enumerate(parameters):
            self.param_map[arg.arg] = f"PARAM_{i}"

        # Arguments *args et **kwargs
        if args.vararg:
            self.param_map[args.vararg.arg] = (
                f"PARAM_{len(self.param_map)}"
            )

        if args.kwarg:
            self.param_map[args.kwarg.arg] = (
                f"PARAM_{len(self.param_map)}"
            )

        # Recherche des variables locales
        collector = LocalVariableCollector(
            set(self.param_map)
        )
        collector.visit(function_node)

        for i, name in enumerate(collector.locals):
            self.local_map[name] = f"LOCAL_{i}"

    def visit_Name(self, node):
        if node.id in self.param_map:
            node.id = self.param_map[node.id]

        elif node.id in self.local_map:
            node.id = self.local_map[node.id]

        return node

    def visit_arg(self, node):
        if node.arg in self.param_map:
            node.arg = self.param_map[node.arg]

        return node


class LocalVariableCollector(ast.NodeVisitor):

    def __init__(self, parameters):
        self.parameters = parameters
        self.locals = []
        self.seen = set()

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Store):
            if node.id not in self.parameters and node.id not in self.seen:
                self.locals.append(node.id)
                self.seen.add(node.id)

    def visit_FunctionDef(self, node):
        # On parcourt le corps de la fonction,
        # mais pas ses éventuelles fonctions imbriquées.
        for statement in node.body:
            self.visit(statement)

    def visit_AsyncFunctionDef(self, node):
        self.visit_FunctionDef(node)

    def visit_Lambda(self, node):
        pass


class SymbolExtractor(ast.NodeVisitor):

    def __init__(self):
        self.symbols = set()
        self.identifiers = set()

    def visit_Name(self, node):
        self.identifiers.add(node.id)
        self.symbols.add(node.id)

    def visit_Constant(self, node):
        if isinstance(node.value, bool) or node.value is None:
            self.symbols.add(str(node.value))
        elif isinstance(node.value, int):
            self.symbols.add(str(node.value))
        elif isinstance(node.value, float):
            self.symbols.add("float")

    def visit_arg(self, node):
        # Paramètres des lambdas (ceux de la fonction ne sont pas visités).
        self.symbols.add(node.arg)

    def visit_Assign(self, node):
        self.symbols.add("=")
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        self.symbols.update({OPERATORS[type(node.op)], "="})
        self.generic_visit(node)

    def visit_Attribute(self, node):
        self.symbols.update({".", node.attr})
        self.generic_visit(node)

    def visit_keyword(self, node):
        self.symbols.update({node.arg, "="})
        self.generic_visit(node)

    def visit_Lambda(self, node):
        self.symbols.update({"lambda", ":"})

        if len(node.args.args) > 1:
            self.symbols.add(",")

        self.generic_visit(node)

    def visit_comprehension(self, node):
        self.symbols.update({"for", "in"})

        if node.ifs:
            self.symbols.add("if")

        self.generic_visit(node)

    def visit_IfExp(self, node):
        self.symbols.update({"if", "else"})
        self.generic_visit(node)

    def visit_Starred(self, node):
        self.symbols.add("*")
        self.generic_visit(node)

    def visit_Slice(self, node):
        self.symbols.add(":")
        self.generic_visit(node)

    def visit_Dict(self, node):
        self.symbols.update({"{", "}", ":"})

        if len(node.keys) > 1:
            self.symbols.add(",")

        self.generic_visit(node)

    def visit_ListComp(self, node):
        self.symbols.update({"[", "]"})
        self.generic_visit(node)

    def visit_SetComp(self, node):
        self.symbols.update({"{", "}"})
        self.generic_visit(node)

    def visit_Continue(self, node):
        self.symbols.add("continue")

    def visit_Break(self, node):
        self.symbols.add("break")

    def visit_BinOp(self, node):
        self.symbols.add(OPERATORS[type(node.op)])
        self.generic_visit(node)

    def visit_UnaryOp(self, node):
        self.symbols.add(OPERATORS[type(node.op)])
        self.generic_visit(node)

    def visit_BoolOp(self, node):
        self.symbols.add(OPERATORS[type(node.op)])
        self.generic_visit(node)

    def visit_Compare(self, node):
        for op in node.ops:
            self.symbols.add(OPERATORS[type(op)])
        self.generic_visit(node)

    def visit_Return(self, node):
        self.symbols.add("return")
        self.generic_visit(node)

    def visit_If(self, node):
        self.symbols.add("if")

        if node.orelse:
            if len(node.orelse) == 1 and isinstance(
                node.orelse[0], ast.If
            ):
                self.symbols.add("elif")
            else:
                self.symbols.add("else")

        self.generic_visit(node)

    def visit_For(self, node):
        self.symbols.update({"for", "in"})
        self.generic_visit(node)

    def visit_While(self, node):
        self.symbols.add("while")
        self.generic_visit(node)

    def visit_Call(self, node):
        self.symbols.update({"(", ")"})

        if len(node.args) + len(node.keywords) > 1:
            self.symbols.add(",")

        self.generic_visit(node)

    def visit_Tuple(self, node):
        self.symbols.update({"(", ")"})

        if len(node.elts) > 1:
            self.symbols.add(",")

        self.generic_visit(node)

    def visit_List(self, node):
        self.symbols.update({"[", "]"})

        if len(node.elts) > 1:
            self.symbols.add(",")

        self.generic_visit(node)

    def visit_Set(self, node):
        self.symbols.update({"{", "}"})

        if len(node.elts) > 1:
            self.symbols.add(",")

        self.generic_visit(node)

    def visit_Subscript(self, node):
        self.symbols.update({"[", "]"})
        self.generic_visit(node)


def extract_functions(filepath=DSL_PATH):

    source = Path(filepath).read_text(encoding="utf-8")
    module = ast.parse(source)

    results = {}

    for node in module.body:

        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        extractor = SymbolExtractor()

        # On analyse uniquement le corps de la fonction.
        # Les annotations et la docstring sont exclues.
        if isinstance(node, ast.FunctionDef):
            canonical_node = canonicalize_function(node)
            body = canonical_node.body
        else:
            body = node.body

        if body and isinstance(body[0], ast.Expr):
            if isinstance(body[0].value, ast.Constant) and isinstance(
                body[0].value.value, str
            ):
                body = body[1:]

        for statement in body:
            extractor.visit(statement)

        used = extractor.symbols

        results[node.name] = {
            "ast": ast.dump(node, indent=2),
            "symbols": sorted(used),
            "unknown_symbols": sorted(used - SYMBOLS),
            "identifiers": sorted(extractor.identifiers),
        }

    return results


def canonicalize_function(function_node):

    # Copie pour ne pas modifier l'AST original
    function_node = ast.fix_missing_locations(
        ast.parse(ast.unparse(function_node)).body[0]
    )

    canonicalizer = VariableCanonicalizer(function_node)

    function_node = canonicalizer.visit(function_node)

    return function_node


if __name__ == "__main__":

    results = extract_functions("dsl.py")

    for name, data in results.items():

        print(f"\n{'=' * 50}")
        print(f"FUNCTION: {name}")
        print(f"SYMBOLS: {data['symbols']}")

        assert(not len(data['unknown_symbols']))

        """
        import json

        Path(f"ast_{name}.json").write_text(
            json.dumps(data, indent=2),
            encoding="utf-8"
        )
        """
