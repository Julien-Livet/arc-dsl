"""
Semantic signal of the DSL primitives, without training (issue #9).

  python analyze_semantics.py --model dsl_model.pt --dataset dsl_dataset.txt

1. Symbol sets (subdsl.extract_functions) vs ordered semantic graphs
   (semantic_graph.py): which primitives they cannot tell apart.
2. A training-free proxy for semantic similarity: Weisfeiler-Lehman kernel on
   the semantic graphs, where each callee contributes its own features
   (grounding through the call graph, in topological order).
3. Whether the embeddings learned by the model already reflect it.
4. Whether DSLProgramEncoder sees the order of arguments.
5. The least-seen primitives of the dataset and their semantic neighbours.

The checkpoint is read with a restricted unpickler and numpy, so the script
does not need torch.
"""

import argparse
import ast
import collections
import hashlib
import pickle
import re
import zipfile
from pathlib import Path

import numpy as np

import subdsl
from semantic_graph import build_semantic_graphs, call_graph, self_calls, topological_levels

HERE = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------
# Weisfeiler-Lehman features
# ----------------------------------------------------------------------------
def _hash(text):
    return hashlib.md5(text.encode()).hexdigest()[:12]


def wl_features(graph, iterations=3):
    """Counter of WL labels; a node label is kind:symbol, a child is role:label."""
    children = collections.defaultdict(list)

    for parent, child, role in graph.edges:
        children[parent].append((role, child))

    labels = [f"{n.kind}:{n.symbol}" for n in graph.nodes]
    features = collections.Counter(labels)

    for _ in range(iterations):
        labels = [
            _hash(labels[i] + "|" + ",".join(sorted(f"{r}:{labels[c]}" for r, c in children[i])))
            for i in range(len(labels))
        ]
        features.update(labels)

    return features


def grounded_features(graphs, iterations=3, weight=0.5):
    """Own WL features + weight * grounded features of each callee."""
    calls = call_graph(graphs)
    own = {name: wl_features(g, iterations) for name, g in graphs.items()}
    grounded = {}

    for level in topological_levels(calls):
        for name in level:
            features = collections.Counter(own[name])

            for callee in calls[name]:
                for key, value in grounded[callee].items():
                    features[key] += weight * value

            grounded[name] = features

    return own, {name: grounded[name] for name in graphs}


def similarity_matrix(features):
    """Cosine similarity of log(1 + count) * idf vectors."""
    vocabulary = {}

    for counter in features.values():
        for key in counter:
            vocabulary.setdefault(key, len(vocabulary))

    X = np.zeros((len(features), len(vocabulary)))

    for i, counter in enumerate(features.values()):
        for key, value in counter.items():
            X[i, vocabulary[key]] = value

    document_frequency = (X > 0).sum(0)
    X = np.log1p(X) * np.log((1 + len(X)) / (1 + document_frequency))
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12

    return X @ X.T


# ----------------------------------------------------------------------------
# Checkpoint without torch
# ----------------------------------------------------------------------------
_DTYPES = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "BoolStorage": np.bool_,
    "ByteStorage": np.uint8,
}


def read_checkpoint(path):
    """torch.save archive -> dict of numpy arrays (refuses any other class)."""
    archive = zipfile.ZipFile(path)
    prefix = archive.namelist()[0].split("/")[0]
    storages = {}

    def rebuild_tensor(storage, offset, size, stride, *_):
        if not size:
            return storage[offset].copy()

        return np.lib.stride_tricks.as_strided(
            storage[offset:], shape=tuple(size),
            strides=tuple(s * storage.itemsize for s in stride),
        ).copy()

    class StorageType:
        def __init__(self, name):
            self.name = name

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name.startswith("_rebuild_tensor"):
                return rebuild_tensor
            if module == "torch._utils" and name == "_rebuild_parameter":
                return lambda data, *_: data
            if module == "torch" and name.endswith("Storage"):
                return StorageType(name)
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            raise pickle.UnpicklingError(f"refused: {module}.{name}")

        def persistent_load(self, pid):
            _, storage_type, key, _, _ = pid

            if key not in storages:
                dtype = _DTYPES[storage_type.name]
                storages[key] = np.frombuffer(archive.read(f"{prefix}/data/{key}"), dtype=dtype)

            return storages[key]

    return Unpickler(archive.open(f"{prefix}/data.pkl")).load()


def model_tokens(path=HERE):
    """Same order as dsl_model.utils.DSLVocab, without importing torch."""
    constants = re.findall(r"^(\w+)\s*:\s*\w+\s*=", (Path(path) / "constants.py").read_text(), re.M)
    primitives = re.findall(r"^def (\w+)\(", (Path(path) / "dsl.py").read_text(), re.M)

    return ["<PAD>", "<BOS>", "<EOS>", ",", "(", ")"] + sorted(set(constants) | set(primitives) | {"I"})


def centered_cosine(W):
    W = W - W.mean(0)
    W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)

    return W @ W.T


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))

    return float(np.corrcoef(ra, rb)[0, 1])


def knn_overlap(A, B, k=5):
    total = 0

    for i in range(len(A)):
        a = set(np.argsort(-A[i])[1:k + 1])
        b = set(np.argsort(-B[i])[1:k + 1])
        total += len(a & b)

    return total / (k * len(A))


# ----------------------------------------------------------------------------
# DSLProgramEncoder (3 GCNConv layers, mean pooling) with the checkpoint weights
# ----------------------------------------------------------------------------
def program_graph(program, token_index):
    """Same graph as dsl_model.dsl_graph_builder.DSLGraphBuilder."""
    features, edges = [], []

    def visit(node, parent=None):
        index = len(features)

        if isinstance(node, ast.Call):
            features.append(token_index.get(node.func.id, 0))
        elif isinstance(node, ast.Name):
            features.append(token_index.get(node.id, 0))
        else:
            features.append(token_index.get(str(node.value), 0))

        if parent is not None:
            edges.append((parent, index))

        for argument in getattr(node, "args", []):
            visit(argument, index)

    visit(ast.parse(program, mode="eval").body)

    return np.array(features), np.array(edges, dtype=int).reshape(-1, 2)


def program_embedding(state, program, token_index):
    ids, edges = program_graph(program, token_index)
    x = state["prog_encoder.embedding.weight"][ids]
    n = len(ids)
    source = np.concatenate([edges[:, 0], np.arange(n)])   # messages parent -> child
    target = np.concatenate([edges[:, 1], np.arange(n)])   # plus self-loops
    degree = np.bincount(target, minlength=n).astype(float)
    norm = degree[source] ** -0.5 * degree[target] ** -0.5

    for layer in (1, 2, 3):
        xw = x @ state[f"prog_encoder.conv{layer}.lin.weight"].T
        out = np.zeros_like(xw)
        np.add.at(out, target, norm[:, None] * xw[source])
        x = np.maximum(out + state[f"prog_encoder.conv{layer}.bias"], 0)

    return state["prog_encoder.proj.weight"] @ x.mean(0) + state["prog_encoder.proj.bias"]


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def neighbours(S, names, name, k=4):
    i = names.index(name)
    order = [j for j in np.argsort(-S[i]) if j != i][:k]

    return ", ".join(f"{names[j]} {S[i, j]:.2f}" for j in order)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=str(HERE / "dsl_model.pt"))
    parser.add_argument("--dataset", default=str(HERE / "dsl_dataset.txt"))
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--show", nargs="*", default=[
        "tophalf", "hmirror", "rot90", "argmax", "mfilter", "uppermost", "box",
        "shoot", "fork", "underfill", "hperiod",
    ])
    args = parser.parse_args()

    graphs = build_semantic_graphs()
    names = list(graphs)
    calls = call_graph(graphs)

    print("== 1. Symbol sets vs semantic graphs ==")
    symbol_sets = collections.defaultdict(list)

    for name, data in subdsl.extract_functions().items():
        symbol_sets[tuple(data["symbols"])].append(name)

    same_set = [group for group in symbol_sets.values() if len(group) > 1]
    print(f"same symbol set: {len(same_set)} groups, {sum(map(len, same_set))} primitives")

    for group in same_set:
        print("  " + " / ".join(group))

    own, grounded = grounded_features(graphs, args.iterations)
    same_graph = collections.defaultdict(list)

    for name in names:
        same_graph[tuple(sorted(own[name].items()))].append(name)

    print(f"same semantic graph (WL): {sum(1 for g in same_graph.values() if len(g) > 1)} groups")

    print("\n== 2. Call graph ==")
    levels = topological_levels(calls)
    print(f"{sum(1 for c in calls.values() if c)}/{len(names)} primitives call other primitives; "
          f"primitives per level: {[len(level) for level in levels]}; self calls: {self_calls(graphs)}")

    print("\n== 3. Semantic neighbours (WL, callees grounded) ==")
    S = similarity_matrix(grounded)

    for name in args.show:
        print(f"  {name:10s} -> {neighbours(S, names, name)}")

    if Path(args.model).exists():
        checkpoint = read_checkpoint(args.model)
        state = checkpoint["model_state"]
        tokens = model_tokens()

        if state["decoder.token_embed.weight"].shape[0] != len(tokens):
            raise SystemExit(f"vocabulary mismatch: {len(tokens)} tokens vs checkpoint "
                             f"{state['decoder.token_embed.weight'].shape[0]}")

        token_index = {t: i for i, t in enumerate(tokens)}
        rows = [token_index[name] for name in names]
        pairs = np.triu_indices(len(names), 1)

        print(f"\n== 4. Learned embeddings of {Path(args.model).name} vs semantic similarity ==")
        print(f"(Spearman over {len(pairs[0])} pairs; overlap of the 5 nearest neighbours, "
              f"chance {5 / (len(names) - 1):.3f})")

        for key in ("decoder.token_embed.weight", "decoder.output_proj.weight",
                    "prog_encoder.embedding.weight"):
            L = centered_cosine(state[key][rows])
            print(f"  {key[:-7]:24s} Spearman {spearman(S[pairs], L[pairs]):+.3f}   "
                  f"5-NN overlap {knn_overlap(S, L):.3f}")

        L = centered_cosine(state["decoder.output_proj.weight"][rows])

        for name in args.show[:4]:
            print(f"  learned (output_proj) {name:10s} -> {neighbours(L, names, name)}")

        print("\n== 5. DSLProgramEncoder and the order of arguments ==")

        for a, b in [("hconcat(I, vmirror(I))", "hconcat(vmirror(I), I)"),
                     ("crop(I, ORIGIN, TWO_BY_TWO)", "crop(I, TWO_BY_TWO, ORIGIN)"),
                     ("hconcat(I, vmirror(I))", "hconcat(I, hmirror(I))")]:
            za, zb = program_embedding(state, a, token_index), program_embedding(state, b, token_index)
            print(f"  {a:28s} vs {b:28s} relative difference "
                  f"{np.linalg.norm(za - zb) / np.linalg.norm(za):.1e}")

    if Path(args.dataset).exists():
        counts = collections.Counter(
            node.id
            for line in Path(args.dataset).read_text().splitlines() if line.strip()
            for node in ast.walk(ast.parse(line, mode="eval"))
            if isinstance(node, ast.Name)
        )

        print(f"\n== 6. Least-seen primitives in {Path(args.dataset).name} ==")

        for name in sorted(names, key=lambda n: counts[n])[:6]:
            i = names.index(name)
            j = max((k for k in range(len(names)) if k != i), key=lambda k: S[i, k])
            print(f"  {name:12s} {counts[name]:3d} times; nearest: {names[j]} "
                  f"({counts[names[j]]} times, {S[i, j]:.2f})")


if __name__ == "__main__":
    main()
