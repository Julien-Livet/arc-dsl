# Semantic description of the primitives

Answer to [issue #9](https://github.com/Julien-Livet/arc-dsl/issues/9): *Provide a semantic description to the current model*.

**Short answer: yes.** The semantic description holds information the current model does not have, and a GNN fits well, with two conditions: it must work on the ordered AST rather than on the symbol set, and calls to other primitives must point to those primitives' own descriptions.

Everything below was computed without training, with the weights read from `dsl_model.pt`. `python analyze_semantics.py` prints the figures again.

## 1. The current model does not know what the primitives do

`semantic_graph.py` builds the canonical AST of each primitive's body, with symbols from a finite vocabulary and edges typed by AST field or argument index. As a crude, training-free proxy for semantics, `analyze_semantics.py` compares the primitives with a Weisfeiler-Lehman kernel (3 iterations, tf-idf). Most neighbours make sense, though the proxy is syntactic and also produces noise (`hmirror`–`lrcorner`):

| primitive | semantic neighbours (WL) | neighbours in `dsl_model.pt` (`output_proj`) |
|---|---|---|
| `tophalf` | bottomhalf 0.51, lefthalf 0.34 | branch, lefthalf, portrait |
| `hmirror` | vmirror 0.40, lrcorner 0.35 | dmirror, rot180, switch, rot270 |
| `argmax` | argmin 0.37, valmax 0.32 | ofcolor, combine, bottomhalf |

Others: `hperiod`→`vperiod` 0.83, `box`→`inbox`/`outbox` 0.85, `uppermost`→`leftmost` 0.77, `shoot`→`connect` 0.81.

Over the 12,720 pairs of primitives, the Spearman correlation between this similarity and the cosine similarity of the learned embeddings is +0.021 for `decoder.token_embed`, +0.011 for `decoder.output_proj` and +0.006 for `prog_encoder.embedding`. The overlap of the 5 nearest neighbours is 5–6 %, against 3 % by chance.

The least-seen primitives should gain the most. In `dsl_dataset.txt`, `vperiod` appears 4 times (neighbour `hperiod`, 0.83), `underpaint` 3 times (`underfill`: 61 times, 0.59) and `leastcommon` 3 times (`mostcommon`, 0.66).

## 2. The set of symbols is not enough

- 13 groups of primitives (26 primitives) have exactly the same symbol set: toivec/tojvec, uppermost/leftmost, lowermost/rightmost, rot90/rot270, hsplit/vsplit, hline/vline, inbox/outbox, dneighbors/ineighbors, urcorner/llcorner, hmatching/vmatching, invert/decrement, rot180/trim, apply/rapply. Only the position of the symbols separates them (`(i, 0)` vs `(0, i)`). With the ordered AST and typed edges, all 160 primitives are distinct.
- 64 of the 160 primitives call other primitives. If callees are embedded as free tokens, the description is not grounded in the finite base symbols. The call graph is acyclic apart from `power` calling itself, with 5 levels, so each callee node can take the callee's own semantic embedding, computed first.

## 3. The current `DSLProgramEncoder` cannot see argument order

Its edges go only from parent to child and carry no argument index. With the weights of `dsl_model.pt`, `hconcat(I, vmirror(I))` and `hconcat(vmirror(I), I)` get the same `z_prog` (relative difference 8e-8, float noise), and so do `crop(I, ORIGIN, TWO_BY_TWO)` and `crop(I, TWO_BY_TWO, ORIGIN)`. The root node also receives nothing but its own self-loop. A semantic GNN built the same way would not tell `x - 1` from `1 - x`. It needs typed edges plus reverse edges: `RGCNConv`, or `GINEConv`/`TransformerConv` with edge embeddings.

## 4. Proposed design (next step, not implemented)

- **`PrimitiveSemanticEncoder`.** Input: the 160 graphs (152 distinct symbols, 48 edge roles, 5,422 nodes in all, median 21 per primitive). 3–4 layers with typed, bidirectional edges. Readout: root node + mean, giving `e_sem[p]`. Callee nodes use `e_sem[callee]`. The signature types from the registry are added as extra features, since the body alone carries no types.
- **Three injection points.** Each goes through a zero-initialized linear map, so `dsl_model.pt` still loads (`strict=False`) and behaves exactly as now at step 0:
  - decoder output, `logits[p] = h · (W_out[p] + Q e_sem[p])`. This is where primitives are chosen, and the gradient on one primitive also moves its semantic neighbours;
  - decoder input, `token_embed[p] + P e_sem[p]`;
  - `DSLProgramEncoder` node features, `embedding[p] + R e_sem[p]`.
- **When `e_sem` is computed.** Once per learner step; it is sent to the actors with the weights. Constants and `I` keep plain embeddings.
- **Baseline first.** Project the fixed WL vector above linearly into the same three slots, with no GNN. If that helps, the GNN has to beat it. If it does not help, a GNN is unlikely to.

## 5. How to tell whether it works

- **Leave-primitives-out.** Remove from the training targets a few primitives that have a close neighbour (`vperiod`, `vmirror`, `rightmost`, `underpaint`…). Then measure the rank of each held-out primitive when it is the correct next symbol. Without semantics it stays near its initialization; with them it should follow its neighbour.
- **Then the usual comparison.** Tasks solved vs training steps, against the current model.
