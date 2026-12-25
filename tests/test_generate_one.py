"""generate_one avec un faux décodeur qui récite un programme donné."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from dsl_model import utils  # noqa: E402
from search.dsl_registry import load_registry  # noqa: E402
from search.expressions import expression_to_str  # noqa: E402

PROGRAMS = [
    "hconcat(I, vmirror(I))",
    "branch(portrait(I), tophalf, lefthalf)(I)",
    "compose(vmirror, hmirror)(I)",
]


class RecitingDecoder:
    """Donne presque toute la probabilité au token suivant du programme."""

    def __init__(self, program):
        self.ids = utils.encode_program_tokens(program, utils.VOCAB).tolist()
        self.context_proj = lambda z: z
        self.seen = []

    def logits(self, position):
        logits = torch.zeros(1, len(utils.VOCAB))
        logits[0, self.ids[position]] = 1e4

        return logits

    def decode_step(self, tgt, z_context):
        self.seen = tgt[0].tolist()

        return self.logits(tgt.shape[1])

    def decode_step_cached(self, token, memory, cache):
        cache = (cache or []) + [token.item()]
        self.seen = cache

        return self.logits(len(cache)), cache


@pytest.fixture(scope="module")
def engine():
    return SimpleNamespace(registry=load_registry())


@pytest.mark.parametrize("generate", [
    utils.generate_one,
    utils.generate_one_cached,
])
@pytest.mark.parametrize("program", PROGRAMS)
def test_decoder_sees_the_same_tokens_as_in_training(engine, generate, program):
    decoder = RecitingDecoder(program)
    model = SimpleNamespace(decoder=decoder, eval=lambda: None)

    expression = generate(
        model, utils.VOCAB, torch.zeros(1, 4), engine, device="cpu"
    )

    assert expression_to_str(expression) == program

    # Tout ce qui précède <EOS>, parenthèses et virgules comprises.
    end = decoder.ids.index(utils.VOCAB.EOS)
    assert decoder.seen == decoder.ids[:end]


def test_graph_of_an_applied_function():
    graph = utils.build_prog_graph("compose(vmirror, hmirror)(I)", utils.VOCAB)
    tokens = [utils.VOCAB.id2token[i] for i in graph.x.tolist()]

    assert tokens == ["(", "compose", "vmirror", "hmirror", "I"]
    assert graph.edge_index.t().tolist() == [[0, 1], [1, 2], [1, 3], [0, 4]]
