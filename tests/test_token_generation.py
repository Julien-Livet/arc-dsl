import inspect

import pytest

import solvers
from search.dsl_registry import load_registry
from search.expressions import expression_to_str
from search.python_to_dsl import parse_solver
from search.token_generation import EOS, TokenGenerator, program_tokens

# Le décodeur lit 128 tokens au plus, <BOS> compris.
MAX_TOKENS = 126


@pytest.fixture(scope="module")
def registry():
    return load_registry()


def recite(registry, program, max_depth=40):
    """Suit les tokens d'un programme et renvoie ce qui a été généré."""
    generator = TokenGenerator(registry, max_depth=max_depth)

    for token in program_tokens(program) + [EOS]:
        assert token in generator.allowed(), (generator.tokens, token)
        generator.push(token)

    assert generator.done

    return generator.result


def test_tokens_of_a_program():
    assert program_tokens("hconcat(I, vmirror(I))") == [
        "hconcat", "(", "I", ",", "vmirror", "(", "I", ")", ")",
    ]


@pytest.mark.parametrize("program", [
    "vmirror(I)",
    "hconcat(I, vmirror(I))",
    # "height" est à la fois une primitive et une référence.
    "crop(I, ORIGIN, shape(I))",
    "fill(I, ONE, mapply(toindices, objects(I, T, F, T)))",
    "hupscale(I, size(apply(height, objects(I, T, F, T))))",
])
def test_program_is_generated_token_by_token(registry, program):
    assert expression_to_str(recite(registry, program)) == program


def test_every_solver_that_fits_the_decoder_can_be_generated(registry):
    programs = {}

    for name, solver in inspect.getmembers(solvers, inspect.isfunction):
        if name.startswith("solve_"):
            expression = parse_solver(inspect.getsource(solver), registry)
            program = expression_to_str(expression)

            if len(program_tokens(program)) <= MAX_TOKENS:
                programs[name] = program

    assert len(programs) >= 280

    for name, program in programs.items():
        result = recite(registry, program)
        assert expression_to_str(result) == program, name


def test_structural_tokens_are_imposed(registry):
    generator = TokenGenerator(registry)
    generator.push("vmirror")

    assert generator.allowed() == {"("}


def test_a_token_outside_the_grammar_is_rejected(registry):
    generator = TokenGenerator(registry)

    with pytest.raises(ValueError):
        generator.push(")")


def test_only_the_given_names_are_offered(registry):
    generator = TokenGenerator(registry, names={"vmirror", "I"})

    assert generator.allowed() == {"vmirror", "I"}


def test_depth_is_limited(registry):
    generator = TokenGenerator(registry, max_depth=1)
    generator.push("vmirror")
    generator.push("(")

    assert "vmirror" not in generator.allowed()
