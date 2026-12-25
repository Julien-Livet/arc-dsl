"""Génération d'un programme token par token, tel qu'à l'entraînement.

Le décodeur est entraîné sur la suite complète des tokens du programme,
parenthèses et virgules comprises (encode_program_tokens). TokenGenerator
produit la même suite : à chaque pas, allowed() donne les tokens possibles
et push() enregistre le token choisi.

Le texte ne dit qu'après coup comment le lire :
- un nom de primitive est un appel s'il est suivi de "(", sinon une
  référence à la fonction ;
- une fonction est appliquée si "(" la suit (symbole __apply__, qui
  n'apparaît pas dans le texte et précède la fonction).

Le générateur garde donc toutes les lectures compatibles avec les tokens
déjà choisis, et abandonne celles que les tokens suivants contredisent.
"""

import re
from dataclasses import replace
from typing import Any

from arc_types import Grid
from search.dsl_generator import (
    APPLY,
    APPLY_NAME,
    GenerationState,
    get_current_depth,
    get_current_goal,
    get_next_symbols,
    is_function_type,
    select_symbol,
)
from search.expressions import PrimitiveRefExpr, expression_to_str
from search.type_system import get_return_type

EOS = "<EOS>"


def program_tokens(program):
    """Découpe le texte d'un programme en noms, parenthèses et virgules."""
    return re.findall(r"[(),]|[^(),\s]+", program)


def state_tokens(state):
    """Tokens déjà déterminés par un état de génération."""
    if state.finished:
        return program_tokens(expression_to_str(state.result))

    tokens = []

    for pending in state.stack:
        arguments = pending.arguments

        if pending.name == APPLY_NAME:
            # Sans sa fonction, une application n'a encore rien écrit.
            if arguments[0] is None:
                continue

            tokens += program_tokens(expression_to_str(arguments[0]))
            arguments = arguments[1:]
        else:
            tokens.append(pending.name)

        tokens.append("(")

        for argument in arguments:
            if argument is None:
                break

            tokens += program_tokens(expression_to_str(argument))
            tokens.append(",")

    return tokens


def _clone(state):
    # Pas de deepcopy : les variables de type sont comparées par identité.
    return replace(
        state,
        stack=[
            replace(pending, arguments=list(pending.arguments))
            for pending in state.stack
        ],
    )


class TokenGenerator:
    """Suite des tokens d'un programme en cours de génération."""

    # f(a)(b)(c) : au plus deux applications autour d'une même fonction.
    MAX_APPLICATIONS = 1

    def __init__(self, registry, max_depth=6, expected_type=Grid, names=None):
        self.registry = registry
        self.names = names  # vocabulaire du modèle, None : tous les noms
        self.tokens = []
        self.done = False
        # Lectures possibles de self.tokens.
        self._states = [
            GenerationState(expected_type=expected_type, max_depth=max_depth)
        ]
        self._options = None
        self._cache = {}

    @property
    def failed(self):
        """Vrai si aucune lecture ne permet de continuer."""
        return not self._states

    @property
    def result(self):
        """Expression générée, ou None si elle n'est pas terminée."""
        for state in self._states:
            if state.finished and self._following(state) == []:
                return state.result

        return None

    def allowed(self):
        """Tokens acceptés au prochain pas."""
        if self._options is None:
            self._options = self._next_options()

        return set(self._options)

    def push(self, token):
        """Ajoute un token choisi parmi allowed()."""
        if token not in self.allowed():
            raise ValueError(f"Token non autorisé : {token}")

        states = self._options[token]
        self._options = None

        if token == EOS:
            self.done = True
            self._states = states
            return

        if token not in ("(", ")", ","):
            # Les lectures qui attendaient un nom s'étendent avec lui.
            states = [
                new
                for state in states
                for new in (
                    [state] if self._following(state)
                    else self._readings(state, token)
                )
            ]

        self.tokens.append(token)
        self._states = states

    def _following(self, state):
        """Tokens déjà fixés par cette lecture et pas encore choisis."""
        return state_tokens(state)[len(self.tokens):]

    def _symbols(self, state):
        goal = get_current_goal(state)
        depth = get_current_depth(state)
        # Les symboles ne dépendent de la profondeur que par ces deux tests.
        key = (repr(goal), depth < state.max_depth, depth <= state.max_depth)

        if key not in self._cache:
            self._cache[key] = get_next_symbols(
                expected_type=goal,
                registry=self.registry,
                depth=depth,
                max_depth=state.max_depth,
            )

        return self._cache[key]

    def _next_options(self):
        options = {}

        if not self.done:
            for state in self._states:
                following = self._following(state)

                if following:
                    names = following[:1]
                elif state.finished:
                    names = [EOS]
                else:
                    names = {
                        symbol if isinstance(symbol, str) else symbol.name
                        for symbol in self._symbols(state)
                        if symbol != APPLY
                    }

                    if self.names is not None:
                        names = {n for n in names if n in self.names}

                for name in names:
                    options.setdefault(name, []).append(state)

        return options or {EOS: []}

    def _select(self, state, symbols):
        state = _clone(state)

        try:
            for symbol in symbols:
                state = select_symbol(state, symbol, self.registry)
        except Exception:
            return None

        if get_current_depth(state) > state.max_depth:
            return None

        return state

    def _may_be_function(self, call, value):
        if isinstance(value, PrimitiveRefExpr):
            return True

        if call is None:
            return False

        declared = get_return_type(self.registry["primitives"][call])

        return declared is Any or is_function_type(declared)

    def _readings(self, state, name):
        """États obtenus en lisant ce nom à partir d'un état."""
        symbols = self._symbols(state)
        call = name if name in symbols else None
        value = next(
            (
                symbol for symbol in symbols
                if not isinstance(symbol, str) and symbol != APPLY
                and symbol.name == name
            ),
            None,
        )
        applications = 0

        # Seule une fonction peut être appliquée : sans ce filtre, les
        # lectures se multiplieraient à chaque nom imbriqué.
        if APPLY in symbols and self._may_be_function(call, value):
            applications = self.MAX_APPLICATIONS

        readings = []

        for count in range(applications + 1):
            prefix = [APPLY] * count
            found = []

            if call is not None:
                found.append(self._select(state, prefix + [call]))

            # "f(" se lit comme un appel : la référence appliquée n'est
            # utile que lorsque l'appel n'est pas possible.
            if value is not None and (count == 0 or not any(found)):
                found.append(self._select(state, prefix + [value]))

            for new in found:
                if new is None:
                    continue

                following = self._following(new)

                # Une référence appliquée doit s'écrire "f(".
                if following[:1] == [name]:
                    readings.append(new)

        return readings
