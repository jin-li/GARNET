"""Adapters: one thermal-hydraulic solver each behind the participant contract
of :mod:`garnet.th.participant` (docs/th_coupling.md, section 1).

    internal    GARNET's own rod-and-channel solver (garnet.th.channel)
    rattle      the Rattle thermal engine: a proved executable, or its Python
                reference in process
    moose_thm   MOOSE's thermal-hydraulics module, driven through input files
    genfoam     GeN-Foam, likewise

Nothing is imported here: every adapter is its own module, imported by name
(``from garnet.th.adapters.rattle import RattleParticipant``) or through
:func:`make` when it is asked for, so that an installation without a solver,
or without the optional packages an adapter needs, can still import the
others. An adapter looks for its solver when a participant is built, not
when its module is imported.
"""

from __future__ import annotations

import importlib

#: the adapters, by the name :func:`make` takes
NAMES = ("internal", "rattle", "moose_thm", "genfoam")

#: name -> (module in this package, participant class)
_CLASSES = {
    "internal": ("internal", "InternalParticipant"),
    "rattle": ("rattle", "RattleParticipant"),
    "moose_thm": ("moose_thm", "MooseTHMParticipant"),
    "genfoam": ("genfoam", "GeNFoamParticipant"),
}


def participant_class(name: str):
    """The participant class of adapter ``name``; its module is imported
    now, and only it."""
    if name not in _CLASSES:
        raise ValueError(f"unknown thermal-hydraulic adapter {name!r}; the adapters are "
                         f"{', '.join(NAMES)}")
    module, cls = _CLASSES[name]
    return getattr(importlib.import_module(f"{__name__}.{module}"), cls)


def make(name: str, problem, **options):
    """A participant of adapter ``name`` (one of :data:`NAMES`) for
    ``problem``; ``options`` go to its constructor. Unknown name:
    ``ValueError`` naming the known ones."""
    return participant_class(name)(problem, **options)
