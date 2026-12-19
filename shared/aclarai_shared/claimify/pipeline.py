"""Keep the original service API while sharing all extraction behavior."""

from aclarai_claimify.pipeline import ClaimifyPipeline as _Pipeline

from . import data_models
from .agents import DecompositionAgent, DisambiguationAgent, SelectionAgent


class ClaimifyPipeline(_Pipeline):
    models = data_models
    selection_type = SelectionAgent
    disambiguation_type = DisambiguationAgent
    decomposition_type = DecompositionAgent
