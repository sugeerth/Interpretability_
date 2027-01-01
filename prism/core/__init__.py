"""Prism's core: one interface for every method.

    Study   a question, answered live (``measure``) or from stored results (``results``), told as a Story
    Story   headline, claims, and evidence labelled exact / measured / read / estimate
    Trace   an agent run as spans (the observability shape) with Prism's readings from inside the model

Concrete studies live in ``prism.studies`` (model-level and agent-level); ``prism.core.ask`` answers questions with them.
"""
from .story import Claim, Evidence, KINDS, Story  # noqa: F401
from .study import BundleStore, Check, REGISTRY, Study, get, register, studies  # noqa: F401
from .trace import Score, Span, Trace, export_traces, from_agentmap, load_traces  # noqa: F401
