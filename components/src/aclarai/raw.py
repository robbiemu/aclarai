"""Explicit opt-in raw material path. Existing knowledge never traverses this module."""

from aclarai_contracts import Answer, Document, Evidence

from .profile import component


def import_source(
    scope, source_id, text, kind, *, author="", title="", extraction=None
) -> Document | Answer[Evidence]:
    if scope.provider != "neo4j":
        raise ValueError("raw extraction requires a compatible authority")
    doc: Document = component("import", "document").document(
        scope, source_id, text, kind, author=author, title=title
    )
    if extraction is None:
        return doc
    result: Answer[Evidence] = component("claimify.adapter", "extract").extract(
        doc, **extraction
    )
    return result
