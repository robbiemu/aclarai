"""Legacy import path. Implementation lives in aclarai-neo4j."""

from aclarai_neo4j.legacy.linking import ClaimConceptNeo4jManager as _Linking

from ..config import aclaraiConfig, load_config


class ClaimConceptNeo4jManager(_Linking):
    def __init__(self, config: aclaraiConfig | None = None):
        super().__init__(config if config is not None else load_config())
