"""Legacy import path. Implementation lives in aclarai-neo4j."""

from aclarai_neo4j.legacy.manager import GraphDatabase
from aclarai_neo4j.legacy.manager import Neo4jGraphManager as _Manager

from ..config import aclaraiConfig, load_config

__all__ = ["GraphDatabase", "Neo4jGraphManager"]


class Neo4jGraphManager(_Manager):
    def __init__(self, config: aclaraiConfig | None = None):
        super().__init__(config if config is not None else load_config(validate=False))
