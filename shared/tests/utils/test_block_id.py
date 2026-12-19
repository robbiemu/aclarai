"""Exercise real Tier 1 identifiers via both public paths."""

import re
from unittest.mock import patch

import pytest
from aclarai_import import block_id
from aclarai_shared.utils.block_id import (
    create_block_id_generator,
    generate_unique_block_id,
)


class TestBlockIdGeneration:
    def test_shared_functions_are_aliases(self):
        assert create_block_id_generator is block_id.create_block_id_generator
        assert generate_unique_block_id is block_id.generate_unique_block_id

    def test_block_id_format(self):
        assert re.fullmatch("blk_[a-z0-9]{6}", generate_unique_block_id(set()))

    def test_generator_retries_collisions(self):
        with patch.object(
            block_id.random, "choices", side_effect=["abc123", "abc123", "xyz789"]
        ):
            generate = create_block_id_generator()
            assert generate() == "blk_abc123"
            assert generate() == "blk_xyz789"

    def test_bound_retries(self):
        with patch.object(block_id.random, "choices", return_value="abc123"):
            with pytest.raises(RuntimeError, match="100 attempts"):
                generate_unique_block_id({"blk_abc123"})
