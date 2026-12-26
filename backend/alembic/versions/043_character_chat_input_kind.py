"""Preserve the distinction between story text and out-of-story turns."""

import sqlalchemy as sa

from alembic import op

revision = "043_character_chat_input_kind"
down_revision = "042_auth_token_revocations"
branch_labels = None
depends_on = None

_TABLE = "character_chat_turns"


def upgrade():
    if "input_kind" not in {column["name"] for column in sa.inspect(op.get_bind()).get_columns(_TABLE)}:
        op.add_column(_TABLE, sa.Column(
            "input_kind", sa.Text(), sa.CheckConstraint("input_kind IN ('story','author','discussion','source')"),
            nullable=False, server_default="story",
        ))


def downgrade():
    # Losing the distinction would turn discussions and author instructions into plot.
    if op.get_bind().scalar(sa.text("SELECT 1 FROM character_chat_turns WHERE input_kind <> 'story' LIMIT 1")):
        raise RuntimeError("Cannot discard non-story character chat input kinds")
    op.drop_column(_TABLE, "input_kind")
