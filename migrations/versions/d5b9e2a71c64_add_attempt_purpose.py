"""add attempt purpose (generation / rewrite)

Revision ID: d5b9e2a71c64
Revises: a7d3e5f10c48
Create Date: 2026-11-28 09:00:00.000000

Component R5.2 (migration #10). Hand-written: do NOT regenerate with --autogenerate.
Adds ``chat_request_attempts.purpose``: 'generation' (every existing row, and the default) or
'rewrite' (the one question-rewrite attempt a request may have).

- Column purpose VARCHAR NOT NULL DEFAULT 'generation'; existing rows take the default.
- CHECK ck_chat_request_attempts_purpose_valid.
- uq_chat_request_attempts_one_succeeded now covers generation attempts only, so a succeeded
  rewrite does not collide with the succeeded generation of the same request.
- New partial unique index uq_chat_request_attempts_one_rewrite: at most one rewrite row per
  request, in any status.
uq_chat_request_attempts_one_running is unchanged and covers both purposes. No other column,
CHECK or foreign key changes. Do not import app constants here.

Downgrade REFUSES to run while any rewrite attempt exists: without the column such a row would
read as a generation attempt and corrupt the retry-cap and replay history.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d5b9e2a71c64"
down_revision: str | Sequence[str] | None = "a7d3e5f10c48"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLE = "chat_request_attempts"
PURPOSE_CHECK_NAME = "ck_chat_request_attempts_purpose_valid"
# Frozen at this revision on purpose. Tests compare these texts with the model's.
PURPOSE_CHECK = "purpose IN ('generation', 'rewrite')"
ONE_SUCCEEDED = "uq_chat_request_attempts_one_succeeded"
ONE_SUCCEEDED_WHERE = "status = 'succeeded' AND purpose = 'generation'"
PREVIOUS_ONE_SUCCEEDED_WHERE = "status = 'succeeded'"
ONE_REWRITE = "uq_chat_request_attempts_one_rewrite"
ONE_REWRITE_WHERE = "purpose = 'rewrite'"


def _create_partial_unique(name: str, where: str) -> None:
    op.create_index(
        name, TABLE, ["request_id"], unique=True, postgresql_where=sa.text(where)
    )


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        TABLE,
        sa.Column(
            "purpose",
            sa.String(),
            nullable=False,
            server_default=sa.text("'generation'"),
        ),
    )
    op.create_check_constraint(PURPOSE_CHECK_NAME, TABLE, PURPOSE_CHECK)
    op.drop_index(ONE_SUCCEEDED, table_name=TABLE)
    _create_partial_unique(ONE_SUCCEEDED, ONE_SUCCEEDED_WHERE)
    _create_partial_unique(ONE_REWRITE, ONE_REWRITE_WHERE)


def downgrade() -> None:
    """Downgrade schema. Refuses while any rewrite attempt exists (see module docstring)."""
    rewrites = (
        op.get_bind()
        .exec_driver_sql(f"SELECT count(*) FROM {TABLE} WHERE purpose = 'rewrite'")
        .scalar_one()
    )
    if rewrites:
        raise RuntimeError(
            f"cannot downgrade: {rewrites} 'rewrite' attempt row(s) exist; "
            "they would be read as generation attempts"
        )
    op.drop_index(ONE_REWRITE, table_name=TABLE)
    op.drop_index(ONE_SUCCEEDED, table_name=TABLE)
    _create_partial_unique(ONE_SUCCEEDED, PREVIOUS_ONE_SUCCEEDED_WHERE)
    op.drop_constraint(PURPOSE_CHECK_NAME, TABLE, type_="check")
    op.drop_column(TABLE, "purpose")
