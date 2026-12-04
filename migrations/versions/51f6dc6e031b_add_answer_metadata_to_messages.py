"""add answer metadata to messages

Revision ID: 51f6dc6e031b
Revises: d5b9e2a71c64
Create Date: 2026-12-04 12:40:00.000000

CP5 step 4 (migration #11). Hand-written: do NOT regenerate with --autogenerate.
Adds three nullable columns to ``messages``: ``answer_source``, ``answer_format`` and
``attribution_issue``. No default and no backfill: existing rows, user messages and answers
generated without tags keep all three NULL.

- ck_messages_answer_metadata_consistent: all three NULL, or an assistant message with both
  source and format.
- ck_messages_attribution_issue_consistent: an issue exactly when the source is 'unlabelled'.
- ck_messages_answer_source_valid: the source vocabulary. 'general' is storable although the
  application does not accept it today.
Format and issue codes are deliberately not listed here: a new code needs no migration.
No other column, constraint, index or table changes. Do not import app constants here.

Downgrade REFUSES to run while any message carries metadata: dropping the columns would lose it.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "51f6dc6e031b"
down_revision: str | Sequence[str] | None = "d5b9e2a71c64"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLE = "messages"
COLUMNS = ("answer_source", "answer_format", "attribution_issue")
# Frozen at this revision on purpose. Tests compare these texts with the model's.
# None of them can evaluate to NULL, so PostgreSQL never accepts a row by default.
CHECKS = (
    (
        "ck_messages_answer_metadata_consistent",
        (
            "(answer_source IS NULL AND answer_format IS NULL AND attribution_issue IS NULL) "
            "OR (role = 'assistant' AND answer_source IS NOT NULL AND answer_format IS NOT NULL)"
        ),
    ),
    (
        "ck_messages_attribution_issue_consistent",
        (
            "answer_source IS NULL "
            "OR (answer_source = 'unlabelled') = (attribution_issue IS NOT NULL)"
        ),
    ),
    (
        "ck_messages_answer_source_valid",
        (
            "answer_source IS NULL "
            "OR answer_source IN ('documents', 'general', 'unknown', 'unlabelled')"
        ),
    ),
)
ANY_METADATA = " OR ".join(f"{name} IS NOT NULL" for name in COLUMNS)


def upgrade() -> None:
    """Upgrade schema."""
    for name in COLUMNS:
        op.add_column(TABLE, sa.Column(name, sa.String(), nullable=True))
    for name, condition in CHECKS:
        op.create_check_constraint(name, TABLE, condition)


def downgrade() -> None:
    """Downgrade schema. Refuses while any message carries metadata (see module docstring)."""
    bind = op.get_bind()
    # Held to the end of the transaction: no row can gain metadata after the count.
    bind.exec_driver_sql(f"LOCK TABLE {TABLE} IN ACCESS EXCLUSIVE MODE")
    rows = bind.exec_driver_sql(
        f"SELECT count(*) FROM {TABLE} WHERE {ANY_METADATA}"
    ).scalar_one()
    if rows:
        raise RuntimeError(
            f"cannot downgrade: {rows} message row(s) carry answer metadata that would be lost"
        )
    for name, _ in reversed(CHECKS):
        op.drop_constraint(name, TABLE, type_="check")
    for name in reversed(COLUMNS):
        op.drop_column(TABLE, name)
