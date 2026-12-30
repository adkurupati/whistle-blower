"""RefereeAI: numeric L2M clock, l2m_checks, l2m_call_embeddings

Revision ID: d5e1f7a3b920
Revises: c7d2a4e8f91a
Create Date: 2026-12-29

Needs the pgvector extension, so Postgres must run from the
pgvector/pgvector:pg16 image (both compose files) before upgrading.
"""

from typing import Sequence, Union

from alembic import op
from pgvector.sqlalchemy import Vector
import sqlalchemy as sa


revision: str = "d5e1f7a3b920"
down_revision: Union[str, Sequence[str], None] = "c7d2a4e8f91a"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.add_column("l2m_calls", sa.Column("seconds_remaining", sa.Float()))
    # Same rule as app.l2m_text.parse_pc_time; unparseable clocks stay null.
    op.execute(
        r"""
        UPDATE l2m_calls
        SET seconds_remaining =
            split_part(trim(pc_time), ':', 1)::float * 60
            + split_part(trim(pc_time), ':', 2)::float
        WHERE trim(pc_time) ~ '^\d{1,2}:[0-5]?\d(\.\d+)?$'
        """
    )
    op.create_index("ix_l2m_calls_l2m_report_id", "l2m_calls", ["l2m_report_id"])

    op.create_table(
        "l2m_checks",
        sa.Column("game_id", sa.String(), primary_key=True),
        sa.Column(
            "last_checked_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("outcome", sa.String(), nullable=False),
        sa.ForeignKeyConstraint(["game_id"], ["games.id"]),
        sa.CheckConstraint(
            "outcome IN ('report', 'no_report')", name="ck_l2m_checks_outcome"
        ),
    )
    # Games with a report were clearly checked. Games without one are left out
    # on purpose: past "no report" responses were never recorded, so claiming
    # we know would be a guess.
    op.execute(
        """
        INSERT INTO l2m_checks (game_id, last_checked_at, outcome)
        SELECT game_id, coalesce(published_at, now()), 'report' FROM l2m_reports
        """
    )

    op.create_table(
        "l2m_call_embeddings",
        sa.Column("l2m_call_id", sa.Integer(), primary_key=True),
        sa.Column("embedding", Vector(384), nullable=False),
        sa.Column("model_name", sa.String(), nullable=False),
        sa.ForeignKeyConstraint(
            ["l2m_call_id"], ["l2m_calls.id"], ondelete="CASCADE"
        ),
    )


def downgrade() -> None:
    # The extension stays: other objects may have come to depend on it.
    op.drop_table("l2m_call_embeddings")
    op.drop_table("l2m_checks")
    op.drop_index("ix_l2m_calls_l2m_report_id", table_name="l2m_calls")
    op.drop_column("l2m_calls", "seconds_remaining")
