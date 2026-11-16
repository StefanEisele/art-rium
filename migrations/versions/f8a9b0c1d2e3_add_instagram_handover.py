"""add the Instagram handover path (music note + handed_over status)

A post with dispatch_target='handover' is never published by art-rium: it is
prepared here and handed to the phone, where the Instagram app adds library
music and collaborators and schedules it. `handed_over` marks it as done;
`music_note` is what the app should add.

dispatch_target has no CHECK constraint (local | outpost | handover is
validated in routers/instagram.py), so only the status vocabulary changes.

Revision ID: f8a9b0c1d2e3
Revises: e7f8a9b0c1d2
Create Date: 2026-11-16
"""
from alembic import op
import sqlalchemy as sa

revision = 'f8a9b0c1d2e3'
down_revision = 'e7f8a9b0c1d2'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('instagram_posts', sa.Column('music_note', sa.Text(), nullable=True))
    op.drop_constraint('ck_instagram_posts_status', 'instagram_posts', type_='check')
    op.create_check_constraint(
        'ck_instagram_posts_status', 'instagram_posts',
        "status IN ('scheduled', 'posted', 'cancelled', 'failed', 'handed_over')",
    )


def downgrade() -> None:
    op.execute("UPDATE instagram_posts SET status = 'posted' WHERE status = 'handed_over'")
    op.drop_constraint('ck_instagram_posts_status', 'instagram_posts', type_='check')
    op.create_check_constraint(
        'ck_instagram_posts_status', 'instagram_posts',
        "status IN ('scheduled', 'posted', 'cancelled', 'failed')",
    )
    op.drop_column('instagram_posts', 'music_note')
