"""
Embed L2M review comments into l2m_call_embeddings. Only rows that have no
vector, or one from a different model, so it's cheap to re-run after ingest.
The first run downloads the MiniLM ONNX weights.

Run from backend/:
    python scripts/embed_l2m_calls.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.chat.embeddings import Embedder, call_document, get_embedder
from app.db import SessionLocal
from app.models import L2MCall, L2MCallEmbedding

BATCH = 128


def embed_missing(session: Session, embedder: Embedder) -> int:
    """Commits per batch, so an interrupted run keeps its progress."""
    calls = session.execute(
        select(L2MCall.id, L2MCall.call_type, L2MCall.committing_player_name,
               L2MCall.disadvantaged_player_name, L2MCall.nba_comment)
        .outerjoin(L2MCallEmbedding, L2MCallEmbedding.l2m_call_id == L2MCall.id)
        .where(or_(L2MCallEmbedding.l2m_call_id.is_(None),
                   L2MCallEmbedding.model_name != embedder.model_name))
        .order_by(L2MCall.id)
    ).all()
    for i in range(0, len(calls), BATCH):
        batch = calls[i:i + BATCH]
        vectors = embedder.embed([call_document(*c[1:]) for c in batch])
        stmt = pg_insert(L2MCallEmbedding).values([
            {"l2m_call_id": c.id, "embedding": v, "model_name": embedder.model_name}
            for c, v in zip(batch, vectors)
        ])
        session.execute(stmt.on_conflict_do_update(
            index_elements=[L2MCallEmbedding.l2m_call_id],
            set_={"embedding": stmt.excluded.embedding,
                  "model_name": stmt.excluded.model_name},
        ))
        session.commit()
    return len(calls)


def main() -> None:
    t0 = time.time()
    with SessionLocal() as session:
        n = embed_missing(session, get_embedder())
    print(f"embedded {n} calls in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
