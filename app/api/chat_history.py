"""Owner-scoped saved conversations. Never replay historical actions."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from app.api.auth import DB, Owner, accounts_only
from app.db import chat

router = APIRouter(prefix="/me/chats", dependencies=[Depends(accounts_only)])


@router.get("")
def threads(conn: DB, customer: Owner):
    return {"chats": chat.list_threads(conn, customer)}


@router.get("/{thread}")
def thread_detail(thread: UUID, conn: DB, customer: Owner):
    turns = chat.read_thread(conn, customer, thread)
    if not turns:
        raise HTTPException(404, "Saved chat was not found.")
    return {"turns": turns}


@router.post("/{thread}/delete")
def remove_thread(thread: UUID, conn: DB, customer: Owner):
    conn.execute(
        "DELETE FROM chat_threads WHERE id=%s AND customer_id=%s", (thread, customer)
    )
    return {"ok": True}
