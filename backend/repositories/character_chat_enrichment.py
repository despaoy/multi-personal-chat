"""Database authority for replayable background enrichment activities."""

import copy
import json

from db.errors import RevisionConflictError
from repositories.character_chat import CharacterChatRepository, EvidenceScope, finish_pending_processing
from repositories.character_library import CharacterNotFoundError


class CharacterChatEnrichmentRepository:
    def __init__(self, database):
        self.database = database
        self.chats = CharacterChatRepository(database)

    def pending(self, limit=100):
        return self.database.execute_sql(
            "SELECT turn_id,expected_revision FROM character_chat_enrichment_jobs WHERE status='pending' "
            "ORDER BY created_at,turn_id LIMIT :limit", {"limit": limit},
        )

    def submitted_page(self, after, limit):
        return self.database.execute_sql(
            "SELECT turn_id,expected_revision FROM character_chat_enrichment_jobs "
            "WHERE status='submitted' AND turn_id>:after ORDER BY turn_id LIMIT :limit",
            {"after": after, "limit": limit},
        )

    def is_pending(self, session):
        return self.pending_revision(session["owner_user_id"], session["id"], session["revision"])

    def pending_revision(self, owner, session_id, revision):
        return bool(self.database.execute_sql(
            "SELECT j.turn_id FROM character_chat_enrichment_jobs j "
            "JOIN character_chat_sessions s ON s.id=j.session_id AND s.revision=j.expected_revision "
            "WHERE s.owner_user_id=:owner AND s.id=:session AND s.revision=:revision "
            "AND j.status IN ('pending','submitted') LIMIT 1",
            {"owner": owner, "session": session_id, "revision": revision},
        ))

    def _active_job(self, turn_id, expected_revision):
        rows = self.database.execute_sql(
            "SELECT j.session_id,j.expected_revision,s.owner_user_id,s.revision,t.active "
            "FROM character_chat_enrichment_jobs j JOIN character_chat_sessions s ON s.id=j.session_id "
            "LEFT JOIN character_chat_turns t ON t.id=j.turn_id AND t.session_id=j.session_id "
            "WHERE j.turn_id=:turn AND j.status IN ('pending','submitted')", {"turn": turn_id},
        )
        if not rows:
            return None
        job = rows[0]
        if expected_revision is not None and job["expected_revision"] != expected_revision:
            return None
        if job["revision"] != job["expected_revision"] or not job["active"]:
            self.supersede(turn_id, job["expected_revision"])
            return None
        return job

    def load(self, turn_id, expected_revision=None):
        loaded = self.load_snapshot(turn_id, expected_revision, evidence="all")
        return loaded[:2] if loaded is not None else None

    def load_snapshot(self, turn_id, expected_revision=None, *, evidence: EvidenceScope = "none"):
        job = self._active_job(turn_id, expected_revision)
        if job is None:
            return None
        try:
            session, turns = self.chats.snapshot(
                job["owner_user_id"], job["session_id"], include_active_states=False, evidence=evidence,
            )
            turn = next((item for item in turns if item["id"] == turn_id), None)
            if session["revision"] != job["expected_revision"] or turn is None:
                self.supersede(turn_id, job["expected_revision"])
                return None
            return session, turn, turns
        except CharacterNotFoundError:
            return None

    def keep_active(self, turn_id, expected_revision):
        return self._active_job(turn_id, expected_revision) is not None

    def supersede(self, turn_id, expected_revision):
        self.database.revision_transaction([
            ("UPDATE character_chat_enrichment_jobs SET status='superseded' "
             "WHERE turn_id=:turn AND expected_revision=:revision AND status IN ('pending','submitted')",
             {"turn": turn_id, "revision": expected_revision}, None)
        ])

    def submitted(self, turn_id, expected_revision):
        self.database.revision_transaction([
            ("UPDATE character_chat_enrichment_jobs SET status='submitted' "
             "WHERE turn_id=:turn AND status='pending' AND expected_revision=:revision",
             {"turn": turn_id, "revision": expected_revision}, None)
        ])

    def fail(self, turn_id, expected_revision=None, stage=None):
        job = self._active_job(turn_id, expected_revision)
        if job is None:
            return "inactive"
        try:
            session = self.chats.current_checkpoint(job["owner_user_id"], job["session_id"])
        except CharacterNotFoundError:
            return "inactive"
        if session["revision"] != job["expected_revision"]:
            self.supersede(turn_id, job["expected_revision"])
            return "inactive"
        state = copy.deepcopy(session["state"])
        finish_pending_processing(state, "failed")
        if stage:
            state["enrichment_failed_stage"] = stage
        try:
            self.database.revision_transaction([
                self.chats.cas(session, state),
                ("UPDATE character_chat_enrichment_jobs SET status='failed' WHERE turn_id=:turn "
                 "AND expected_revision=:revision AND status IN ('pending','submitted')",
                 {"turn": turn_id, "revision": session["revision"]}, 1),
                ("UPDATE character_chat_turns SET state_after_json=:state WHERE id=:turn AND active=1",
                 {"turn": turn_id, "state": json.dumps(state, ensure_ascii=False)}, 1),
            ])
        except RevisionConflictError:
            self.supersede(turn_id, session["revision"])
            return "superseded"
        return "failed"

    def retryable(self, session):
        return bool(self.database.execute_sql(
            "SELECT turn_id FROM character_chat_enrichment_jobs WHERE session_id=:session "
            "AND expected_revision=:revision AND status='failed' LIMIT 1",
            {"session": session["id"], "revision": session["revision"] - 1},
        ))

    def retry(self, owner, session_id, revision):
        session, latest_id = self.chats.session_with_latest_turn_id(owner, session_id, revision, include_history=False)
        if latest_id is None or not self.retryable(session):
            raise RevisionConflictError()
        state = copy.deepcopy(session["state"])
        state.update(memory_processing="pending", relationship_processing="pending", summary_processing="pending")
        state.pop("enrichment_failed_stage", None)
        self.database.revision_transaction([
            self.chats.cas(session, state),
            ("UPDATE character_chat_enrichment_jobs SET status='pending',expected_revision=:next "
             "WHERE turn_id=:turn AND session_id=:session AND expected_revision=:previous AND status='failed'",
             {"turn": latest_id, "session": session_id, "previous": revision - 1, "next": revision + 1}, 1),
            ("UPDATE character_chat_turns SET state_after_json=:state WHERE id=:turn AND active=1",
             {"turn": latest_id, "state": json.dumps(state, ensure_ascii=False)}, 1),
        ])
        return {"queued": True}

    def commit(self, session, turn, state, vector_batch=None):
        state = copy.deepcopy(state)
        derived = [state.get("relationship", {}), state.get("relationship_proposal", {}), *state.get("memories", [])]
        for item in derived:
            if item.get("source_request_id") == turn["request_id"] and item.get("source_session_id") == session["id"]:
                item["source_turn_id"] = turn["id"]
        vector_statements = []
        if vector_batch is not None:
            from repositories.character_chat_vectors import CharacterChatVectorRepository

            model_id, vectors = vector_batch
            vector_statements = CharacterChatVectorRepository(self.database).replacement_statements(
                {**session, "state": state, "revision": session["revision"] + 1}, model_id, vectors)
        try:
            self.database.revision_transaction([
                self.chats.cas(session, state),
                ("UPDATE character_chat_enrichment_jobs SET status='completed' WHERE turn_id=:turn "
                 "AND expected_revision=:revision AND status IN ('pending','submitted')",
                 {"turn": turn["id"], "revision": session["revision"]}, 1),
                ("UPDATE character_chat_turns SET state_after_json=:state WHERE id=:turn AND session_id=:session AND active=1",
                 {"turn": turn["id"], "session": session["id"], "state": json.dumps(state, ensure_ascii=False)}, 1),
                *self.chats.revoke_changed_shares(session["id"], state),
                *vector_statements,
            ])
        except RevisionConflictError:
            self.supersede(turn["id"], session["revision"])
            return False
        return True
