"""Durable generation attempts and fencing, independent of HTTP connections."""

import json
import time
import uuid

from db.errors import RevisionConflictError
from repositories.character_library import CharacterNotFoundError

_ATTEMPT_FIELDS = (
    "g.request_id,g.status,g.lease_until,g.turn_id,g.error_code,g.attempt,g.payload_json,"
    "g.draft_text,g.draft_revision,g.request_revision,s.revision AS session_revision"
)


class GenerationInProgressError(RuntimeError):
    pass


class EnrichmentInProgressError(RuntimeError):
    pass


class CharacterChatGenerationRepository:
    def __init__(self, database):
        self.database = database

    def get(self, owner, session_id, request_id):
        rows = self.database.execute_sql(
            f"SELECT {_ATTEMPT_FIELDS},"
            "EXISTS (SELECT 1 FROM character_chat_turns t WHERE t.id=g.turn_id AND t.session_id=s.id AND t.active=1) AS active_turn "
            "FROM character_chat_sessions s LEFT JOIN character_chat_generations g ON g.session_id=s.id "
            "AND g.request_id=:request WHERE s.id=:session AND s.owner_user_id=:owner",
            {"session": session_id, "owner": owner, "request": request_id},
        )
        return self._attempt(rows)

    def pending(self, owner, session_id):
        # A failed attempt keeps its deadline, which can exceed the active lease.
        rows = self.database.execute_sql(
            f"SELECT {_ATTEMPT_FIELDS} FROM character_chat_sessions s "
            "JOIN character_library c ON c.id=s.character_id AND c.owner_user_id=s.owner_user_id "
            "JOIN character_library_versions v ON v.character_id=c.id AND v.revision=s.character_revision "
            "LEFT JOIN character_chat_generations g ON g.session_id=s.id AND g.request_id=("
            "SELECT request_id FROM character_chat_generations WHERE session_id=s.id AND request_revision=s.revision "
            "AND status IN ('running','failed') "
            "ORDER BY CASE WHEN status='running' AND lease_until>:now THEN 0 ELSE 1 END, "
            "lease_until DESC,request_id LIMIT 1) "
            "WHERE s.id=:session AND s.owner_user_id=:owner",
            {"session": session_id, "owner": owner, "now": time.time()},
        )
        return self._attempt(rows)

    @staticmethod
    def _attempt(rows):
        if not rows:
            raise CharacterNotFoundError("会话不存在")
        if rows[0]["request_id"] is None:
            return None
        result = dict(rows[0])
        payload = result.pop("payload_json")
        revision = result.pop("request_revision")
        session_revision = result.pop("session_revision")
        active_turn = result.pop("active_turn", False)
        if result["status"] == "running" and result["lease_until"] <= time.time():
            result["status"] = "interrupted"
        if result["status"] == "completed":
            if not active_turn:
                result["status"] = "superseded"
        elif session_revision != revision:
            result["status"] = "superseded"
        if result["status"] in {"running", "failed", "interrupted"}:
            _, message, replace_turn_id, *kind = json.loads(payload)
            result["body"] = {
                "revision": revision, "request_id": result["request_id"],
                "message": message, "replace_turn_id": replace_turn_id,
                **({"input_kind": kind[0]} if kind else {}),
            }
        else:
            result.pop("draft_text", None)
        return result

    def claim(self, session, request_id, message, replace_turn_id=None, input_kind="story", *, lease_seconds=660):
        from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository

        jobs = CharacterChatEnrichmentRepository(self.database)
        creative = "creative" in session["state"]
        pending = (creative or not replace_turn_id) and jobs.is_pending(session)
        if pending and not creative:
            raise EnrichmentInProgressError()
        now = time.time()
        # Keep the original payload byte-identical for in-flight requests across upgrades.
        body = [session["revision"], message, replace_turn_id]
        if input_kind != "story":
            body.append(input_kind)
        payload = json.dumps(body, ensure_ascii=False)
        params = {
            "session": session["id"], "owner": session["owner_user_id"], "revision": session["revision"],
            "request": request_id, "payload": payload, "now": now,
            "until": now + lease_seconds, "token": uuid.uuid4().hex,
        }
        rows = self.database.execute_sql(
            "SELECT payload_json,status,lease_until FROM character_chat_generations "
            "WHERE session_id=:session AND request_id=:request", params
        )
        if rows:
            old = rows[0]
            if old["payload_json"] != payload or old["status"] == "completed":
                raise RevisionConflictError()
            if old["status"] == "running" and old["lease_until"] > now:
                raise GenerationInProgressError()
        statements = [
            ("UPDATE character_chat_sessions SET revision=revision "
             "WHERE id=:session AND owner_user_id=:owner AND revision=:revision", params, 1),
            ("INSERT INTO character_chat_generations "
             "(session_id,request_id,payload_json,request_revision,status,lease_token,lease_until,attempt) "
             "VALUES (:session,:request,:payload,:revision,'failed','',0,0) "
             "ON CONFLICT (session_id,request_id) DO NOTHING", params, None),
            ("UPDATE character_chat_generations SET status='running',lease_token=:token,lease_until=:until,"
             "attempt=attempt+1,error_code=NULL,draft_text='',draft_revision=draft_revision+1 "
             "WHERE session_id=:session AND request_id=:request AND request_revision=:revision "
             "AND payload_json=:payload AND (status='failed' OR (status='running' AND lease_until<=:now)) "
             "AND NOT EXISTS (SELECT 1 FROM character_chat_generations active "
             "WHERE active.session_id=:session AND active.request_revision=:revision "
             "AND active.status='running' AND active.lease_until>:now)", params, 1),
        ]
        if pending:
            statements.extend(jobs.interrupt_creative_summary(session))
        self.database.revision_transaction(statements)
        return params["token"]

    def require_active(self, session, request_id, token, *, source_corpus_id=None):
        """Check the lease and any admitted edition in one snapshot before dispatch."""
        params = {"session": session["id"], "owner": session["owner_user_id"], "revision": session["revision"],
                  "request": request_id, "token": token, "now": time.time()}
        edition = ""
        if source_corpus_id is not None:
            params["corpus"] = source_corpus_id
            edition = (
                " AND EXISTS (SELECT 1 FROM character_source_corpora c WHERE c.id=:corpus "
                "AND c.owner_user_id=s.owner_user_id AND c.character_id=s.character_id "
                "AND c.character_revision=s.character_revision AND c.revoked=0)"
            )
        rows = self.database.execute_sql(
            "SELECT 1 FROM character_chat_sessions s JOIN character_chat_generations g ON g.session_id=s.id "
            "WHERE s.id=:session AND s.owner_user_id=:owner AND s.revision=:revision "
            "AND g.request_id=:request AND g.request_revision=s.revision "
            "AND g.lease_token=:token AND g.lease_until>:now AND g.status='running'" + edition,
            params,
        )
        if not rows:
            raise RevisionConflictError()

    def publish(self, session, request_id, token, event):
        kind = event.get("type")
        delta = event.get("text", "")
        if kind not in {"draft_reset", "draft_delta"} or not isinstance(delta, str):
            raise ValueError("Invalid draft event")
        params = {"session": session["id"], "owner": session["owner_user_id"],
                  "revision": session["revision"], "request": request_id, "token": token,
                  "now": time.time(), "delta": delta, "reset": int(kind == "draft_reset")}
        self.database.revision_transaction([
            ("UPDATE character_chat_sessions SET revision=revision "
             "WHERE id=:session AND owner_user_id=:owner AND revision=:revision", params, 1),
            ("UPDATE character_chat_generations SET draft_text=CASE WHEN :reset=1 THEN '' ELSE draft_text || :delta END,"
             "draft_revision=draft_revision+1 WHERE session_id=:session AND request_id=:request "
             "AND lease_token=:token AND status='running' AND lease_until>:now "
             "AND (:reset=1 OR length(draft_text)+length(:delta)<=1000000)", params, 1),
        ])

    def fail(self, session_id, request_id, token, code):
        # A late attempt cannot change a newer attempt or a completed result.
        self.database.revision_transaction([
            ("UPDATE character_chat_generations SET status='failed',error_code=:code "
             "WHERE session_id=:session AND request_id=:request AND lease_token=:token AND status='running'",
             {"session": session_id, "request": request_id, "token": token, "code": code}, None)
        ])

    @staticmethod
    def completion_statement(session_id, request_id, token, turn_id):
        return (
            "UPDATE character_chat_generations SET status='completed',turn_id=:turn,error_code=NULL "
            "WHERE session_id=:session AND request_id=:request AND lease_token=:token "
            "AND status='running' AND lease_until>:now",
            {"session": session_id, "request": request_id, "token": token, "turn": turn_id, "now": time.time()}, 1,
        )
