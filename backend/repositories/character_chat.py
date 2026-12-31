"""Persist version-bound sessions, inherited snapshots and revision-checked turns."""

import copy
import hashlib
import json
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Literal

from pydantic import ConfigDict, TypeAdapter, with_config
from typing_extensions import TypedDict

from character.chat_habits import HabitReplacementRequired, habit_replacements, shared_memory_needs_review
from character.story import (
    cast_titles,
    contains_knowledge_denial,
    has_actor_card,
    name_key,
    plot_line,
    recipient_spans,
    same_message,
)
from db.character_chat_erasure import ERASURE_TABLE, SESSION_ROWS
from db.character_chat_history import (
    HISTORY_NODES,
    HISTORY_PATH,
    ORPHANED_HISTORY_NODE,
    READ_PATH,
    create_path,
    materialize_baseline,
    stored_baseline,
    valid_summaries,
)
from db.errors import RevisionConflictError
from repositories.character_library import CharacterLibraryRepository, CharacterNotFoundError

EvidenceScope = Literal["all", "latest", "latest_source", "after_cursor", "none"]

# Read paths and snapshots together without repeating large baselines for every origin.
_DELETION_SCOPE = (
    "SELECT id,character_id,title,revision,mode,source_session_id,baseline_json,state_json,updated_at,NULL AS origin "
    "FROM character_chat_sessions WHERE owner_user_id=:owner "
    "UNION ALL "
    "SELECT session_id,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,origin_session_id FROM ("
    "SELECT DISTINCT p.session_id,n.origin_session_id "
    f"FROM {HISTORY_PATH} p JOIN {HISTORY_NODES} n "
    "ON n.owner_user_id=p.owner_user_id AND n.node_key=p.node_key "
    "WHERE p.owner_user_id=:owner AND n.origin_session_id IS NOT NULL) AS origins "
    "ORDER BY updated_at DESC,id"
)


def _discard_memory_vectors(session_id):
    # The revision check blocks reuse, but an empty memory set never triggers an index rebuild.
    return "DELETE FROM character_chat_memory_vectors WHERE session_id=:id", {"id": session_id}, None


@with_config(ConfigDict(extra="ignore"))
class _CompactCheckpoint(TypedDict, total=False):
    """Keep identity hints for author review without decoding nested state_after."""
    namesake_roles: list[str]
    recipient_spans: dict[str, list[list[int]]]


@with_config(ConfigDict(extra="allow", hide_input_in_errors=True))
class _CompactBaseline(TypedDict):
    history_states: list[_CompactCheckpoint]


_compact_baseline = TypeAdapter(_CompactBaseline)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def initial_state():
    return {"relationship": {"stage": "stranger", "summary": ""}, "memories": []}


def _with_creative(state, creative):
    """Only unchanged, continuously enabled cards retain their server-issued identity."""
    previous = {card["id"]: card for card in state.get("creative", {}).get("settings", ())}
    old_ids = state.get("cast_ids", {})
    cast_ids = {}
    for card in creative["settings"]:
        if card["kind"] != "character" or not card["enabled"] or not card.get("track_knowledge"):
            continue
        key = card["id"]
        old = previous.get(key)
        if old and key in old_ids and old == {**card, "locked": old["locked"]}:
            cast_ids[key] = old_ids[key]
        else:
            cast_ids[key] = uuid.uuid4().hex
    result = {**state, "creative": creative}
    if cast_ids:
        result["cast_ids"] = cast_ids
    else:
        result.pop("cast_ids", None)
    return result


def _creative_checkpoint(turn):
    """Keep the selected transcript and recall restrictions, not personal chat state."""
    previous = turn.get("state_after")
    if previous is not None and "creative" in previous:
        return turn
    checkpoint = turn.copy()
    checkpoint.pop("relationship_edits", None)
    if previous is not None:
        state = initial_state()
        if "summary_excluded_turn_ids" in previous:
            state["summary_excluded_turn_ids"] = previous["summary_excluded_turn_ids"]
        checkpoint["state_after"] = state
    return checkpoint


def finish_pending_processing(state, status):
    for field in ("memory_processing", "relationship_processing", "summary_processing"):
        if state.get(field) == "pending":
            state[field] = status


class CharacterChatRepository:
    def __init__(self, database):
        self.database = database
        self.characters = CharacterLibraryRepository(database)

    def get(self, owner, session_id, *, include_inherited_states=True):
        session = self._read_session(owner, session_id, include_inherited_states=include_inherited_states)
        session["baseline"].pop("creation_digest", None)
        return session

    def _read_session(self, owner, session_id, *, include_inherited_states=True):
        rows = self.database.execute_sql(
            "SELECT * FROM character_chat_sessions WHERE id=:id AND owner_user_id=:owner",
            {"id": session_id, "owner": owner},
        )
        if not rows:
            raise CharacterNotFoundError("会话不存在")
        row = dict(rows[0])
        if include_inherited_states:
            baseline = json.loads(row.pop("baseline_json"))
        else:
            # Explicit bytes avoid retaining a second UTF-8 copy on large Unicode strings.
            baseline = _compact_baseline.validate_json(row.pop("baseline_json").encode())
        path = (
            self.database.execute_sql(READ_PATH, {"session": session_id, "owner": owner})
            if baseline["history_states"] else []
        )
        row["baseline"] = materialize_baseline(baseline, path)
        row["network_policy"] = row["baseline"].get("network_policy", "cloud_allowed")
        row["source_corpus_id"] = row["baseline"].get("source_corpus_id")
        row["state"] = json.loads(row.pop("state_json"))
        row["character"] = self.characters.get(owner, row["character_id"], row["character_revision"])
        return row

    def list(self, owner, character_id=None, limit=50, offset=0):
        character_filter = " AND character_id=:character" if character_id is not None else ""
        return self.database.execute_sql(
            "SELECT id,character_id,character_revision,title,revision,mode,source_session_id,created_at,updated_at "
            "FROM character_chat_sessions WHERE owner_user_id=:owner" + character_filter
            + " ORDER BY updated_at DESC,id LIMIT :limit OFFSET :offset",
            {"owner": owner, "character": character_id, "limit": limit, "offset": offset},
        )

    def creative_tree(self, owner, character_id):
        """Resolve parents outside the recent-session page without loading snapshots."""
        marker = {
            "sqlite": "json_type({alias}.state_json, '$.creative') = 'object'",
            "postgres": "json_typeof(CAST({alias}.state_json AS JSON) -> 'creative') = 'object'",
        }[self.database.sql_dialect]
        rows = self.database.execute_sql(
            "SELECT s.id,s.title,s.source_session_id,s.source_turn_id, "
            "CASE WHEN s.source_session_id IS NULL THEN 'root' WHEN p.id IS NULL THEN 'missing' "
            f"WHEN {marker.format(alias='p')} THEN 'creative' ELSE 'chat' END AS origin "
            "FROM character_chat_sessions s LEFT JOIN character_chat_sessions p "
            "ON p.id=s.source_session_id AND p.owner_user_id=s.owner_user_id AND p.character_id=s.character_id "
            "WHERE s.owner_user_id=:owner AND s.character_id=:character AND s.mode='branch' "
            f"AND {marker.format(alias='s')} ORDER BY s.updated_at DESC,s.id",
            {"owner": owner, "character": character_id},
        )
        for row in rows:
            if row["origin"] != "creative":
                row["source_session_id"] = row["source_turn_id"] = None
        return rows

    def turns(self, owner, session_id):
        self.get(owner, session_id)
        return self._active_turns(owner, session_id)

    def story_start_states(self, session, segment):
        """Return only the settings and cast IDs at input and reply creation.

        An edit retains the edited reply's origin. A restore skips the version
        it undoes. Only private edit/restore receipts exceed 128 characters.
        """
        params = {f"t{i}": turn["id"] for i, turn in enumerate(segment)}
        if not params:
            return {}
        ids = ",".join(f":{key}" for key in params)
        # A full checkpoint also contains the entire accumulated summary and memory history.
        cards = {
            "sqlite": "json_extract(p.state_after_json, '$.creative.settings', '$.cast_ids')",
            "postgres": """(
                SELECT CAST(json_build_array(s.creative->'settings', s.cast_ids) AS TEXT)
                FROM json_to_record(CAST(p.state_after_json AS JSON)) AS s(creative JSON, cast_ids JSON)
            )""",
        }[self.database.sql_dialect]
        rows = self.database.execute_sql(
            f"""
            SELECT c.id, c.role, CASE WHEN c.changed THEN (
                SELECT {cards} FROM character_chat_turns p
                WHERE p.session_id=:session AND p.position=c.pos AND p.active=0
            ) ELSE (
                SELECT {cards} FROM character_chat_turns p
                WHERE p.session_id=:session AND p.active=1 AND p.position<c.pos
                ORDER BY p.position DESC LIMIT 1
            ) END AS prior FROM (
                WITH RECURSIVE chain(id, role, pos, previous, message, kind, receipt, skip_reply, changed) AS (
                    SELECT t.id, r.role, t.position, t.replaces_turn_id, t.message, t.input_kind,
                           t.request_id, FALSE, FALSE
                    FROM character_chat_turns t JOIN character_chat_sessions s ON s.id=t.session_id
                    CROSS JOIN (SELECT 'user' AS role UNION ALL SELECT 'assistant') r
                    WHERE s.owner_user_id=:owner AND s.id=:session AND t.active=1 AND t.id IN ({ids})
                    UNION ALL
                    SELECT c.id, c.role, p.position, p.replaces_turn_id, c.message, c.kind, p.request_id,
                           NOT c.skip_reply AND length(c.receipt)>128 AND substr(c.receipt,1,8)='restore:',
                           CASE WHEN c.role='user' THEN p.message<>c.message OR p.input_kind<>c.kind
                                ELSE NOT c.skip_reply AND length(c.receipt)<=128 END
                    FROM chain c JOIN character_chat_turns p ON p.id=c.previous
                    WHERE c.previous IS NOT NULL AND NOT c.changed
                      AND p.session_id=:session AND p.active=0 AND p.position<c.pos
                )
                SELECT id, CASE WHEN count(*)=2 THEN 'both' ELSE min(role) END AS role, pos, changed
                FROM chain WHERE changed OR previous IS NULL
                GROUP BY id, pos, changed
            ) c
            """,
            {**params, "owner": session["owner_user_id"], "session": session["id"]},
        )
        starts = {}
        for row in rows:
            if row["prior"] is None:
                baseline = session["baseline"]["state"]
                settings = baseline.get("creative", {}).get("settings", [])
                cast_ids = baseline.get("cast_ids", {})
            else:
                settings, cast_ids = json.loads(row["prior"])
            state = {"creative": {"settings": settings or []}, "cast_ids": cast_ids or {}}
            for role in ("user", "assistant") if row["role"] == "both" else (row["role"],):
                starts[row["id"], role] = state
        return starts

    def local_story_turns(self, owner, session_id, *, before=None):
        """Only the active plot written here, without source snapshots or inherited turns."""
        rows = self.database.execute_sql(
            "SELECT t.id,t.session_id,t.message,t.reply,t.input_kind FROM character_chat_turns t "
            "JOIN character_chat_sessions s ON s.id=t.session_id "
            "WHERE s.owner_user_id=:owner AND s.id=:session AND t.active=1 "
            "AND t.input_kind IN ('story','author') "
            + ("AND t.position<:before " if before is not None else "") + "ORDER BY t.position",
            {"owner": owner, "session": session_id, "before": before},
        )
        return [dict(row) for row in rows]

    def _active_turns(self, owner, session_id, *, include_states=True, from_turn=None, through_turn=None,
                      evidence: EvidenceScope = "all"):
        # A rewind snapshot can contain every memory and summary accumulated so far.
        columns = "t.*" if include_states else (
            "t.id,t.session_id,t.position,t.request_id,t.request_revision,t.replaces_turn_id,"
            "t.message,t.reply,t.model,t.active,t.created_at,t.input_kind"
        )
        params = {"id": session_id, "owner": owner}
        bounds = ""
        if from_turn:
            # Include the cursor only as proof the cached prefix survived. A missing or
            # retracted cursor falls back to the full path (positions start at 1).
            bounds = (
                "AND t.position >= COALESCE((SELECT position FROM character_chat_turns "
                "WHERE session_id=:id AND id=:cursor AND active=1), 0) "
            )
            params["cursor"] = from_turn
        if through_turn:
            # A missing or retracted branch point must not select the full path.
            bounds += (
                "AND t.position <= (SELECT position FROM character_chat_turns "
                "WHERE session_id=:id AND id=:endpoint AND active=1) "
            )
            params["endpoint"] = through_turn
        join = ""
        if evidence != "none":
            columns += ",e.payload_json"
            join = "LEFT JOIN character_chat_evidence e ON e.turn_id=t.id "
            if evidence == "after_cursor" and from_turn:
                join += "AND t.id<>:cursor "
            if evidence == "latest" and through_turn:
                join += "AND t.id=:endpoint "
            elif evidence in {"latest", "latest_source"}:
                # Apply the same edit boundary to the last turn visible to the task.
                visible = "AND t.input_kind <> 'discussion' " if evidence == "latest_source" else ""
                join += (
                    "AND t.id=(SELECT t.id FROM character_chat_turns t WHERE t.session_id=:id AND t.active=1 "
                    f"{bounds}{visible}ORDER BY t.position DESC LIMIT 1) "
                )
        rows = self.database.execute_sql(
            f"SELECT {columns} FROM character_chat_turns t "
            "JOIN character_chat_sessions s ON s.id=t.session_id "
            f"{join}WHERE t.session_id=:id AND s.owner_user_id=:owner AND t.active=1 "
            f"{bounds}ORDER BY t.position",
            params,
        )
        return [self.decode_turn(row) for row in rows]

    @staticmethod
    def decode_turn(row):
        result = dict(row)
        payload = result.pop("payload_json", None)
        result["evidence"] = json.loads(payload) if payload else {}
        return result

    @staticmethod
    def _deletion_ids(selections):
        if not selections or len(selections) > 100:
            raise ValueError("请选择 1 至 100 个会话")
        ids = [item["id"] for item in selections]
        if len(set(ids)) != len(ids):
            raise ValueError("会话不能重复选择")
        return ids

    def preview_deletion(self, owner, selections):
        """Return account-owned session metadata and links, without transcript contents."""
        ids = self._deletion_ids(selections)
        rows = self.database.execute_sql(_DELETION_SCOPE, {"owner": owner})
        by_id = {row["id"]: row for row in rows if row["origin"] is None}
        for selection in selections:
            row = by_id.get(selection["id"])
            if row is None:
                raise CharacterNotFoundError("会话不存在")
            if row["revision"] != selection["revision"]:
                raise RevisionConflictError()

        related = self._related_ids(rows, ids)

        def summary(row):
            return {key: row[key] for key in ("id", "character_id", "title", "revision", "mode")}

        return {
            "selected": [summary(by_id[session_id]) for session_id in ids],
            "related": [summary(row) for key, row in by_id.items() if key in related],
        }

    @staticmethod
    def _related_ids(rows, ids):
        children = defaultdict(set)
        for row in rows:
            if row["origin"] is not None:
                children[row["origin"]].add(row["id"])
                continue
            baseline = json.loads(row["baseline_json"])
            parents = {row["source_session_id"]}
            parents.update(baseline.get("relationship_lineage", ()))
            for ancestry in baseline.get("shared_memory_lineage", {}).values():
                parents.update(ancestry)
            states = [json.loads(row["state_json"]), baseline.get("state", {})]
            states.extend(step.get("state_after", {}) for step in baseline["history_states"])
            for state in states:
                for memory in state.get("memories", []):
                    # A continuation can retain the original memory without a share or a history path.
                    parents.update((memory.get("source_session_id"), memory.get("shared_from_session_id")))
            for parent in parents - {None, row["id"]}:
                children[parent].add(row["id"])

        related = set(ids)
        queue = deque(ids)
        while queue:
            for child in children[queue.popleft()] - related:
                related.add(child)
                queue.append(child)

        return related.difference(ids)

    def delete_sessions(self, owner, selections, preview_session_ids=None, preview_related_session_ids=None):
        """Erase exactly the selected snapshots, including inactive replacement history."""
        ids = self._deletion_ids(selections)
        if (preview_session_ids is None) != (preview_related_session_ids is None):
            raise ValueError("请同时提供预览会话和关联会话")
        statements = []
        # Lock all selected rows in stable order before deleting their dependent data.
        # Creation/branching locks the same source row; stale in-flight writers cannot revive it.
        for item in sorted(selections, key=lambda item: item["id"]):
            if preview_session_ids is None:
                self.get(owner, item["id"])
            statements.append(
                (
                    "UPDATE character_chat_sessions SET revision=revision+1 "
                    "WHERE id=:id AND owner_user_id=:owner AND revision=:revision",
                    {"id": item["id"], "owner": owner, "revision": item["revision"]},
                    1,
                )
            )
        path_params = {f"session_{index}": session_id for index, session_id in enumerate(ids)}
        placeholders = ",".join(f":{name}" for name in path_params)
        if preview_session_ids is not None:
            roots, related = set(preview_session_ids), set(preview_related_session_ids)
            if not roots or not roots <= set(ids) <= roots | related:
                raise RevisionConflictError()
            # Shared-memory imports lock the share instead of the source session.
            # A separate SELECT after both locks sees copies that committed while waiting.
            statements.append((
                "UPDATE character_shared_memories SET id=id "
                f"WHERE owner_user_id=:owner AND source_session_id IN ({placeholders})",
                {**path_params, "owner": owner}, None,
            ))
            statements.append((_DELETION_SCOPE, {"owner": owner}, lambda rows: self._related_ids(rows, roots) == related))
        nodes = self.database.execute_sql(
            f"SELECT DISTINCT node_key FROM {HISTORY_PATH} "
            f"WHERE owner_user_id=:owner AND session_id IN ({placeholders}) ORDER BY node_key",
            {**path_params, "owner": owner},
        )
        node_params = [{"owner": owner, "node": row["node_key"]} for row in nodes]
        # A path creation holds the same node locks until its references have committed.
        statements.extend(
            (f"UPDATE {HISTORY_NODES} SET node_key=node_key WHERE owner_user_id=:owner AND node_key=:node", params, 1)
            for params in node_params
        )
        for session_id in sorted(ids):
            params = {"id": session_id}
            statements.extend((
                (f"INSERT INTO {ERASURE_TABLE} (session_id) VALUES (:id) ON CONFLICT (session_id) DO NOTHING", params, None),
                ("DELETE FROM character_chat_evidence WHERE turn_id IN "
                 "(SELECT id FROM character_chat_turns WHERE session_id=:id)", params, None),
            ))
            statements.extend(
                (f"DELETE FROM {table} WHERE {column}=:id", params, 1 if table == "character_chat_sessions" else None)
                for table, column in SESSION_ROWS
            )
        statements.extend(
            (f"DELETE FROM {HISTORY_NODES} WHERE owner_user_id=:owner AND node_key=:node AND {ORPHANED_HISTORY_NODE}",
             params, None)
            for params in node_params
        )
        self.database.revision_transaction(statements)
        return {"deleted_session_ids": ids}

    def current_revision(self, owner, session_id):
        return self.current_checkpoint(owner, session_id, include_state=False)["revision"]

    def current_checkpoint(self, owner, session_id, *, include_state=True):
        """Check the owner and bound character version without loading the branch path."""
        columns = "s.id,s.owner_user_id,s.revision,s.mode"
        if include_state:
            columns += ",s.state_json"
        rows = self.database.execute_sql(
            f"SELECT {columns} FROM character_chat_sessions s "
            "JOIN character_library c ON c.id=s.character_id AND c.owner_user_id=s.owner_user_id "
            "JOIN character_library_versions v ON v.character_id=c.id AND v.revision=s.character_revision "
            "WHERE s.id=:id AND s.owner_user_id=:owner",
            {"id": session_id, "owner": owner},
        )
        if not rows:
            raise CharacterNotFoundError("会话不存在")
        row = dict(rows[0])
        if include_state:
            row["state"] = json.loads(row.pop("state_json"))
        return row

    def snapshot(self, owner, session_id, *, include_active_states=True, include_inherited_states=True,
                 from_turn=None, evidence: EvidenceScope = "all"):
        session = self.get(owner, session_id, include_inherited_states=include_inherited_states)
        turns = self._active_turns(owner, session_id, include_states=include_active_states, from_turn=from_turn,
                                   evidence=evidence)
        if self.current_revision(owner, session_id) != session["revision"]:
            raise RevisionConflictError()
        return session, turns

    def session_with_latest_turn_id(self, owner, session_id, revision, *, include_history=True):
        """Anchor a state change without loading every message and rewind snapshot."""
        # Baseline rewrites must preserve the private creation receipt.
        session = self._read_session(owner, session_id) if include_history else self.current_checkpoint(owner, session_id)
        rows = self.database.execute_sql(
            "SELECT s.revision, (SELECT t.id FROM character_chat_turns t "
            "WHERE t.session_id=s.id AND t.active=1 ORDER BY t.position DESC LIMIT 1) AS latest_id "
            "FROM character_chat_sessions s WHERE s.id=:id AND s.owner_user_id=:owner",
            {"id": session_id, "owner": owner},
        )
        if not rows:
            raise CharacterNotFoundError("会话不存在")
        if rows[0]["revision"] != session["revision"] or session["revision"] != revision:
            raise RevisionConflictError()
        return session, rows[0]["latest_id"]

    def branch_relationship_edits(self, session, turns):
        """Return edited fields and the local turn count at a proven summary change."""
        current = session["state"]["relationship"]
        anchor = current.get("source_turn_id")
        changed = set(session["state"].get("branch_relationship_edits", ()))
        summary_after = 0 if not anchor and "summary" in changed else None
        for index in range(len(turns) - 1, -1, -1):
            if not anchor:
                break
            if turns[index]["id"] != anchor:
                continue
            if index == 0:
                previous = session["baseline"]["state"]["relationship"]
            else:
                rows = self.database.execute_sql(
                    "SELECT t.state_after_json FROM character_chat_turns t "
                    "JOIN character_chat_sessions s ON s.id=t.session_id "
                    "WHERE s.id=:session AND s.owner_user_id=:owner AND s.revision=:revision "
                    "AND t.id=:turn AND t.active=1",
                    {"owner": session["owner_user_id"], "session": session["id"],
                     "revision": session["revision"], "turn": turns[index - 1]["id"]},
                )
                if not rows:
                    raise RevisionConflictError()
                previous = json.loads(rows[0]["state_after_json"])["relationship"]
            changed.update(key for key in ("stage", "summary") if previous.get(key) != current.get(key))
            # A later tone-only save also moves source_turn_id. It cannot date the summary.
            if anchor == current.get("source_turn_id") and previous.get("summary") != current.get("summary"):
                summary_after = index + 1
            # Keep the first revision check. Only missing fields need older checkpoints.
            if not session["hypothesis"] or {"stage", "summary"} <= changed:
                break
            anchor = previous.get("source_turn_id") if previous.get("origin") == "user" else None
        return changed, summary_after

    def continuation_preview(self, owner, session_id):
        from repositories.character_sources import CharacterSourceRepository

        source = self.get(owner, session_id)
        latest = self.characters.get(owner, source["character_id"])
        sources = CharacterSourceRepository(self.database)
        bound_corpus = source["source_corpus_id"]
        editions = sources.list(
            owner, source["character_id"], latest["settings_revision"], 1,
        )
        return {
            "source_session_id": session_id,
            "source_revision": source["revision"],
            "character_revision": latest["settings_revision"],
            "previous_character_revision": source["character_revision"],
            "source_corpus_id": bound_corpus,
            "source_corpus_available": bool(bound_corpus) and sources.has_edition(
                owner, source["character_id"], source["character_revision"], bound_corpus,
            ),
            "latest_source_corpus": editions[0] if editions else None,
            "changes": {
                key: {"previous": source["character"]["settings"][key], "next": value}
                for key, value in latest["settings"].items()
                if value != source["character"]["settings"][key]
            },
            "relationship": source["state"]["relationship"],
            "memories": source["state"]["memories"],
        }

    def _fork_identities(self, source, turns, snapshots):
        """Use the existing checkpoints except where a revision changed the source."""
        name = name_key(source["character"]["settings"]["name"])
        revised = [turn for turn in turns if turn["replaces_turn_id"]]
        starts = {}
        for i in range(0, len(revised), 100):
            starts.update(self.story_start_states(source, revised[i:i + 100]))

        def namesake(state):
            return has_actor_card(state.get("creative", {}).get("settings", ()), name)

        previous = source["baseline"]["state"]
        for index, turn in enumerate(snapshots):
            roles = []
            verified = not turns[index]["replaces_turn_id"] or all(
                (turn["id"], role) in starts for role in ("user", "assistant")
            )
            denial = False
            for role, field in (("user", "message"), ("assistant", "reply")):
                if not plot_line(turn, role):
                    continue
                start = starts.get((turn["id"], role), previous)
                titles = cast_titles(start.get("creative", {}).get("settings", ()))
                if name in titles:
                    roles.append(role)
                elif verified and not roles and not denial:
                    denial = contains_knowledge_denial(turn[field], name, titles)
                if spans := recipient_spans(turn[field], titles, name):
                    turn.setdefault("recipient_spans", {})[role] = spans
            # Missing roles on legacy snapshots mean "consult the previous checkpoint".
            # A rewritten line can instead have a verified empty scope.
            revised_line = (turn["id"], "assistant") in starts and plot_line(turn, "assistant")
            # An absent key cannot distinguish a legacy fork from a verified denial.
            if roles or denial or (index and revised_line and namesake(previous)):
                turn["namesake_roles"] = roles
            previous = turn["state_after"]

    def _inheritance_history(self, source, through_turn):
        inherited = source["baseline"]["history"]
        if through_turn:
            for index, point in enumerate(inherited):
                if point["id"] == through_turn:
                    return inherited[:index + 1]

        owner, session_id = source["owner_user_id"], source["id"]
        turns = self._active_turns(owner, session_id, through_turn=through_turn)
        if self.current_revision(owner, session_id) != source["revision"]:
            raise RevisionConflictError()
        if through_turn and (not turns or turns[-1]["id"] != through_turn):
            raise CharacterNotFoundError("分支起点不存在或已撤回")

        history = list(inherited)
        for turn in turns:
            state = json.loads(turn["state_after_json"])
            # Keep edits on their original path, never in the child's starting state.
            edits = state.pop("branch_relationship_edits", None)
            history.append({
                "id": turn["id"],
                "session_id": session_id,
                "created_at": turn["created_at"],
                "message": turn["message"],
                "input_kind": turn["input_kind"],
                "reply": turn["reply"],
                "evidence": turn["evidence"],
                "state_after": state,
                **({"relationship_edits": edits} if edits else {}),
                "character_revision": source["character_revision"],
                "hypothesis": source["hypothesis"],
                "source_corpus_id": source["source_corpus_id"],
            })
        if through_turn and source["mode"] == "branch":
            if "creative" in source["state"]:
                self._fork_identities(source, turns, history[len(inherited):])
            # The parent's pre-turn baseline is not copied into its child's history.
            first = history[len(inherited)]
            before = source["baseline"]["state"]["relationship"]
            after = first["state_after"]["relationship"]
            if after.get("origin") == "user":
                changed = [key for key in ("stage", "summary") if before.get(key) != after.get(key)]
                if changed:
                    first["relationship_edits"] = sorted(set(changed).union(first.get("relationship_edits", ())))
        return history

    def create(self, owner, character_id, title, *, request_id=None, **options):
        # Keep pre-creative creation receipts replayable when the API supplies its default.
        if options.get("creative") is None:
            options.pop("creative", None)
        if request_id is None:
            return self._create(owner, character_id, title, uuid.uuid4().hex, None, **options)

        key = json.dumps(["character-chat", owner, request_id])
        session_id = uuid.uuid5(uuid.NAMESPACE_URL, key).hex
        payload = json.dumps([character_id, title, options], sort_keys=True)
        digest = hashlib.sha256(payload.encode()).hexdigest()

        def replay():
            try:
                session = self._read_session(owner, session_id)
            except CharacterNotFoundError:
                return None
            if session["baseline"].pop("creation_digest", None) != digest:
                raise ValueError("本次创建请求已用于其他会话内容，请重新发起创建")
            return session

        # The source revision or character settings may have changed since the first response.
        existing = replay()
        if existing is not None:
            return existing
        try:
            return self._create(owner, character_id, title, session_id, digest, **options)
        except RevisionConflictError:
            existing = replay()
            if existing is not None:
                return existing
            raise

    def _create(
        self,
        owner,
        character_id,
        title,
        session_id,
        creation_digest,
        *,
        source_session_id=None,
        source_revision=None,
        source_turn_id=None,
        hypothesis="",
        accept_settings_change=False,
        expected_character_revision=None,
        excluded_memory_ids=None,
        reset_relationship=False,
        relationship_settings_only=False,
        revised_relationship_summary=None,
        inherit_history=True,
        shared_memory_ids=None,
        network_policy=None,
        source_corpus_id=None,
        without_original_sources=False,
        creative=None,
    ):
        if network_policy not in {None, "cloud_allowed", "local_only"}:
            raise ValueError("无效的模型网络策略")
        character = self.characters.get(owner, character_id)
        state = initial_state()
        baseline = {"history": [], "state": state}
        independent_creation = creative is not None and not source_session_id
        mode = "branch" if independent_creation else "initial"
        settings_changed = False
        statements = []
        if source_session_id:
            source = self.get(owner, source_session_id)
            if source["network_policy"] == "local_only":
                if network_policy == "cloud_allowed":
                    raise ValueError("仅本地会话的继承与分支必须保留仅本地策略")
                network_policy = "local_only"
            if source["character_id"] != character_id:
                raise ValueError("只能继承同一个角色的会话")
            if source_revision != source["revision"]:
                raise RevisionConflictError()
            mode = "branch" if source_turn_id else "continuation"
            if source["mode"] == "branch" and mode == "continuation":
                raise ValueError("假想分支只能继续原分支或创建子分支，不能作为普通会话的关系起点")
            history = self._inheritance_history(source, source_turn_id) if inherit_history or source_turn_id else []
            if source_turn_id:
                selected = history[-1]
                if "state_after" not in selected or "character_revision" not in selected:
                    raise ValueError("这段旧版继承记录未保存逐轮状态，无法准确创建分支")
                # Earlier inherited turns can themselves become the next fork point.
                if creative is not None and "creative" not in selected["state_after"]:
                    history = [_creative_checkpoint(turn) for turn in history]
                state = history[-1]["state_after"]
                character = self.characters.get(owner, character_id, selected["character_revision"])
                # Preserve the premise at the selected point when branching again.
                previous_hypothesis = selected.get("hypothesis", "")
                if previous_hypothesis:
                    hypothesis = previous_hypothesis + ("\n后续调整：" + hypothesis if hypothesis else "")
            else:
                state = source["state"]
                settings_changed = source["character_revision"] != character["settings_revision"]
                if settings_changed and not accept_settings_change:
                    raise ValueError("角色设定已有新版本，请查看差异并确认继承")
                if settings_changed and expected_character_revision is None:
                    raise ValueError("请先查看并指定确认的角色设定版本")
            state.pop("enrichment_failed_stage", None)
            for turn in history:
                turn.get("state_after", {}).pop("enrichment_failed_stage", None)
            baseline = {"history": history, "state": state}
            # Lock/check the source revision in the same transaction as the new snapshot.
            statements.append(
                (
                    "UPDATE character_chat_sessions SET revision=revision WHERE id=:id AND owner_user_id=:owner AND revision=:revision",
                    {"id": source_session_id, "owner": owner, "revision": source_revision},
                    1,
                )
            )
        elif source_turn_id or source_revision is not None:
            raise ValueError("继承起点需要指定来源会话")
        if creative is not None:
            if mode != "branch":
                raise ValueError("创作分支只能独立创建或从消息节点分叉")
            if "creative" in state and state["creative"] != creative:
                raise ValueError("请先继承分叉点的创作设定，再在新分支修改")
        if source_session_id or creative is not None:
            # Jobs stay with the source session. Preserve the historical checkpoint.
            state = _with_creative(state, creative) if creative is not None else state.copy()
            finish_pending_processing(state, "skipped")
            baseline["state"] = state
        if hypothesis and mode != "branch":
            raise ValueError("剧情假设仅能用于假想分支")
        excluded = set(excluded_memory_ids or [])
        revising = revised_relationship_summary is not None
        keep_settings = relationship_settings_only or revising
        if excluded or reset_relationship or keep_settings or not inherit_history:
            if mode != "continuation":
                raise ValueError("继承调整仅适用于延续关系")
            if sum((reset_relationship, relationship_settings_only, revising)) > 1:
                raise ValueError("不能同时选择多种关系继承方式")
            if revising:
                if not settings_changed:
                    raise ValueError("仅跨版本延续时可修订关系摘要")
                if not revised_relationship_summary.strip() or len(revised_relationship_summary) > 2000:
                    raise ValueError("修订后的关系摘要不能为空或超过 2000 字")
            known = {item.get("id") for item in state["memories"] if isinstance(item, dict)}
            if not excluded.issubset(known):
                raise ValueError("所选记忆已变化，请刷新继承预览")
            baseline = copy.deepcopy(baseline)

            def adjusted(value):
                result = copy.deepcopy(value)
                # Summaries may contain excluded facts or relationship context.
                result.pop("summaries", None)
                result.pop("summary_processing", None)
                result["memories"] = [item for item in result["memories"] if item.get("id") not in excluded]
                if reset_relationship or keep_settings:
                    result.pop("relationship_proposal", None)
                    relationship = initial_state()["relationship"]
                    if keep_settings:
                        # Keep manual ownership so enrichment still requires approval.
                        previous = result["relationship"]
                        for key in ("stage", "dimensions", "origin"):
                            if key in previous:
                                relationship[key] = previous[key]
                    result["relationship"] = relationship
                return result

            state = adjusted(state)
            if revising:
                # The edit belongs to the new session, never to earlier branch points.
                state["relationship"].update(
                    summary=revised_relationship_summary.strip(), origin="user", source_turn_id=None,
                )
            baseline["state"] = state
            for turn in baseline["history"]:
                if "state_after" in turn:
                    turn["state_after"] = adjusted(turn["state_after"])
            baseline["inheritance_choices"] = {
                "excluded_memory_ids": sorted(excluded),
                "reset_relationship": reset_relationship,
                **({"relationship_settings_only": True} if relationship_settings_only else {}),
                **({"relationship_revised": True} if revising else {}),
                "inherit_history": inherit_history,
            }
        if not source_turn_id:
            if (
                expected_character_revision is not None
                and expected_character_revision != character["settings_revision"]
            ):
                raise RevisionConflictError()
            statements.append(
                (
                    "UPDATE character_library SET revision=revision WHERE id=:id AND owner_user_id=:owner AND revision=:revision",
                    {"id": character_id, "owner": owner, "revision": character["settings_revision"]},
                    1,
                )
            )
        now = timestamp()
        shared_lineage = {}
        if source_session_id:
            # A relationship can outlive both the transcript and an intermediate session.
            if state["relationship"] != initial_state()["relationship"] or state.get("relationship_proposal"):
                baseline["relationship_lineage"] = [*source["baseline"].get("relationship_lineage", ()), source_session_id]
            retained_ids = {memory.get("id") for memory in state["memories"] if isinstance(memory, dict)}
            shared_lineage = {
                identity: ancestry for identity, ancestry in source["baseline"].get("shared_memory_lineage", {}).items()
                if baseline["history"] or identity in retained_ids
            }
        if shared_memory_ids:
            if mode != "initial":
                raise ValueError("共享记忆仅在初识新会话中显式带入")
            state = copy.deepcopy(state)
            for shared_id in dict.fromkeys(shared_memory_ids):
                rows = self.database.execute_sql(
                    "SELECT * FROM character_shared_memories WHERE id=:id AND owner_user_id=:owner",
                    {"id": shared_id, "owner": owner},
                )
                if not rows:
                    raise CharacterNotFoundError("共享记忆不存在或已取消共享")
                shared_source = self.get(owner, rows[0]["source_session_id"])
                if shared_source["network_policy"] == "local_only":
                    if network_policy == "cloud_allowed":
                        raise ValueError("仅本地会话的共享记忆只能带入仅本地会话")
                    network_policy = "local_only"
                memory = json.loads(rows[0]["memory_json"])
                # Share the chosen fact, not an entire source utterance containing other facts.
                memory.pop("evidence", None)
                memory.pop("source_request_id", None)
                memory_id = uuid.uuid4().hex
                ancestry = set(shared_source["baseline"].get("shared_memory_lineage", {}).get(rows[0]["source_memory_id"], ()))
                ancestry.update((memory.get("source_session_id"), memory.get("shared_from_session_id"), shared_source["id"]))
                shared_lineage[memory_id] = sorted(ancestry - {None})
                collision = shared_memory_needs_review(memory, state["memories"])
                state["memories"].append(
                    {
                        **memory,
                        "id": memory_id,
                        "origin": "shared",
                        "shared_memory_id": shared_id,
                        "shared_from_session_id": shared_source["id"],
                        "status": "pending" if collision else "confirmed",
                    }
                )
                statements.append(
                    (
                        "UPDATE character_shared_memories SET id=id WHERE id=:id AND owner_user_id=:owner",
                        {"id": shared_id, "owner": owner},
                        1,
                    )
                )
            baseline["state"] = state
        if shared_lineage:
            # Provenance belongs to the snapshot, so scrubbing the copied memory
            # does not conceal a conversation that may have used it.
            baseline["shared_memory_lineage"] = shared_lineage
        baseline["network_policy"] = network_policy or "cloud_allowed"
        from repositories.character_sources import CharacterSourceRepository

        source_repo = CharacterSourceRepository(self.database)
        if without_original_sources:
            if (mode != 'continuation' and not independent_creation) or source_corpus_id is not None:
                raise ValueError('仅可为延续会话或独立创作选择不使用原作资料，且不能同时指定资料版本')
        elif source_turn_id:
            inherited_corpus = selected.get('source_corpus_id')
            if source_corpus_id is not None and source_corpus_id != inherited_corpus:
                raise ValueError('分支必须使用起点的资料版本')
            source_corpus_id = inherited_corpus
        elif mode == 'continuation' and source['character_revision'] == character['settings_revision']:
            source_corpus_id = source_corpus_id or source['source_corpus_id']
        elif source_corpus_id is None:
            editions = source_repo.list(owner, character_id, character['settings_revision'], 1)
            source_corpus_id = editions[0]['id'] if editions else None
        if source_corpus_id:
            if not source_turn_id:
                corpus = source_repo.get(owner, source_corpus_id)
                if corpus['character_id'] != character_id or corpus['character_revision'] != character['settings_revision']:
                    raise ValueError('资料版本不属于当前角色设定版本')
            # A historical branch preserves the edition's identity even after
            # retrieval is revoked. It does not read the edition's source text.
            active_only = '' if source_turn_id else ' AND revoked=0'
            statements.append((
                'UPDATE character_source_corpora SET revoked=revoked WHERE id=:corpus AND owner_user_id=:owner '
                'AND character_id=:character AND character_revision=:revision' + active_only,
                {'corpus': source_corpus_id, 'owner': owner, 'character': character_id,
                 'revision': character['settings_revision']}, 1,
            ))
        baseline['source_corpus_id'] = source_corpus_id
        if creation_digest is not None:
            baseline["creation_digest"] = creation_digest
        params = {
            "id": session_id,
            "owner": owner,
            "character": character_id,
            "version": character["settings_revision"],
            "title": title,
            "mode": mode,
            "source": source_session_id,
            "turn": source_turn_id,
            "hypothesis": hypothesis,
            "baseline": stored_baseline(baseline),
            "state": json.dumps(state, ensure_ascii=False),
            "now": now,
        }
        statements.append(
            (
                "INSERT INTO character_chat_sessions (id,owner_user_id,character_id,character_revision,title,revision,mode,"
                "source_session_id,source_turn_id,hypothesis,baseline_json,state_json,created_at,updated_at) "
                "VALUES (:id,:owner,:character,:version,:title,1,:mode,:source,:turn,:hypothesis,:baseline,:state,:now,:now) "
                "ON CONFLICT (id) DO NOTHING",
                params,
                1,
            )
        )
        if creation_digest is not None:
            # A concurrent delete may commit while PostgreSQL waits on the unique ID.
            # Check its erasure receipt in a fresh statement after acquiring the row.
            statements.append((
                "UPDATE character_chat_sessions SET revision=revision WHERE id=:id "
                f"AND NOT EXISTS (SELECT 1 FROM {ERASURE_TABLE} WHERE session_id=:id)",
                {"id": session_id}, 1,
            ))
        statements.extend(create_path(owner, session_id, baseline["history"]))
        self.database.revision_transaction(statements)
        return self.get(owner, session_id)

    @staticmethod
    def cas(session, state):
        return (
            "UPDATE character_chat_sessions SET revision=revision+1,state_json=:state,updated_at=:now "
            "WHERE id=:id AND owner_user_id=:owner AND revision=:revision",
            {
                "id": session["id"],
                "owner": session["owner_user_id"],
                "revision": session["revision"],
                "state": json.dumps(state, ensure_ascii=False),
                "now": timestamp(),
            },
            1,
        )

    def require_latest_turn(self, owner, session_id, turn_id):
        rows = self.database.execute_sql(
            "SELECT t.id,t.session_id,t.position,t.replaces_turn_id,t.message,t.reply,t.input_kind "
            "FROM character_chat_turns t JOIN character_chat_sessions s ON s.id=t.session_id "
            "WHERE s.owner_user_id=:owner AND s.id=:session AND t.active=1 ORDER BY t.position DESC LIMIT 1",
            {"owner": owner, "session": session_id},
        )
        if not rows or rows[0]["id"] != turn_id:
            raise RevisionConflictError()
        return dict(rows[0])

    def previous_reply(self, owner, turn):
        rows = self.database.execute_sql(
            "SELECT t.reply,t.model,t.message,t.input_kind,e.payload_json FROM character_chat_turns t "
            "JOIN character_chat_sessions s ON s.id=t.session_id "
            "LEFT JOIN character_chat_evidence e ON e.turn_id=t.id "
            "WHERE s.owner_user_id=:owner AND t.session_id=:session AND t.id=:id AND t.active=0 AND t.position<:position",
            {"owner": owner, "session": turn["session_id"], "id": turn["replaces_turn_id"], "position": turn["position"]},
        )
        if not rows:
            raise RevisionConflictError()
        return self.decode_turn(rows[0])

    def reply_revision_receipt(self, owner, session_id, edit_key, restore_key):
        rows = self.database.execute_sql(
            "SELECT t.*,e.payload_json,old.replaces_turn_id AS previous_id FROM character_chat_turns t "
            "JOIN character_chat_sessions s ON s.id=t.session_id "
            "JOIN character_chat_turns old ON old.session_id=t.session_id AND old.id=t.replaces_turn_id "
            "LEFT JOIN character_chat_evidence e ON e.turn_id=t.id "
            "WHERE s.owner_user_id=:owner AND t.session_id=:session AND t.request_id IN (:edit,:restore)",
            {"owner": owner, "session": session_id, "edit": edit_key, "restore": restore_key},
        )
        return self.decode_turn(rows[0]) if rows else None

    def prior(self, owner, session_id, request_id):
        self.current_revision(owner, session_id)
        rows = self.database.execute_sql(
            "SELECT t.*,e.payload_json FROM character_chat_turns t LEFT JOIN character_chat_evidence e ON e.turn_id=t.id "
            "WHERE t.session_id=:id AND t.request_id=:request",
            {"id": session_id, "request": request_id},
        )
        return self.decode_turn(rows[0]) if rows else None

    def commit_turn(
        self, session, request_id, message, reply, model, *, state=None, replace_turn_id=None, evidence=None,
        generation_token=None, input_kind="story",
        enqueue_enrichment=False,
        source_corpus_id=None,
    ):
        owner, session_id = session["owner_user_id"], session["id"]
        if not reply.strip():
            raise ValueError("模型回复为空")
        state = copy.deepcopy(session["state"] if state is None else state)
        state.pop("enrichment_failed_stage", None)
        turn_id = uuid.uuid4().hex
        if replace_turn_id:
            excluded = state.get("summary_excluded_turn_ids", ())
            lookup = self.require_latest_turn if "creative" in state and replace_turn_id in excluded else self._active_turn
            previous = lookup(owner, session_id, replace_turn_id)
            replace_position = previous["position"]
            # Regenerating a reply does not grant permission to summarize the same input.
            if replace_turn_id in excluded and same_message(previous["message"], message):
                state["summary_excluded_turn_ids"] = sorted((set(excluded) - {replace_turn_id}) | {turn_id})
                if "creative" in state:
                    enqueue_enrichment = False
        if "creative" in state:
            finish_pending_processing(state, "skipped")
            if enqueue_enrichment:
                state["summary_processing"] = "pending"
        relationship = state["relationship"]
        if relationship.get("source_request_id") == request_id and relationship.get("source_session_id") == session_id:
            relationship["source_turn_id"] = turn_id
        proposal = state.get("relationship_proposal", {})
        if proposal.get("source_request_id") == request_id and proposal.get("source_session_id") == session_id:
            proposal["source_turn_id"] = turn_id
        for memory in state.get("memories", []):
            if (
                isinstance(memory, dict)
                and memory.get("source_request_id") == request_id
                and memory.get("source_session_id") == session_id
            ):
                memory["source_turn_id"] = turn_id
        statements = [self.cas(session, state), *self.revoke_changed_shares(session_id, state)]
        if source_corpus_id:
            if source_corpus_id != session.get('source_corpus_id'):
                raise ValueError('回答资料版本与会话绑定不一致')
            statements.append((
                'UPDATE character_source_corpora SET revoked=revoked WHERE id=:corpus AND owner_user_id=:owner '
                'AND character_id=:character AND character_revision=:revision AND revoked=0',
                {'corpus': source_corpus_id, 'owner': owner, 'character': session['character_id'], 'revision': session['character_revision']}, 1,
            ))
        if generation_token is not None:
            from repositories.character_chat_generation import CharacterChatGenerationRepository

            statements.append(CharacterChatGenerationRepository.completion_statement(
                session_id, request_id, generation_token, turn_id
            ))
        if replace_turn_id:
            statements.extend(self.deactivate_after(session_id, replace_position))
        position = self.database.execute_sql(
            "SELECT COALESCE(MAX(position),0)+1 AS next_position FROM character_chat_turns WHERE session_id=:id",
            {"id": session_id},
        )[0]["next_position"]
        params = {
            "id": turn_id,
            "session": session_id,
            "position": position,
            "request": request_id,
            "message": message,
            "input_kind": input_kind,
            "reply": reply,
            "model": model,
            "revision": session["revision"],
            "replaces": replace_turn_id,
            "state": json.dumps(state, ensure_ascii=False),
            "now": timestamp(),
        }
        statements.append(
            (
                "INSERT INTO character_chat_turns (id,session_id,position,request_id,request_revision,replaces_turn_id,"
                "message,input_kind,reply,model,active,state_after_json,created_at) "
                "VALUES (:id,:session,:position,:request,:revision,:replaces,:message,:input_kind,:reply,:model,1,:state,:now)",
                params,
                1,
            )
        )
        if evidence:
            statements.append(
                (
                    "INSERT INTO character_chat_evidence (turn_id,payload_json) VALUES (:turn,:payload)",
                    {"turn": turn_id, "payload": json.dumps(evidence, ensure_ascii=False)},
                    1,
                )
            )
        if enqueue_enrichment:
            statements.append((
                "INSERT INTO character_chat_enrichment_jobs (turn_id,session_id,expected_revision,status,created_at) "
                "VALUES (:turn,:session,:revision,'pending',:now)",
                {"turn": turn_id, "session": session_id, "revision": session["revision"] + 1, "now": timestamp()}, 1,
            ))
        statements.append((
            "UPDATE character_chat_proactive_policies SET inactivity_turn_id=:turn,"
            "inactivity_due_at=CAST(:now_epoch AS DOUBLE PRECISION)+inactivity_hours*3600 "
            "WHERE session_id=:session AND enabled=1 AND inactivity_hours IS NOT NULL",
            {"turn": turn_id, "now_epoch": datetime.fromisoformat(params["now"]).timestamp(), "session": session_id}, None,
        ))
        self.database.revision_transaction(statements)
        # Another page can replace or retract this turn between commit and receipt.
        receipt = self.prior(owner, session_id, request_id)
        if receipt is None or not receipt["active"]:
            raise RevisionConflictError()
        return receipt

    def _active_turn(self, owner, session_id, turn_id):
        rows = self.database.execute_sql(
            "SELECT t.position,t.message FROM character_chat_turns t JOIN character_chat_sessions s ON s.id=t.session_id "
            "WHERE t.id=:turn AND t.session_id=:session AND t.active=1 AND s.owner_user_id=:owner",
            {"turn": turn_id, "session": session_id, "owner": owner},
        )
        if not rows:
            raise CharacterNotFoundError("消息不存在或已撤回")
        return rows[0]

    @staticmethod
    def deactivate_after(session_id, position):
        params = {"id": session_id, "position": position}
        return (
            _discard_memory_vectors(session_id),
            ("UPDATE character_chat_proactive_jobs SET status='cancelled',topic='',content=NULL "
             "WHERE session_id=:id AND status IN ('pending','failed','sent') AND source_turn_id IN ("
             "SELECT id FROM character_chat_turns WHERE session_id=:id AND position>=:position AND active=1)",
             params, None),
            ("UPDATE character_chat_turns SET active=0 WHERE session_id=:id AND position>=:position AND active=1",
             params, None),
        )

    def _rewind_point(self, session, turn_id):
        session_id = session["id"]
        position = self._active_turn(session["owner_user_id"], session_id, turn_id)["position"]
        # Previous edits can leave gaps. Restore exactly the last surviving checkpoint.
        previous = self.database.execute_sql(
            "SELECT id,state_after_json FROM character_chat_turns "
            "WHERE session_id=:session AND active=1 AND position<:position ORDER BY position DESC LIMIT 1",
            {"session": session_id, "position": position},
        )
        state = json.loads(previous[0]["state_after_json"]) if previous else session["baseline"]["state"]
        # Rewind derived story state, not the author's current settings and locks.
        if "creative" in session["state"]:
            current = session["state"]
            state = {**state, "creative": current["creative"]}
            if "cast_ids" in current:
                state["cast_ids"] = current["cast_ids"]
            else:
                state.pop("cast_ids", None)
            # A late job can summarize older prose while anchored to the discarded turn.
            # Preserve only complete segments still backed by the surviving path.
            if current.get("summaries") != state.get("summaries"):
                history = self.local_story_turns(session["owner_user_id"], session_id, before=position)
                state["summaries"] = valid_summaries(current, [*session["baseline"]["history"], *history])
            finish_pending_processing(state, "skipped")
        return position, previous[0]["id"] if previous else None, state

    def before_turn(self, owner, session_id, turn_id, *, include_history=True, evidence: EvidenceScope = "all"):
        session = self.get(owner, session_id)
        position, previous_id, state = self._rewind_point(session, turn_id)
        # Repeated revisions can have newer exclusions than the preceding checkpoint.
        if turn_id in session["state"].get("summary_excluded_turn_ids", ()):
            state["summary_excluded_turn_ids"] = session["state"]["summary_excluded_turn_ids"]
        earlier = []
        if previous_id and include_history:
            earlier = self._active_turns(owner, session_id, include_states=False, through_turn=previous_id,
                                         evidence=evidence)
        if self.current_revision(owner, session_id) != session["revision"]:
            raise RevisionConflictError()
        return session, earlier, state, position

    def retract(self, owner, session_id, turn_id, revision):
        session = self._read_session(owner, session_id)
        if session["revision"] != revision:
            raise RevisionConflictError()
        position, previous_id, state = self._rewind_point(session, turn_id)
        statements = [
            self.cas(session, state),
            *self.deactivate_after(session_id, position),
            ("UPDATE character_chat_proactive_policies SET inactivity_due_at=NULL,inactivity_turn_id=NULL "
             "WHERE session_id=:session AND inactivity_due_at IS NOT NULL", {"session": session_id}, None),
            *self.revoke_changed_shares(session_id, state),
        ]
        if "creative" in state:
            statements.append(self._checkpoint(session, previous_id, state))
        self.database.revision_transaction(statements)
        return self.get(owner, session_id)

    def update_creative(self, owner, session_id, revision, creative):
        session, latest_id = self.session_with_latest_turn_id(owner, session_id, revision)
        current = session["state"].get("creative")
        if session["mode"] != "branch" or current is None:
            raise ValueError("只能修改创作分支的设定")
        settings = {item["id"]: item for item in creative["settings"]}
        for item in current["settings"]:
            if item["locked"] and settings.get(item["id"]) not in (item, {**item, "locked": False}):
                raise ValueError("请先单独解锁设定，再修改或删除")
        state = _with_creative(session["state"], creative)
        return self._save_at_latest_turn(session, latest_id, state)

    def update_relationship(self, owner, session_id, revision, stage, summary, dimensions=None):
        """Anchor an explicit relationship adjustment at the current conversation point."""
        if stage not in {"stranger", "acquaintance", "familiar", "close"} or len(summary) > 2000:
            raise ValueError("关系阶段或摘要无效")
        session, latest_id = self.session_with_latest_turn_id(owner, session_id, revision)
        state = copy.deepcopy(session["state"])
        choices = state["relationship"].get("dimensions", {})
        if dimensions is not None:
            choices = dimensions.apply_to(choices)
        state["relationship"] = {
            "stage": stage,
            "summary": summary.strip(),
            "origin": "user",
            "source_turn_id": latest_id,
            **({"dimensions": choices} if choices else {}),
        }
        if session["mode"] == "branch":
            # Consecutive saves can restore the old value before the next turn.
            before = session["state"]["relationship"]
            edited = set(state.get("branch_relationship_edits", ()))
            edited.update(key for key in ("stage", "summary") if before.get(key) != state["relationship"][key])
            if edited:
                state["branch_relationship_edits"] = sorted(edited)
        state.pop("relationship_proposal", None)
        return self._save_at_latest_turn(session, latest_id, state)

    def resolve_relationship_proposal(self, owner, session_id, revision, proposal_id, accept):
        session, latest_id = self.session_with_latest_turn_id(owner, session_id, revision)
        state = copy.deepcopy(session["state"])
        proposal = state.pop("relationship_proposal", None)
        if not proposal or proposal["id"] != proposal_id:
            raise RevisionConflictError()
        if accept:
            proposal.pop("id")
            state["relationship"] = {**proposal, "origin": "user"}
        return self._save_at_latest_turn(session, latest_id, state)

    def _save_at_latest_turn(self, session, latest_id, state):
        owner, session_id = session["owner_user_id"], session["id"]
        # A manual edit advances the revision, fencing out the previous job.
        finish_pending_processing(state, "skipped")
        statements = [self.cas(session, state)]
        if state["memories"] != session["state"]["memories"]:
            statements.extend(self.revoke_changed_shares(session_id, state))
        statements.append(self._checkpoint(session, latest_id, state))
        self.database.revision_transaction(statements)
        return self.get(owner, session_id)

    @staticmethod
    def _checkpoint(session, latest_id, state):
        if latest_id is not None:
            return (
                "UPDATE character_chat_turns SET state_after_json=:state WHERE id=:id AND session_id=:session AND active=1",
                {"id": latest_id, "session": session["id"], "state": json.dumps(state, ensure_ascii=False)},
                1,
            )
        baseline = {**session["baseline"], "state": state}
        return (
            "UPDATE character_chat_sessions SET baseline_json=:baseline WHERE id=:id",
            {"id": session["id"], "baseline": stored_baseline(baseline)},
            1,
        )

    def manage_memory(self, owner, session_id, revision, *, content=None, memory_id=None, replace_ids=()):
        """User corrections apply to every snapshot in this session, never other branches.

        New manual facts are anchored to the latest active turn (or the baseline).
        Rewinding past that turn removes them. Corrections/deletions rewrite older
        snapshots too, so rewinding cannot resurrect the superseded fact.
        """
        session, latest_id = self.session_with_latest_turn_id(owner, session_id, revision)
        if content is not None:
            content = content.strip()
            if not content or len(content) > 2000:
                raise ValueError("记忆内容需要为 1 至 2000 个字符")
        memories = session["state"].get("memories", [])
        current = None
        if memory_id is not None:
            current = next((item for item in memories if item.get("id") == memory_id), None)
            if current is None:
                raise CharacterNotFoundError("记忆不存在")
        replacements = None
        manual = current is None or current.get("status") != "pending" or current.get("content") != content
        if content is not None:
            replacements = habit_replacements({**(current or {}), "content": content}, memories, manual=manual)
        if replacements and not replace_ids:
            raise HabitReplacementRequired(replacements)
        if set(replace_ids) != set(replacements or ()):
            raise ValueError("待替换的习惯与确认范围不一致，请刷新会话，核对后再确认")
        now = timestamp()
        if memory_id is None:
            if content is None:
                raise ValueError("新增记忆需要提供内容")
            memory = {
                "id": uuid.uuid4().hex,
                "content": content,
                "status": "confirmed",
                "origin": "user",
                "source_session_id": session_id,
                "source_turn_id": latest_id,
                "created_at": now,
                "updated_at": now,
            }
            if not replace_ids:
                state = {**session["state"], "memories": [*memories, memory]}
                return self._save_at_latest_turn(session, latest_id, state)

        # A corrected/deleted fact must not survive in generated summaries, including on rewind.
        excluded_summary_sources = set(session["state"].get("summary_excluded_turn_ids", []))
        excluded_summary_sources.update(
            source["turn_id"] for segment in session["state"].get("summaries", [])
            for source in segment.get("sources", [])
        )
        for item in memories:
            if (item is current or (manual and item.get("id") in replace_ids)) and item.get("source_turn_id"):
                excluded_summary_sources.add(item["source_turn_id"])

        def changed(state):
            result = copy.deepcopy(state)
            result.pop("summaries", None)
            result["summary_excluded_turn_ids"] = sorted(excluded_summary_sources)
            target = next((item for item in result.get("memories", []) if item.get("id") == memory_id), None)
            confirming = target and target.get("status") == "pending" and content is not None
            confirmed_key = target.get("memory_key") if confirming and replacements is None else None
            items = []
            for item in result.get("memories", []):
                if (manual or confirming) and item.get("id") in replace_ids:
                    continue
                if confirmed_key and item.get("memory_key") == confirmed_key and item.get("id") != memory_id:
                    continue
                if memory_id is None or item.get("id") != memory_id:
                    items.append(item)
                elif content is not None:
                    items.append({**item, "content": content, "status": "confirmed", "origin": "user", "updated_at": now})
            result["memories"] = items
            return result

        current_state = changed(session["state"])
        if memory_id is None:
            current_state["memories"].append(memory)
        finish_pending_processing(current_state, "skipped")
        statements = [
            self.cas(session, current_state),
            _discard_memory_vectors(session_id),
            *self.revoke_changed_shares(session_id, current_state),
        ]
        baseline = copy.deepcopy(session["baseline"])
        # Keep the original evidence source and the session that supplied the corrected wording.
        if (current is not None and content is not None and content != current["content"]
                and current.get("source_session_id") != session_id):
            ancestry = baseline.setdefault("shared_memory_lineage", {}).setdefault(memory_id, [])
            if session_id not in ancestry:
                ancestry.append(session_id)
        baseline["state"] = current_state if latest_id is None else changed(baseline["state"])
        for inherited in baseline["history"]:
            if "state_after" in inherited:
                inherited["state_after"] = changed(inherited["state_after"])
        statements.append(
            (
                "UPDATE character_chat_sessions SET baseline_json=:baseline WHERE id=:id",
                {"id": session_id, "baseline": stored_baseline(baseline)},
                1,
            )
        )
        # Include inactive turns: superseded snapshots must not retain corrected facts.
        snapshots = self.database.execute_sql(
            "SELECT id,state_after_json FROM character_chat_turns WHERE session_id=:id", {"id": session_id}
        )
        for row in snapshots:
            state = current_state if row["id"] == latest_id else changed(json.loads(row["state_after_json"]))
            statements.append(
                (
                    "UPDATE character_chat_turns SET state_after_json=:state WHERE id=:id AND session_id=:session",
                    {"id": row["id"], "session": session_id, "state": json.dumps(state, ensure_ascii=False)},
                    1,
                )
            )
        self.database.revision_transaction(statements)
        return self.get(owner, session_id)

    def shared_memories(self, owner, limit=100, offset=0):
        rows = self.database.execute_sql(
            "SELECT * FROM character_shared_memories WHERE owner_user_id=:owner ORDER BY created_at DESC,id LIMIT :limit OFFSET :offset",
            {"owner": owner, "limit": limit, "offset": offset},
        )
        return [
            {"id": row["id"], "source_session_id": row["source_session_id"], "memory": json.loads(row["memory_json"])}
            for row in rows
        ]

    def share_memory(self, owner, session_id, memory_id, revision):
        session = self.get(owner, session_id)
        if session["revision"] != revision:
            raise RevisionConflictError()
        if session["mode"] == "branch":
            raise ValueError("假想分支记忆不能作为普通会话的共享记忆")
        memory = next((item for item in session["state"]["memories"] if item.get("id") == memory_id), None)
        if memory is None:
            raise CharacterNotFoundError("记忆不存在")
        if memory["status"] != "confirmed":
            raise ValueError("请先确认记忆，再选择共享")

        from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository

        # Sharing increments the revision and would invalidate the worker or its retry.
        jobs = CharacterChatEnrichmentRepository(self.database)
        if jobs.is_pending(session):
            raise ValueError("后台正在整理，请稍后再共享记忆")
        if jobs.retryable(session):
            raise ValueError("后台整理失败，请先重试整理再共享记忆")
        params = {
            "id": uuid.uuid4().hex,
            "owner": owner,
            "session": session_id,
            "memory": memory_id,
            "payload": json.dumps(memory, ensure_ascii=False),
            "now": timestamp(),
        }
        self.database.revision_transaction(
            [
                self.cas(session, session["state"]),
                (
                    "DELETE FROM character_shared_memories WHERE source_session_id=:session AND source_memory_id=:memory",
                    params,
                    None,
                ),
                (
                    "INSERT INTO character_shared_memories (id,owner_user_id,source_session_id,source_memory_id,memory_json,created_at) "
                    "VALUES (:id,:owner,:session,:memory,:payload,:now)",
                    params,
                    1,
                ),
            ]
        )
        return self.get(owner, session_id)

    def unshare_memory(self, owner, shared_id):
        self.database.revision_transaction(
            [
                (
                    "DELETE FROM character_shared_memories WHERE id=:id AND owner_user_id=:owner",
                    {"id": shared_id, "owner": owner},
                    1,
                )
            ]
        )

    def revoke_changed_shares(self, session_id, state):
        current = {item.get("id"): item for item in state["memories"] if isinstance(item, dict)}
        rows = self.database.execute_sql(
            "SELECT id,source_memory_id,memory_json FROM character_shared_memories WHERE source_session_id=:id",
            {"id": session_id},
        )
        return [
            (
                "DELETE FROM character_shared_memories WHERE id=:id",
                {"id": row["id"]},
                None,
            )
            for row in rows
            if current.get(row["source_memory_id"]) != json.loads(row["memory_json"])
        ]
