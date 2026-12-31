"""Revise the active creative ending without reopening old state or running a model."""

from hashlib import sha512

from db.errors import RevisionConflictError
from repositories.character_sources import CharacterSourceRepository
from repositories.narrative import narrative_prose


class ReplyUnavailable(ValueError):
    """A previous reply exists but cannot be reused as this ending."""


def _previous(repo, session, current):
    previous = repo.previous_reply(session["owner_user_id"], current)
    if previous["message"] != current["message"] or previous["input_kind"] != current["input_kind"]:
        raise ReplyUnavailable("上一版使用了不同的输入，不能只恢复回复")
    if narrative_prose(previous["reply"]) != previous["reply"]:
        raise ReplyUnavailable("上一版包含内部提议数据，无法恢复")
    evidence = previous["evidence"]
    if evidence.get("retrieval_status") != "ok" and not evidence.get("sources"):
        return previous, None
    corpus = session["source_corpus_id"]
    if not corpus or not CharacterSourceRepository(repo.database).has_edition(
        session["owner_user_id"], session["character_id"], session["character_revision"], corpus,
    ):
        raise ReplyUnavailable("上一版使用的原作资料已失效，无法恢复")
    # commit_turn checks the binding and revocation again inside the write.
    return previous, corpus


def can_restore_reply(repo, session, current):
    if not current["replaces_turn_id"] or current["input_kind"] not in {"story", "author"}:
        return False
    try:
        _previous(repo, session, current)
    except (RevisionConflictError, ReplyUnavailable):
        return False
    return True


def _editor_text(reply):
    """Match textarea line endings only for the no-change check."""
    return reply.replace("\r\n", "\n").replace("\r", "\n")


def revise_reply(repo, owner, session_id, turn_id, *, revision, request_id, reply=None, restore_turn_id=None):
    if (reply is None) == (restore_turn_id is None):
        raise ValueError("请选择编辑回复或恢复上一版")
    if reply is not None and (not reply.strip() or len(reply) > 32000 or narrative_prose(reply) != reply):
        raise ValueError("回复需为 1 至 32000 字的正文，不能包含内部提议数据")

    # Public generation IDs are at most 128 characters. These private receipt
    # keys are longer, even for short client IDs, and share the same TEXT column.
    digest = sha512(request_id.encode()).hexdigest()
    edit_key, restore_key = "edit:" + digest, "restore:" + digest
    key = edit_key if reply is not None else restore_key
    session = repo.current_checkpoint(owner, session_id)
    if session["mode"] != "branch" or "creative" not in session["state"]:
        raise ValueError("只能修改创作分支的最后一轮回复")
    if prior := repo.reply_revision_receipt(owner, session_id, edit_key, restore_key):
        previous_id = prior.pop("previous_id")
        if (
            not prior["active"]
            or prior["request_id"] != key
            or prior["request_revision"] != revision
            or prior["replaces_turn_id"] != turn_id
            or (reply is not None and reply != prior["reply"])
            or (restore_turn_id is not None and restore_turn_id != previous_id)
        ):
            raise RevisionConflictError()
        return prior
    if session["revision"] != revision:
        raise RevisionConflictError()
    current = repo.require_latest_turn(owner, session_id, turn_id)
    if current["input_kind"] not in {"story", "author"}:
        raise ValueError("只能修改剧情输入或作者指令对应的回复")
    if reply is not None and _editor_text(reply) == _editor_text(current["reply"]):
        raise ValueError("回复内容未变化，无需保存")
    session, _, state, _ = repo.before_turn(owner, session_id, turn_id, include_history=False)
    if session["revision"] != revision:
        raise RevisionConflictError()
    evidence, model, corpus = {}, "author", None
    if restore_turn_id is not None:
        if current["replaces_turn_id"] != restore_turn_id:
            raise RevisionConflictError()
        old, corpus = _previous(repo, session, current)
        reply, model, evidence = old["reply"], old["model"], old["evidence"]
    return repo.commit_turn(
        session, key, current["message"], reply, model, state=state, replace_turn_id=turn_id,
        input_kind=current["input_kind"], evidence=evidence, source_corpus_id=corpus,
    )
