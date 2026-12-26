"""Display snapshots come from admitted sources, never model-authored source labels."""

import re
from dataclasses import dataclass, field

from inference.citation_recovery import disclaims_requested_detail


@dataclass(frozen=True)
class CharacterChatCompletion:
    reply: str
    model: str
    evidence: dict = field(default_factory=dict)


_LINE_LOOKUP = re.compile(
    r"(?:请问[，,]?\s*)?那?(?:(?:原文|原作)[里中]?的?)?\s*([上下])一?句(?:话)?"
    r"(?:呢|是什么|是啥|怎么说的)?[？?。]?"
)


def followup_directions(question):
    lookup = _LINE_LOOKUP.fullmatch(question.strip())
    if lookup:
        return [lookup[1]]
    return re.findall(
        r"(?:^|[，,、和与及的那这他她它]|刚才|当时|接着|随后|后来|然后|这句(?:话)?)\s*([上下])一?句", question,
    )


def followup_passage_id(question, history):
    """Only a single citation in the immediately preceding visible turn can anchor a follow-up."""
    question = question.strip()
    if not history or not (
        re.match(r"^(?:[那这他她它]|刚才|当时|紧?接着|随后|后来|然后|[上下]一?句)", question)
        or _LINE_LOOKUP.fullmatch(question)
    ):
        return None
    sources = (history[-1].get("evidence") or {}).get("sources", [])
    return sources[0].get("id") if len(sources) == 1 else None


def _only_expresses_uncertainty(question, reply):
    """Match standalone abstentions, including ones that repeat the question's topic."""
    if re.fullmatch(r"(?:我(?:也|可)?)?(?:不确定|说不准|不知道|不清楚|无法确认|不能确定)[。.!！]?", reply.strip()):
        return True
    answer = re.fullmatch(
        r"(?P<topic>[\w· ]+)[，,]\s*(?:(?:原作|原文|资料)没(?:有)?(?:交代|说明|提到)[，,]\s*)?"
        r"我(?:也|可)?(?:说不准|不知道|不清楚|无法确认|不能确定)[。.!！]?",
        reply.strip(),
    )
    if not answer:
        return False
    detail = re.search(r"是(?:什么|哪种|哪一种)(?P<field>[\w·]+)[？?]?$", question.strip())
    if not detail:
        return False
    topic = answer['topic'].replace('的', '')
    subject = question[:detail.start()].replace('的', '')
    for ending in (detail.group().rstrip('？?'), detail['field']):
        if topic.endswith(ending):
            echoed_subject = topic.removesuffix(ending)
            return bool(echoed_subject) and subject.endswith(echoed_subject)
    return False


def evidence_snapshot(result, *, question=""):
    retrieval = result.plan.retrieval
    documents = {}
    for item in retrieval.documents:
        identity = str(item.get("id") or item.get("chunk_id") or "")
        if not identity or identity in documents:
            raise ValueError("Retrieved source snapshot has missing or duplicate identity")
        documents[identity] = item
    sources = {}
    for citation in result.response_citations:
        identity = str(citation.get("source_id") or citation.get("id") or "")
        if not identity:
            raise ValueError("Answer-used citation has no source identity")
        if identity not in documents:
            raise ValueError("Answer-used citation has no retrieved source snapshot")
        # A reviewed excerpt can disappear when a private branch proposal is removed.
        answer = citation.get("answer_excerpt")
        if answer and answer not in result.reply:
            continue
        document = documents[identity]
        text = str(document.get("content") or document.get("text") or "")
        if question and disclaims_requested_detail(question, result.reply, (text,)):
            continue
        if question and _only_expresses_uncertainty(question, result.reply):
            # The same words can be an actual line of dialogue. Check the cited
            # document itself, so another retrieved document cannot vouch for it.
            utterance = result.reply.strip().rstrip("。.!！")
            if not re.search(r"(?<!\w)" + re.escape(utterance) + r"(?!\w)", text):
                continue
        source = sources.setdefault(identity, {
            "id": identity,
            "title": str(document.get("title") or document.get("original_title") or identity),
            "excerpt": text[:12000],
            "truncated": len(text) > 12000,
            "line_start": citation.get("line_start"),
            "line_end": citation.get("line_end"),
        })
        quote = citation.get("evidence_quote")
        if answer and quote and quote in text:
            # Keep the original pair readable by older clients and one anchor per passage.
            if "answer_excerpt" in source:
                source.setdefault("additional_claims", []).append({"answer_excerpt": answer, "evidence_quote": quote})
            else:
                source.update(answer_excerpt=answer, evidence_quote=quote)
    snapshot = {
        "sources": list(sources.values()),
        "retrieval_status": retrieval.status,
        "response_mode": result.response_mode,
        "reason": retrieval.reason,
    }
    if result.citation_repair_status in {"review_deadline", "review_exceeds_budget", "review_unavailable"}:
        snapshot["citation_review_unavailable"] = True
    return snapshot
