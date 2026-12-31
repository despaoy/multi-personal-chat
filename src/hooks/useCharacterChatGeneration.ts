import { useCallback, useEffect, useRef, useState } from 'react';
import { api, ApiRequestError } from '@/lib/api';
import type { CreativeInputKind, SendCharacterChatMessage } from '@/lib/api-contracts';
import { createClientId } from '@/lib/client-id';

export type CharacterChatSnapshot = Awaited<ReturnType<typeof api.getCharacterChat>>;

export function editorText(text: string) {
  return text.replace(/\r\n?/g, '\n');
}

type PendingMessage = { sessionId: string; body: SendCharacterChatMessage; regenerate?: boolean };
type Composer = { draft: string; inputKind: CreativeInputKind; origin?: 'local' | 'submitted' | 'server' };
type Recovery = PendingMessage & { deadline: number; error: string; previousAttempt?: number; saved: boolean };
const STATUS_READ_TIMEOUT_MS = 10_000;

const generationErrors: Record<string, string> = {
  completion_length: '回复达到模型长度上限，未保存为正式消息。建议请角色简短回答。',
  local_model_required: '此会话仅允许本地模型，请先配置本地模型服务。',
  local_search_required: '此会话仅允许本地原作资料检索，请先配置本地检索服务。',
  story_selection_failed: '核对历史剧情时失败，请稍后重试。',
  scene_recall_failed: '从历史对话核对当前剧情地点时失败。',
  source_index_pending: '上次发送时，原作资料索引尚未就绪。',
  source_index_failed: '上次发送时，原作资料索引处理失败。',
  source_search_unconfigured: '原作资料检索地址未配置，请联系管理员设置 CHARACTER_SEARCH_URL。',
  source_search_failed: '原作资料检索失败。',
  source_rerank_failed: '原作资料重排失败。',
  source_rerank_busy: '原作资料重排服务繁忙。',
  source_rerank_timeout: '原作资料重排超时。',
};

export function generationFailure(code?: string | null) {
  return code && generationErrors[code];
}

function generationPending(snapshot?: CharacterChatSnapshot) {
  return snapshot?.generation_queued || snapshot?.generation?.status === 'running';
}

function stoppedAttempt(snapshot: CharacterChatSnapshot, body: SendCharacterChatMessage, previousAttempt?: number) {
  const { generation } = snapshot;
  return !generationPending(snapshot) && generation?.request_id === body.request_id && generation.attempt !== previousAttempt
    ? generation : undefined;
}

function includesTurn(snapshot: CharacterChatSnapshot, requestId: string) {
  return snapshot.turns.some(turn => turn.request_id === requestId);
}

function sessionUnavailable(error: unknown) {
  return error instanceof ApiRequestError && [401, 403, 404].includes(error.status);
}

export function useCharacterChatGeneration(
  snapshot: CharacterChatSnapshot | undefined,
  { paused, onPoll, onPollError, onMissing, onReplaced }: {
    paused: boolean;
    onPoll: (snapshot: CharacterChatSnapshot, recoveredError?: string) => void;
    onPollError: (message: string) => void;
    onMissing: (sessionId: string) => void;
    onReplaced: (sessionId: string) => void;
  },
) {
  const [{ draft, inputKind }, setInput] = useState<Composer>({ draft: '', inputKind: 'story' });
  const [editing, setEditing] = useState<string>();
  const [streamRequest, setStreamRequest] = useState<{ sessionId: string; requestId: string } | null>(null);
  const pending = useRef<PendingMessage | null>(null);
  const setDraft = (draft: string) => {
    const submitted = draft === pending.current?.body.message;
    setInput(current => ({ ...current, draft, origin: editing || (current.origin === 'server' && current.draft)
      ? 'server' : submitted ? 'submitted' : 'local' }));
  };
  const setInputKind = (inputKind: CreativeInputKind) => setInput(current => ({ ...current, inputKind }));
  const [recovery, setRecovery] = useState<Recovery | null>(null);
  // The server committed a newer version. Draft changes and polling timeouts cannot undo that.
  const [invalidated, setInvalidated] = useState<{ id: string; revision: number; reason: string }>();
  const staleSnapshot = invalidated && snapshot?.session.id === invalidated.id
    && snapshot.session.revision === invalidated.revision ? invalidated.reason : undefined;
  const invalidateSnapshot = useCallback((reason = '回复已保存') => {
    if (snapshot) setInvalidated({ id: snapshot.session.id, revision: snapshot.session.revision, reason });
  }, [snapshot]);
  const sessionId = snapshot?.session.id;
  const generation = snapshot?.generation;
  const pendingGeneration = generationPending(snapshot);
  const enrichmentPending = snapshot?.enrichment_pending;
  const previous = snapshot?.turns?.length ? snapshot.turns : undefined;

  const creative = snapshot?.session.state?.creative;
  const latest = creative ? snapshot.turns.at(-1) : undefined;
  const ending = latest?.input_kind === 'discussion' || latest?.input_kind === 'source' ? undefined : latest;
  const sourceUnavailable = creative?.sources === 'off' || !snapshot?.session.source_corpus_id;
  const editMissing = !!editing && (creative ? latest?.id !== editing : !snapshot?.turns.some(turn => turn.id === editing));
  const unchangedQuestion = !!editing && !!latest && !ending && editorText(draft).trim() === editorText(latest.message).trim();
  const canSend = !!sessionId && !staleSnapshot && !!draft.trim() && !editMissing && !unchangedQuestion && !(inputKind === 'source' && sourceUnavailable)
    && !pendingGeneration && (!enrichmentPending || !!creative || !!editing);

  const resetDraft = useCallback((message = '', turnId?: string, inputKind: CreativeInputKind = 'story') => {
    setRecovery(null);
    pending.current = null;
    setInput({ draft: message, inputKind, origin: message ? 'server' : undefined });
    setEditing(turnId);
  }, []);

  // A missing session can leave a locally typed next message, never an editable server turn.
  const detachDraft = useCallback(() => {
    setRecovery(null);
    pending.current = null;
    setInput(current => current.origin === 'local' ? current : { draft: '', inputKind: 'story' });
    setEditing(undefined);
  }, []);

  function restoreDraft(sessionId: string, body: SendCharacterChatMessage) {
    resetDraft(body.message, body.replace_turn_id || undefined, body.input_kind);
    pending.current = { sessionId, body };
  }

  const confirmSave = useCallback((waiting: PendingMessage) => {
    pending.current = null;
    setRecovery(null);
    const { body } = waiting;
    if (!waiting.regenerate) setInput(current =>
      current.draft === body.message && current.inputKind === (body.input_kind ?? 'story')
        ? { draft: '', inputKind: 'story' } : current);
    setEditing(undefined);
    if (body.replace_turn_id) onReplaced(waiting.sessionId);
  }, [onReplaced]);

  const reconcileDraft = useCallback((response: CharacterChatSnapshot) => {
    const waiting = pending.current;
    if (!waiting || waiting.sessionId !== response.session.id) return;
    const { body } = waiting;
    if (includesTurn(response, body.request_id)) return confirmSave(waiting);
    if (body.revision === response.session.revision) return;
    pending.current = null;
    setRecovery(null);
  }, [confirmSave]);

  async function send({
    reload,
    refreshSessions,
    regenerate = false,
  }: {
    reload: (sessionId: string, options: { signal: AbortSignal; previous?: CharacterChatSnapshot['turns'] }) => Promise<CharacterChatSnapshot>;
    refreshSessions: () => Promise<void>;
    regenerate?: boolean;
  }) {
    const session = snapshot?.session;
    const last = regenerate ? ending : undefined;
    if (!session || staleSnapshot || (regenerate ? !last || editing || generating : !canSend)) return;
    const message = last?.message ?? draft;
    const target = last?.id ?? editing;
    const kind = last ? last.input_kind ?? 'story' : inputKind;
    const reloadSession = () => reload(session.id, { signal: AbortSignal.timeout(STATUS_READ_TIMEOUT_MS), previous });
    const existing = pending.current;
    const body = existing?.sessionId === session.id
      && existing.body.revision === session.revision
      && existing.body.message === message
      && (existing.body.input_kind ?? 'story') === kind
      && (existing.body.replace_turn_id || undefined) === target
      ? existing.body
      : {
        revision: session.revision,
        request_id: createClientId(),
        message,
        ...(kind !== 'story' ? { input_kind: kind } : {}),
        ...(target ? { replace_turn_id: target } : {}),
      };
    const previousAttempt = generation?.request_id === body.request_id ? generation.attempt : undefined;
    const submission = { sessionId: session.id, body, regenerate };
    pending.current = submission;
    if (!regenerate) setInput(current => ({ ...current, origin: 'submitted' }));
    setRecovery(null);
    setStreamRequest({ sessionId: session.id, requestId: body.request_id });
    let saved = false;
    try {
      await api.sendCharacterChat(session.id, body);
      // A successful POST returns a committed turn, even if the next read fails.
      saved = true;
      if (pending.current === submission) confirmSave(submission);
      await reloadSession();
    } catch (error) {
      if (saved) {
        invalidateSnapshot();
        if (sessionUnavailable(error)) throw error;
      }
      let response: CharacterChatSnapshot | undefined;
      try {
        response = await reloadSession();
      } catch (readError) {
        if (sessionUnavailable(readError)) throw readError;
      }
      if (response && (saved || includesTurn(response, body.request_id))) {
        reconcileDraft(response);
        return;
      }
      if (response) {
        if (generationFailure(stoppedAttempt(response, body, previousAttempt)?.error_code)) return;
        reconcileDraft(response);
      }
      if (!saved && (pending.current?.body !== body || (error instanceof ApiRequestError && error.status < 500))) throw error;
      const failure = saved ? new Error('回复已保存，暂时无法读取会话。请刷新会话，无需重发。', { cause: error })
        : error instanceof TypeError ? new Error('发送连接中断，暂时无法确认是否保存。请刷新会话核对结果。', { cause: error })
        : error;
      setRecovery({
        sessionId: session.id, body, deadline: Date.now() + 60_000, previousAttempt, saved,
        error: failure instanceof Error ? failure.message : String(failure),
      });
      throw failure;
    } finally {
      setStreamRequest(null);
    }
    try {
      await refreshSessions();
    } catch (cause) {
      throw new Error('回复已保存，会话列表刷新失败。请稍后点击“刷新会话”，无需重发。', { cause });
    }
  }

  const watchedRequest = streamRequest && streamRequest.sessionId === sessionId
    ? streamRequest.requestId
    : generation?.status === 'running' ? generation.request_id : undefined;

  const recovering = recovery && recovery.sessionId === sessionId && (!recovery.saved || staleSnapshot) ? recovery : null;
  const generating = pendingGeneration || !!recovering;
  const polling = !!sessionId && (generating || !!enrichmentPending) && !paused;
  const waitingRevision = enrichmentPending && !generating
    ? snapshot.session.revision : undefined;
  useEffect(() => {
    if (!polling) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(STATUS_READ_TIMEOUT_MS)]);
        const response = await api.getCharacterChat(sessionId, signal, waitingRevision, previous);
        if (controller.signal.aborted) return;
        const saved = recovering && includesTurn(response, recovering.body.request_id);
        const stopped = recovering ? stoppedAttempt(response, recovering.body, recovering.previousAttempt) : undefined;
        onPoll(response, saved || generationFailure(stopped?.error_code) ? recovering?.error : undefined);
        reconcileDraft(response);
        if (recovering && (saved || response.session.revision !== recovering.body.revision || stopped)) {
          setRecovery(null);
          return;
        }
        if (!recovering && !generationPending(response) && !response.enrichment_pending) return;
        if (waitingRevision !== undefined && response.enrichment_pending) {
          timer = setTimeout(poll, 500);
          return;
        }
      } catch (error) {
        if (controller.signal.aborted) return;
        if (error instanceof ApiRequestError && error.status === 404) {
          detachDraft();
          onMissing(sessionId);
          return;
        }
        const denied = sessionUnavailable(error);
        const message = denied
          ? '无法读取会话，请检查登录状态和访问权限。'
          : (recovering?.saved ? '回复已保存，暂时无法读取会话。'
            : waitingRevision === undefined ? '暂时无法确认回复状态，请勿重复发送。' : '回复已保存，暂时无法获取整理进度。')
            + '正在自动重试查询，也可以点击“刷新会话”。';
        onPollError(message);
        if (denied) {
          setRecovery(null);
          return;
        }
      }
      if (recovering && Date.now() >= recovering.deadline) {
        setRecovery(null);
        return;
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, 3000);
    };
    timer = setTimeout(poll, waitingRevision === undefined ? 1500 : 500);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [sessionId, polling, onPoll, onPollError, onMissing, detachDraft, reconcileDraft, recovering, waitingRevision, previous]);

  return { draft, setDraft, inputKind, setInputKind, ending, sourceUnavailable, unchangedQuestion, staleSnapshot, invalidateSnapshot,
    editing, editMissing, resetDraft, detachDraft, restoreDraft, reconcileDraft, watchedRequest, canSend, send, generating, polling, recoveryError: recovering?.error };
}
