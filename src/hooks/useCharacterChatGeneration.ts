import { useCallback, useEffect, useRef, useState } from 'react';
import { api, ApiRequestError } from '@/lib/api';
import type { SendCharacterChatMessage } from '@/lib/api-contracts';
import { createClientId } from '@/lib/client-id';

export type CharacterChatSnapshot = Awaited<ReturnType<typeof api.getCharacterChat>>;

type PendingMessage = { sessionId: string; body: SendCharacterChatMessage };
type Recovery = PendingMessage & { deadline: number; error: string; previousAttempt?: number; saved: boolean };
const STATUS_READ_TIMEOUT_MS = 10_000;

const generationErrors: Record<string, string> = {
  completion_length: '回复达到模型长度上限，未保存为正式消息。建议请角色简短回答。',
  local_model_required: '此会话仅允许本地模型，请先配置本地模型服务。',
  local_search_required: '此会话仅允许本地原作资料检索，请先配置本地检索服务。',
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

function stoppedAttempt({ generation }: CharacterChatSnapshot, body: SendCharacterChatMessage, previousAttempt?: number) {
  return generation?.request_id === body.request_id && generation.status !== 'running' && generation.attempt !== previousAttempt
    ? generation : undefined;
}

function includesTurn(snapshot: CharacterChatSnapshot, requestId: string) {
  return snapshot.turns.some(turn => turn.request_id === requestId);
}

function sessionUnavailable(error: unknown) {
  return error instanceof ApiRequestError && [401, 403, 404].includes(error.status);
}

async function refreshAfterSave(refresh: () => Promise<void>, list: '会话' | '共享') {
  try {
    await refresh();
  } catch (cause) {
    const action = list === '会话' ? '刷新会话' : '刷新共享列表';
    throw new Error(`回复已保存，${list}列表刷新失败。请稍后点击“${action}”，无需重发。`, { cause });
  }
}

export function useCharacterChatGeneration(
  snapshot: CharacterChatSnapshot | undefined,
  { paused, onPoll, onPollError, onMissing }: {
    paused: boolean;
    onPoll: (snapshot: CharacterChatSnapshot, recoveredError?: string) => void;
    onPollError: (message: string) => void;
    onMissing: (sessionId: string) => void;
  },
) {
  const [draft, setDraft] = useState('');
  const [editing, setEditing] = useState<string>();
  const [streamRequest, setStreamRequest] = useState<{ sessionId: string; requestId: string } | null>(null);
  const pending = useRef<PendingMessage | null>(null);
  const [recovery, setRecovery] = useState<Recovery | null>(null);
  const sessionId = snapshot?.session.id;
  const generation = snapshot?.generation;
  const generationStatus = generation?.status;
  const enrichmentPending = snapshot?.enrichment_pending;
  const previous = snapshot?.turns?.length ? snapshot.turns : undefined;

  const editMissing = !!editing && !snapshot?.turns.some(turn => turn.id === editing);
  const canSend = !!draft.trim() && !editMissing && generationStatus !== 'running' && (!enrichmentPending || !!editing);

  const resetDraft = useCallback((message = '', turnId?: string) => {
    setRecovery(null);
    pending.current = null;
    setDraft(message);
    setEditing(turnId);
  }, []);

  function restoreDraft(sessionId: string, body: SendCharacterChatMessage) {
    resetDraft(body.message, body.replace_turn_id || undefined);
    pending.current = { sessionId, body };
  }

  const reconcileDraft = useCallback((response: CharacterChatSnapshot) => {
    const waiting = pending.current;
    if (!waiting || waiting.sessionId !== response.session.id) return;
    const { body } = waiting;
    if (includesTurn(response, body.request_id)) {
      setDraft(current => current === body.message ? '' : current);
      setEditing(undefined);
    } else if (body.revision === response.session.revision) {
      return;
    }
    pending.current = null;
    setRecovery(null);
  }, []);

  async function send({
    reload,
    refreshSessions,
    refreshShared,
  }: {
    reload: (sessionId: string, options: { signal: AbortSignal; previous?: CharacterChatSnapshot['turns'] }) => Promise<CharacterChatSnapshot>;
    refreshSessions: () => Promise<void>;
    refreshShared: () => Promise<void>;
  }) {
    const session = snapshot?.session;
    if (!session || !canSend) return;
    const reloadSession = () => reload(session.id, { signal: AbortSignal.timeout(STATUS_READ_TIMEOUT_MS), previous });
    const existing = pending.current;
    const body = existing?.sessionId === session.id
      && existing.body.message === draft
      && (existing.body.replace_turn_id || undefined) === editing
      ? existing.body
      : {
        revision: session.revision,
        request_id: createClientId(),
        message: draft,
        ...(editing ? { replace_turn_id: editing } : {}),
      };
    const previousAttempt = generation?.request_id === body.request_id ? generation.attempt : undefined;
    pending.current = { sessionId: session.id, body };
    setRecovery(null);
    setStreamRequest({ sessionId: session.id, requestId: body.request_id });
    let saved = false;
    try {
      await api.sendCharacterChat(session.id, body);
      // A successful POST returns a committed turn, even if the next read fails.
      saved = true;
      resetDraft();
      await reloadSession();
    } catch (error) {
      if (saved && sessionUnavailable(error)) throw error;
      let response: CharacterChatSnapshot | undefined;
      try {
        response = await reloadSession();
      } catch (readError) {
        if (sessionUnavailable(readError)) throw readError;
      }
      if (response && (saved || includesTurn(response, body.request_id))) {
        if (!saved) resetDraft();
        if (body.replace_turn_id) await refreshAfterSave(refreshShared, '共享');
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
    await refreshAfterSave(refreshSessions, '会话');
    if (body.replace_turn_id) await refreshAfterSave(refreshShared, '共享');
  }

  const watchedRequest = streamRequest && streamRequest.sessionId === sessionId
    ? streamRequest.requestId
    : generation?.status === 'running' ? generation.request_id : undefined;

  const recovering = recovery?.sessionId === sessionId ? recovery : null;
  const polling = !!sessionId && (generationStatus === 'running' || !!enrichmentPending || !!recovering) && !paused;
  const waitingRevision = enrichmentPending && !recovering && generationStatus !== 'running'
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
        if (!recovering && response.generation?.status !== 'running' && !response.enrichment_pending) return;
        if (waitingRevision !== undefined && response.enrichment_pending) {
          timer = setTimeout(poll, 500);
          return;
        }
      } catch (error) {
        if (controller.signal.aborted) return;
        if (error instanceof ApiRequestError && error.status === 404) {
          resetDraft();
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
  }, [sessionId, polling, onPoll, onPollError, onMissing, resetDraft, reconcileDraft, recovering, waitingRevision, previous]);

  return { draft, setDraft, editing, editMissing, resetDraft, restoreDraft, reconcileDraft, watchedRequest, canSend, send, polling, recoveryError: recovering?.error };
}
