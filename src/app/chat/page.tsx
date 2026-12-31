'use client';

import Link from 'next/link';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AppLayout } from '@/components/layout/AppLayout';
import { AuthGuard } from '@/components/layout/AuthGuard';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { api, ApiRequestError } from '@/lib/api';
import { ChatTranscript, creativeInputLabels } from '@/components/chat/ChatTranscript';
import { CreativeSettings } from '@/components/chat/CreativeSettings';
import { CreativeSummary, CreativeSummaryReview } from '@/components/chat/CreativeSummary';
import { CreativeBranchTree } from '@/components/chat/CreativeBranchTree';
import { CreativeExport } from '@/components/chat/CreativeExport';
import { CharacterSourceRetry } from '@/components/chat/CharacterSourceRetry';
import { GenerationDraft } from '@/components/chat/GenerationDraft';
import { eventExcerpt, memoriesByTurn, MemoryContent, MemoryList } from '@/components/chat/MemoryList';
import { ProactivePanel } from '@/components/chat/ProactivePanel';
import { ProactiveInbox } from '@/components/chat/ProactiveInbox';
import { generationFailure, useCharacterChatGeneration, type CharacterChatSnapshot } from '@/hooks/useCharacterChatGeneration';
import { useRelationshipDraft } from '@/hooks/useRelationshipDraft';
import type { CharacterChatDeletionPreview, CharacterChatRelationshipDimensions, CreateCharacterChat, SendCharacterChatMessage } from '@/lib/api-contracts';
import { createClientId } from '@/lib/client-id';
import type { CharacterChatSession, CharacterChatSummary, CharacterLibraryRecord, ContinuationPreview, CharacterSharedMemory, CreativeConfig } from '@/lib/api-contracts';

const relationshipStages = { stranger: '初识', acquaintance: '认识', familiar: '熟悉', close: '亲近' };
const relationshipTones = { restrained: '保持克制', playful: '可以轻松接梗' };
const relationshipInitiatives = { wait: '跟随我的话题', offer: '适时追问或提议' };
const enrichmentStages = new Map([
  ['memory', '提取记忆'],
  ['relationship', '更新关系'],
  ['summary', '生成对话摘要'],
  ['embeddings', '生成记忆向量'],
  ['commit', '写入整理结果'],
]);

const DEFAULT_SESSION_TITLE = '新的相遇';
const DEFAULT_CREATIVE: CreativeConfig = { mode: 'roleplay', sources: 'explicit', temperature: 0.85, settings: [] };

function completeSettings(config: CreativeConfig) {
  return config.settings.every(item => item.title.trim() && item.content.trim());
}

function confirmDiscard(...drafts: (string | undefined)[]) {
  const names = drafts.filter(Boolean).join('、');
  return !names || window.confirm(`继续将丢弃${names}，确定继续？`);
}

function rememberChatLocation(characterId: string, sessionId?: string) {
  const url = new URL(window.location.href);
  if (url.pathname !== '/chat') return;
  url.searchParams.set('character', characterId);
  if (sessionId) url.searchParams.set('session', sessionId);
  else url.searchParams.delete('session');
  if (url.href !== window.location.href) window.history.replaceState(null, '', url);
}

function describeRelationshipDimensions(dimensions?: CharacterChatRelationshipDimensions) {
  const tone = dimensions?.tone ? relationshipTones[dimensions.tone] : '随人物和情境';
  const initiative = dimensions?.initiative ? relationshipInitiatives[dimensions.initiative] : '随人物和情境';
  return `交流语气：${tone}。聊天中的话题推进：${initiative}。`;
}

function editorText(text: string) {
  return text.replace(/\r\n?/g, '\n');
}

function hasTurn(snapshot: CharacterChatSnapshot, turnId: string) {
  return snapshot.turns.some(turn => turn.id === turnId)
    || snapshot.session.baseline.history.some(turn => turn.id === turnId);
}

function focusTurn(turnId: string) {
  const element = document.getElementById(`turn-${turnId}`);
  if (!element) return;
  const details = element.closest('details');
  if (details) details.open = true;
  element.scrollIntoView({ behavior: 'smooth', block: 'center' });
  element.focus({ preventScroll: true });
}

export default function ChatPage() {
  return <AuthGuard><AppLayout><ChatWorkspace /></AppLayout></AuthGuard>;
}

function ChatWorkspace() {
  const [characters, setCharacters] = useState<CharacterLibraryRecord[]>([]);
  const [characterOffset, setCharacterOffset] = useState(0);
  const [moreCharacters, setMoreCharacters] = useState(false);
  const [characterId, setCharacterId] = useState('');
  const [sessions, setSessions] = useState<CharacterChatSummary[]>([]);
  const [sessionOffset, setSessionOffset] = useState(0);
  const [moreSessions, setMoreSessions] = useState(false);
  const [deleteSelection, setDeleteSelection] = useState<string[]>([]);
  const [deletionPreview, setDeletionPreview] = useState<CharacterChatDeletionPreview>();
  const [relatedDeletionIds, setRelatedDeletionIds] = useState<string[]>([]);
  const [deletedInboxSessions, setDeletedInboxSessions] = useState<ReadonlySet<string>>(() => new Set());
  const [sourceExcerpt, setSourceExcerpt] = useState<{ message: string; reply: string; title: string }>();
  const [branchOrigin, setBranchOrigin] = useState<string>();
  const [pollError, setPollError] = useState('');
  const [snapshot, setSnapshot] = useState<CharacterChatSnapshot>();
  const [continuation, setContinuation] = useState<Pick<CharacterChatSession, 'id' | 'title'>>();
  const source = continuation?.id ?? '';
  const [title, setTitle] = useState(DEFAULT_SESSION_TITLE);
  const [acceptChange, setAcceptChange] = useState(false);
  const [previewResult, setPreview] = useState<ContinuationPreview>();
  const [previewNeedsRefresh, setPreviewNeedsRefresh] = useState(false);
  const previewRequest = useRef(0);
  const [sourceSelection, setSourceSelection] = useState<'default' | 'latest' | 'none'>('default');
  const [excludedMemories, setExcludedMemories] = useState<string[]>([]);
  const [relationshipScope, setRelationshipScope] = useState<'full' | 'settings' | 'revised' | 'reset'>('full');
  const [revisionDraft, setRevisionDraft] = useState<string>();
  const [inheritHistory, setInheritHistory] = useState(true);
  const [sharedMemories, setSharedMemories] = useState<CharacterSharedMemory[]>([]);
  const [selectedShared, setSelectedShared] = useState<string[]>([]);
  const [moreShared, setMoreShared] = useState(false);
  const [branch, setBranch] = useState<{ turnId: string; title: string; hypothesis: string }>();
  const hypothesisInput = useRef<HTMLTextAreaElement>(null);
  const [working, setBusy] = useState(false);
  const [creation, setCreation] = useState<{ premise: string; config: CreativeConfig }>();
  const [creativeDraft, setCreativeDraft] = useState<{ revision: number; config: CreativeConfig }>();
  const [replyDraft, setReplyDraft] = useState<{ turnId: string; text: string }>();
  const pendingReply = useRef<{ payload: string; id: string } | null>(null);
  const busy = working || !!creativeDraft || replyDraft !== undefined;
  const [error, setError] = useState('');
  const [messageError, setMessageError] = useState('');
  const [newSession, setNewSession] = useState(true);
  const pendingCreation = useRef<{ payload: string; request: CreateCharacterChat } | null>(null);
  const resetCreation = useCallback(() => { pendingCreation.current = null; }, []);
  const [unopenedSession, setUnopenedSession] = useState<string>();
  const [localOnly, setLocalOnly] = useState(false);
  const [memoryDraft, setMemoryDraft] = useState('');
  const [memoryEditing, setMemoryEditing] = useState<{ id: string; content: string }>();
  const [memoryTurn, setMemoryTurn] = useState<string>();
  const memoryPanel = useRef<HTMLDetailsElement>(null);
  const memoryInput = useRef<HTMLTextAreaElement>(null);
  const messageInput = useRef<HTMLTextAreaElement>(null);
  const session = snapshot?.session;
  const staleSettings = creativeDraft && creativeDraft.revision !== session?.revision;
  const canSaveSettings = !working && !staleSettings && creativeDraft && completeSettings(creativeDraft.config);
  const turnMemories = useMemo(() => memoriesByTurn(session), [session]);
  const selectedMemories = memoryTurn ? turnMemories.get(memoryTurn) : undefined;
  const relationship = session?.state.relationship;
  const { stage: relationshipStage, summary: relationshipSummary, dimensions: relationshipDimensions,
    change: changeRelationship, reset: resetRelationshipDraft, dirty: relationshipDirty,
    conflicts, resolve } = useRelationshipDraft(relationship);
  const editingMemory = memoryEditing ? session?.state.memories.find(item =>
    item.id === memoryEditing.id && item.content === memoryEditing.content) : undefined;
  const staleMemory = !!memoryEditing && !editingMemory;
  const editingExcerpt = editingMemory && eventExcerpt(editingMemory);
  const staleBranch = !!branch && !!snapshot && !hasTurn(snapshot, branch.turnId);
  const defaultBranchTitle = session ? `${session.title} · 分支`.slice(0, 100) : '';
  const turns = snapshot?.turns ?? [];
  const latestInput = session?.state.creative ? turns.at(-1)?.input_kind : undefined;
  const generation = snapshot?.generation;
  const failure = generationFailure(generation?.error_code);
  const enrichmentPending = !session?.state.creative && snapshot?.enrichment_pending;
  const enrichmentRetryable = !session?.state.creative && snapshot?.enrichment_retryable;
  const failedStage = session?.state.enrichment_failed_stage;
  const failedStep = failedStage && enrichmentStages.get(failedStage);
  const editWarning = enrichmentPending
    ? '现在保存修改会中止本轮后台整理。若要保留整理结果，请等整理完成后再改。'
    : enrichmentRetryable ? '保存修改后将无法重试本轮整理。若需重试，请先到输入框上方选择“重试后台整理”。' : '';
  const selectedCharacter = characters.find(item => item.id === characterId);
  const preview = previewResult?.source_session_id === source ? previewResult : undefined;
  const settingsChanged = Boolean(preview && preview.previous_character_revision !== preview.character_revision);
  const latestEdition = preview?.latest_source_corpus;
  const sourceRevoked = Boolean(preview?.source_corpus_id && preview.source_corpus_available === false);
  const needsSourceChoice = sourceRevoked && sourceSelection === 'default';
  const revisedSummary = settingsChanged && relationshipScope === 'revised'
    ? revisionDraft ?? preview?.relationship.summary ?? '' : undefined;
  const canStart = !busy && !!selectedCharacter && (!source || (preview && !previewNeedsRefresh))
    && (!creation || (!!creation.premise.trim() && completeSettings(creation.config)))
    && !needsSourceChoice && (!settingsChanged || acceptChange) && revisedSummary?.trim() !== '';
  const activeChat = useRef<{ sessionId: string; index: number; id?: string } | null>(null);
  const [historyRewrite, setHistoryRewrite] = useState(0);
  const requestedSession = useRef<{ id: string; controller: AbortController } | null>(null);
  const [restoring, setRestoring] = useState(false);

  function cancelRestore() {
    requestedSession.current?.controller.abort();
    requestedSession.current = null;
    setRestoring(false);
  }

  const applySnapshot = useCallback((response: CharacterChatSnapshot, recoveredError?: string) => {
    if (recoveredError) setMessageError(current => current === recoveredError ? '' : current);
    setPollError('');
    setSnapshot(response);
    const { id, revision } = response.session;
    const previous = activeChat.current;
    if (previous?.sessionId !== id) {
      setMemoryTurn(undefined);
      setBranch(undefined);
    } else {
      setBranch(current => current && (current.title || current.hypothesis || hasTurn(response, current.turnId))
        ? current : undefined);
      if (response.turns[previous.index]?.id !== previous.id) setHistoryRewrite(value => value + 1);
    }
    const index = response.turns.length - 1;
    activeChat.current = { sessionId: id, index, id: response.turns[index]?.id };
    setSessions(previous => previous.map(item => item.id === id ? { ...item, revision } : item));
  }, []);
  const sharedRequest = useRef(0);
  const refreshShared = useCallback(async (offset = 0) => {
    const request = ++sharedRequest.current;
    try {
      const { memories } = await api.listSharedChatMemories(offset);
      if (request !== sharedRequest.current) return;
      if (offset) {
        setSharedMemories(items => [...new Map([...items, ...memories].map(item => [item.id, item])).values()]);
      } else {
        setSharedMemories(memories);
        setSelectedShared(ids => ids.filter(id => memories.some(item => item.id === id)));
      }
      setMoreShared(memories.length === 100);
    } catch (error) {
      if (request === sharedRequest.current) throw error;
    }
  }, []);

  const onReplaced = useCallback((id: string) => {
    setSharedMemories(items => items.filter(item => item.source_session_id !== id));
    void refreshShared().catch(() => setError('回复已保存，共享列表刷新失败。请稍后点击“刷新共享列表”，无需重发。'));
  }, [refreshShared]);

  const removeSessions = useCallback((ids: string[], keepLocalBranch = false) => {
    const removed = new Set(ids);
    setContinuation(current => current && removed.has(current.id) ? undefined : current);
    setDeletedInboxSessions(previous => new Set([...previous, ...ids]));
    setSessions(previous => previous.filter(item => !removed.has(item.id)));
    ++sharedRequest.current;
    setSharedMemories(previous => previous.filter(item => !removed.has(item.source_session_id)));
    setDeleteSelection([]);
    setDeletionPreview(undefined);
    setRelatedDeletionIds([]);
    setSourceExcerpt(undefined);
    if (!activeChat.current || !removed.has(activeChat.current.sessionId)) return false;
    activeChat.current = null;
    rememberChatLocation(characterId);
    setSnapshot(undefined);
    setCreativeDraft(undefined);
    setReplyDraft(undefined);
    setNewSession(true);
    if (!keepLocalBranch) setBranch(undefined);
    return true;
  }, [characterId]);

  const onMissing = useCallback((id: string) => {
    if (removeSessions([id], true)) setError('会话已删除或不可访问。');
  }, [removeSessions]);

  const { draft, setDraft, inputKind, setInputKind, ending, sourceUnavailable, unchangedQuestion, staleSnapshot, invalidateSnapshot,
    editing, editMissing, resetDraft, detachDraft, restoreDraft, reconcileDraft, watchedRequest, canSend, send, generating, polling, recoveryError } =
    useCharacterChatGeneration(snapshot, {
      paused: busy || newSession, onPoll: applySnapshot, onPollError: setPollError, onMissing, onReplaced,
    });
  const previousAttempt = generation && generation.status !== 'running' && generation.request_id === watchedRequest
    ? generation.attempt : undefined;

  const dismissMissing = useCallback((id: string) => {
    if (activeChat.current?.sessionId !== id) return false;
    onMissing(id);
    detachDraft();
    return true;
  }, [onMissing, detachDraft]);

  useEffect(() => { refreshShared().catch(error => setError(String(error))); }, [refreshShared]);

  useEffect(() => {
    let active = true;
    const request = ++previewRequest.current;
    setPreview(undefined);
    setPreviewNeedsRefresh(false);
    setSourceSelection('default');
    setSelectedShared([]);
    setAcceptChange(false);
    setExcludedMemories([]);
    setRelationshipScope('full');
    setRevisionDraft(undefined);
    setInheritHistory(true);
    if (source) api.getContinuationPreview(source).then(result => { if (active && request === previewRequest.current) setPreview(result); })
      .catch(error => { if (active && request === previewRequest.current) setError(String(error)); });
    return () => { active = false; };
  }, [source]);

  const refreshSessions = useCallback(async (id: string) => {
    const response = await api.listCharacterChats(id);
    setSessions(response.sessions);
    setSessionOffset(response.sessions.length); setMoreSessions(response.sessions.length === 100);
  }, []);

  const open = useCallback(async (id: string, { expectedCharacter, signal, previous }: {
    expectedCharacter?: string; signal?: AbortSignal;
    previous?: CharacterChatSnapshot['turns'];
  } = {}) => {
    const refreshing = activeChat.current?.sessionId === id;
    const response = await api.getCharacterChat(id, signal, undefined, previous).catch(error => {
      if (!signal?.aborted && error instanceof ApiRequestError && error.status === 404 && dismissMissing(id)) {
        throw new Error('会话已删除或不可访问。');
      }
      throw error;
    });
    signal?.throwIfAborted();
    // Independent polling can report deletion while this refresh is in flight.
    if (refreshing && activeChat.current?.sessionId !== id) throw new Error('会话已删除或不可访问。');
    if (expectedCharacter && response.session.character_id !== expectedCharacter) throw new Error('会话不属于所选角色');
    rememberChatLocation(response.session.character_id, response.session.id);
    reconcileDraft(response);
    if (activeChat.current?.sessionId !== id) {
      resetRelationshipDraft();
      setMemoryDraft('');
      setMemoryEditing(undefined);
    }
    applySnapshot(response);
    setSourceExcerpt(undefined);
    const pending = pendingCreation.current?.request;
    if (!pending?.source_turn_id || pending.source_session_id !== id || !hasTurn(response, pending.source_turn_id)) {
      resetCreation();
    }
    setCreation(undefined);
    setCreativeDraft(undefined);
    setReplyDraft(undefined);
    setContinuation(undefined);
    setNewSession(false);
    setUnopenedSession(undefined);
    return response;
  }, [applySnapshot, dismissMissing, reconcileDraft, resetCreation, resetRelationshipDraft]);

  useEffect(() => {
    if (branchOrigin) focusTurn(branchOrigin);
  }, [branchOrigin]);

  useEffect(() => {
    let active = true;
    api.listCharacterLibrary().then(async response => {
      const query = new URLSearchParams(window.location.search);
      const requested = query.get('character');
      const sessionId = query.get('session');
      const { characters } = response;
      let linked: CharacterLibraryRecord | undefined;
      if (requested && !characters.some(item => item.id === requested)) {
        try { linked = await api.getLibraryCharacter(requested); }
        catch (error) {
          if (active) setError(error instanceof ApiRequestError && error.status === 404
            ? '链接中的角色不存在或不可访问，请选择其他角色。'
            : error instanceof Error ? error.message : String(error));
        }
      }
      if (!active) return;
      const choices = linked ? [linked, ...characters] : characters;
      setCharacters(choices);
      setCharacterOffset(characters.length); setMoreCharacters(characters.length === 100);
      const selected = requested ? choices.find(item => item.id === requested) : choices[0];
      if (requested && selected && sessionId) {
        requestedSession.current = { id: sessionId, controller: new AbortController() };
        setRestoring(true);
      }
      setCharacterId(selected?.id ?? '');
    }).catch(error => { if (active) setError(String(error)); });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    setSessions([]);
    setTitle(DEFAULT_SESSION_TITLE);
    setDeleteSelection([]);
    setDeletionPreview(undefined);
    setRelatedDeletionIds([]);
    setSessionOffset(0); setMoreSessions(false); setSourceExcerpt(undefined);
    activeChat.current = null;
    setSelectedShared([]);
    setUnopenedSession(undefined);
    setSnapshot(undefined);
    setCreation(undefined);
    setCreativeDraft(undefined);
    setReplyDraft(undefined);
    setContinuation(undefined);
    setAcceptChange(false);
    resetCreation();
    setNewSession(true);
    resetDraft();
    resetRelationshipDraft();
    setMemoryDraft('');
    setMemoryEditing(undefined);
    setBranch(undefined);
    if (!characterId) return;
    let active = true;
    const initial = requestedSession.current;
    api.listCharacterChats(characterId).then(async response => {
      if (!active) return;
      setSessions(response.sessions); setSessionOffset(response.sessions.length); setMoreSessions(response.sessions.length === 100);
      if (initial && !initial.controller.signal.aborted) {
        const { signal } = initial.controller;
        await open(initial.id, { expectedCharacter: characterId, signal }).catch(error => {
          if (!signal.aborted) setError(String(error));
        });
      }
    }).catch(error => {
      if (active) setError(String(error));
    }).finally(() => {
      if (active && initial && requestedSession.current === initial) {
        requestedSession.current = null;
        setRestoring(false);
      }
    });
    return () => { active = false; initial?.controller.abort(); };
  }, [characterId, resetCreation, resetDraft, resetRelationshipDraft, open]);

  const run = useCallback(async (operation: () => Promise<void>, report: (message: string) => void = setError) => {
    setBusy(true);
    setError('');
    setMessageError('');
    try { await operation(); }
    catch (error) {
      report(error instanceof ApiRequestError && error.retryAfterSeconds
        ? `请求过于频繁，请等待约 ${error.retryAfterSeconds} 秒后再试。`
        : error instanceof Error ? error.message : String(error));
    }
    finally { setBusy(false); }
  }, []);

  const unsavedMemory = memoryDraft !== (memoryEditing?.content ?? '') ? '记忆草稿' : undefined;
  const sessionDrafts = [
    draft || editing ? '消息草稿' : undefined,
    relationshipDirty ? '关系草稿' : undefined,
    unsavedMemory,
  ];
  const branchDraft = branch && (branch.title || branch.hypothesis) ? '未保存的分支名称与剧情前提' : undefined;
  const summaryDraft = preview && revisionDraft !== undefined && revisionDraft !== (preview.relationship.summary ?? '')
    ? '未保存的关系摘要修订' : undefined;
  const creationDraft = creation && (creation.premise || creation.config !== DEFAULT_CREATIVE)
    ? '尚未创建的剧情前提与设定' : summaryDraft;

  async function createSession(body: CreateCharacterChat) {
    if (!confirmDiscard(...sessionDrafts, !session ? branchDraft : undefined,
      body.revised_relationship_summary === undefined ? summaryDraft : undefined)) return;
    // A summary can advance the parent while a branch receipt is in flight.
    // Replay the original revision until the form changes or the server rejects it.
    const payload = JSON.stringify(body.source_turn_id ? { ...body, source_revision: undefined } : body);
    if (pendingCreation.current?.payload !== payload) {
      pendingCreation.current = { payload, request: { ...body, request_id: createClientId() } };
    }
    const created = await api.createCharacterChat(pendingCreation.current.request).catch(error => {
      if (body.source_turn_id && error instanceof ApiRequestError && error.status === 409) resetCreation();
      throw error;
    });
    setCreation(undefined);
    resetCreation();
    await enterCreatedSession(created.id);
  }

  async function enterCreatedSession(id: string) {
    try {
      await open(id);
    } catch (error) {
      rememberChatLocation(characterId, id);
      setUnopenedSession(id);
      setNewSession(true);
      setBranch(undefined);
      setContinuation(undefined);
      setError(`会话已创建，打开失败。请重新打开，无需重复创建。${error instanceof Error ? error.message : error}`);
      return;
    }
    resetDraft();
    try {
      await refreshSessions(characterId);
    } catch (error) {
      setError(`会话已创建，列表更新失败。请点击“刷新会话”。${error instanceof Error ? error.message : error}`);
    }
  }

  const startBranch = useCallback((turnId: string) => {
    if (turnId === branch?.turnId) {
      hypothesisInput.current?.focus();
      return;
    }
    if (!confirmDiscard(branchDraft)) return;
    resetCreation();
    setBranch({ turnId, title: '', hypothesis: '' });
  }, [branchDraft, branch?.turnId, resetCreation]);

  const showMemories = useCallback((turnId: string) => {
    setMemoryTurn(turnId);
    const panel = memoryPanel.current;
    if (!panel) return;
    panel.open = true;
    panel.querySelector('summary')?.focus({ preventScroll: true });
    panel.scrollIntoView({ block: 'start' });
  }, []);

  const confirmDraftChange = useCallback((
    current: string, next: Pick<SendCharacterChatMessage, 'message' | 'replace_turn_id' | 'input_kind'>, prompt: string,
  ) => {
    if (!current && !editing) return true;
    const targetChanged = editing !== (next.replace_turn_id || undefined);
    if (!targetChanged && current === next.message && inputKind === (next.input_kind ?? 'story')) return true;
    const action = next.replace_turn_id ? '保存时会替换原消息及后续对话。' : '发送时会新增一条消息。';
    return window.confirm(prompt + (targetChanged ? action : ''));
  }, [editing, inputKind]);

  const editTurn = useCallback((message: string, turnId: string) => {
    const next = { message, replace_turn_id: turnId, input_kind: latestInput };
    if (!confirmDraftChange(messageInput.current?.value ?? '', next, '用这条消息替换当前草稿？')) return;
    resetDraft(message, turnId, latestInput);
    messageInput.current?.focus();
  }, [confirmDraftChange, latestInput, resetDraft]);

  const refreshAfterChange = useCallback(async (sessionId: string, reason: string, {
    sharesMayChange = true, applied = false,
  } = {}) => {
    const [chat, list, shared] = await Promise.allSettled([
      open(sessionId), refreshSessions(characterId), sharesMayChange && refreshShared(),
    ]);
    if (!applied && chat.status === 'rejected') invalidateSnapshot(reason);
    if (shared.status === 'rejected') {
      setSharedMemories(items => items.filter(item => item.source_session_id !== sessionId));
      setSelectedShared([]);
    }
    const failed = [applied && chat.status === 'rejected' && '会话', list.status === 'rejected' && '会话列表',
      shared.status === 'rejected' && '共享列表'].filter(Boolean);
    if (failed.length && activeChat.current) setError(`${reason}，${failed.join('和')}刷新失败，请刷新相应内容，无需重复操作。`);
  }, [open, refreshSessions, characterId, refreshShared, invalidateSnapshot]);

  const storySummaries = session?.state.creative && session.state.summaries;
  const endingInSummary = ending && storySummaries?.some(segment =>
    segment.sources?.some(source => source.turn_id === ending.id));

  const retractTurn = useCallback((turnId: string) => {
    if (!session || !snapshot) return;
    const start = snapshot.turns.findIndex(turn => turn.id === turnId);
    const removed = new Set(start >= 0 ? snapshot.turns.slice(start).map(turn => turn.id) : []);
    const warning = storySummaries?.some(segment => segment.sources?.some(source => removed.has(source.turn_id)))
      ? '涉及撤回内容的整段剧情摘要及其中的知情线索也会移除。' : '';
    const target = editing && removed.has(editing) ? snapshot.turns.find(turn => turn.id === editing) : undefined;
    const draftWarning = target && (draft !== target.message || inputKind !== (target.input_kind ?? 'story'))
      ? '正在编辑的消息也会撤回，未保存的改动将丢失。' : '';
    if (!window.confirm('撤回这条消息和后续对话？相关关系和记忆将回到此前状态。' + warning + draftWarning)) return;
    void run(async () => {
      const saved = await api.retractCharacterChat(session.id, turnId, session.revision);
      if (activeChat.current?.sessionId !== session.id) return;
      if (target) resetDraft();
      // Only a single revision advance guarantees the retained prefix still matches the receipt.
      const applied = start >= 0 && saved.id === session.id && saved.revision === session.revision + 1;
      if (applied) {
        applySnapshot({
          session: saved, turns: snapshot.turns.slice(0, start),
          generation: null, enrichment_pending: false, enrichment_retryable: false,
        });
        setSourceExcerpt(undefined);
      }
      await refreshAfterChange(session.id, '已撤回', { applied });
    });
  }, [session, snapshot, storySummaries, editing, draft, inputKind, run, applySnapshot, refreshAfterChange, resetDraft]);

  const staleReply = replyDraft && replyDraft.turnId !== ending?.id;
  const canSaveReply = !working && !staleReply && !!replyDraft?.text.trim() && ending
    && editorText(replyDraft.text) !== editorText(ending.reply);

  async function saveCreativeDraft<T>(base: CharacterChatSession, save: Promise<T>): Promise<T> {
    try {
      return await save;
    } catch (error) {
      if (!(error instanceof ApiRequestError) || error.status !== 409 || (!replyDraft && !creativeDraft)) throw error;
      // Drafts pause polling. A summary can still advance the revision while the editor is open.
      const latest = await api.getCharacterChat(base.id, undefined, undefined, turns);
      if (activeChat.current?.sessionId !== base.id || latest.session.revision <= base.revision) throw error;
      applySnapshot(latest);
      if (creativeDraft) {
        if (!snapshot?.enrichment_pending || latest.enrichment_pending || latest.session.revision !== base.revision + 1 ||
            latest.turns.at(-1)?.id !== turns.at(-1)?.id ||
            JSON.stringify(latest.session.state.creative) !== JSON.stringify(base.state.creative)) throw error;
        setCreativeDraft({ ...creativeDraft, revision: latest.session.revision });
      }
      if (replyDraft && replyDraft.turnId !== latest.turns.at(-1)?.id) throw error;
      throw new Error('会话已更新，草稿已保留。请核对最新内容后再保存。');
    }
  }

  function confirmEndingChange(action: string, notice = '') {
    const turnId = turns.at(-1)?.id;
    if (!session?.state.creative || !turnId) return true;
    const changes = [];
    if (relationship?.origin === 'user' && relationship.source_turn_id === turnId) {
      changes.push('撤销本轮手动调整的关系');
    }
    const count = session.state.memories.filter(memory => memory.origin === 'user'
      && memory.source_session_id === session.id && memory.source_turn_id === turnId).length;
    if (count) changes.push(`移除本轮手动添加的 ${count} 条记忆`);
    const warning = changes.length ? `操作成功后将${changes.join('，并')}。切换回原回复也无法恢复这些记录。` : '';
    return (!notice && !warning) || window.confirm(`${action}？${notice}${warning}`);
  }

  async function refreshSession(id: string) {
    await open(id);
    await refreshSessions(characterId);
  }

  async function reviseReply(change: { reply: string } | { restore_turn_id: string }) {
    if (!ending || !session || working || editing || generating) return;
    const payload = JSON.stringify([session.id, ending.id, session.revision, change]);
    if (pendingReply.current?.payload !== payload) pendingReply.current = { payload, id: createClientId() };
    await saveCreativeDraft(session, api.reviseCharacterReply(session.id, ending.id, {
      revision: session.revision, request_id: pendingReply.current.id, ...change,
    }));
    pendingReply.current = null;
    setReplyDraft(undefined);
    onReplaced(session.id);
    try {
      await refreshSession(session.id);
    } catch (cause) {
      // The receipt confirms replacement, but only a fresh snapshot can restore derived state.
      if (activeChat.current?.id === ending.id) {
        invalidateSnapshot();
        return;
      }
      throw new Error('回复已保存，刷新失败。请刷新会话，无需重复保存。', { cause });
    }
  }

  function generate(regenerate = false) {
    if (regenerate && !confirmEndingChange('重新生成')) return;
    return run(() => send({
      reload: open, refreshSessions: () => refreshSessions(characterId), regenerate,
    }), setMessageError);
  }

  async function sendMessage(form: HTMLFormElement) {
    if (busy || !canSend || (editing && !confirmEndingChange('保存修改并继续'))) return;
    const viewport = form.closest('main');
    const start = viewport?.scrollTop ?? 0;
    await generate();
    // Keep feedback and the next input visible unless the reader scrolled back.
    requestAnimationFrame(() => {
      if (form.isConnected && viewport && viewport.scrollTop >= start) form.scrollIntoView({ block: 'nearest' });
    });
  }

  async function refreshSettings(saved: CharacterChatSession, label = '关系') {
    if (!snapshot || activeChat.current?.sessionId !== snapshot.session.id) return;
    const { session } = snapshot;
    // A later revision can include another tab's edits to turns or shared memories.
    if (saved.id !== session.id || saved.revision !== session.revision + 1) {
      return refreshAfterChange(session.id, `${label}已保存`);
    }
    // Only this change committed. Keep the read-only memory conflict metadata from GET.
    applySnapshot({
      ...snapshot, enrichment_pending: false, enrichment_retryable: false,
      session: { ...session, revision: saved.revision, state: { ...saved.state, memories: session.state.memories } },
    });
    try {
      await open(session.id);
      await refreshSessions(characterId);
    } catch (error) {
      setError(`${label}已保存，刷新失败。请刷新会话，无需重复保存。${error instanceof Error ? error.message : error}`);
    }
  }

  const saveMemory = useCallback(async (session: CharacterChatSession, content: string, {
    memoryId, replaceIds, fromEditor,
  }: { memoryId?: string; replaceIds?: string[]; fromEditor?: boolean }) => {
    const save = (ids?: string[]) => api.saveCharacterChatMemory(session.id, session.revision, content, memoryId, ids);
    if (!replaceIds?.length) {
      try {
        await save();
      } catch (error) {
        if (!(error instanceof ApiRequestError) || error.status !== 422) throw error;
        const detail = error.detail as { code?: string; replace_ids?: unknown } | null;
        if (detail?.code !== 'habit_replacement_required' || !Array.isArray(detail.replace_ids)
          || !detail.replace_ids.length) throw error;
        replaceIds = detail.replace_ids;
      }
    }
    if (replaceIds?.length) {
      const previous = session.state.memories.filter(item => item.status === 'confirmed' && replaceIds.includes(item.id));
      if (previous.length !== replaceIds.length) throw new Error('记忆已变化，请刷新会话后重新核对。');
      if (!window.confirm(`确认「${content}」并替换以下习惯？\n\n${previous.map(item => item.content).join('\n')}`)) return;
      await save(replaceIds);
    }
    if (fromEditor) {
      setMemoryDraft('');
      setMemoryEditing(undefined);
    }
    if (!memoryId) setMemoryTurn(undefined);
    await refreshAfterChange(session.id, '记忆已更新', { sharesMayChange: Boolean(memoryId || replaceIds?.length) });
  }, [refreshAfterChange]);

  const renderMemoryActions = useCallback((memory: CharacterChatSession['state']['memories'][number]) => {
    if (!snapshot) return null;
    const { session, turns } = snapshot;
    const sourceTurn = memory.source_turn_id;
    const shareDisabled = busy || snapshot.enrichment_pending || snapshot.enrichment_retryable;
    const update = (action: () => Promise<unknown>, reason = '记忆已更新') => run(async () => {
      await action();
      await refreshAfterChange(session.id, reason);
    });
    return <>
      {sourceTurn && <Button variant="link" size="sm" disabled={busy} onClick={() => void run(async () => {
        const local = turns.some(turn => turn.id === sourceTurn)
          || session.baseline.history.some(turn => turn.id === sourceTurn);
        if (local) {
          focusTurn(sourceTurn);
          return;
        }
        const response = await api.getCharacterChat(memory.source_session_id);
        const original = response.turns.find(turn => turn.id === sourceTurn)
          ?? response.session.baseline.history.find(turn => turn.id === sourceTurn);
        if (!original) throw new Error('来源消息已撤回或不再可用；可查看此记忆保留的来源原文。');
        setSourceExcerpt({ message: original.message, reply: original.reply, title: response.session.title });
      })}>查看来源消息</Button>}
      {memory.evidence && <details className="text-sm"><summary className="cursor-pointer">查看来源原文</summary><p className="whitespace-pre-wrap">{memory.evidence}</p></details>}
      {memory.status === 'pending' && <Button variant="outline" size="sm" disabled={busy} onClick={() => {
        const content = memory.content.replace(/^待确认：/, '');
        const prompt = memory.fact_kind === 'shared_event'
          ? `将保存以下整条内容。只想保留其中一件事，请取消后选择“纠正”。\n\n${content}\n\n`
          : '';
        if (!memory.replace_ids?.length && !window.confirm(prompt + '确认这条记忆？同一事项的旧记忆会由本条替换。')) return;
        void run(() => saveMemory(session, content, { memoryId: memory.id, replaceIds: memory.replace_ids }));
      }}>{memory.fact_kind === 'shared_event' ? '确认整条记忆' : '确认记忆'}</Button>}
      <Button variant="ghost" size="sm" disabled={busy} onClick={() => {
        if (editingMemory?.id !== memory.id) {
          if (!confirmDiscard(unsavedMemory)) return;
          setMemoryEditing({ id: memory.id, content: memory.content });
          setMemoryDraft(memory.content);
        }
        memoryInput.current?.focus();
      }}>纠正</Button>
      {session.mode !== 'branch' && memory.status === 'confirmed' && <Button variant="ghost" size="sm" disabled={shareDisabled} onClick={() => {
        if (!window.confirm('将这条记忆加入账号内共享列表，供其他角色的新会话选择带入？')) return;
        void update(() => api.shareChatMemory(session.id, memory.id, session.revision), '记忆已共享');
      }}>共享给其他角色</Button>}
      <Button variant="ghost" size="sm" disabled={busy} onClick={() => {
        if (!window.confirm('从当前会话及其状态快照中删除这条记忆？已有分支不受影响。')) return;
        void update(() => api.deleteCharacterChatMemory(session.id, session.revision, memory.id));
      }}>删除</Button>
    </>;
  }, [snapshot, busy, run, saveMemory, refreshAfterChange, editingMemory?.id, unsavedMemory]);

  function clearDeletionPreview() {
    setDeletionPreview(undefined);
    setRelatedDeletionIds([]);
  }

  async function reviewDeletion() {
    clearDeletionPreview();
    const selected = sessions.filter(item => deleteSelection.includes(item.id));
    try {
      setDeletionPreview(await api.previewCharacterChatDeletion(selected.map(({ id, revision }) => ({ id, revision }))));
    } catch (error) {
      if (error instanceof ApiRequestError && [404, 409].includes(error.status)) await refreshSessions(characterId);
      throw error;
    }
  }

  async function confirmDeletion() {
    if (!deletionPreview) return;
    const selected = [...deletionPreview.selected, ...deletionPreview.related.filter(item => relatedDeletionIds.includes(item.id))];
    try {
      const result = await api.deleteCharacterChats(selected.map(({ id, revision }) => ({ id, revision })), {
        preview_session_ids: deletionPreview.selected.map(item => item.id),
        preview_related_session_ids: deletionPreview.related.map(item => item.id),
      });
      if (removeSessions(result.deleted_session_ids)) resetDraft();
      await refreshSessions(characterId); await refreshShared();
    } catch (error) {
      if (error instanceof ApiRequestError && [404, 409].includes(error.status)) await refreshSessions(characterId);
      throw error;
    } finally {
      clearDeletionPreview();
    }
  }

  async function returnToBranchSource(branch: CharacterChatSession) {
    if (!branch.source_session_id || !confirmDiscard(branchDraft, ...sessionDrafts)) return;
    setBranchOrigin(undefined);
    try {
      const parent = await open(branch.source_session_id);
      resetDraft();
      if (branch.source_turn_id) {
        if (hasTurn(parent, branch.source_turn_id)) {
          setBranchOrigin(branch.source_turn_id);
        } else {
          setError('来源消息已撤回或被替换，已打开来源会话。');
        }
      }
    } catch (error) {
      if (error instanceof ApiRequestError && error.status === 404) {
        throw new Error('来源会话已删除或不可访问，当前分支仍可继续。');
      }
      throw error;
    }
  }

  function selectSession(id: string) {
    const sameSession = session?.id === id;
    if ((!newSession && sameSession) || !confirmDiscard(creationDraft, branchDraft, ...sameSession ? [] : sessionDrafts)) return;
    void run(async () => {
      cancelRestore();
      await open(id, { expectedCharacter: characterId });
      if (!sameSession) resetDraft();
    });
  }

  function confirmExit() {
    return confirmDiscard(creationDraft, branchDraft, ...sessionDrafts,
      creativeDraft ? '创作设置草稿' : undefined, replyDraft ? '回复草稿' : undefined);
  }

  return <div className="mx-auto max-w-6xl space-y-4">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <h1 className="text-2xl font-semibold">角色聊天</h1>
      <Button asChild variant="outline"><Link href="/character-library" onNavigate={event => {
        if (!confirmExit()) event.preventDefault();
      }}>管理角色</Link></Button>
    </div>
    {error && <p role="alert" className="rounded-lg border border-destructive p-3 text-destructive">{error}</p>}
    {!session && (draft || branchDraft) && <section aria-label="未发送的本机草稿" className="space-y-2 rounded-lg border p-3">
      <p>原会话已不可用。以下草稿仅供复制，刷新页面后会丢失。</p>
      {draft && <textarea aria-label={inputKind === 'story' ? '未发送的消息' : creativeInputLabels[inputKind]}
        className="w-full rounded-md border bg-background p-2" readOnly value={draft} />}
      {branch?.title && <Input aria-label="未保存的分支名称" readOnly value={branch.title} />}
      {branch?.hypothesis && <textarea aria-label="未保存的剧情前提" readOnly value={branch.hypothesis}
        className="w-full rounded-md border bg-background p-2" />}
      <Button variant="outline" onClick={() => { resetDraft(); setBranch(undefined); }}>丢弃本机草稿</Button>
    </section>}
    <ProactiveInbox key={historyRewrite} hiddenSessions={deletedInboxSessions} allowNavigation={id => {
      if (!newSession && session?.id === id) {
        if (!busy) void run(() => refreshSession(id));
        return false;
      }
      return confirmExit();
    }} />
    <div className="grid grid-cols-1 gap-5 wrap-anywhere md:grid-cols-[240px_minmax(0,1fr)]">
      <aside className="space-y-3">
        <Label htmlFor="chat-character">角色</Label>
        <select id="chat-character" disabled={busy} className="w-full rounded-md border bg-background p-2" value={characterId} onChange={event => {
          const nextCharacter = event.target.value;
          if (nextCharacter === characterId || !confirmExit()) return;
          cancelRestore();
          rememberChatLocation(nextCharacter);
          setError('');
          setCharacterId(nextCharacter);
        }}>
          <option value="" disabled>选择角色</option>
          {characters.map(character => <option key={character.id} value={character.id}>
            {character.settings.name}{character.source_update_available && ' · 作者有更新'}
          </option>)}
        </select>
        {moreCharacters && <Button variant="outline" disabled={busy} className="w-full" onClick={() => void run(async () => {
          const response = await api.listCharacterLibrary(characterOffset);
          setCharacters(previous => [...new Map([...previous, ...response.characters].map(item => [item.id, item])).values()]);
          setCharacterOffset(previous => previous + response.characters.length); setMoreCharacters(response.characters.length === 100);
        })}>加载更多角色</Button>}
        {!characters.length && <p className="text-sm text-muted-foreground">先在“我的角色”中创建或导入角色。</p>}
        <Button disabled={busy || !characterId} className="w-full" onClick={() => {
          if (!confirmDiscard(creationDraft, branchDraft)) return;
          setCreation(undefined);
          cancelRestore();
          rememberChatLocation(characterId);
          setUnopenedSession(undefined);
          resetCreation();
          setBranch(undefined);
          setNewSession(true); setContinuation(undefined); setAcceptChange(false); setSelectedShared([]);
        }}>新会话</Button>
        {characterId && <CreativeBranchTree key={characterId} characterId={characterId}
          activeId={newSession ? undefined : session?.id} disabled={busy} onOpen={selectSession}
          refreshKey={sessions.map(item => item.id).join(',')} />}
        <nav aria-label="会话列表" className="space-y-2">
          {sessions.map(item => <button key={item.id} disabled={busy} onClick={() => selectSession(item.id)}
            className={`w-full rounded-lg border p-3 text-left ${session?.id === item.id && !newSession ? 'bg-muted' : ''}`}>
            <span className="block">{item.title}</span>
            <span className="text-xs text-muted-foreground">{item.mode === 'branch' ? '假想分支' : item.mode === 'continuation' ? '延续关系' : '初识'} · 角色版本 {item.character_revision}</span>
          </button>)}
          {moreSessions && <Button variant="outline" disabled={busy} className="w-full" onClick={() => void run(async () => {
            const response = await api.listCharacterChats(characterId, sessionOffset);
            setSessions(previous => [...new Map([...previous, ...response.sessions].map(item => [item.id, item])).values()]);
            setSessionOffset(previous => previous + response.sessions.length); setMoreSessions(response.sessions.length === 100);
          })}>加载更多会话</Button>}
        </nav>
        {sessions.length > 0 && <details className="rounded-lg border p-3">
          <summary className="cursor-pointer text-sm">彻底删除会话</summary>
          <p className="my-2 text-xs text-muted-foreground">删除所选会话的消息、关系、记忆和共享入口。你可以先查看关联分支和副本，再决定删除范围。</p>
          {sessions.map(item => <label key={item.id} className="my-2 flex items-start gap-2 text-sm">
            <input type="checkbox" disabled={busy} checked={deleteSelection.includes(item.id)} onChange={event => {
              clearDeletionPreview();
              const checked = event.target.checked;
              setDeleteSelection(previous => checked ? [...previous, item.id] : previous.filter(id => id !== item.id));
            }} />
            <span>{item.title} · {item.mode === 'branch' ? '分支' : item.mode === 'continuation' ? '延续' : '初识'}</span>
          </label>)}
          {moreSessions && <p className="text-xs">更多会话可通过上方“加载更多会话”展开。</p>}
          <Button variant="outline" disabled={busy || !deleteSelection.length || deleteSelection.length > 100} onClick={() => void run(reviewDeletion)}>
            预览删除范围（{deleteSelection.length}）
          </Button>
          {deleteSelection.length > 100 && <p className="text-xs">每次最多删除 100 个会话。</p>}
          {deletionPreview && <section aria-label="删除范围" className="mt-3 space-y-2 rounded border p-3 text-sm">
            <p>已选：{deletionPreview.selected.map(item => item.title).join('、')}</p>
            {deletionPreview.related.length > 0 ? <fieldset disabled={busy} className="space-y-1">
              <legend>关联会话，可选择一并删除</legend>
              {deletionPreview.related.map(item => <label key={item.id} className="flex items-start gap-2">
                <input type="checkbox" checked={relatedDeletionIds.includes(item.id)} onChange={event => {
                  const checked = event.target.checked;
                  setRelatedDeletionIds(previous => checked ? [...previous, item.id] : previous.filter(id => id !== item.id));
                }} />
                <span>{item.title} · {item.mode === 'branch' ? '分支' : item.mode === 'continuation' ? '延续' : '记忆副本'}{item.character_id !== characterId && ' · 其他角色'}</span>
              </label>)}
            </fieldset> : <p>未发现关联分支或会话副本。</p>}
            <p>只删除本次勾选的会话，包括其中已撤回和替换的内容。未选的副本仍保留。</p>
            {deletionPreview.selected.length + relatedDeletionIds.length > 100 && <p>每次最多删除 100 个会话。</p>}
            <div className="flex flex-wrap gap-2">
              <Button variant="destructive" disabled={busy || deletionPreview.selected.length + relatedDeletionIds.length > 100} onClick={() => void run(confirmDeletion)}>
                永久删除 {deletionPreview.selected.length + relatedDeletionIds.length} 个会话
              </Button>
              <Button variant="ghost" disabled={busy} onClick={clearDeletionPreview}>取消</Button>
            </div>
          </section>}
        </details>}
      </aside>
      <section className="min-w-0 space-y-4">
        {restoring ? <p role="status">正在打开会话…</p> : unopenedSession ? (
          <Button disabled={busy} onClick={() => void run(() => enterCreatedSession(unopenedSession))}>重新打开会话</Button>
        ) : newSession ? <form className="space-y-4 rounded-xl border p-5" onChange={resetCreation} onSubmit={event => { event.preventDefault(); void run(async () => {
          if (!selectedCharacter || !canStart) return;
          await createSession({ character_id: characterId, title,
            ...(localOnly ? { network_policy: 'local_only' as const } : {}),
            expected_character_revision: preview?.character_revision ?? selectedCharacter.revision,
            ...(creation ? { creative: creation.config, hypothesis: creation.premise.trim() }
              : !source ? { shared_memory_ids: selectedShared.filter(id => sharedMemories.some(item => item.id === id)) } : {}),
            ...(preview && sourceSelection === 'none' ? { without_original_sources: true }
              : latestEdition && (sourceSelection === 'latest' || settingsChanged) ? { source_corpus_id: latestEdition.id } : {}),
            ...(preview ? { source_session_id: preview.source_session_id, source_revision: preview.source_revision, accept_settings_change: acceptChange,
              excluded_memory_ids: excludedMemories, reset_relationship: relationshipScope === 'reset',
              ...(relationshipScope === 'settings' ? { relationship_settings_only: true } : {}),
              ...(revisedSummary !== undefined ? { revised_relationship_summary: revisedSummary.trim() } : {}),
              inherit_history: inheritHistory } : {}) });
        }); }}>
          <h2 className="text-lg font-medium">开始新的对话</h2>
          <label className="flex items-center gap-2"><input type="checkbox" checked={localOnly} disabled={busy} onChange={event => setLocalOnly(event.target.checked)} />仅使用本地模型</label>
          <p className="text-sm text-muted-foreground">开启后，聊天内容只交给管理员配置的本地模型；云端记忆、关系和摘要处理会跳过。继承仅本地会话或其共享记忆时自动保留此限制。</p>
          <Label htmlFor="chat-title">会话名称</Label><Input id="chat-title" required maxLength={100} value={title} onChange={event => setTitle(event.target.value)} disabled={busy} />
          <Label htmlFor="chat-source">关系起点</Label>
          <select id="chat-source" className="w-full rounded-md border bg-background p-2" disabled={busy} value={creation ? 'creative' : source} onChange={event => {
            if (!confirmDiscard(creationDraft)) return;
            const independent = event.target.value === 'creative';
            setCreation(independent ? { premise: '', config: DEFAULT_CREATIVE } : undefined);
            if (independent) setSelectedShared([]);
            const selected = sessions.find(item => item.id === event.target.value);
            setContinuation(selected && { id: selected.id, title: selected.title });
            setAcceptChange(false);
          }}>
            <option value="">从初识开始</option>
            <option value="creative">独立创作（不继承私人记忆）</option>
            {continuation && !sessions.some(item => item.id === source) &&
              <option value={source}>延续「{continuation.title}」</option>}
            {sessions.filter(item => item.mode !== 'branch').map(item => <option key={item.id} value={item.id}>延续「{item.title}」</option>)}
          </select>
          {creation && <>
            <Label htmlFor="creative-premise">剧情前提</Label>
            <textarea id="creative-premise" required maxLength={8000} disabled={busy} rows={3} className="w-full rounded-md border bg-background p-3"
              value={creation.premise} onChange={event => setCreation({ ...creation, premise: event.target.value })} />
            <CreativeSettings value={creation.config} disabled={busy} onChange={config => setCreation({ ...creation, config })} />
            {!completeSettings(creation.config) && <p role="status">请补全每条设定的标题和正文。</p>}
          </>}
          {!source && !creation && <details className="space-y-2 rounded-lg border p-3">
            <summary className="cursor-pointer">选择带入共享记忆（默认不带入）</summary>
            <p className="text-sm text-muted-foreground">仅供你自己的角色会话使用。取消共享只阻止之后带入，已经复制到其他会话的记忆需在对应会话中删除。</p>
            {sharedMemories.map(item => <div key={item.id} className="flex items-start justify-between gap-2 py-2">
              <label className="flex gap-2 text-sm"><input type="checkbox" disabled={busy} checked={selectedShared.includes(item.id)} onChange={event => setSelectedShared(previous => event.target.checked ? [...previous, item.id] : previous.filter(id => id !== item.id))} /><MemoryContent memory={item.memory} /></label>
              <Button type="button" size="sm" variant="ghost" disabled={busy} onClick={() => void run(async () => {
                await api.unshareChatMemory(item.id);
                ++sharedRequest.current;
                setSharedMemories(previous => previous.filter(memory => memory.id !== item.id));
                setSelectedShared(previous => previous.filter(id => id !== item.id));
              })}>取消共享</Button>
            </div>)}
            {!sharedMemories.length && <p className="text-sm">尚无共享记忆，可在已有会话的记忆面板中选择共享。</p>}
            <Button type="button" variant="outline" disabled={busy} onClick={() => void run(refreshShared)}>刷新共享列表</Button>
            {moreShared && <Button type="button" variant="ghost" disabled={busy}
              onClick={() => void run(() => refreshShared(sharedMemories.length))}>加载更多共享记忆</Button>}
          </details>}
          {source && <Button type="button" variant="outline" disabled={busy} onClick={() => void run(async () => {
            const selected = new Map(preview?.memories.filter(memory => !excludedMemories.includes(memory.id))
              .map(memory => [memory.id, memory.content]));
            setAcceptChange(false);
            const request = ++previewRequest.current;
            setPreviewNeedsRefresh(true);
            const updated = await api.getContinuationPreview(source);
            if (request !== previewRequest.current) return;
            const changed = updated.source_revision !== preview?.source_revision
              || updated.character_revision !== preview?.character_revision
              || updated.relationship.summary !== preview?.relationship.summary;
            if (changed && revisionDraft !== updated.relationship.summary && !confirmDiscard(summaryDraft)) {
              setError('来源已更新，已保留当前修订。请先复制需要的内容，再刷新继承预览。');
              return;
            }
            setExcludedMemories(updated.memories.filter(memory => selected.get(memory.id) !== memory.content)
              .map(memory => memory.id));
            if (sourceSelection === 'latest' && latestEdition?.id !== updated.latest_source_corpus?.id) {
              setSourceSelection('default');
            }
            if (changed) setRevisionDraft(undefined);
            setPreview(updated);
            setPreviewNeedsRefresh(false);
          })}>刷新继承预览</Button>}
          {sourceRevoked && <fieldset className="space-y-2 rounded-lg border p-3 text-sm" disabled={busy}>
            <legend>原会话绑定的资料版本已撤销</legend>
            <p>请选择新会话使用的资料。原会话中已保存的出处仍可查看。</p>
            {latestEdition && <label className="flex items-start gap-2">
              <input type="radio" name="continuation-sources" checked={sourceSelection === 'latest'} onChange={() => setSourceSelection('latest')} />
              在新会话中使用最新资料版本
              {latestEdition.index_status !== 'completed' && (latestEdition.index_status === 'failed' ? '（索引处理失败）' : '（索引尚未就绪）')}
            </label>}
            <label className="flex items-start gap-2">
              <input type="radio" name="continuation-sources" checked={sourceSelection === 'none'} onChange={() => setSourceSelection('none')} />
              不使用原作资料
            </label>
          </fieldset>}
          {!sourceRevoked && preview && latestEdition && preview.source_corpus_id !== latestEdition.id && <div className="space-y-2 rounded-lg border p-3 text-sm">
            {settingsChanged ? <p>延续到新角色设定时，将使用与它对应的资料版本。</p> : <label className="flex items-start gap-2">
              <input type="checkbox" checked={sourceSelection === 'latest'} disabled={busy} onChange={event => setSourceSelection(event.target.checked ? 'latest' : 'default')} />
              在新会话中使用最新资料版本
            </label>}
            <p>资料发布于 {new Date(latestEdition.created_at).toLocaleString()}。{latestEdition.index_status === 'completed' ? '索引已就绪。'
              : latestEdition.index_status === 'failed' ? '索引处理失败，请在“我的角色”中找到该资料版本并选择“重试处理”。'
              : '索引尚未就绪，使用该版本的会话需等待索引完成后才能发送。'}原会话继续使用原来的版本。</p>
          </div>}
          {preview && <details className="rounded-lg border p-3" open={settingsChanged}>
            <summary className="cursor-pointer">查看设定差异，选择要带入的关系、记忆和对话</summary>
            {Object.entries(preview.changes).map(([field, change]) => <div key={field} className="my-3 space-y-1">
              <p className="font-medium">{({ name: '名字', persona: '人物设定', greeting: '开场白', scenario: '初始场景', relationships: '人物关系', examples: '示范对话', reference_text: '参考资料' } as Record<string, string>)[field] || field}</p>
              <pre className="whitespace-pre-wrap break-words text-sm">原设定：{typeof change.previous === 'string' ? change.previous : JSON.stringify(change.previous, null, 2)}</pre>
              <pre className="whitespace-pre-wrap break-words text-sm">新设定：{typeof change.next === 'string' ? change.next : JSON.stringify(change.next, null, 2)}</pre>
            </div>)}
            {!Object.keys(preview.changes).length && <p className="my-2 text-sm">设定内容没有变化。</p>}
            <p className="text-sm">关系记录：{preview.relationship.summary || '暂无关系摘要'}</p>
            {preview.relationship.dimensions && <p className="text-sm">{describeRelationshipDimensions(preview.relationship.dimensions)}</p>}
            <fieldset disabled={busy} className="my-3 space-y-2 text-sm">
              <legend className="font-medium">关系继承范围（当前为{relationshipStages[preview.relationship.stage]}）</legend>
              <label className="flex items-start gap-2"><input type="radio" name="relationship-scope" checked={relationshipScope === 'full'} onChange={() => setRelationshipScope('full')} />保留完整关系，包括摘要、引文和待确认建议</label>
              <label className="flex items-start gap-2"><input type="radio" name="relationship-scope" checked={relationshipScope === 'settings'} onChange={() => setRelationshipScope('settings')} />只保留熟悉程度、语气和话题偏好</label>
              {settingsChanged && <label className="flex items-start gap-2"><input type="radio" name="relationship-scope" checked={relationshipScope === 'revised'} onChange={() => setRelationshipScope('revised')} />修订后带入，保留熟悉程度、语气和话题偏好</label>}
              {revisedSummary !== undefined && <div className="space-y-2">
                <Label htmlFor="revised-relationship-summary">新会话的关系摘要</Label>
                <textarea id="revised-relationship-summary" required maxLength={2000} rows={4} className="w-full rounded-md border bg-background p-2" value={revisedSummary} onChange={event => setRevisionDraft(event.target.value)} />
                <p className="text-muted-foreground">请删去与新设定冲突的内容。原会话保持不变，旧引文和待确认建议不会带入。</p>
              </div>}
              <label className="flex items-start gap-2"><input type="radio" name="relationship-scope" checked={relationshipScope === 'reset'} onChange={() => setRelationshipScope('reset')} />重置关系状态</label>
            </fieldset>
            <p className="my-2 text-sm">选择要带入的记忆，可取消与新设定冲突的内容：</p>
            <ul className="space-y-2 text-sm">{preview.memories.map(memory => <li key={memory.id}>
              <label className="flex items-start gap-2"><input type="checkbox" disabled={busy} checked={!excludedMemories.includes(memory.id)} onChange={event => setExcludedMemories(previous => event.target.checked ? previous.filter(id => id !== memory.id) : [...previous, memory.id])} /><MemoryContent memory={memory} /></label>
            </li>)}</ul>
            <label className="my-2 flex items-start gap-2 text-sm"><input type="checkbox" disabled={busy} checked={inheritHistory} onChange={event => setInheritHistory(event.target.checked)} />带入原始对话文字</label>
            <p className="text-sm text-muted-foreground">关系、记忆和原始对话分别选择。{relationshipScope === 'full' && '完整关系里的摘要和引文可能提及未勾选的记忆。'}{inheritHistory && '原始对话仍可能提及旧关系或未勾选的记忆。'}这些选择只影响新会话。</p>
          </details>}
          {settingsChanged && <label className="flex items-start gap-2 rounded-lg border p-3 text-sm">
            <input type="checkbox" checked={acceptChange} disabled={busy} onChange={event => setAcceptChange(event.target.checked)} />
            角色设定从版本 {preview?.previous_character_revision} 更新为 {preview?.character_revision}。确认使用所展示的新设定，并按上方选择继承关系、记忆与对话。
          </label>}
          <Button disabled={!canStart}>{creation ? '开始创作' : '开始聊天'}</Button>
        </form> : session && <>
          {staleSnapshot ? <div className="space-y-2">
            <p role="alert">{polling && pollError ? pollError : `${staleSnapshot}，暂时无法读取最新会话。请刷新会话，无需重复操作。`}</p>
            <Button disabled={busy} onClick={() => void run(() => refreshSession(session.id))}>刷新会话</Button>
          </div> : <>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-lg font-medium">{session.title}</h2>
            <p className="text-sm text-muted-foreground">{session.network_policy === 'local_only' ? '仅使用本地模型 · 未配置本地辅助模型时，记忆、关系和摘要需手动管理' : '允许使用已配置的云端模型'}</p>
            {turns.length > 0 && <Button disabled={busy} variant="outline" onClick={() => messageInput.current?.focus()}>跳到输入框</Button>}
            <Button disabled={busy} variant="outline" onClick={() => void run(() => refreshSession(session.id))}>刷新会话</Button>
            {session.mode === 'branch' && session.source_turn_id && <Button disabled={busy} variant="outline"
              onClick={() => { if (session.source_turn_id) focusTurn(session.source_turn_id); }}>查看分支起点</Button>}
            {session.mode === 'branch' && session.source_session_id && <Button disabled={busy} variant="outline"
              onClick={() => void run(() => returnToBranchSource(session))}>返回来源会话</Button>}
            {session.mode !== 'branch' && <Button disabled={busy} variant="outline" onClick={() => {
              if (!confirmDiscard(branchDraft)) return;
              setBranch(undefined);
              resetCreation();
              setContinuation({ id: session.id, title: session.title }); setNewSession(true);
            }}>延续此会话</Button>}
          </div>
          {session.hypothesis && <p className="rounded-lg bg-muted p-3">剧情假设：{session.hypothesis}</p>}
          {session.state.creative && <CreativeExport key={session.id} session={session} disabled={busy || generating} />}
          {session.state.creative && <form key={`settings:${session.id}`} className="space-y-2" onSubmit={event => {
            event.preventDefault();
            if (!creativeDraft || !canSaveSettings) return;
            void run(async () => {
              const saved = await saveCreativeDraft(session,
                api.updateCreativeSettings(session.id, creativeDraft.revision, creativeDraft.config));
              setCreativeDraft(undefined);
              await refreshSettings(saved, '创作设置');
            });
          }}>
            <CreativeSettings saved={session.state.creative} value={creativeDraft?.config ?? session.state.creative}
              knowledge={staleSettings ? undefined : session.state.cast_knowledge} onSource={focusTurn}
              disabled={working || replyDraft !== undefined || generating}
              onChange={config => setCreativeDraft(JSON.stringify(config) === JSON.stringify(session.state.creative)
                ? undefined : { revision: creativeDraft?.revision ?? session.revision, config })} />
            {creativeDraft && <div className="flex flex-wrap items-center gap-2">
              {staleSettings
                ? <p role="alert" className="text-sm">会话已更新，当前设置草稿无法保存。请先复制需要保留的内容，再放弃更改并核对最新设置。</p>
                : <p role="status" className="text-sm">{completeSettings(creativeDraft.config)
                  ? '请先保存或放弃创作设置，再发送消息或切换会话。' : '请补全每条设定的标题和正文。'}</p>}
              <Button disabled={!canSaveSettings}>保存创作设置</Button>
              <Button type="button" variant="ghost" disabled={working} onClick={() => setCreativeDraft(undefined)}>放弃更改</Button>
            </div>}
          </form>}
          {session.mode !== 'branch' && <ProactivePanel key={session.id} sessionId={session.id}
            historyRewrite={historyRewrite} onMissing={dismissMissing} />}
          {session.state.creative && snapshot?.creative_summary &&
            <CreativeSummary key={`${session.id}:${session.revision}`} snapshot={snapshot}
              disabled={busy || generating} onUpdate={applySnapshot} />}
          {session.state.creative ? <CreativeSummaryReview session={session} turns={turns} onSource={focusTurn} />
            : !!session.state.summaries?.length && <details className="rounded-lg border p-4">
            <summary className="cursor-pointer">对话摘要 · {session.state.summaries.length} 段</summary>
            <p className="my-2 text-xs text-muted-foreground">摘要用于衔接较早对话，是模型概括，可展开原话核对。</p>
            {session.state.summaries.map((segment, index) => <details key={`${segment.source_request_id}-${index}`} className="my-2 rounded border p-3">
              <summary className="cursor-pointer whitespace-pre-wrap text-sm">{segment.summary}</summary>
              {segment.evidence.map((item, evidenceIndex) => <blockquote key={evidenceIndex} className="my-2 border-l-2 pl-3 text-sm">
                {item.role === 'user' ? '你' : '角色'}：{item.quote}
              </blockquote>)}
            </details>)}
          </details>}
          <details className="rounded-lg border p-4">
            <summary className="cursor-pointer">关系记录 · {relationshipStages[session.state.relationship.stage]}</summary>
            {editWarning ? <p role="status" className="my-2 text-sm">{editWarning}</p>
              : turns.length > 0 && !failedStage && session.state.relationship_processing === 'failed' && <p role="status" className="my-2 text-sm">本轮未能更新关系，已保留原关系和对话。</p>}
            {session.state.relationship_processing === 'disabled' && <p className="my-2 text-sm text-muted-foreground">服务端尚未启用自动关系更新，当前可手动调整。</p>}
            {session.state.relationship.evidence?.map((item, index) => <blockquote key={index} className="my-2 border-l-2 pl-3 text-sm">{item.role === 'user' ? '你' : '角色'}：{item.quote}</blockquote>)}
            {session.state.relationship_proposal && <div className="my-3 space-y-2 rounded-md border p-3">
              <p className="font-medium">关系变化建议 · 待你确认</p>
              <p className="text-sm">建议熟悉程度为{relationshipStages[session.state.relationship_proposal.stage]}。接受后才会生效。</p>
              {(session.state.relationship.dimensions || session.state.relationship_proposal.dimensions) &&
                <p className="text-sm">{describeRelationshipDimensions(session.state.relationship_proposal.dimensions)}</p>}
              <p className="whitespace-pre-wrap text-sm">{session.state.relationship_proposal.summary}</p>
              {session.state.relationship_proposal.evidence.map((item, index) => <blockquote key={index} className="border-l-2 pl-3 text-sm">{item.role === 'user' ? '你' : '角色'}：{item.quote}</blockquote>)}
              <div className="flex gap-2">{[true, false].map(accept => <Button key={String(accept)} disabled={busy} variant={accept ? 'default' : 'outline'} onClick={() => void run(async () => {
                const saved = await api.resolveChatRelationshipProposal(session.id, session.revision, session.state.relationship_proposal!.id, accept);
                await refreshSettings(saved);
              })}>{accept ? '接受建议' : '保留原关系'}</Button>)}</div>
            </div>}
            <p className="my-3 text-sm text-muted-foreground">记录目前的相处状态与共同经历。调整绑定当前对话位置，撤回到此前会恢复当时的关系；已有分支保持独立。人物仍保有自己的立场。</p>
            <form className="space-y-2" onSubmit={event => {
              event.preventDefault();
              if (conflicts.length) return;
              void run(async () => {
                const saved = await api.updateChatRelationship(session.id, session.revision, relationshipStage, relationshipSummary, relationshipDimensions);
                resetRelationshipDraft();
                await refreshSettings(saved);
              });
            }}>
              <Label htmlFor="relationship-stage">熟悉程度</Label>
              <select id="relationship-stage" className="w-full rounded-md border bg-background p-2" disabled={busy} value={relationshipStage} onChange={event => changeRelationship('stage', event.target.value as typeof relationshipStage)}>
                {Object.entries(relationshipStages).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
              </select>
              <Label htmlFor="relationship-tone">交流语气</Label>
              <select id="relationship-tone" className="w-full rounded-md border bg-background p-2" disabled={busy}
                value={relationshipDimensions.tone ?? ''} onChange={event => {
                  changeRelationship('tone', (event.target.value || null) as Required<CharacterChatRelationshipDimensions>['tone']);
                }}>
                <option value="">随人物和情境</option>
                {Object.entries(relationshipTones).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
              </select>
              <Label htmlFor="relationship-initiative">聊天中的话题推进</Label>
              <select id="relationship-initiative" className="w-full rounded-md border bg-background p-2" disabled={busy}
                value={relationshipDimensions.initiative ?? ''} onChange={event => {
                  changeRelationship('initiative', (event.target.value || null) as Required<CharacterChatRelationshipDimensions>['initiative']);
                }}>
                <option value="">随人物和情境</option>
                {Object.entries(relationshipInitiatives).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
              </select>
              <Label htmlFor="relationship-summary">关系摘要</Label>
              <textarea id="relationship-summary" disabled={busy} maxLength={2000} rows={3} className="w-full rounded-md border bg-background p-2" value={relationshipSummary} onChange={event => changeRelationship('summary', event.target.value)} />
              {!!conflicts.length && <div role="alert" className="text-sm">
                <p>{conflicts.join('、')}已在编辑期间更新。请先复制需要保留的草稿，再核对最新值。</p>
                <Button type="button" variant="outline" disabled={busy} onClick={resolve}>冲突项使用最新值</Button>
              </div>}
              <Button disabled={busy || !!conflicts.length}>保存关系记录</Button>
            </form>
          </details>
          <details ref={memoryPanel} className="scroll-mt-4 rounded-lg border p-4">
            <summary className="cursor-pointer">会话记忆（{session.state.memories.length}）</summary>
            {editWarning ? <p role="status" className="my-2 text-sm">{editWarning}</p>
              : turns.length > 0 && !failedStage && session.state.memory_processing === 'failed' && <p role="status" className="my-2 text-sm">本轮未能自动保存记忆，对话已保存。可以手动补充记忆。</p>}
            {session.state.memory_processing === 'disabled' && <p className="my-2 text-sm text-muted-foreground">服务端尚未启用自动记忆，当前可手动管理。</p>}
            <p className="my-3 text-sm text-muted-foreground">修改仅作用于当前会话，已有分支保持独立。删除记忆不会删除原始聊天文字。手动添加的记忆绑定当前对话位置，撤回到此前会移除它。</p>
            {session.mode !== 'branch' && session.state.memories.some(memory => memory.status === 'confirmed') &&
              (enrichmentPending || enrichmentRetryable) && <p className="my-2 text-sm" role="status">
                {enrichmentPending ? '后台正在整理，完成后即可共享记忆。' : '请先重试后台整理，完成后即可共享记忆。'}
              </p>}
            {selectedMemories && <div className="mb-2 flex flex-wrap items-center gap-2 text-sm">
              只看所选消息的记忆
              <Button variant="link" size="sm" onClick={() => setMemoryTurn(undefined)}>查看全部记忆</Button>
            </div>}
            <MemoryList key={selectedMemories ? memoryTurn : session.id} memories={selectedMemories ?? session.state.memories}>
              {renderMemoryActions}
            </MemoryList>
            <form className="mt-3 space-y-2" onSubmit={event => {
              event.preventDefault();
              if (!staleMemory) void run(() => saveMemory(session, memoryDraft, { memoryId: memoryEditing?.id, fromEditor: true }));
            }}>
              <Label htmlFor="memory-content">{memoryEditing ? '纠正记忆内容' : '添加会话记忆'}{editingExcerpt && ` · 「${editingExcerpt}」`}</Label>
              <textarea ref={memoryInput} id="memory-content" required maxLength={2000} disabled={busy} rows={2} className="w-full rounded-md border bg-background p-2" value={memoryDraft} onChange={event => setMemoryDraft(event.target.value)} />
              {staleMemory && <p role="alert" className="text-sm text-destructive">原记忆已修改或移除。请先复制草稿，再取消编辑并核对最新记忆。</p>}
              <Button disabled={busy || staleMemory || !memoryDraft.trim()}>保存记忆</Button>
              {memoryEditing && <Button type="button" variant="ghost" disabled={busy} onClick={() => { setMemoryEditing(undefined); setMemoryDraft(''); }}>取消</Button>}
            </form>
          </details>
          {sourceExcerpt && <aside className="space-y-2 rounded-lg border p-4" aria-label="记忆来源对话">
            <p className="font-medium">来源会话：{sourceExcerpt.title}</p>
            <p className="whitespace-pre-wrap">你：{sourceExcerpt.message}</p>
            <p className="whitespace-pre-wrap">角色：{sourceExcerpt.reply}</p>
            <Button variant="ghost" onClick={() => setSourceExcerpt(undefined)}>关闭来源预览</Button>
          </aside>}
          <ChatTranscript session={session} turns={turns} busy={busy}
            turnMemories={turnMemories} onMemories={showMemories}
            onBranch={startBranch} onEdit={editTurn} onRetract={retractTurn} />
          {endingInSummary && <p className="text-sm text-muted-foreground">
            编辑末轮、重新生成或切换回复会移除本轮所在的整段剧情摘要及其中的知情线索。切回原回复也不会恢复。分叉前可先重新整理剧情。
          </p>}
          {ending && !replyDraft && <fieldset disabled={busy || generating || !!editing || !!branch}
            className="flex flex-wrap gap-2">
            <legend className="sr-only">末轮回复</legend>
            <Button variant="outline" onClick={() => setReplyDraft({ turnId: ending.id, text: ending.reply })}>编辑回复</Button>
            <Button variant="outline" onClick={() => void generate(true)}>重新生成</Button>
            {ending.can_restore_reply && ending.replaces_turn_id && <Button variant="outline" onClick={() => {
              const previous = ending.replaces_turn_id;
              if (previous && confirmEndingChange('恢复上一版回复', '当前回复将保留为可切换的上一版。')) {
                void run(() => reviseReply({ restore_turn_id: previous }), setMessageError);
              }
            }}>恢复上一版回复</Button>}
          </fieldset>}
          {replyDraft && <form className="space-y-3 rounded-xl border p-4" onSubmit={event => {
            event.preventDefault();
            if (canSaveReply && confirmEndingChange('保存回复')) {
              void run(() => reviseReply({ reply: replyDraft.text }), setMessageError);
            }
          }}>
            <Label htmlFor="creative-reply">编辑末轮回复</Label>
            <textarea id="creative-reply" autoFocus required maxLength={32000} rows={8} disabled={working}
              className="w-full rounded-md border bg-background p-3" value={replyDraft.text}
              onChange={event => setReplyDraft({ ...replyDraft, text: event.target.value })} />
            {staleReply
              ? <p role="alert">末轮已变化，无法保存到新回复。请复制需要保留的草稿，再取消编辑。</p>
              : <p className="text-sm text-muted-foreground">手动修改后将移除该回复的原作引文标记，可切换回上一版。</p>}
            <Button disabled={!canSaveReply}>保存回复</Button>
            <Button type="button" variant="ghost" disabled={working} onClick={() => setReplyDraft(undefined)}>取消编辑回复</Button>
          </form>}
          {branch && <form key={branch.turnId} className="space-y-3 rounded-lg border p-4" onChange={resetCreation} onSubmit={event => {
            event.preventDefault();
            if (staleBranch) return;
            void run(() => createSession({ character_id: characterId, title: branch.title.trim() || defaultBranchTitle,
              source_session_id: session.id, source_revision: session.revision, source_turn_id: branch.turnId, hypothesis: branch.hypothesis }));
          }}>
            {staleBranch && <p role="alert">分支起点已撤回或被替换，无法保存。请先复制草稿，再选择新的起点。</p>}
            {!staleBranch && session.state.creative && session.baseline.history.some(turn => turn.id === branch.turnId) &&
              <p className="text-sm text-muted-foreground">新分支沿用这条消息当时的设定。若当时还没开始创作，将创建普通假想分支，不带入后来的人物卡和知情线索。</p>}
            <Label htmlFor="branch-title">分支名称（可选）</Label>
            <Input id="branch-title" name="branchTitle" maxLength={100} disabled={busy} placeholder={defaultBranchTitle}
              readOnly={staleBranch} value={branch.title} onChange={event => setBranch({ ...branch, title: event.target.value })} />
            <Label htmlFor="chat-hypothesis">这个分支有什么不同？</Label>
            <textarea ref={hypothesisInput} autoFocus id="chat-hypothesis" required maxLength={8000} disabled={busy} rows={3} className="w-full rounded-md border bg-background p-3" readOnly={staleBranch} value={branch.hypothesis} onChange={event => setBranch({ ...branch, hypothesis: event.target.value })} />
            <div className="flex gap-2"><Button disabled={busy || staleBranch}>保存并进入分支</Button><Button type="button" variant="ghost" disabled={busy} onClick={() => setBranch(undefined)}>取消</Button></div>
          </form>}
          {messageError && !(polling && pollError && messageError === recoveryError) &&
            <p role="alert" className="rounded-lg border border-destructive p-3 text-destructive">{messageError}</p>}
          {watchedRequest && <GenerationDraft key={`${session.id}:${watchedRequest}`}
            sessionId={session.id} requestId={watchedRequest} previousAttempt={previousAttempt} />}
          {polling && pollError && <p role="alert" className="rounded-lg border border-destructive p-3 text-sm">{pollError}</p>}
          {enrichmentPending && !(polling && pollError) && <p role="status" className="rounded-lg border p-3 text-sm">回复已保存，正在整理记忆、关系和对话摘要。你可以先输入下一条，整理结束后即可发送。</p>}
          {enrichmentRetryable && <div role="status" className="space-y-2 rounded-lg border p-3 text-sm">
            <p>回复已保存。{failedStep ? `本轮后台整理在「${failedStep}」时失败，整理结果未写入。` : '本轮后台整理失败。'}要补充这轮的记忆、关系和摘要，请在继续聊天前重试，无需重发消息。</p>
            <Button variant="outline" disabled={busy} onClick={() => run(async () => {
              try {
                await api.retryChatEnrichment(session.id, session.revision);
              } catch (error) {
                const status = error instanceof ApiRequestError ? error.status : undefined;
                if (status !== undefined && status < 500 && status !== 408 && status !== 409) throw error;
                setPollError(status === 409
                  ? '会话已变化，正在核对最新整理状态。'
                  : '暂时无法确认后台重试是否已受理，正在查询整理进度。');
              }
              // Another tab may have retried already. Reconcile without resubmitting.
              setSnapshot(current => current?.session === session
                ? { ...current, enrichment_pending: true, enrichment_retryable: false }
                : current);
            }, setMessageError)}>重试后台整理</Button>
          </div>}
          {snapshot.generation_queued && !watchedRequest && <p role="status" className="rounded-lg border p-3">正在排队，开始生成后会自动更新。</p>}
          {!snapshot.generation_queued && generation && previousAttempt === undefined && <div role={failure ? 'alert' : 'status'} className="space-y-2 rounded-lg border p-3">
            <p>{generation.status === 'running'
              ? `正在等待正式回复，可以先离开页面。如果到 ${new Date(generation.lease_until * 1000).toLocaleTimeString('zh-CN', { hour12: false })} 仍未收到回复，可恢复原消息后重试。`
              : `${failure || '上次生成未完成。'}可恢复原消息后重试。`}</p>
            {session.source_corpus_id && (generation.error_code === 'source_index_failed' || generation.error_code === 'source_index_pending') &&
              <CharacterSourceRetry key={`${session.id}:${generation.request_id}:${generation.attempt}`}
                session={session} failed={generation.error_code === 'source_index_failed'} busy={busy} run={run} />}
            {generation.body && <p className="max-h-32 overflow-auto whitespace-pre-wrap break-words text-sm">
              {session.state.creative && `${creativeInputLabels[generation.body.input_kind ?? 'story']} · `}{generation.body.message}
            </p>}
            {generation.status !== 'running' && generation.body && <Button disabled={busy} variant="outline" onClick={() => {
              const body = generation.body;
              if (!body || !confirmDraftChange(draft, body, '用上次未完成的消息替换当前草稿？')) return;
              restoreDraft(session.id, body);
              messageInput.current?.focus();
            }}>恢复到输入框</Button>}
          </div>}
          </>}
          <form className="space-y-3 rounded-xl border p-4" onSubmit={event => {
            event.preventDefault();
            void sendMessage(event.currentTarget);
          }}>
            {session.state.creative && <>
              <Label htmlFor="creative-input-kind">输入类型</Label>
              <select id="creative-input-kind" className="w-full rounded-md border bg-background p-2"
                value={inputKind} disabled={busy || !!editing} onChange={event => setInputKind(event.target.value as typeof inputKind)}>
                {Object.entries(creativeInputLabels).map(([kind, label]) => <option key={kind} value={kind}
                  disabled={kind === 'source' && sourceUnavailable}>{label}</option>)}
              </select>
              <p className="text-sm text-muted-foreground">
                剧情输入和作者指令会推进剧情。剧情讨论和原作查询仅供参考，不进入后续剧情。
                {sourceUnavailable && '使用原作查询需绑定资料并开启原作检索。'}
              </p>
            </>}
            <Label htmlFor="chat-message">{editing ? '编辑消息并替换后续走向' : '发送消息'}</Label>
            {unchangedQuestion && <p className="text-sm text-muted-foreground">请修改问题后再提交。</p>}
            {editMissing
              ? <p role="alert" className="text-sm text-destructive">原消息已撤回或被替换，无法保存此次编辑。请先复制需要保留的文字，再取消编辑。</p>
              : editing && <p className="text-sm text-muted-foreground">生成成功后，原消息及后续对话会退出当前走向。</p>}
            <textarea ref={messageInput} id="chat-message" required maxLength={8000} disabled={busy} rows={4} className="w-full rounded-md border bg-background p-3" value={draft} onChange={event => setDraft(event.target.value)} />
            <div className="flex gap-2"><Button disabled={busy || !canSend}>{working ? '正在处理…' : editing ? '保存并继续' : '发送'}</Button>
              {editing && <Button type="button" variant="ghost" disabled={busy} onClick={() => resetDraft()}>取消编辑</Button>}
            </div>
          </form>
        </>}
      </section>
    </div>
  </div>;
}
