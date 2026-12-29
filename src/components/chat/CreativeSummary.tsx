import { useEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/button';
import type { CharacterChatSnapshot } from '@/hooks/useCharacterChatGeneration';
import { api, ApiRequestError } from '@/lib/api';

const availability = {
  disabled: '后台整理或摘要功能未开启。',
  local_only: '仅本地会话无法使用当前摘要服务。',
  unavailable: '摘要服务暂不可用。',
  ready: '每积累 6 轮未整理的剧情会自动整理一次，也可提前手动整理。',
};

export function CreativeSummary({ snapshot, disabled, onUpdate }: {
  snapshot: CharacterChatSnapshot;
  disabled: boolean;
  onUpdate: (snapshot: CharacterChatSnapshot) => void;
}) {
  const { session, creative_summary: summary, enrichment_pending: pending, enrichment_retryable: failed } = snapshot;
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');
  const request = useRef<AbortController | null>(null);
  useEffect(() => () => request.current?.abort(), []);
  if (!summary) return null;

  async function enqueue(signal: AbortSignal) {
    try {
      const saved = await api.summarizeCreativeChat(session.id, session.revision);
      if (saved.id === session.id && saved.state.summary_processing === 'pending' && saved.revision === session.revision + 1) {
        // Enqueue only changes task status. Verified clues are derived on snapshot reads.
        const state = { ...saved.state, cast_knowledge: session.state.cast_knowledge };
        return { ...snapshot, session: { ...saved, state }, generation: null, enrichment_pending: true, enrichment_retryable: false };
      }
    } catch (cause) {
      if (signal.aborted) throw cause;
      const status = cause instanceof ApiRequestError ? cause.status : undefined;
      setError(status === 409 ? '会话已变化，请核对最新状态。' : '提交剧情整理失败，请重试。');
    }
    // A lost receipt can still mean the task is queued. Read once without resubmitting.
    return api.getCharacterChat(session.id, signal, undefined, snapshot.turns);
  }

  async function submit() {
    if (request.current) return;
    const controller = new AbortController();
    request.current = controller;
    setSubmitting(true);
    setError('');
    try {
      const latest = await enqueue(controller.signal);
      if (!controller.signal.aborted) onUpdate(latest);
    } catch {
      if (!controller.signal.aborted) setError('无法核对剧情摘要状态，请刷新会话后再试。');
    } finally {
      request.current = null;
      if (!controller.signal.aborted) setSubmitting(false);
    }
  }

  const count = summary.pending_turns;
  return <section aria-label="剧情摘要" className="space-y-2 rounded-lg border p-4 text-sm">
    <p className="font-medium">剧情摘要{summary.status === 'ready' && ` · ${count >= 6 ? '至少 6' : count} 轮待整理`}</p>
    <p className="text-muted-foreground">作者指令生成的剧情正文可纳入摘要，指令本身、剧情讨论和原作查询不进入摘要。{availability[summary.status]}</p>
    {pending && <p role="status">正在整理剧情。可继续创作，提交新内容后旧任务会失效。</p>}
    {failed && <p role="alert">剧情摘要整理失败，已保存的回复不受影响，可继续创作。</p>}
    {error && <p role="alert" className="text-destructive">{error}</p>}
    {summary.status === 'ready' && count > 0 &&
      <Button variant="outline" disabled={disabled || pending || submitting} onClick={submit}>
        {submitting ? '正在提交…' : failed || error ? '重试剧情整理' : '整理剧情'}
      </Button>}
  </section>;
}
