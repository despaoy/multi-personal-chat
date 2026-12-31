import { memo, useEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/button';
import type { CharacterChatSnapshot } from '@/hooks/useCharacterChatGeneration';
import { api, ApiRequestError } from '@/lib/api';
import type { CharacterChatSession, CharacterChatTurn } from '@/lib/api-contracts';

const availability = {
  disabled: '后台整理或摘要功能未开启。',
  local_only: '仅本地会话无法使用当前摘要服务。',
  unavailable: '摘要服务暂不可用。',
  ready: '每积累 6 轮未整理的剧情会自动整理一次，也可提前手动整理。',
};

// A later price like 25元 can also occur inside an earlier 125元 or 1.25元.
function quotePosition(text: string, quote: string, wholeSentence: boolean) {
  const first = text.indexOf(quote);
  if (first === text.lastIndexOf(quote)) return first;
  const numbers = [...text.matchAll(/[0-9０-９]+(?:,[0-9０-９]{3})*(?:[.．][0-9０-９]+)?/g)];
  const cuts = (pos: number) => numbers.some(m => m.index < pos && pos < m.index + m[0].length);
  for (let i = first; i >= 0; i = text.indexOf(quote, i + 1)) {
    if (cuts(i) || cuts(i + quote.length)) continue;
    // Verified clues are complete sentences. Summary excerpts can start mid-sentence.
    if (!wholeSentence || /(?:^|[。！？.!?\n])\s*$/.test(text.slice(0, i))) return i;
  }
  return first;
}

export const CreativeSummaryReview = memo(function CreativeSummaryReview({ session, turns, onSource }: {
  session: CharacterChatSession;
  turns: CharacterChatTurn[];
  onSource: (turnId: string) => void;
}) {
  const { creative, summaries } = session.state;
  if (!creative || !summaries?.length) return null;
  const cards = new Map<string, string>();
  creative.settings.forEach((card, index) => {
    if (card.kind === 'character' && card.enabled && card.track_knowledge) {
      cards.set(card.id, `${card.title}（设定 ${index + 1}）`);
    }
  });
  const inherited = session.baseline.history;
  const sources = new Map([...inherited, ...turns].map((turn, index) => [turn.id, { turn, index }]));

  return <details className="rounded-lg border p-4">
    <summary className="cursor-pointer">剧情核对 · {summaries.length} 段</summary>
    <p className="my-2 text-xs text-muted-foreground">摘要是模型对剧情的概括。知情线索只记录已标注的原话，未标记不代表人物不知情。</p>
    {summaries.map((segment, index) => {
      const quotes = new Map<string, {
        turnId: string; index: number; input: boolean; offset: number; quote: string; labels: Set<string>;
      }>();
      function add(item: typeof segment.evidence[number], label?: string) {
        const source = sources.get(item.turn_id);
        if (!source) return;
        const { turn } = source;
        const input = item.role === 'user';
        const kind = turn.input_kind ?? 'story';
        if (kind !== 'story' && (input || kind !== 'author')) return;
        const text = input ? turn.message : turn.reply;
        const start = item.offset_utf16;
        const offset = start !== undefined && start >= 0 && text.startsWith(item.quote, start)
          ? start : quotePosition(text, item.quote, label !== undefined);
        if (offset < 0) return;
        const key = `${turn.id}-${item.role}-${item.quote}`;
        const labels = quotes.get(key)?.labels ?? new Set<string>();
        if (label) labels.add(label);
        quotes.set(key, { turnId: turn.id, index: source.index, input, offset, quote: item.quote, labels });
      }
      for (const item of segment.evidence) add(item);
      for (const clue of segment.knowledge_clues ?? []) {
        const name = clue.setting_id === undefined ? session.character.settings.name : cards.get(clue.setting_id);
        if (name) add(clue, `${name} · ${clue.method}`);
      }
      const rows = [...quotes.values()].sort((a, b) => a.index - b.index || Number(b.input) - Number(a.input) || a.offset - b.offset);
      return <details key={`${segment.source_request_id}-${index}`} className="my-2 rounded border p-3 text-sm">
        <summary className="cursor-pointer whitespace-pre-wrap break-words">{segment.summary}</summary>
        {rows.map((row, i) => <blockquote key={i} className="mt-3 space-y-1 border-l-2 pl-3">
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            {row.index < inherited.length ? '分叉前' : '本分支'} · {row.input ? '剧情输入' : '剧情回复'}
            <Button type="button" variant="link" size="sm" onClick={() => onSource(row.turnId)}>查看原文</Button>
          </div>
          <p className="whitespace-pre-wrap break-words">{row.quote}</p>
          {!!row.labels.size && <p className="text-xs text-muted-foreground">{[...row.labels].join('、')}</p>}
        </blockquote>)}
      </details>;
    })}
  </details>;
});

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
        const { summaries, cast_knowledge } = session.state;
        const state = { ...saved.state, summaries, cast_knowledge };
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
