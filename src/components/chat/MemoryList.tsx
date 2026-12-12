import { memo, useState, type ReactNode } from 'react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import type { CharacterChatSession } from '@/lib/api-contracts';

type Memory = CharacterChatSession['state']['memories'][number];
const filters = { all: '全部', pending: '待确认', confirmed: '已确认' };

export function memoriesByTurn(session?: CharacterChatSession) {
  const groups = new Map<string, Memory[]>();
  if (!session) return groups;
  for (const memory of session.state.memories) {
    // A manual note may be anchored at this turn without being extracted from it.
    if (memory.origin === 'shared' || !memory.source_request_id ||
      !memory.source_turn_id || memory.source_session_id !== session.id) continue;
    const list = groups.get(memory.source_turn_id);
    if (list) list.push(memory);
    else groups.set(memory.source_turn_id, [memory]);
  }
  return groups;
}

export function turnMemoryLabel(memories: Memory[]) {
  const pending = memories.filter(memory => memory.status === 'pending').length;
  const confirmed = memories.length - pending;
  return ['本轮记忆', confirmed && `已确认 ${confirmed} 条`, pending && `待确认 ${pending} 条`].filter(Boolean).join(' · ');
}

function preferenceLabel(memory: Memory) {
  if (memory.fact_kind === 'like' || memory.fact_kind === 'dislike') return ' · 喜好';
  if (memory.fact_kind !== 'other_user_fact') return;
  const frequency = memory.qualifiers?.frequency;
  if ((memory.origin === 'conversation' && memory.memory_key?.startsWith('fact_habit_')) ||
    (frequency && memory.content.includes(frequency))) return ' · 习惯';
}

function displayText({ content, evidence, qualifiers }: Memory) {
  // Keep edits and confirmation payloads intact. Hide only a repeated, source-backed annotation.
  if (!evidence || !qualifiers) return content;
  const entries = Object.entries(qualifiers);
  if (!entries.length || !entries.every(([, value]) => evidence.includes(value))) return content;
  const suffix = `（${entries.map(([key, value]) => `${key}=${value}`).join('；')}）`;
  if (!content.endsWith(suffix)) return content;
  const text = content.slice(0, -suffix.length);
  return text.includes(evidence) ? text.replace(/[，,]$/, '') : content;
}

export function eventExcerpt(memory: Memory) {
  // Several event keys can refer to the same full utterance. A key may also
  // survive a correction, so only show text that is still in the record.
  if (memory.fact_kind !== 'shared_event' || !memory.memory_key?.startsWith('event_')) return;
  const excerpt = memory.memory_key.slice('event_'.length);
  if (excerpt && memory.evidence?.includes(excerpt) && memory.content.includes(JSON.stringify(memory.evidence))) return excerpt;
}

export function MemoryContent({ memory }: { memory: Memory }) {
  const excerpt = eventExcerpt(memory);
  return <span className="whitespace-pre-wrap break-words">
    {excerpt && <strong className="block">原文片段「{excerpt}」</strong>}
    {displayText(memory)}
  </span>;
}

export const MemoryList = memo(function MemoryList({ memories, children }: {
  memories: Memory[];
  children: (memory: Memory) => ReactNode;
}) {
  const [status, setStatus] = useState<keyof typeof filters>('all');
  const [preferencesOnly, setPreferencesOnly] = useState(false);
  const [search, setSearch] = useState('');
  const query = search.trim().toLowerCase();
  const matches = memories.filter(memory =>
    (!preferencesOnly || preferenceLabel(memory)) &&
    (!query || memory.content.toLowerCase().includes(query) || memory.evidence?.toLowerCase().includes(query))
  );
  const visible = status === 'all' ? matches : matches.filter(memory => memory.status === status);
  const pending = matches.filter(memory => memory.status === 'pending').length;
  const counts = { all: matches.length, pending, confirmed: matches.length - pending };

  if (!memories.length) return null;
  return <div className="space-y-3">
    <Input type="search" aria-label="搜索记忆或来源原文" placeholder="搜索记忆或来源原文"
      value={search} onChange={event => setSearch(event.target.value)} />
    <div role="group" aria-label="筛选会话记忆" className="flex flex-wrap items-center gap-2">
      {(Object.keys(filters) as (keyof typeof filters)[]).map(key =>
        <Button key={key} type="button" size="sm" variant={status === key ? 'default' : 'outline'}
          aria-pressed={status === key} onClick={() => setStatus(key)}>{filters[key]} {counts[key]}</Button>
      )}
      <label className="flex items-center gap-2 text-sm">
        <input type="checkbox" checked={preferencesOnly} onChange={event => setPreferencesOnly(event.target.checked)} />
        只看喜好和习惯
      </label>
    </div>
    {!visible.length && <p role="status" className="text-sm text-muted-foreground">没有符合条件的记忆。</p>}
    <ul className="space-y-3">
      {visible.map(memory => <li key={memory.id} className="space-y-1 rounded-md border p-3">
        <p className="text-xs text-muted-foreground">
          {filters[memory.status]} · {memory.origin === 'shared' ? '共享带入' : memory.origin === 'user' ? '手动记录' : '对话提取'}
          {preferenceLabel(memory)}
          {memory.fact_kind === 'shared_event' && ' · 经历或计划'}
          {memory.fact_kind === 'promise' && ' · 约定'}
        </p>
        <p><MemoryContent memory={memory} /></p>
        {children(memory)}
      </li>)}
    </ul>
  </div>;
});
