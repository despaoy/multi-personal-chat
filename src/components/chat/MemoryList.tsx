import { useState, type ReactNode } from 'react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import type { CharacterChatSession } from '@/lib/api-contracts';

type Memory = CharacterChatSession['state']['memories'][number];
const filters = { all: '全部', pending: '待确认', confirmed: '已确认' };

function isPreference(memory: Memory) {
  return memory.fact_kind === 'like' || memory.fact_kind === 'dislike';
}

export function MemoryList({ memories, children }: {
  memories: Memory[];
  children: (memory: Memory) => ReactNode;
}) {
  const [status, setStatus] = useState<keyof typeof filters>('all');
  const [preferencesOnly, setPreferencesOnly] = useState(false);
  const [search, setSearch] = useState('');
  const query = search.trim().toLowerCase();
  const matches = memories.filter(memory =>
    (!preferencesOnly || isPreference(memory)) &&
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
        只看标为喜好的记忆
      </label>
    </div>
    {!visible.length && <p role="status" className="text-sm text-muted-foreground">没有符合条件的记忆。</p>}
    <ul className="space-y-3">
      {visible.map(memory => <li key={memory.id} className="space-y-1 rounded-md border p-3">
        <p className="text-xs text-muted-foreground">
          {filters[memory.status]} · {memory.origin === 'user' ? '手动记录' : '对话提取'}
          {isPreference(memory) && ' · 喜好'}
          {memory.fact_kind === 'shared_event' && ' · 经历或计划'}
          {memory.fact_kind === 'promise' && ' · 约定'}
        </p>
        <p className="whitespace-pre-wrap break-words">{memory.content}</p>
        {children(memory)}
      </li>)}
    </ul>
  </div>;
}
