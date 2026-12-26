import { useEffect, useState } from 'react';
import { api, type CreativeBranchNode } from '@/lib/api';

interface Props {
  characterId: string;
  refreshKey?: string;
  activeId?: string;
  disabled: boolean;
  onOpen: (id: string) => void;
}

// Use a flat list so deep branches don't grow the DOM or the call stack.
function branchRows(branches: CreativeBranchNode[]) {
  const children = new Map<string, CreativeBranchNode[]>();
  const roots: CreativeBranchNode[] = [];
  for (const node of branches) {
    if (node.origin !== 'creative' || !node.source_session_id) {
      roots.push(node);
      continue;
    }
    const siblings = children.get(node.source_session_id) ?? [];
    siblings.push(node);
    children.set(node.source_session_id, siblings);
  }

  const seen = new Set<string>();
  const rows: { node: CreativeBranchNode; depth: number }[] = [];
  // Visit malformed or disconnected records once, after all reachable branches.
  for (const root of [...roots, ...branches]) {
    if (seen.has(root.id)) continue;
    const stack = [{ node: root, depth: 0 }];
    while (stack.length) {
      const row = stack.pop()!;
      if (seen.has(row.node.id)) continue;
      seen.add(row.node.id);
      rows.push(row);
      const next = children.get(row.node.id) ?? [];
      for (let i = next.length - 1; i >= 0; i--) stack.push({ node: next[i], depth: row.depth + 1 });
    }
  }
  return rows;
}

function BranchList({ characterId, activeId, disabled, onOpen }: Props) {
  const [rows, setRows] = useState<ReturnType<typeof branchRows> | null>();
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    api.getCreativeBranchTree(characterId, signal).then(({ branches }) => {
      if (!signal.aborted) setRows(branchRows(branches));
    }).catch(() => {
      if (!signal.aborted) setRows(null);
    });
    return () => controller.abort();
  }, [characterId]);

  if (rows === undefined) return <p role="status">正在加载分支…</p>;
  if (rows === null) return <p role="alert" className="text-destructive">分支加载失败，请刷新分支。</p>;
  if (!rows.length) return <p className="text-muted-foreground">此角色暂无创作分支。</p>;
  return <nav aria-label="创作分支" className="max-h-80 space-y-1 overflow-y-auto">
    {rows.map(({ node, depth }) => {
      const active = node.id === activeId;
      return <button key={node.id} type="button" disabled={disabled} aria-current={active ? 'page' : undefined}
        className="block w-full rounded-md p-2 text-left wrap-anywhere hover:bg-muted aria-[current=page]:bg-muted aria-[current=page]:font-medium"
        style={{ paddingInlineStart: `${8 + 12 * Math.min(depth, 6)}px` }}
        onClick={() => onOpen(node.id)}>
        {depth > 0 && <span className="text-muted-foreground" aria-hidden>↳ </span>}
        {node.title}
        {active && <span className="ml-2 text-xs text-primary">当前</span>}
        {depth === 0 && node.origin !== 'root' && <span className="block text-xs text-muted-foreground">
          {node.origin === 'chat' ? '从非创作会话分出' : '来源不可用'}
        </span>}
      </button>;
    })}
  </nav>;
}

export function CreativeBranchTree(props: Props) {
  const [open, setOpen] = useState(false);
  const [refresh, setRefresh] = useState(0);
  return <details className="space-y-2 rounded-lg border p-3 text-sm" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary className="cursor-pointer">创作分支树</summary>
    {open && <>
      <BranchList key={`${props.characterId}:${props.refreshKey}:${refresh}`} {...props} />
      <button type="button" className="text-xs text-muted-foreground underline" onClick={() => setRefresh(n => n + 1)}>
        刷新分支
      </button>
    </>}
  </details>;
}
