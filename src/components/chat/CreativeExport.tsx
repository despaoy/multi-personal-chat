import { useLayoutEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/button';
import { api, ApiRequestError } from '@/lib/api';
import type { CharacterChatSession, CharacterChatTurn } from '@/lib/api-contracts';

type Line = Pick<CharacterChatTurn, 'message' | 'reply' | 'input_kind'>;

function prose(turns: Line[]) {
  return turns.flatMap(({ input_kind = 'story', message, reply }) => {
    if (input_kind === 'story') return [message, reply];
    if (input_kind === 'author') return [reply];
    return [];
  });
}

export function CreativeExport({ session, disabled }: {
  session: CharacterChatSession;
  disabled: boolean;
}) {
  const [includeHistory, setIncludeHistory] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const request = useRef<AbortController | null>(null);
  const visible = useRef(session);
  useLayoutEffect(() => { visible.current = session; }, [session]);
  useLayoutEffect(() => () => request.current?.abort(), []);

  async function download(format: 'txt' | 'json') {
    if (request.current) return;
    const controller = new AbortController();
    request.current = controller;
    setPending(true);
    setError('');
    try {
      const latest = await api.getCharacterChat(session.id, controller.signal);
      if (controller.signal.aborted) return;
      // A late response may still match the click even after a retraction reached the page.
      if (!latest.session.state.creative || [latest.session, visible.current].some(
        current => current.id !== session.id || current.revision !== session.revision
      )) {
        setError('会话已变化，请刷新会话并核对后再导出。');
        return;
      }
      const history = includeHistory ? latest.session.baseline.history : [];
      const paragraphs = prose([...history, ...latest.turns]);
      if (!paragraphs.length) {
        setError('所选范围内还没有已保存的剧情正文。');
        return;
      }
      const title = latest.session.title;
      const text = format === 'txt' ? [title, ...paragraphs].join('\n\n') : JSON.stringify({ title, paragraphs }, null, 2);
      const type = format === 'txt' ? 'text/plain' : 'application/json';
      const url = URL.createObjectURL(new Blob([text], { type: type + ';charset=utf-8' }));
      try {
        const link = document.createElement('a');
        link.href = url;
        const filename = Array.from(title).slice(0, 50).join('').replace(/[\\/:*?"<>|]/g, '_');
        link.download = `剧情-${filename}.${format}`;
        link.click();
      } finally {
        URL.revokeObjectURL(url);
      }
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause instanceof ApiRequestError && cause.status === 404
        ? '会话已删除或不可访问，未导出。' : '无法导出剧情，请稍后重试。');
    } finally {
      request.current = null;
      if (!controller.signal.aborted) setPending(false);
    }
  }

  return <details className="space-y-2 rounded-lg border p-3 text-sm">
    <summary className="cursor-pointer">导出剧情正文</summary>
    <p>在本机下载当前分支已保存的剧情输入和正文。排除作者指令、讨论、原作查询、旧版本和草稿。</p>
    {session.baseline.history.length > 0 && <label className="flex items-start gap-2">
      <input type="checkbox" checked={includeHistory} disabled={pending || disabled}
        onChange={event => { setIncludeHistory(event.target.checked); setError(''); }} />
      包含分支起点及之前的继承记录，可能含普通聊天原文
    </label>}
    <div className="flex flex-wrap gap-2">
      <Button type="button" variant="outline" disabled={pending || disabled} onClick={() => download('txt')}>下载 TXT</Button>
      <Button type="button" variant="outline" disabled={pending || disabled} onClick={() => download('json')}>下载 JSON</Button>
    </div>
    {pending && <p role="status">正在核对会话版本…</p>}
    {error && <p role="alert" className="text-destructive">{error}</p>}
  </details>;
}
