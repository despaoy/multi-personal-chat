import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { api } from '@/lib/api';
import type { CharacterChatSession, CharacterSourceEditionSummary } from '@/lib/api-contracts';

// A chat can outlive its character revision. Look up metadata without downloading the original texts.
async function boundEdition(session: CharacterChatSession) {
  let offset = 0;
  for (;;) {
    const { corpora } = await api.listCharacterSources(session.character_id, session.character_revision, offset);
    const edition = corpora.find(item => item.id === session.source_corpus_id);
    if (edition || corpora.length < 50) return edition;
    offset += corpora.length;
  }
}

export function CharacterSourceRetry({ session, failed, busy, run }: {
  session: CharacterChatSession;
  failed: boolean;
  busy: boolean;
  run: (action: () => Promise<void>) => Promise<void>;
}) {
  const [status, setStatus] = useState<CharacterSourceEditionSummary['index_status'] | 'unavailable'>();
  const retry = status ? status === 'failed' : failed;

  async function checkIndex() {
    const edition = await boundEdition(session);
    if (retry && edition?.index_status === 'failed') {
      const updated = await api.retryCharacterSources(session.character_id, edition.id, edition.index_attempt);
      setStatus(updated.index_status);
    } else {
      setStatus(edition?.index_status ?? 'unavailable');
    }
  }

  return <div className="space-y-2 text-sm">
    {status && <p role="status">{status === 'completed' ? '资料索引已就绪，可以重新发送消息。'
      : status === 'unavailable' ? '未找到本会话绑定的资料版本。如已撤销，可直接重新发送消息。'
      : status === 'failed' ? '索引处理失败，请重试。' : '正在处理本会话的资料，完成后请重新发送消息。'}</p>}
    {status !== 'completed' && <Button variant="outline" disabled={busy} onClick={() => void run(checkIndex)}>
      {retry ? '重试本会话资料索引' : '刷新索引状态'}
    </Button>}
  </div>;
}
