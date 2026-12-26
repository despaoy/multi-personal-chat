import { memo } from 'react';
import { Button } from '@/components/ui/button';
import { turnMemoryLabel } from '@/components/chat/MemoryList';
import type { CharacterChatEvidence, CharacterChatSession, CharacterChatTurn } from '@/lib/api-contracts';

type AnswerSource = NonNullable<CharacterChatEvidence['sources']>[number];

export const creativeInputLabels = {
  story: '剧情输入',
  author: '作者指令',
  discussion: '剧情讨论',
  source: '原作查询',
};

function lineRange(start: number, end?: number | null) {
  return end == null || start === end ? `第 ${start} 行` : `第 ${start}—${end} 行`;
}

function quoteLocation(source: AnswerSource, quote?: string) {
  const { excerpt, truncated, line_start: start, line_end: end } = source;
  if (!quote || !excerpt || truncated || !start || !end) return '';
  const offset = excerpt.indexOf(quote);
  if (offset < 0 || offset !== excerpt.lastIndexOf(quote)) return '';
  // Only label an exact match within a complete, consistently numbered snapshot.
  if (excerpt.split('\n').length !== end - start + 1) return '';
  const first = start + excerpt.slice(0, offset).split('\n').length - 1;
  const last = first + quote.split('\n').length - 1;
  return `（${lineRange(first, last)}）`;
}

function sourceNotice(reason?: string) {
  switch (reason) {
    case 'source_version_revoked':
      return '当时绑定的资料版本已撤销，本轮未读取该版本。';
    case 'no_matching_original_sources':
      return '本轮没找到匹配的原文。可以补充人物、章节或场景再问。';
    case 'retrieval_unavailable':
      return '本轮未能读取原作资料，可稍后重新提问。';
    default:
      return '本轮未取得足够的资料依据。';
  }
}

function AnswerSources({ evidence, corpusId }: { evidence?: CharacterChatEvidence; corpusId?: string | null }) {
  if (!evidence) return null;
  return <div className="space-y-2 text-sm">
    {evidence.citation_review_unavailable && <p className="text-muted-foreground">本条回答的原作出处未能核实。</p>}
    {evidence.retrieval_status === 'character_abstention' && <p className="text-muted-foreground">
      {sourceNotice(evidence.reason)}
    </p>}
    {!!evidence.sources?.length && <details className="rounded-lg border p-3">
      <summary className="cursor-pointer">本条回答的资料出处（{evidence.sources.length}）</summary>
      <p className="my-2 text-xs text-muted-foreground">
        {corpusId && `资料版本 ${corpusId.slice(0, 8)} · `}以下保存的是回答生成时的资料片段。出处可核对，不代表模型对原文的理解一定正确。
      </p>
      {evidence.sources.map((source, index) => <section key={`${source.id}-${index}`} className="mt-3 space-y-1">
        <p className="font-medium">{source.title}</p>
        {source.answer_excerpt && source.evidence_quote && [source, ...(source.additional_claims ?? [])].map((claim, i) =>
          <dl key={i} className="space-y-1">
            <dt className="text-xs text-muted-foreground">这份资料支持的回答片段</dt>
            <dd className="whitespace-pre-wrap break-words">{claim.answer_excerpt}</dd>
            <dt className="text-xs text-muted-foreground">对应原文{quoteLocation(source, claim.evidence_quote)}</dt>
            <dd className="whitespace-pre-wrap break-words">{claim.evidence_quote}</dd>
          </dl>)}
        {source.line_start != null && <p className="text-xs text-muted-foreground">所收录资料内{lineRange(source.line_start, source.line_end)}</p>}
        <blockquote className="whitespace-pre-wrap break-words border-l-2 pl-3">{source.excerpt || '本条记录未保存原文片段。'}</blockquote>
        {source.truncated && <p className="text-xs text-muted-foreground">片段较长，此处保存了部分内容。</p>}
      </section>)}
    </details>}
  </div>;
}

type ChatTranscriptProps = {
  session: CharacterChatSession;
  turns: CharacterChatTurn[];
  busy: boolean;
  turnMemories: ReadonlyMap<string, CharacterChatSession['state']['memories']>;
  onMemories: (turnId: string) => void;
  onBranch: (turnId: string) => void;
  onEdit: (message: string, turnId: string) => void;
  onRetract: (turnId: string) => void;
};

// Draft changes should not render the entire conversation on every keystroke.
export const ChatTranscript = memo(function ChatTranscript({
  session, turns, busy, turnMemories, onMemories, onBranch, onEdit, onRetract,
}: ChatTranscriptProps) {
  const creative = session.state?.creative;
  const speaker = (kind: CharacterChatTurn['input_kind']) => creative ? `你 · ${creativeInputLabels[kind ?? 'story']}` : '你';
  return <div className="space-y-4" aria-label="聊天记录">
    <p className="whitespace-pre-wrap rounded-lg bg-muted p-4">{session.character.settings.greeting}</p>
    {session.baseline.history.length > 0 && <details key={session.id} className="rounded-lg border p-3"><summary className="cursor-pointer">继承的对话经历</summary>
      {session.baseline.history.map((turn, index) => <div key={`${turn.id}-${index}`} id={`turn-${turn.id}`} tabIndex={-1} className="mt-3 space-y-2 whitespace-pre-wrap text-sm focus:outline focus:outline-2 focus:outline-ring">
        <p>{speaker(turn.input_kind)}：{turn.message}</p><p>{turn.character_revision !== undefined && turn.character_revision !== session.character_revision
          ? `角色（旧设定版本 ${turn.character_revision}）` : session.character.settings.name}：{turn.reply}</p>
        <AnswerSources evidence={turn.evidence} corpusId={turn.source_corpus_id} />
        {turn.character_revision !== undefined && <Button variant="ghost" size="sm" disabled={busy} onClick={() => onBranch(turn.id)}>从这里创建分支</Button>}
      </div>)}
    </details>}
    {turns.map(turn => <article key={turn.id} id={`turn-${turn.id}`} tabIndex={-1} className="space-y-3 rounded-xl border p-4 focus:outline focus:outline-2 focus:outline-ring">
      <p className="whitespace-pre-wrap"><span className="font-medium">{speaker(turn.input_kind)}</span><br />{turn.message}</p>
      <p className="whitespace-pre-wrap"><span className="font-medium">{session.character.settings.name}</span><br />{turn.reply}</p>
      <AnswerSources evidence={turn.evidence} corpusId={session.source_corpus_id} />
      <div className="flex flex-wrap gap-2">
        {turnMemories.has(turn.id) && <Button variant="link" size="sm" disabled={busy}
          onClick={() => onMemories(turn.id)}>{turnMemoryLabel(turnMemories.get(turn.id)!)}</Button>}
        {(!creative || turn === turns.at(-1)) &&
          <Button variant="ghost" size="sm" disabled={busy} onClick={() => onEdit(turn.message, turn.id)}>{creative ? '编辑输入' : '编辑'}</Button>}
        <Button variant="ghost" size="sm" disabled={busy} onClick={() => onRetract(turn.id)}>从此处撤回</Button>
        <Button variant="ghost" size="sm" disabled={busy} onClick={() => onBranch(turn.id)}>创建分支</Button>
      </div>
    </article>)}
  </div>;
});
