import { useCallback, useState } from 'react';
import type { CharacterChatSession, CharacterChatRelationshipDimensions } from '@/lib/api-contracts';

type Relationship = CharacterChatSession['state']['relationship'];
type Fields = Required<Pick<Relationship, 'stage' | 'summary'> & CharacterChatRelationshipDimensions>;
type Edits = { [K in keyof Fields]?: { base: Fields[K]; value: Fields[K] } };
const labels = { stage: '熟悉程度', summary: '关系摘要', tone: '交流语气', initiative: '话题推进' };

export function useRelationshipDraft(relationship?: Relationship) {
  const [edits, setEdits] = useState<Edits>({});
  const reset = useCallback(() => setEdits({}), []);
  const saved: Fields = {
    stage: relationship?.stage ?? 'stranger', summary: relationship?.summary ?? '',
    tone: relationship?.dimensions?.tone ?? null, initiative: relationship?.dimensions?.initiative ?? null,
  };

  // Each field starts tracking changes only when the user first edits it.
  function change<K extends keyof Fields>(key: K, value: Fields[K]) {
    setEdits(previous => {
      const base = previous[key] ? previous[key].base : saved[key];
      if (value !== base && value !== saved[key]) return { ...previous, [key]: { base, value } };
      const next = { ...previous };
      delete next[key];
      return next;
    });
  }

  const conflicts = (Object.keys(edits) as (keyof Fields)[]).filter(key => {
    const edit = edits[key]!;
    return edit.base !== saved[key] && (edit.value?.trim() ?? null) !== saved[key];
  });
  function resolve() {
    const next = { ...edits };
    for (const key of conflicts) delete next[key];
    setEdits(next);
  }

  return {
    stage: edits.stage?.value ?? saved.stage, summary: edits.summary?.value ?? saved.summary,
    dimensions: {
      tone: edits.tone ? edits.tone.value : relationship?.dimensions?.tone,
      initiative: edits.initiative ? edits.initiative.value : relationship?.dimensions?.initiative,
    },
    conflicts: conflicts.map(key => labels[key]), change, reset, resolve,
  };
}
