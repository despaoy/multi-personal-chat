import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import type { CreativeConfig } from '@/lib/api-contracts';
import { createClientId } from '@/lib/client-id';

type Setting = CreativeConfig['settings'][number];
const kinds: Record<Setting['kind'], string> = {
  world: '世界观', character: '人物卡', relationship: '人物关系', background: '背景',
  outline: '剧情大纲', constraint: '限制条件', custom: '自定义',
};
const limit = 30;
const selectClass = 'h-9 w-full rounded-md border bg-background px-2 disabled:opacity-50';

export function CreativeSettings({ value, onChange, disabled, saved }: {
  value: CreativeConfig;
  onChange: (value: CreativeConfig) => void;
  disabled: boolean;
  saved?: CreativeConfig;
}) {
  const { settings } = value;
  function update(patch: Partial<CreativeConfig>) {
    onChange({ ...value, ...patch });
  }
  function add() {
    const item: Setting = { id: createClientId(), kind: 'world', title: '', content: '', locked: false, enabled: true };
    update({ settings: [...settings, item] });
  }

  return <details className="min-w-0 space-y-3 rounded-lg border p-4 text-sm">
    <summary className="cursor-pointer font-medium">创作设置（已启用 {settings.filter(item => item.enabled).length} 条设定）</summary>
    <div className="grid gap-3 sm:grid-cols-2">
      <label className="grid gap-1">创作方式
        <select className={selectClass} disabled={disabled} value={value.mode}
          onChange={e => update({ mode: e.target.value as CreativeConfig['mode'] })}>
          <option value="roleplay">角色扮演</option>
          <option value="story">故事续写</option>
          <option value="novel">小说创作</option>
        </select>
      </label>
      <label className="grid gap-1">原作检索
        <select className={selectClass} disabled={disabled} value={value.sources}
          onChange={e => update({ sources: e.target.value as CreativeConfig['sources'] })}>
          <option value="explicit">仅明确查询原作时</option>
          <option value="off">关闭</option>
          <option value="always">始终参考</option>
        </select>
      </label>
    </div>
    <label className="grid gap-1">生成温度 {value.temperature.toFixed(2)}
      <input type="range" min={0} max={1.5} step={0.01} disabled={disabled} className="w-full accent-primary"
        value={value.temperature} onChange={e => update({ temperature: Number(e.target.value) })} />
      <span className="text-xs text-muted-foreground">温度越低，用词越稳定。调高可增加变化。</span>
    </label>
    {settings.map(item => {
      const original = saved?.settings.find(s => s.id === item.id);
      const unlocking = original?.locked && !item.locked;
      const readOnly = disabled || item.locked || !!unlocking;
      function edit(patch: Partial<Setting>) {
        update({ settings: settings.map(s => s.id === item.id ? { ...s, ...patch } : s) });
      }
      function remove() {
        if (window.confirm(`删除设定「${item.title.trim() || '未命名'}」？`)) {
          update({ settings: settings.filter(s => s.id !== item.id) });
        }
      }
      return <details key={item.id} open={!original} className="space-y-3 rounded-md border p-3">
        <summary className="cursor-pointer break-words">
          {kinds[item.kind]} · {item.title.trim() || '未命名'}
          {!item.enabled && ' · 已停用'}{item.locked && ' · 已锁定'}{unlocking && ' · 待解锁'}
        </summary>
        <div className="grid gap-3 sm:grid-cols-[8rem_1fr]">
          <label className="grid gap-1">类型
            <select className={selectClass} disabled={readOnly} value={item.kind}
              onChange={e => edit({ kind: e.target.value as Setting['kind'] })}>
              {Object.entries(kinds).map(([kind, name]) => <option key={kind} value={kind}>{name}</option>)}
            </select>
          </label>
          <label className="grid min-w-0 gap-1">设定标题
            <Input required maxLength={80} disabled={readOnly} value={item.title} onChange={e => edit({ title: e.target.value })} />
          </label>
        </div>
        <label className="grid gap-1">设定正文
          <textarea required rows={3} maxLength={2000} disabled={readOnly} value={item.content}
            className="w-full rounded-md border bg-background p-2 disabled:opacity-50"
            onChange={e => edit({ content: e.target.value })} />
        </label>
        <div className="flex flex-wrap items-center gap-2">
          <label className="mr-auto flex items-center gap-2">
            <input type="checkbox" disabled={readOnly} checked={item.enabled} onChange={e => edit({ enabled: e.target.checked })} />
            启用
          </label>
          <Button type="button" size="sm" variant="outline" onClick={() => edit({ locked: !item.locked })}
            disabled={disabled || (!item.locked && (!item.title.trim() || !item.content.trim()))}>
            {item.locked ? '解锁' : unlocking ? '取消解锁' : '锁定'}
          </Button>
          <Button type="button" size="sm" variant="ghost" className="text-destructive" disabled={readOnly} onClick={remove}>删除</Button>
        </div>
        {unlocking && <p role="status" className="text-muted-foreground">请先保存解锁，再编辑、停用或删除这条设定。</p>}
      </details>;
    })}
    <Button type="button" variant="outline" disabled={disabled || settings.length >= limit} onClick={add}>
      新增设定（{settings.length}/{limit}）
    </Button>
  </details>;
}
