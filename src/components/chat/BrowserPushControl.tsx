'use client';

import { useEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/button';
import { api, ApiRequestError } from '@/lib/api';

function applicationKey(value: string): Uint8Array<ArrayBuffer> {
  const base64 = value.replaceAll('-', '+').replaceAll('_', '/').padEnd(Math.ceil(value.length / 4) * 4, '=');
  return Uint8Array.from(atob(base64), character => character.charCodeAt(0));
}

async function deviceId(sessionId: string, endpoint: string) {
  // Match the server's session-scoped identifier without transmitting the endpoint.
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(sessionId + '\0' + endpoint));
  return Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('');
}

async function currentDevice(sessionId: string) {
  const registration = await navigator.serviceWorker.getRegistration('/');
  const subscription = await registration?.pushManager.getSubscription();
  if (!subscription) return;
  return { id: await deviceId(sessionId, subscription.endpoint), key: subscription.options.applicationServerKey };
}

const stalePolicy = '主动联系设置已变化，请刷新页面核对后重新开启浏览器提醒。';

export function BrowserPushControl({ sessionId, policyRevision }: { sessionId: string; policyRevision?: number }) {
  const registrationEpoch = useRef(0);
  const localKey = `character-browser-push:${sessionId}`;
  const [supported, setSupported] = useState<boolean>();
  const [publicKey, setPublicKey] = useState<string | null>();
  const [subscriptionId, setSubscriptionId] = useState('');
  const [deviceReady, setDeviceReady] = useState<boolean>();
  const [readFailed, setReadFailed] = useState(false);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const epoch = registrationEpoch.current;
    let active = true;
    const available = window.isSecureContext && 'serviceWorker' in navigator && 'PushManager' in window && 'Notification' in window;
    setSupported(available);
    let local: string | null = null;
    void (async () => {
      local = localStorage.getItem(localKey);
      const config = await api.getCharacterBrowserPush(sessionId);
      if (!active) return;
      let id = local && config.subscription_ids.includes(local) ? local : '';
      if (!id && available && config.subscription_ids.length) {
        const device = await currentDevice(sessionId);
        if (!active) return;
        if (device && config.subscription_ids.includes(device.id)) id = device.id;
      }
      setPublicKey(config.public_key);
      setSubscriptionId(id);
      setReadFailed(false);
    })().catch(error => {
      if (!active) return;
      setReadFailed(true);
      setPublicKey(undefined);
      // A broken push configuration must not prevent revoking a saved registration.
      if (error instanceof ApiRequestError && error.status === 503 && local && /^[a-f0-9]{64}$/.test(local)) {
        setSubscriptionId(local);
      }
    });
    return () => { active = false; registrationEpoch.current = epoch + 1; };
  }, [policyRevision, localKey, sessionId]);

  useEffect(() => {
    if (!subscriptionId || !supported || !publicKey) return;
    let generation = 0;
    const check = async () => {
      const current = ++generation;
      try {
        const device = await currentDevice(sessionId);
        if (generation === current) setDeviceReady(
          Notification.permission === 'granted' && device?.id === subscriptionId
          && !!device.key && new Uint8Array(device.key).join(',') === applicationKey(publicKey).join(','),
        );
      } catch {
        if (generation === current) setDeviceReady(false);
      }
    };
    void check();
    window.addEventListener('focus', check);
    return () => {
      generation = -1;
      window.removeEventListener('focus', check);
    };
  }, [publicKey, sessionId, subscriptionId, supported]);

  async function verifyChange(error: unknown, id: string, enabled: boolean) {
    if (error instanceof ApiRequestError && error.status < 500 && error.status !== 408) throw error;
    const state = await api.getCharacterBrowserPush(sessionId).catch(() => {
      throw new Error('无法确认浏览器提醒是否已更改，请刷新页面核对。');
    });
    if (state.subscription_ids.includes(id) !== enabled) throw error;
  }

  async function toggle() {
    setBusy(true);
    setError('');
    try {
      if (subscriptionId) {
        await api.removeCharacterBrowserPush(sessionId, subscriptionId)
          .catch(error => verifyChange(error, subscriptionId, false));
        setSubscriptionId('');
        setDeviceReady(undefined);
        localStorage.removeItem(localKey);
        return;
      }
      if (!policyRevision || !publicKey || !supported) return;
      const epoch = registrationEpoch.current;
      function checkPolicy() {
        if (epoch !== registrationEpoch.current) throw new Error(stalePolicy);
      }
      const permission = await Notification.requestPermission();
      checkPolicy();
      if (permission !== 'granted') throw new Error('浏览器未授予通知权限，应用内消息仍可查看。');
      await navigator.serviceWorker.register('/character-push-worker.js', { scope: '/' });
      const registration = await navigator.serviceWorker.ready;
      const key = applicationKey(publicKey);
      const existing = await registration.pushManager.getSubscription();
      const existingKey = existing?.options.applicationServerKey;
      if (existingKey && new Uint8Array(existingKey).join(',') !== key.join(',')) {
        throw new Error('浏览器订阅使用了旧密钥，请清除该站点的通知权限后重试。');
      }
      checkPolicy();
      const subscription = existing ?? await registration.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: key });
      const { endpoint, keys } = subscription.toJSON();
      if (!endpoint || !keys?.p256dh || !keys.auth) throw new Error('浏览器未提供完整通知订阅。');
      checkPolicy();
      const result = await api.registerCharacterBrowserPush(sessionId, {
        endpoint, p256dh: keys.p256dh, auth: keys.auth, policy_revision: policyRevision,
      })
        .catch(async error => {
          if (error instanceof ApiRequestError && error.status === 409) throw new Error(stalePolicy);
          const id = await deviceId(sessionId, endpoint);
          await verifyChange(error, id, true);
          return { id };
        });
      checkPolicy();
      setSubscriptionId(result.id);
      localStorage.setItem(localKey, result.id);
    } catch (error) {
      setError(error instanceof Error ? error.message : '浏览器通知设置失败。');
    } finally {
      setBusy(false);
    }
  }

  return <div className="space-y-2 rounded-md border p-3 text-sm">
    <p className="font-medium">浏览器提醒</p>
    {readFailed ? <p role="alert" className="text-destructive">暂时无法读取浏览器通知设置。{subscriptionId && '可按本机记录关闭提醒。'}</p>
      : supported === false ? <p>此浏览器或地址不支持 Web Push。应用内消息仍可查看。</p>
      : publicKey === null ? <p>服务器尚未启用浏览器提醒。</p>
      : subscriptionId && deviceReady === false ? <p role="status">此浏览器的通知权限或订阅已失效。请关闭旧登记，再重新开启。</p>
      : <p>提醒不显示聊天内容，点击后可进入收件箱。</p>}
    {error && <p role="alert" className="text-destructive">{error}</p>}
    <Button type="button" variant="outline" disabled={busy || (!subscriptionId && (!policyRevision || !publicKey || !supported))}
      onClick={() => void toggle()}>
      {subscriptionId ? '关闭此浏览器提醒' : '为此会话开启浏览器提醒'}
    </Button>
  </div>;
}
