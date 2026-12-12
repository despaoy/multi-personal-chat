'use client';

import { createContext, useContext, useState, useEffect, useCallback, useRef, ReactNode } from 'react';
import { api, User } from '@/lib/api';

interface AuthContextType {
  user: User | null;
  loading: boolean;
  login: (username: string, password: string) => Promise<void>;
  register: (username: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthContextType | null>(null);

export function useAuth() {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);
  const pending = useRef<ReturnType<typeof api.getCurrentUser> | null>(null);
  const channel = useRef<BroadcastChannel | null>(null);

  useEffect(() => {
    async function verify() {
      const request = api.getCurrentUser();
      pending.current = request;
      const result = await request.catch(() => null);
      if (request !== pending.current) return;
      pending.current = null;
      setUser(result?.user ?? null);
      setLoading(false);
    }
    // Tabs share the HttpOnly cookie. Invalidate the old view before asking
    // the server for the new identity, never trust a message to supply it.
    if (window.BroadcastChannel) {
      channel.current = new BroadcastChannel('chat-session-change');
      channel.current.onmessage = () => {
        setUser(null);
        setLoading(true);
        void verify();
      };
    }
    function onPageShow(event: PageTransitionEvent) {
      if (event.persisted) void verify();
    }
    window.addEventListener('pageshow', onPageShow);
    void verify();
    return () => {
      pending.current = null;
      channel.current?.close();
      channel.current = null;
      window.removeEventListener('pageshow', onPageShow);
    };
  }, []);

  const changeUser = useCallback((next: User | null) => {
    pending.current = null;
    setUser(next);
    setLoading(false);
    channel.current?.postMessage(null);
  }, []);

  const login = useCallback(async (username: string, password: string) => {
    const { user } = await api.login({ username, password });
    changeUser(user);
  }, [changeUser]);

  const register = useCallback(async (username: string, password: string) => {
    const { user } = await api.register({ username, password });
    changeUser(user);
  }, [changeUser]);

  const logout = useCallback(async () => {
    try {
      // 等待响应完成，确保 HttpOnly Cookie 在页面跳转前已经清除。
      await fetch('/api/auth/logout', {
        method: 'POST',
        credentials: 'include',
      });
    } finally {
      changeUser(null);
    }
  }, [changeUser]);

  return (
    <AuthContext.Provider value={{ user, loading, login, register, logout }}>
      {children}
    </AuthContext.Provider>
  );
}
