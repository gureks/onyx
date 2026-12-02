"use client";

import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type {
  UncodeAuthContextValue,
  UncodeAuthHeaders,
  UncodeAuthProviderKind,
  UncodeAuthSession,
  UncodeRole,
} from "@/uncode/auth/types";

const UNCODE_AUTH_STORAGE_KEY = "uncode_auth_session";

const UncodeAuthContext = createContext<UncodeAuthContextValue | undefined>(
  undefined
);

export function getUncodeAuthHeaders(
  token: string | null | undefined,
  orgId?: string | null
): UncodeAuthHeaders {
  const headers: UncodeAuthHeaders = {};
  const normalizedToken = typeof token === "string" ? token.trim() : "";
  if (normalizedToken) {
    headers.Authorization = `Bearer ${normalizedToken}`;
  }
  const normalizedOrgId = typeof orgId === "string" ? orgId.trim() : "";
  if (normalizedOrgId) {
    headers["X-Uncode-Org-Id"] = normalizedOrgId;
  }
  return headers;
}

function isAuthProviderKind(value: string): value is UncodeAuthProviderKind {
  return value === "clerk" || value === "google";
}

function isUncodeRole(value: string): value is UncodeRole {
  return value === "admin" || value === "curator" || value === "member";
}

function parseStoredSession(raw: string): UncodeAuthSession | null {
  try {
    const parsed = JSON.parse(raw);
    if (
      parsed === null ||
      typeof parsed !== "object" ||
      typeof parsed.token !== "string" ||
      typeof parsed.orgId !== "string" ||
      typeof parsed.provider !== "string" ||
      !isAuthProviderKind(parsed.provider)
    ) {
      return null;
    }
    const role =
      typeof parsed.role === "string" && isUncodeRole(parsed.role)
        ? parsed.role
        : undefined;
    const email = typeof parsed.email === "string" ? parsed.email : undefined;
    return {
      token: parsed.token,
      orgId: parsed.orgId,
      provider: parsed.provider,
      email,
      role,
    };
  } catch {
    return null;
  }
}

export interface UncodeAuthProviderProps {
  children: React.ReactNode;
  initialToken?: string | null;
  initialOrgId?: string | null;
  initialProvider?: UncodeAuthProviderKind | null;
  initialEmail?: string | null;
  initialRole?: UncodeRole | null;
}

export function UncodeAuthProvider({
  children,
  initialToken = null,
  initialOrgId = null,
  initialProvider = null,
  initialEmail = null,
  initialRole = null,
}: UncodeAuthProviderProps) {
  const [token, setTokenState] = useState<string | null>(initialToken);
  const [orgId, setOrgIdState] = useState<string | null>(initialOrgId);
  const [provider, setProviderState] = useState<UncodeAuthProviderKind | null>(
    initialProvider
  );
  const [email, setEmailState] = useState<string | null>(initialEmail);
  const [role, setRoleState] = useState<UncodeRole | null>(initialRole);
  const sessionRef = useRef<{
    token: string | null;
    orgId: string | null;
    provider: UncodeAuthProviderKind | null;
    email: string | null;
    role: UncodeRole | null;
  }>({
    token: initialToken,
    orgId: initialOrgId,
    provider: initialProvider,
    email: initialEmail,
    role: initialRole,
  });

  useEffect(() => {
    if (initialToken || initialOrgId) {
      return;
    }
    if (typeof window === "undefined") {
      return;
    }
    const stored = window.localStorage.getItem(UNCODE_AUTH_STORAGE_KEY);
    if (!stored) {
      return;
    }
    const parsed = parseStoredSession(stored);
    if (!parsed) {
      return;
    }
    sessionRef.current = {
      token: parsed.token,
      orgId: parsed.orgId,
      provider: parsed.provider,
      email: parsed.email ?? null,
      role: parsed.role ?? null,
    };
    setTokenState(parsed.token);
    setOrgIdState(parsed.orgId);
    setProviderState(parsed.provider);
    setEmailState(parsed.email ?? null);
    setRoleState(parsed.role ?? null);
  }, [initialToken, initialOrgId]);

  const persistSession = useCallback((nextSession: UncodeAuthSession | null) => {
    if (typeof window === "undefined") {
      return;
    }
    if (nextSession === null) {
      window.localStorage.removeItem(UNCODE_AUTH_STORAGE_KEY);
      return;
    }
    window.localStorage.setItem(
      UNCODE_AUTH_STORAGE_KEY,
      JSON.stringify(nextSession)
    );
  }, []);

  const persistDraftSession = useCallback(
    (draft: {
      token: string | null;
      orgId: string | null;
      provider: UncodeAuthProviderKind | null;
      email: string | null;
      role: UncodeRole | null;
    }) => {
      if (!draft.token || !draft.orgId) {
        persistSession(null);
        return;
      }
      const nextSession: UncodeAuthSession = {
        token: draft.token,
        orgId: draft.orgId,
        provider: draft.provider ?? "clerk",
      };
      if (draft.email) {
        nextSession.email = draft.email;
      }
      if (draft.role) {
        nextSession.role = draft.role;
      }
      persistSession(nextSession);
    },
    [persistSession]
  );

  const setSession = useCallback(
    (nextSession: UncodeAuthSession | null) => {
      if (nextSession === null) {
        sessionRef.current = {
          token: null,
          orgId: null,
          provider: null,
          email: null,
          role: null,
        };
        setTokenState(null);
        setOrgIdState(null);
        setProviderState(null);
        setEmailState(null);
        setRoleState(null);
        persistSession(null);
        return;
      }
      sessionRef.current = {
        token: nextSession.token,
        orgId: nextSession.orgId,
        provider: nextSession.provider,
        email: nextSession.email ?? null,
        role: nextSession.role ?? null,
      };
      setTokenState(nextSession.token);
      setOrgIdState(nextSession.orgId);
      setProviderState(nextSession.provider);
      setEmailState(nextSession.email ?? null);
      setRoleState(nextSession.role ?? null);
      persistSession(nextSession);
    },
    [persistSession]
  );

  const setToken = useCallback(
    (nextToken: string | null) => {
      const nextDraft = {
        ...sessionRef.current,
        token: nextToken,
      };
      sessionRef.current = nextDraft;
      setTokenState(nextToken);
      persistDraftSession(nextDraft);
    },
    [persistDraftSession]
  );

  const setOrgId = useCallback(
    (nextOrgId: string | null) => {
      const nextDraft = {
        ...sessionRef.current,
        orgId: nextOrgId,
      };
      sessionRef.current = nextDraft;
      setOrgIdState(nextOrgId);
      persistDraftSession(nextDraft);
    },
    [persistDraftSession]
  );

  const clearSession = useCallback(() => {
    setSession(null);
  }, [setSession]);

  const getAuthHeaders = useCallback(
    () => getUncodeAuthHeaders(token, orgId),
    [token, orgId]
  );

  const value = useMemo<UncodeAuthContextValue>(
    () => ({
      token,
      orgId,
      provider,
      email,
      role,
      isAuthenticated: Boolean(token && token.trim()),
      setSession,
      setToken,
      setOrgId,
      clearSession,
      getAuthHeaders,
    }),
    [
      token,
      orgId,
      provider,
      email,
      role,
      setSession,
      setToken,
      setOrgId,
      clearSession,
      getAuthHeaders,
    ]
  );

  return (
    <UncodeAuthContext.Provider value={value}>
      {children}
    </UncodeAuthContext.Provider>
  );
}

export function useOptionalUncodeAuth(): UncodeAuthContextValue | null {
  return useContext(UncodeAuthContext) ?? null;
}

export function useUncodeAuth(): UncodeAuthContextValue {
  const context = useContext(UncodeAuthContext);
  if (context === undefined) {
    throw new Error("useUncodeAuth must be used within an UncodeAuthProvider");
  }
  return context;
}
