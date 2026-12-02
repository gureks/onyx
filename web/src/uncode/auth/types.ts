export type UncodeAuthProviderKind = "clerk" | "google";

export type UncodeRole = "admin" | "curator" | "member";

export interface UncodeAuthSession {
  token: string;
  orgId: string;
  provider: UncodeAuthProviderKind;
  email?: string;
  role?: UncodeRole;
}

export interface UncodeAuthHeaders {
  Authorization?: string;
  "X-Uncode-Org-Id"?: string;
}

export interface UncodeAuthContextValue {
  token: string | null;
  orgId: string | null;
  provider: UncodeAuthProviderKind | null;
  email: string | null;
  role: UncodeRole | null;
  isAuthenticated: boolean;
  setSession: (session: UncodeAuthSession | null) => void;
  setToken: (token: string | null) => void;
  setOrgId: (orgId: string | null) => void;
  clearSession: () => void;
  getAuthHeaders: () => UncodeAuthHeaders;
}
