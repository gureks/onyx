/**
 * @jest-environment jsdom
 */

import React from "react";
import { act, render, screen, waitFor } from "@testing-library/react";
import {
  UncodeAuthProvider,
  getUncodeAuthHeaders,
  useUncodeAuth,
} from "@/uncode/auth/UncodeAuthProvider";
import { BrandProvider, useUncodeBrand } from "@/uncode/branding/BrandProvider";
import type { UncodeAuthContextValue } from "@/uncode/auth/types";

const STORAGE_KEY = "uncode_auth_session";

function AuthProbe({
  onContext,
}: {
  onContext?: (ctx: UncodeAuthContextValue) => void;
}) {
  const auth = useUncodeAuth();
  React.useEffect(() => {
    onContext?.(auth);
  }, [auth, onContext]);

  return (
    <div data-testid="auth-probe">
      <span data-testid="token">{auth.token ?? ""}</span>
      <span data-testid="org-id">{auth.orgId ?? ""}</span>
      <span data-testid="provider">{auth.provider ?? ""}</span>
      <span data-testid="email">{auth.email ?? ""}</span>
      <span data-testid="role">{auth.role ?? ""}</span>
      <span data-testid="authenticated">{String(auth.isAuthenticated)}</span>
      <span data-testid="headers">{JSON.stringify(auth.getAuthHeaders())}</span>
    </div>
  );
}

function BrandAndAuthProbe({
  onAuth,
}: {
  onAuth?: (ctx: UncodeAuthContextValue) => void;
}) {
  const auth = useUncodeAuth();
  const { brand } = useUncodeBrand();
  React.useEffect(() => {
    onAuth?.(auth);
  }, [auth, onAuth]);

  return (
    <div>
      <span data-testid="auth-org">{auth.orgId ?? ""}</span>
      <span data-testid="brand-name">{brand.app_name}</span>
      <span data-testid="brand-primary">{brand.primary_color}</span>
    </div>
  );
}

function makeJsonResponse(payload: object, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => payload,
  } as Response;
}

describe("UncodeAuthProvider", () => {
  beforeEach(() => {
    window.localStorage.clear();
    document.title = "";
    document.documentElement.style.removeProperty("--uncode-primary");
    document.documentElement.style.removeProperty("--uncode-accent");
  });

  afterEach(() => {
    jest.restoreAllMocks();
    window.localStorage.clear();
  });

  test("hydrates initial session from localStorage", async () => {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        token: "jwt-hydrated",
        orgId: "org_hydrated",
        provider: "clerk",
        email: "alice@acme.com",
        role: "admin",
      })
    );

    render(
      <UncodeAuthProvider>
        <AuthProbe />
      </UncodeAuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    });

    expect(screen.getByTestId("token")).toHaveTextContent("jwt-hydrated");
    expect(screen.getByTestId("org-id")).toHaveTextContent("org_hydrated");
    expect(screen.getByTestId("provider")).toHaveTextContent("clerk");
    expect(screen.getByTestId("email")).toHaveTextContent("alice@acme.com");
    expect(screen.getByTestId("role")).toHaveTextContent("admin");
    expect(
      JSON.parse(screen.getByTestId("headers").textContent ?? "{}")
    ).toEqual({
      Authorization: "Bearer jwt-hydrated",
      "X-Uncode-Org-Id": "org_hydrated",
    });
  });

  test("ignores invalid localStorage payload safely", () => {
    window.localStorage.setItem(STORAGE_KEY, "{not-valid-json");

    render(
      <UncodeAuthProvider>
        <AuthProbe />
      </UncodeAuthProvider>
    );

    expect(screen.getByTestId("authenticated")).toHaveTextContent("false");
    expect(screen.getByTestId("token")).toHaveTextContent("");
    expect(screen.getByTestId("org-id")).toHaveTextContent("");
  });

  test("setSession persists to localStorage and clearSession removes it", () => {
    let latestAuth: UncodeAuthContextValue | null = null;
    render(
      <UncodeAuthProvider>
        <AuthProbe
          onContext={(ctx) => {
            latestAuth = ctx;
          }}
        />
      </UncodeAuthProvider>
    );

    act(() => {
      latestAuth?.setSession({
        token: "jwt-session-1",
        orgId: "org_alpha",
        provider: "google",
        email: "bob@alpha.com",
        role: "curator",
      });
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    expect(screen.getByTestId("provider")).toHaveTextContent("google");
    expect(JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? "{}")).toEqual(
      {
        token: "jwt-session-1",
        orgId: "org_alpha",
        provider: "google",
        email: "bob@alpha.com",
        role: "curator",
      }
    );

    act(() => {
      latestAuth?.clearSession();
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("false");
    expect(screen.getByTestId("token")).toHaveTextContent("");
    expect(screen.getByTestId("org-id")).toHaveTextContent("");
    expect(window.localStorage.getItem(STORAGE_KEY)).toBeNull();
  });

  test("setToken and setOrgId persist updated session to localStorage", () => {
    let latestAuth: UncodeAuthContextValue | null = null;
    render(
      <UncodeAuthProvider>
        <AuthProbe
          onContext={(ctx) => {
            latestAuth = ctx;
          }}
        />
      </UncodeAuthProvider>
    );

    act(() => {
      latestAuth?.setSession({
        token: "jwt-initial",
        orgId: "org_one",
        provider: "google",
        email: "user@one.com",
        role: "member",
      });
    });

    act(() => {
      latestAuth?.setToken("jwt-rotated");
    });

    expect(JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? "{}")).toEqual(
      {
        token: "jwt-rotated",
        orgId: "org_one",
        provider: "google",
        email: "user@one.com",
        role: "member",
      }
    );

    act(() => {
      latestAuth?.setOrgId("org_two");
    });

    expect(JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? "{}")).toEqual(
      {
        token: "jwt-rotated",
        orgId: "org_two",
        provider: "google",
        email: "user@one.com",
        role: "member",
      }
    );

    // Clearing token removes persisted session so stale credentials do not linger.
    act(() => {
      latestAuth?.setToken(null);
    });
    expect(window.localStorage.getItem(STORAGE_KEY)).toBeNull();

    // Setting both token and orgId from empty state persists a complete session.
    act(() => {
      latestAuth?.setToken("jwt-fresh");
      latestAuth?.setOrgId("org_fresh");
    });
    expect(JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? "{}")).toEqual(
      {
        token: "jwt-fresh",
        orgId: "org_fresh",
        provider: "google",
        email: "user@one.com",
        role: "member",
      }
    );
  });

  test("useUncodeAuth throws outside UncodeAuthProvider and getUncodeAuthHeaders trims values", () => {
    expect(getUncodeAuthHeaders("  tok  ", "  org_1  ")).toEqual({
      Authorization: "Bearer tok",
      "X-Uncode-Org-Id": "org_1",
    });
    expect(getUncodeAuthHeaders("", null)).toEqual({});

    const consoleSpy = jest
      .spyOn(console, "error")
      .mockImplementation(() => {});
    expect(() => render(<AuthProbe />)).toThrow(
      "useUncodeAuth must be used within an UncodeAuthProvider"
    );
    consoleSpy.mockRestore();
  });

  test("integrates with BrandProvider to fetch authenticated org branding", async () => {
    let latestAuth: UncodeAuthContextValue | null = null;
    const fetchSpy = jest
      .spyOn(global, "fetch")
      .mockImplementation(async (input) => {
        const url = String(input);
        if (url === "/api/uncode/branding") {
          return makeJsonResponse({
            org_id: "org_acme",
            app_name: "Acme Workspace",
            primary_color: "#123456",
            accent_color: "#654321",
            hide_powered_by: true,
          });
        }
        return makeJsonResponse({
          org_id: "default",
          app_name: "Uncode",
          primary_color: "#0F172A",
          accent_color: "#2563EB",
          hide_powered_by: true,
        });
      });

    render(
      <UncodeAuthProvider>
        <BrandProvider>
          <BrandAndAuthProbe
            onAuth={(ctx) => {
              latestAuth = ctx;
            }}
          />
        </BrandProvider>
      </UncodeAuthProvider>
    );

    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalled();
    });
    expect(screen.getByTestId("brand-name")).toHaveTextContent("Uncode");

    act(() => {
      latestAuth?.setSession({
        token: "jwt-acme",
        orgId: "org_acme",
        provider: "clerk",
      });
    });

    await waitFor(() => {
      expect(screen.getByTestId("brand-name")).toHaveTextContent(
        "Acme Workspace"
      );
    });

    expect(fetchSpy).toHaveBeenLastCalledWith(
      "/api/uncode/branding",
      expect.objectContaining({
        headers: {
          Authorization: "Bearer jwt-acme",
          "X-Uncode-Org-Id": "org_acme",
        },
      })
    );
    expect(
      document.documentElement.style.getPropertyValue("--uncode-primary")
    ).toBe("#123456");
  });
});
