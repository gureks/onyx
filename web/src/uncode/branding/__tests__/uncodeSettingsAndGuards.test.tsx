/**
 * @jest-environment jsdom
 */

import React from "react";
import { render, renderHook, screen, waitFor } from "@testing-library/react";
import { SWRConfig } from "swr";
import { NextIntlClientProvider } from "next-intl";
import { BrandProvider } from "@/uncode/branding/BrandProvider";
import {
  DEFAULT_UNCODE_BRAND,
  isSafeBrandAssetUrl,
  sanitizeBrandAssetUrl,
} from "@/uncode/branding/types";
import { useSettings } from "@/lib/settings/hooks";
import { useCurrentUser } from "@/lib/users/hooks";
import { useLanguageModels } from "@/lib/languageModels/hooks";
import { useBannerQueue } from "@/lib/banner/hooks";
import { IncognitoProvider } from "@/providers/IncognitoProvider";
import type { UserContextType } from "@/providers/UserProvider";
import CreateAccountPage from "@/app/auth/create-account/page";
import HealthBanner from "@/sections/banners/HealthBanner";
import arMessages from "@/i18n/messages/ar.json";
import deMessages from "@/i18n/messages/de.json";
import enMessages from "@/i18n/messages/en.json";
import esMessages from "@/i18n/messages/es.json";
import frMessages from "@/i18n/messages/fr.json";
import jaMessages from "@/i18n/messages/ja.json";
import koMessages from "@/i18n/messages/ko.json";
import ptMessages from "@/i18n/messages/pt.json";
import zhMessages from "@/i18n/messages/zh.json";

const mockUsePathname = jest.fn<string, []>(() => "/app");
const mockUseOptionalUser = jest.fn<UserContextType | null, []>(() => null);

jest.mock("server-only", () => ({}), { virtual: true });

jest.mock("@/lib/utilsSS", () => ({
  buildUrl: (path: string) => `http://api-server:8080${path}`,
}));

jest.mock("next/navigation", () => ({
  ...jest.requireActual<typeof import("@tests/setup/mocks/nextNavigation")>(
    "@tests/setup/mocks/nextNavigation"
  ).nextNavigationMock,
  usePathname: () => mockUsePathname(),
}));

jest.mock("@/providers/UserProvider", () => ({
  useOptionalUser: () => mockUseOptionalUser(),
}));

function makeJsonResponse(payload: object, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("isSafeBrandAssetUrl SVG data URI guard", () => {
  test("rejects data:image/svg+xml and accepts raster data:image/ URLs", () => {
    expect(
      isSafeBrandAssetUrl(
        "data:image/svg+xml;base64,PHN2ZyBvbmxvYWQ9ImFsZXJ0KDEpIj48L3N2Zz4="
      )
    ).toBe(false);
    expect(
      isSafeBrandAssetUrl(
        "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg'></svg>"
      )
    ).toBe(false);
    expect(
      sanitizeBrandAssetUrl(
        "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4="
      )
    ).toBeNull();

    const pngDataUrl = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB";
    expect(isSafeBrandAssetUrl(pngDataUrl)).toBe(true);
    expect(sanitizeBrandAssetUrl(pngDataUrl)).toBe(pngDataUrl);
    expect(
      isSafeBrandAssetUrl("data:image/webp;base64,UklGRh4AAABXRUJQ")
    ).toBe(true);
    expect(
      isSafeBrandAssetUrl("data:image/x-icon;base64,AAABAAEAEBAAAAEA")
    ).toBe(true);
  });
});

describe("useSettings branding and EE disabled guard", () => {
  const originalEeFlag = process.env.NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES;

  afterEach(() => {
    jest.restoreAllMocks();
    if (originalEeFlag === undefined) {
      delete process.env.NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES;
    } else {
      process.env.NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES = originalEeFlag;
    }
  });

  test("skips /api/enterprise-settings when NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES=false", async () => {
    process.env.NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES = "false";
    mockUsePathname.mockReturnValue("/auth/login");

    const fetchSpy = jest
      .spyOn(global, "fetch")
      .mockResolvedValue(makeJsonResponse({}));

    jest.isolateModules(() => {
      jest.doMock("react", () => React);
      const {
        useSettings: isolatedUseSettings,
      } = require("@/lib/settings/hooks") as typeof import("@/lib/settings/hooks");

      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SWRConfig value={{ provider: () => new Map() }}>{children}</SWRConfig>
      );

      const { result } = renderHook(() => isolatedUseSettings(), { wrapper });
      expect(result.current.enterprise).toBeNull();
      expect(result.current.error).toBeUndefined();
    });

    const requestedUrls = fetchSpy.mock.calls.map(([url]) => String(url));
    expect(
      requestedUrls.some((url) => url.includes("/api/enterprise-settings"))
    ).toBe(false);
    expect(requestedUrls.some((url) => url.includes("/api/settings"))).toBe(
      false
    );
  });

  test("resolves Uncode appName and logoUrl from BrandProvider", () => {
    mockUsePathname.mockReturnValue("/auth/login");

    function SettingsProbe() {
      const settings = useSettings();
      return (
        <div>
          <span data-testid="settings-app-name">{settings.appName}</span>
          <span data-testid="settings-logo-url">
            {settings.logoUrl ?? "none"}
          </span>
        </div>
      );
    }

    const { rerender } = render(
      <SWRConfig value={{ provider: () => new Map() }}>
        <BrandProvider initialBrand={DEFAULT_UNCODE_BRAND}>
          <SettingsProbe />
        </BrandProvider>
      </SWRConfig>
    );

    expect(screen.getByTestId("settings-app-name")).toHaveTextContent("Uncode");
    expect(screen.getByTestId("settings-logo-url")).toHaveTextContent("none");

    rerender(
      <SWRConfig value={{ provider: () => new Map() }}>
        <BrandProvider
          initialBrand={{
            ...DEFAULT_UNCODE_BRAND,
            app_name: "Acme Intel",
            logo_url: "https://cdn.acme.com/logo.png",
          }}
        >
          <SettingsProbe />
        </BrandProvider>
      </SWRConfig>
    );

    expect(screen.getByTestId("settings-app-name")).toHaveTextContent(
      "Acme Intel"
    );
    expect(screen.getByTestId("settings-logo-url")).toHaveTextContent(
      "https://cdn.acme.com/logo.png"
    );
  });
});

describe("IncognitoProvider fetch guards", () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  test("skips incognito-availability fetch on /auth/login", () => {
    mockUsePathname.mockReturnValue("/auth/login");
    mockUseOptionalUser.mockReturnValue(null);
    const fetchSpy = jest
      .spyOn(global, "fetch")
      .mockResolvedValue(makeJsonResponse({ available: true }));

    render(
      <SWRConfig value={{ provider: () => new Map() }}>
        <IncognitoProvider>
          <div>child</div>
        </IncognitoProvider>
      </SWRConfig>
    );

    expect(fetchSpy).not.toHaveBeenCalled();
  });

  test("skips incognito-availability fetch for unauthenticated users", () => {
    mockUsePathname.mockReturnValue("/app");
    mockUseOptionalUser.mockReturnValue({
      user: null,
      userResolution: "resolved",
      isAdmin: false,
      hasAdminAccess: false,
      permissions: [],
      adminCapabilities: [],
      isUserLoading: false,
      refreshUser: async () => {},
      isCloudSuperuser: false,
      authTypeMetadata: undefined,
      updatePreferences: async () => true,
      updateUserPersonalization: async () => {},
      updateUserLanguage: async () => {},
    });
    const fetchSpy = jest
      .spyOn(global, "fetch")
      .mockResolvedValue(makeJsonResponse({ available: true }));

    render(
      <SWRConfig value={{ provider: () => new Map() }}>
        <IncognitoProvider>
          <div>child</div>
        </IncognitoProvider>
      </SWRConfig>
    );

    expect(fetchSpy).not.toHaveBeenCalled();
  });

  test("fetches incognito-availability for authenticated non-anonymous users", async () => {
    mockUsePathname.mockReturnValue("/app");
    mockUseOptionalUser.mockReturnValue({
      user: {
        id: "user-1",
        email: "alice@example.com",
        is_anonymous_user: false,
      } as UserContextType["user"],
      userResolution: "resolved",
      isAdmin: false,
      hasAdminAccess: false,
      permissions: [],
      adminCapabilities: [],
      isUserLoading: false,
      refreshUser: async () => {},
      isCloudSuperuser: false,
      authTypeMetadata: undefined,
      updatePreferences: async () => true,
      updateUserPersonalization: async () => {},
      updateUserLanguage: async () => {},
    });
    const fetchSpy = jest
      .spyOn(global, "fetch")
      .mockResolvedValue(makeJsonResponse({ available: true }));

    render(
      <SWRConfig value={{ provider: () => new Map() }}>
        <IncognitoProvider>
          <div>child</div>
        </IncognitoProvider>
      </SWRConfig>
    );

    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalledWith(
        "/api/chat/incognito-availability"
      );
    });
  });
});

function makeUnauthenticatedUserContext(): UserContextType {
  return {
    user: null,
    userResolution: "resolved",
    isAdmin: false,
    hasAdminAccess: false,
    permissions: [],
    adminCapabilities: [],
    isUserLoading: false,
    refreshUser: async () => {},
    isCloudSuperuser: false,
    authTypeMetadata: undefined,
    updatePreferences: async () => true,
    updateUserPersonalization: async () => {},
    updateUserLanguage: async () => {},
  };
}

describe("QA-005 /auth/create-account branding and i18n parity", () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  test("renders /auth/create-account with BrandProvider appName and zero 'Onyx' leakage", () => {
    mockUsePathname.mockReturnValue("/auth/create-account");
    jest
      .spyOn(global, "fetch")
      .mockResolvedValue(makeJsonResponse({ detail: "Not found" }, 404));

    const { container } = render(
      <SWRConfig value={{ provider: () => new Map(), shouldRetryOnError: false }}>
        <NextIntlClientProvider locale="en" messages={enMessages}>
          <BrandProvider
            initialBrand={{
              ...DEFAULT_UNCODE_BRAND,
              app_name: "Acme Intel",
            }}
          >
            <CreateAccountPage />
          </BrandProvider>
        </NextIntlClientProvider>
      </SWRConfig>
    );

    expect(
      screen.getByText(
        "We couldn't find your account in our records. To access Acme Intel, you need to either:"
      )
    ).toBeInTheDocument();
    expect(
      screen.getByText("Be invited to an existing Acme Intel team")
    ).toBeInTheDocument();
    expect(
      screen.getByText("Create a new Acme Intel team")
    ).toBeInTheDocument();
    expect(container.textContent).not.toContain("Onyx");
  });

  test("all 9 locale catalogs parameterize auth.createAccount with {appName} and no hardcoded Onyx", () => {
    const locales = {
      en: enMessages,
      ar: arMessages,
      de: deMessages,
      es: esMessages,
      fr: frMessages,
      ja: jaMessages,
      ko: koMessages,
      pt: ptMessages,
      zh: zhMessages,
    };

    for (const [locale, catalog] of Object.entries(locales)) {
      const createAccount = catalog.auth.createAccount;
      for (const value of [
        createAccount.notFound.description,
        createAccount.inviteOption.text,
        createAccount.createTeamOption.text,
      ]) {
        expect({ locale, value }).toEqual(
          expect.objectContaining({
            value: expect.stringContaining("{appName}"),
          })
        );
        expect(value).not.toContain("Onyx");
      }
    }
  });
});

describe("Auth-route and unauthenticated client fetch guards", () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  test("useCurrentUser skips /api/me on /auth/login", () => {
    mockUsePathname.mockReturnValue("/auth/login");
    const fetchSpy = jest
      .spyOn(global, "fetch")
      .mockResolvedValue(makeJsonResponse({}));

    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <SWRConfig value={{ provider: () => new Map() }}>{children}</SWRConfig>
    );

    renderHook(() => useCurrentUser(), { wrapper });

    const requestedUrls = fetchSpy.mock.calls.map(([url]) => String(url));
    expect(requestedUrls.some((url) => url.includes("/api/me"))).toBe(false);
  });

  test("UserProvider skips /api/me on /auth/login", () => {
    mockUsePathname.mockReturnValue("/auth/login");
    const fetchSpy = jest
      .spyOn(global, "fetch")
      .mockResolvedValue(
        makeJsonResponse({
          multi_tenant: false,
          requires_verification: false,
          has_users: true,
        })
      );

    const {
      UserProvider: ActualUserProvider,
    } = jest.requireActual<typeof import("@/providers/UserProvider")>(
      "@/providers/UserProvider"
    );

    render(
      <SWRConfig value={{ provider: () => new Map(), shouldRetryOnError: false }}>
        <NextIntlClientProvider locale="en" messages={enMessages}>
          <ActualUserProvider>
            <div>auth-child</div>
          </ActualUserProvider>
        </NextIntlClientProvider>
      </SWRConfig>
    );

    const requestedUrls = fetchSpy.mock.calls.map(([url]) => String(url));
    expect(requestedUrls.some((url) => url.includes("/api/me"))).toBe(false);
  });

  test("useLanguageModels skips /api/llm/provider on /auth/login and when unauthenticated", () => {
    const fetchSpy = jest
      .spyOn(global, "fetch")
      .mockResolvedValue(makeJsonResponse({ providers: [] }));

    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <SWRConfig value={{ provider: () => new Map() }}>
        <NextIntlClientProvider locale="en" messages={enMessages}>
          {children}
        </NextIntlClientProvider>
      </SWRConfig>
    );

    mockUsePathname.mockReturnValue("/auth/login");
    mockUseOptionalUser.mockReturnValue(null);
    renderHook(() => useLanguageModels(), { wrapper });

    mockUsePathname.mockReturnValue("/app");
    mockUseOptionalUser.mockReturnValue(makeUnauthenticatedUserContext());
    renderHook(() => useLanguageModels(), { wrapper });

    const requestedUrls = fetchSpy.mock.calls.map(([url]) => String(url));
    expect(requestedUrls.some((url) => url.includes("/api/llm/provider"))).toBe(
      false
    );
  });

  test("useBannerQueue skips /api/notifications on /auth/login, when unauthenticated, and when outside UserProvider", () => {
    const fetchSpy = jest
      .spyOn(global, "fetch")
      .mockResolvedValue(makeJsonResponse({ notifications: [] }));

    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <SWRConfig value={{ provider: () => new Map() }}>{children}</SWRConfig>
    );

    mockUsePathname.mockReturnValue("/auth/login");
    mockUseOptionalUser.mockReturnValue(null);
    renderHook(() => useBannerQueue(), { wrapper });

    mockUsePathname.mockReturnValue("/app");
    mockUseOptionalUser.mockReturnValue(makeUnauthenticatedUserContext());
    renderHook(() => useBannerQueue(), { wrapper });

    mockUsePathname.mockReturnValue("/app");
    mockUseOptionalUser.mockReturnValue(null);
    renderHook(() => useBannerQueue(), { wrapper });

    const requestedUrls = fetchSpy.mock.calls.map(([url]) => String(url));
    expect(
      requestedUrls.some((url) => url.includes("/api/notifications"))
    ).toBe(false);
  });
});

describe("HealthBanner branding inside BrandProvider", () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  test("renders Uncode and custom appName instead of Onyx when /api/health fails", async () => {
    mockUsePathname.mockReturnValue("/app");
    jest.spyOn(global, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/api/health") {
        throw new Error("Backend offline");
      }
      return makeJsonResponse({ detail: "Not found" }, 404);
    });

    const { rerender, container } = render(
      <SWRConfig value={{ provider: () => new Map(), shouldRetryOnError: false }}>
        <NextIntlClientProvider locale="en" messages={enMessages}>
          <BrandProvider initialBrand={DEFAULT_UNCODE_BRAND}>
            <HealthBanner />
          </BrandProvider>
        </NextIntlClientProvider>
      </SWRConfig>
    );

    expect(
      await screen.findByText(/your Uncode deployment/i)
    ).toBeInTheDocument();
    expect(container.textContent).not.toContain("Onyx");

    rerender(
      <SWRConfig value={{ provider: () => new Map(), shouldRetryOnError: false }}>
        <NextIntlClientProvider locale="en" messages={enMessages}>
          <BrandProvider
            initialBrand={{
              ...DEFAULT_UNCODE_BRAND,
              app_name: "Acme Intel",
            }}
          >
            <HealthBanner />
          </BrandProvider>
        </NextIntlClientProvider>
      </SWRConfig>
    );

    expect(
      await screen.findByText(/your Acme Intel deployment/i)
    ).toBeInTheDocument();
    expect(container.textContent).not.toContain("Onyx");
  });
});
