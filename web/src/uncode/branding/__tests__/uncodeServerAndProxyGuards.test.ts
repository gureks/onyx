/**
 * @jest-environment node
 */

import { NextRequest } from "next/server";
import { proxy } from "@/proxy";
import { SERVER_SIDE_ONLY__AUTH_COOKIE_NAME } from "@/lib/constants";
import {
  fetchAppName,
  generateFaviconMetadata,
} from "@/lib/app/svcSS";
import {
  fetchEnterpriseSettingsSS,
  fetchSettingsSS,
} from "@/lib/settings/svcSS";

jest.mock("server-only", () => ({}), { virtual: true });

jest.mock("@/lib/utilsSS", () => ({
  buildUrl: (path: string) => `http://api-server:8080${path}`,
  fetchSS: jest.fn(),
}));

import { fetchSS } from "@/lib/utilsSS";

const mockFetchSS = fetchSS as jest.MockedFunction<typeof fetchSS>;

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("proxy() EE rewrite gate", () => {
  const originalEeFlag = process.env.NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES;

  afterEach(() => {
    if (originalEeFlag === undefined) {
      delete process.env.NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES;
    } else {
      process.env.NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES = originalEeFlag;
    }
  });

  test("skips /ee/* rewrite when NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES=false", async () => {
    process.env.NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES = "false";

    const response = await proxy(
      new NextRequest("https://uncode.example.com/admin/groups?tab=members", {
        headers: { cookie: `${SERVER_SIDE_ONLY__AUTH_COOKIE_NAME}=session` },
      })
    );

    expect(response.headers.get("x-middleware-rewrite")).toBeNull();
  });

  test("preserves /ee/* rewrite when NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES is unset", async () => {
    delete process.env.NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES;

    const response = await proxy(
      new NextRequest("https://onyx.example.com/admin/groups?tab=members", {
        headers: { cookie: `${SERVER_SIDE_ONLY__AUTH_COOKIE_NAME}=session` },
      })
    );

    expect(response.headers.get("x-middleware-rewrite")).toBe(
      "https://onyx.example.com/ee/admin/groups"
    );
  });
});

describe("SSR settings and branding guards when EE is disabled", () => {
  const originalPublicEeFlag = process.env.NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES;
  const originalServerEeFlag = process.env.ENABLE_PAID_ENTERPRISE_EDITION_FEATURES;

  beforeEach(() => {
    process.env.NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES = "false";
    process.env.ENABLE_PAID_ENTERPRISE_EDITION_FEATURES = "false";
    mockFetchSS.mockReset();
  });

  afterEach(() => {
    jest.restoreAllMocks();
    if (originalPublicEeFlag === undefined) {
      delete process.env.NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES;
    } else {
      process.env.NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES = originalPublicEeFlag;
    }
    if (originalServerEeFlag === undefined) {
      delete process.env.ENABLE_PAID_ENTERPRISE_EDITION_FEATURES;
    } else {
      process.env.ENABLE_PAID_ENTERPRISE_EDITION_FEATURES = originalServerEeFlag;
    }
  });

  test("fetchEnterpriseSettingsSS() returns null without calling /enterprise-settings", async () => {
    const result = await fetchEnterpriseSettingsSS();

    expect(result).toBeNull();
    expect(mockFetchSS).not.toHaveBeenCalled();
  });

  test("fetchSettingsSS() fetches /settings only and skips /enterprise-settings", async () => {
    mockFetchSS.mockImplementation(async (url: string) => {
      if (url === "/settings") {
        return jsonResponse({
          auto_scroll: true,
          application_status: "active",
          gpu_enabled: false,
          maximum_chat_retention_days: null,
          notifications: [],
          needs_reindexing: false,
          anonymous_user_enabled: false,
          invite_only_enabled: false,
          deep_research_enabled: true,
          temperature_override_enabled: true,
          reasoning_override_enabled: true,
          query_history_type: "normal",
          default_language: "en",
          version: "1.0.0",
        });
      }
      throw new Error(`Unexpected fetchSS call to ${url}`);
    });

    const combined = await fetchSettingsSS();

    expect(combined).not.toBeNull();
    expect(combined?.enterpriseSettings).toBeNull();
    expect(combined?.customAnalyticsScript).toBeNull();
    expect(mockFetchSS).toHaveBeenCalledTimes(1);
    expect(mockFetchSS).toHaveBeenCalledWith("/settings");
  });

  test("fetchAppName() returns public Uncode branding or 'Uncode' default without /enterprise-settings", async () => {
    const fetchSpy = jest
      .spyOn(global, "fetch")
      .mockResolvedValueOnce(jsonResponse({ app_name: "Acme Intel" }))
      .mockResolvedValueOnce(jsonResponse({}, 500));

    expect(await fetchAppName()).toBe("Acme Intel");
    expect(await fetchAppName()).toBe("Uncode");

    expect(mockFetchSS).not.toHaveBeenCalled();
    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(fetchSpy).toHaveBeenNthCalledWith(
      1,
      "http://api-server:8080/uncode/branding/public",
      { cache: "no-store" }
    );
  });

  test("generateFaviconMetadata() uses sanitized public branding favicon and skips /enterprise-settings", async () => {
    const fetchSpy = jest
      .spyOn(global, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({ favicon_url: "https://cdn.acme.com/favicon.png" })
      )
      .mockResolvedValueOnce(
        jsonResponse({ favicon_url: "javascript:alert(1)" })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          favicon_url: "data:image/svg+xml;base64,PHN2Zy8+",
        })
      );

    expect(await generateFaviconMetadata()).toEqual({
      icon: "https://cdn.acme.com/favicon.png",
    });
    expect(await generateFaviconMetadata()).toEqual({ icon: "/onyx.ico" });
    expect(await generateFaviconMetadata()).toEqual({ icon: "/onyx.ico" });

    expect(mockFetchSS).not.toHaveBeenCalled();
    expect(fetchSpy).toHaveBeenCalledTimes(3);
  });
});
