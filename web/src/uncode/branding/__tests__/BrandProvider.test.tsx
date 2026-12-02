/**
 * @jest-environment jsdom
 */

import React from "react";
import { render, screen, waitFor } from "@testing-library/react";
import {
  BrandProvider,
  UncodeBrandLogo,
  useUncodeBrand,
} from "@/uncode/branding/BrandProvider";
import {
  DEFAULT_UNCODE_BRAND,
  isValidHexColor,
  normalizeBrandConfig,
  sanitizeBrandAssetUrl,
  type UncodeBrandConfig,
} from "@/uncode/branding/types";

function BrandProbe() {
  const { brand } = useUncodeBrand();
  return (
    <div data-testid="brand-probe">
      <span data-testid="app-name">{brand.app_name}</span>
      <span data-testid="primary-color">{brand.primary_color}</span>
      <span data-testid="accent-color">{brand.accent_color}</span>
      <UncodeBrandLogo showName />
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

describe("BrandProvider", () => {
  beforeEach(() => {
    document.title = "";
    document.documentElement.style.removeProperty("--uncode-primary");
    document.documentElement.style.removeProperty("--uncode-accent");
    document.head.innerHTML = '<link rel="icon" href="/default-favicon.ico" />';
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  test("falls back to default Uncode branding when public fetch fails", async () => {
    const fetchSpy = jest
      .spyOn(global, "fetch")
      .mockRejectedValue(new Error("network offline"));

    render(
      <BrandProvider>
        <BrandProbe />
      </BrandProvider>
    );

    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalledTimes(1);
    });

    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(String(fetchSpy.mock.calls[0]?.[0])).toContain(
      "/api/uncode/branding/public"
    );
    expect(screen.getByTestId("app-name")).toHaveTextContent(
      DEFAULT_UNCODE_BRAND.app_name
    );
    expect(screen.getByTestId("primary-color")).toHaveTextContent("#0F172A");
    expect(screen.getByTestId("accent-color")).toHaveTextContent("#2563EB");
    expect(
      document.documentElement.style.getPropertyValue("--uncode-primary")
    ).toBe("#0F172A");
    expect(
      document.documentElement.style.getPropertyValue("--uncode-accent")
    ).toBe("#2563EB");
    expect(document.querySelector("img")).toBeNull();
  });

  test("fetches /api/uncode/branding/public, updates CSS vars, title, favicon, and logo", async () => {
    const acmeBrand: UncodeBrandConfig = {
      org_id: "org_acme",
      app_name: "Acme Knowledge",
      logo_url: "https://cdn.acme.com/logo.svg",
      favicon_url: "https://cdn.acme.com/favicon.ico",
      primary_color: "#112233",
      accent_color: "#EC4899",
      custom_domain: "intel.acme.com",
      support_email: "support@acme.com",
      hide_powered_by: true,
    };

    const fetchSpy = jest
      .spyOn(global, "fetch")
      .mockResolvedValue(makeJsonResponse(acmeBrand));

    render(
      <BrandProvider orgId="org_acme">
        <BrandProbe />
      </BrandProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("app-name")).toHaveTextContent(
        "Acme Knowledge"
      );
    });

    expect(String(fetchSpy.mock.calls[0]?.[0])).toContain(
      "/api/uncode/branding/public?org_id=org_acme"
    );
    expect(
      document.documentElement.style.getPropertyValue("--uncode-primary")
    ).toBe("#112233");
    expect(
      document.documentElement.style.getPropertyValue("--uncode-accent")
    ).toBe("#EC4899");
    expect(document.title).toBe("Acme Knowledge");

    const logoImg = screen.getByRole("img", { name: "Acme Knowledge" });
    expect(logoImg).toHaveAttribute("src", "https://cdn.acme.com/logo.svg");

    const iconLink = document.querySelector("link[rel~='icon']");
    expect(iconLink).not.toBeNull();
    expect(iconLink).toHaveAttribute(
      "href",
      "https://cdn.acme.com/favicon.ico"
    );
  });

  test("uses authenticated /api/uncode/branding endpoint when authToken and orgId are provided", async () => {
    const fetchSpy = jest.spyOn(global, "fetch").mockResolvedValue(
      makeJsonResponse({
        org_id: "org_beta",
        app_name: "Beta Portal",
        primary_color: "#0F172A",
        accent_color: "#10B981",
        hide_powered_by: true,
      })
    );

    render(
      <BrandProvider authToken="test-jwt-token" orgId="org_beta">
        <BrandProbe />
      </BrandProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("app-name")).toHaveTextContent("Beta Portal");
    });

    expect(fetchSpy).toHaveBeenCalledWith(
      "/api/uncode/branding",
      expect.objectContaining({
        headers: expect.objectContaining({
          Authorization: "Bearer test-jwt-token",
          "X-Uncode-Org-Id": "org_beta",
        }),
      })
    );
  });

  test("rejects unsafe javascript: logo URLs and falls back to SVG logo", async () => {
    jest.spyOn(global, "fetch").mockResolvedValue(
      makeJsonResponse({
        org_id: "org_xss",
        app_name: "Unsafe Corp",
        logo_url: "javascript:alert(1)",
        favicon_url: "javascript:alert(2)",
        primary_color: "not-a-hex",
        accent_color: "#2563EB",
        hide_powered_by: true,
      })
    );

    render(
      <BrandProvider>
        <BrandProbe />
      </BrandProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("app-name")).toHaveTextContent("Unsafe Corp");
    });

    expect(document.querySelector("img")).toBeNull();
    expect(document.querySelector("svg")).not.toBeNull();
    expect(
      document.documentElement.style.getPropertyValue("--uncode-primary")
    ).toBe("#0F172A");

    expect(isValidHexColor("#0F172A")).toBe(true);
    expect(isValidHexColor("red")).toBe(false);
    expect(sanitizeBrandAssetUrl("javascript:alert(1)")).toBeNull();
    expect(sanitizeBrandAssetUrl("//evil.example/logo.png")).toBeNull();
    expect(sanitizeBrandAssetUrl("data:text/html,<script>1</script>")).toBeNull();
    expect(sanitizeBrandAssetUrl("https://cdn.example.com/logo.png")).toBe(
      "https://cdn.example.com/logo.png"
    );

    const normalized = normalizeBrandConfig({
      app_name: "Test Brand",
      logo_url: "javascript:alert(1)",
      primary_color: "invalid",
    });
    expect(normalized.logo_url).toBeNull();
    expect(normalized.primary_color).toBe(DEFAULT_UNCODE_BRAND.primary_color);
  });
});
