import type { Metadata } from "next";
import { fetchEnterpriseSettingsSS } from "@/lib/settings/svcSS";
import { buildUrl } from "@/lib/utilsSS";
import { sanitizeBrandAssetUrl } from "@/uncode/branding/types";

interface PublicUncodeBranding {
  app_name?: string | null;
  favicon_url?: string | null;
}

function isEeExplicitlyDisabled(): boolean {
  return (
    process.env.ENABLE_PAID_ENTERPRISE_EDITION_FEATURES?.toLowerCase() ===
      "false" ||
    process.env.NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES?.toLowerCase() === "false"
  );
}

async function fetchPublicUncodeBrandingSS(): Promise<PublicUncodeBranding | null> {
  try {
    const res = await fetch(buildUrl("/uncode/branding/public"), {
      cache: "no-store",
    });
    if (!res.ok) return null;
    const data: PublicUncodeBranding = await res.json();
    return data;
  } catch {
    return null;
  }
}

/** Server-side twin of useSettings().appName for server components. */
export async function fetchAppName(): Promise<string> {
  const eeDisabled = isEeExplicitlyDisabled();
  const enterprise = await fetchEnterpriseSettingsSS();
  if (enterprise?.application_name?.trim()) {
    return enterprise.application_name.trim();
  }
  if (enterprise === null && eeDisabled) {
    const branding = await fetchPublicUncodeBrandingSS();
    return branding?.app_name?.trim() || "Uncode";
  }
  return "Onyx";
}

export async function generateFaviconMetadata(): Promise<Metadata["icons"]> {
  const eeDisabled = isEeExplicitlyDisabled();
  const enterprise = await fetchEnterpriseSettingsSS();
  if (enterprise?.use_custom_logo) {
    return { icon: "/api/enterprise-settings/logo" };
  }
  if (enterprise === null && eeDisabled) {
    const branding = await fetchPublicUncodeBrandingSS();
    return {
      icon: sanitizeBrandAssetUrl(branding?.favicon_url) || "/onyx.ico",
    };
  }
  return { icon: "/onyx.ico" };
}

export async function generateAdminTitleMetadata(): Promise<Metadata["title"]> {
  return `Admin | ${await fetchAppName()}`;
}

/** The backend's version, from its `/version` route; `null` when it fails. */
export async function getBackendVersion(): Promise<string | null> {
  try {
    const res = await fetch(buildUrl("/version"));
    if (!res.ok) {
      return null;
    }
    const data: { backend_version: string } = await res.json();
    return data.backend_version;
  } catch (e) {
    console.log(`Error fetching backend version info: ${e}`);
    return null;
  }
}
