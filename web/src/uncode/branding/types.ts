export interface UncodeBrandConfig {
  id?: string | null;
  org_id: string;
  app_name: string;
  logo_url: string | null;
  favicon_url: string | null;
  primary_color: string;
  accent_color: string;
  custom_domain: string | null;
  support_email: string | null;
  hide_powered_by: boolean;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface UncodeBrandContextValue {
  brand: UncodeBrandConfig;
  isLoading: boolean;
  refreshBrand: () => Promise<void>;
}

export const DEFAULT_UNCODE_BRAND: UncodeBrandConfig = {
  id: null,
  org_id: "default",
  app_name: "Uncode",
  logo_url: null,
  favicon_url: null,
  primary_color: "#0F172A",
  accent_color: "#2563EB",
  custom_domain: null,
  support_email: null,
  hide_powered_by: true,
  created_at: null,
  updated_at: null,
};

const HEX_COLOR_RE = /^#[0-9a-fA-F]{6}$/;
const ALLOWED_DATA_IMAGE_RE =
  /^data:image\/(png|jpeg|jpg|webp|gif|x-icon|vnd\.microsoft\.icon);base64,[A-Za-z0-9+/=]+$/i;

export function isValidHexColor(color: string | null | undefined): boolean {
  if (!color) return false;
  return HEX_COLOR_RE.test(color.trim());
}

export function isSafeBrandAssetUrl(url: string | null | undefined): boolean {
  if (!url) return false;
  const trimmed = url.trim();
  if (!trimmed) return false;

  const lowered = trimmed.toLowerCase();
  if (lowered.startsWith("data:image/")) {
    return ALLOWED_DATA_IMAGE_RE.test(trimmed);
  }
  if (lowered.startsWith("https://") || lowered.startsWith("http://")) {
    try {
      const parsed = new URL(trimmed);
      return Boolean(parsed.host);
    } catch {
      return false;
    }
  }
  if (trimmed.startsWith("/") && !trimmed.startsWith("//")) {
    return true;
  }
  return false;
}

export function sanitizeBrandAssetUrl(
  url: string | null | undefined
): string | null {
  if (!url) return null;
  const trimmed = url.trim();
  return isSafeBrandAssetUrl(trimmed) ? trimmed : null;
}

export function normalizeBrandConfig(raw: {
  id?: string | null;
  org_id?: string | null;
  app_name?: string | null;
  logo_url?: string | null;
  favicon_url?: string | null;
  primary_color?: string | null;
  accent_color?: string | null;
  custom_domain?: string | null;
  support_email?: string | null;
  hide_powered_by?: boolean | null;
  created_at?: string | null;
  updated_at?: string | null;
} | null): UncodeBrandConfig {
  if (!raw || typeof raw !== "object") {
    return DEFAULT_UNCODE_BRAND;
  }

  const appName =
    typeof raw.app_name === "string" && raw.app_name.trim().length > 0
      ? raw.app_name.trim()
      : DEFAULT_UNCODE_BRAND.app_name;

  const primaryColor = isValidHexColor(raw.primary_color)
    ? (raw.primary_color ?? DEFAULT_UNCODE_BRAND.primary_color).trim()
    : DEFAULT_UNCODE_BRAND.primary_color;

  const accentColor = isValidHexColor(raw.accent_color)
    ? (raw.accent_color ?? DEFAULT_UNCODE_BRAND.accent_color).trim()
    : DEFAULT_UNCODE_BRAND.accent_color;

  return {
    id: typeof raw.id === "string" ? raw.id : null,
    org_id:
      typeof raw.org_id === "string" && raw.org_id.trim().length > 0
        ? raw.org_id.trim()
        : DEFAULT_UNCODE_BRAND.org_id,
    app_name: appName,
    logo_url: sanitizeBrandAssetUrl(
      typeof raw.logo_url === "string" ? raw.logo_url : null
    ),
    favicon_url: sanitizeBrandAssetUrl(
      typeof raw.favicon_url === "string" ? raw.favicon_url : null
    ),
    primary_color: primaryColor,
    accent_color: accentColor,
    custom_domain:
      typeof raw.custom_domain === "string" && raw.custom_domain.trim()
        ? raw.custom_domain.trim()
        : null,
    support_email:
      typeof raw.support_email === "string" && raw.support_email.trim()
        ? raw.support_email.trim()
        : null,
    hide_powered_by:
      typeof raw.hide_powered_by === "boolean"
        ? raw.hide_powered_by
        : DEFAULT_UNCODE_BRAND.hide_powered_by,
    created_at: typeof raw.created_at === "string" ? raw.created_at : null,
    updated_at: typeof raw.updated_at === "string" ? raw.updated_at : null,
  };
}
