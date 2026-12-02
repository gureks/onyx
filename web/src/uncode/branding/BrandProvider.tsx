"use client";

import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";
import { Text } from "@opal/components";
import { Section } from "@opal/layouts";
import { SvgOnyxLogo } from "@opal/logos";
import { useOptionalUncodeAuth } from "@/uncode/auth/UncodeAuthProvider";
import {
  DEFAULT_UNCODE_BRAND,
  UncodeBrandConfig,
  UncodeBrandContextValue,
  isValidHexColor,
  normalizeBrandConfig,
  sanitizeBrandAssetUrl,
} from "./types";

const DEFAULT_BRAND_CONTEXT_VALUE: UncodeBrandContextValue = {
  brand: DEFAULT_UNCODE_BRAND,
  isLoading: false,
  refreshBrand: async () => {},
};

export const BrandContext = createContext<UncodeBrandContextValue | undefined>(
  undefined
);

export interface BrandProviderProps {
  children: React.ReactNode;
  initialBrand?: UncodeBrandConfig;
  authToken?: string | null;
  orgId?: string | null;
}

interface BrandRequestConfig {
  url: string;
  headers?: Record<string, string>;
}

function buildBrandRequest(
  authToken?: string | null,
  orgId?: string | null
): BrandRequestConfig {
  if (authToken && orgId) {
    return {
      url: "/api/uncode/branding",
      headers: {
        Authorization: `Bearer ${authToken}`,
        "X-Uncode-Org-Id": orgId,
      },
    };
  }

  if (orgId && orgId.trim().length > 0) {
    return {
      url: `/api/uncode/branding/public?org_id=${encodeURIComponent(orgId.trim())}`,
    };
  }

  const hostname =
    typeof window !== "undefined" ? window.location.hostname : "";
  if (hostname) {
    return {
      url: `/api/uncode/branding/public?domain=${encodeURIComponent(hostname)}`,
    };
  }

  return { url: "/api/uncode/branding/public" };
}

function applyBrandDocumentStyles(brand: UncodeBrandConfig): void {
  if (typeof document === "undefined") return;

  const primary = isValidHexColor(brand.primary_color)
    ? brand.primary_color
    : DEFAULT_UNCODE_BRAND.primary_color;
  const accent = isValidHexColor(brand.accent_color)
    ? brand.accent_color
    : DEFAULT_UNCODE_BRAND.accent_color;

  document.documentElement.style.setProperty("--uncode-primary", primary);
  document.documentElement.style.setProperty("--uncode-accent", accent);

  if (brand.app_name && brand.app_name.trim().length > 0) {
    document.title = brand.app_name;
  }

  const safeFavicon = sanitizeBrandAssetUrl(brand.favicon_url);
  if (safeFavicon) {
    const iconLink = document.querySelector("link[rel~='icon']");
    if (iconLink instanceof HTMLLinkElement) {
      iconLink.href = safeFavicon;
    }
  }
}

export function BrandProvider({
  children,
  initialBrand,
  authToken,
  orgId,
}: BrandProviderProps) {
  const uncodeAuth = useOptionalUncodeAuth();
  const effectiveAuthToken = authToken ?? uncodeAuth?.token ?? null;
  const effectiveOrgId = orgId ?? uncodeAuth?.orgId ?? null;

  const [brand, setBrand] = useState<UncodeBrandConfig>(
    initialBrand ?? DEFAULT_UNCODE_BRAND
  );
  const [isLoading, setIsLoading] = useState<boolean>(!initialBrand);

  const loadBrand = useCallback(
    async (signal?: AbortSignal) => {
      if (typeof fetch !== "function") {
        setIsLoading(false);
        return;
      }

      setIsLoading(true);
      const { url, headers } = buildBrandRequest(
        effectiveAuthToken,
        effectiveOrgId
      );
      try {
        const response = await fetch(url, {
          headers,
          signal,
        });
        if (!response.ok) {
          if (!signal?.aborted) {
            setBrand(initialBrand ?? DEFAULT_UNCODE_BRAND);
          }
          return;
        }
        const payload = await response.json();
        if (!signal?.aborted) {
          setBrand(normalizeBrandConfig(payload));
        }
      } catch {
        if (!signal?.aborted) {
          setBrand(initialBrand ?? DEFAULT_UNCODE_BRAND);
        }
      } finally {
        if (!signal?.aborted) {
          setIsLoading(false);
        }
      }
    },
    [effectiveAuthToken, effectiveOrgId, initialBrand]
  );

  useEffect(() => {
    if (initialBrand) {
      setBrand(initialBrand);
      setIsLoading(false);
      return;
    }

    const controller = new AbortController();
    void loadBrand(controller.signal);
    return () => {
      controller.abort();
    };
  }, [initialBrand, loadBrand]);

  useEffect(() => {
    applyBrandDocumentStyles(brand);
  }, [brand]);

  const refreshBrand = useCallback(async () => {
    await loadBrand();
  }, [loadBrand]);

  const value = useMemo<UncodeBrandContextValue>(
    () => ({
      brand,
      isLoading,
      refreshBrand,
    }),
    [brand, isLoading, refreshBrand]
  );

  return (
    <BrandContext.Provider value={value}>{children}</BrandContext.Provider>
  );
}

export function useOptionalUncodeBrand(): UncodeBrandContextValue | null {
  return useContext(BrandContext) ?? null;
}

export function useUncodeBrand(): UncodeBrandContextValue {
  return useContext(BrandContext) ?? DEFAULT_BRAND_CONTEXT_VALUE;
}

export interface UncodeBrandLogoProps {
  size?: number;
  showName?: boolean;
  className?: string;
}

export function UncodeBrandLogo({
  size = 24,
  showName = true,
  className,
}: UncodeBrandLogoProps) {
  const { brand } = useUncodeBrand();
  const safeLogoUrl = sanitizeBrandAssetUrl(brand.logo_url);

  return (
    <Section
      flexDirection="row"
      alignItems="center"
      justifyContent="start"
      gap={2}
      width="fit"
      height="fit"
      className={className}
    >
      {safeLogoUrl ? (
        <img
          src={safeLogoUrl}
          alt={brand.app_name}
          width={size}
          height={size}
          className="rounded object-contain shrink-0"
        />
      ) : (
        <SvgOnyxLogo size={size} className="shrink-0" />
      )}
      {showName && (
        <Text font="heading-section" color="text-05" maxLines={1}>
          {brand.app_name}
        </Text>
      )}
    </Section>
  );
}
