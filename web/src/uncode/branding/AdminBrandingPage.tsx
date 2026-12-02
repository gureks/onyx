"use client";

import React, { useCallback, useEffect, useState } from "react";
import { useTranslations } from "next-intl";
import { ADMIN_ROUTES } from "@/lib/admin-routes";
import { Button, Card, InputTypeIn, MessageCard } from "@opal/components";
import { InputVertical, Section, SettingsLayouts } from "@opal/layouts";
import { useUncodeBrand } from "./BrandProvider";
import { DEFAULT_UNCODE_BRAND, isValidHexColor } from "./types";

const route = ADMIN_ROUTES.BRANDING;

interface BrandingFormState {
  org_id: string;
  app_name: string;
  logo_url: string;
  favicon_url: string;
  primary_color: string;
  accent_color: string;
  custom_domain: string;
}

const INITIAL_FORM: BrandingFormState = {
  org_id: "default",
  app_name: DEFAULT_UNCODE_BRAND.app_name,
  logo_url: "",
  favicon_url: "",
  primary_color: DEFAULT_UNCODE_BRAND.primary_color,
  accent_color: DEFAULT_UNCODE_BRAND.accent_color,
  custom_domain: "",
};

export function AdminBrandingPage() {
  const t = useTranslations("admin.branding");
  const { brand, refreshBrand } = useUncodeBrand();
  const [form, setForm] = useState<BrandingFormState>(INITIAL_FORM);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [isSaving, setIsSaving] = useState<boolean>(false);
  const [statusMsg, setStatusMsg] = useState<{
    type: "success" | "error";
    text: string;
  } | null>(null);

  const loadBranding = useCallback(async (orgId: string) => {
    setIsLoading(true);
    setStatusMsg(null);
    try {
      const res = await fetch(
        `/api/uncode/branding/admin?org_id=${encodeURIComponent(orgId)}`,
        {
          method: "GET",
          credentials: "include",
        }
      );
      if (!res.ok) {
        const body = await res.text();
        throw new Error(body || `Failed to load branding (${res.status})`);
      }
      const data = await res.json();
      setForm({
        org_id: data.org_id || orgId,
        app_name: data.app_name || DEFAULT_UNCODE_BRAND.app_name,
        logo_url: data.logo_url || "",
        favicon_url: data.favicon_url || "",
        primary_color: data.primary_color || DEFAULT_UNCODE_BRAND.primary_color,
        accent_color:
          data.accent_color || DEFAULT_UNCODE_BRAND.accent_color,
        custom_domain: data.custom_domain || "",
      });
    } catch (err) {
      setStatusMsg({
        type: "error",
        text: err instanceof Error ? err.message : "Failed to load branding.",
      });
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadBranding(brand.org_id || "default");
  }, [brand.org_id, loadBranding]);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setStatusMsg(null);

    if (!form.app_name.trim()) {
      setStatusMsg({ type: "error", text: t("appNameRequired") });
      return;
    }
    if (!isValidHexColor(form.primary_color)) {
      setStatusMsg({ type: "error", text: t("invalidPrimaryColor") });
      return;
    }
    if (!isValidHexColor(form.accent_color)) {
      setStatusMsg({ type: "error", text: t("invalidSecondaryColor") });
      return;
    }

    setIsSaving(true);
    try {
      const res = await fetch(
        `/api/uncode/branding/admin?org_id=${encodeURIComponent(form.org_id.trim() || "default")}`,
        {
          method: "PUT",
          credentials: "include",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            app_name: form.app_name.trim(),
            logo_url: form.logo_url.trim() || null,
            favicon_url: form.favicon_url.trim() || null,
            primary_color: form.primary_color.trim(),
            accent_color: form.accent_color.trim(),
            custom_domain: form.custom_domain.trim() || null,
          }),
        }
      );
      if (!res.ok) {
        const errData = await res.json().catch(() => null);
        throw new Error(
          errData?.detail || `Failed to save branding (${res.status})`
        );
      }
      await refreshBrand();
      setStatusMsg({
        type: "success",
        text: t("savedMessage"),
      });
    } catch (err) {
      setStatusMsg({
        type: "error",
        text: err instanceof Error ? err.message : "Failed to save branding.",
      });
    } finally {
      setIsSaving(false);
    }
  };

  const handleReset = async () => {
    setStatusMsg(null);
    setIsSaving(true);
    try {
      const orgId = form.org_id.trim() || "default";
      const res = await fetch(
        `/api/uncode/branding/admin?org_id=${encodeURIComponent(orgId)}`,
        {
          method: "DELETE",
          credentials: "include",
        }
      );
      if (!res.ok) {
        throw new Error(`Failed to reset branding (${res.status})`);
      }
      await loadBranding(orgId);
      await refreshBrand();
      setStatusMsg({
        type: "success",
        text: t("resetMessage"),
      });
    } catch (err) {
      setStatusMsg({
        type: "error",
        text: err instanceof Error ? err.message : "Failed to reset branding.",
      });
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <SettingsLayouts.Root width="md">
      <SettingsLayouts.Header
        icon={route.icon}
        title={t("title")}
        description={t("description")}
      />
      <SettingsLayouts.Body>
        <Section gap={1.5}>
          {statusMsg && (
            <MessageCard
              title={statusMsg.text}
              variant={statusMsg.type === "error" ? "error" : "info"}
            />
          )}

          <Card>
            <form onSubmit={handleSave}>
              <Section gap={1.25}>
                <InputVertical title={t("orgIdLabel")} withLabel>
                  <InputTypeIn
                    value={form.org_id}
                    onChange={(e) =>
                      setForm({ ...form, org_id: e.target.value })
                    }
                    placeholder={t("orgIdPlaceholder")}
                  />
                </InputVertical>

                <InputVertical title={t("appNameLabel")} withLabel>
                  <InputTypeIn
                    value={form.app_name}
                    onChange={(e) =>
                      setForm({ ...form, app_name: e.target.value })
                    }
                    placeholder={t("appNamePlaceholder")}
                  />
                </InputVertical>

                <InputVertical title={t("logoUrlLabel")} withLabel>
                  <InputTypeIn
                    value={form.logo_url}
                    onChange={(e) =>
                      setForm({ ...form, logo_url: e.target.value })
                    }
                    placeholder={t("logoUrlPlaceholder")}
                  />
                </InputVertical>

                <InputVertical title={t("faviconUrlLabel")} withLabel>
                  <InputTypeIn
                    value={form.favicon_url}
                    onChange={(e) =>
                      setForm({ ...form, favicon_url: e.target.value })
                    }
                    placeholder={t("faviconUrlPlaceholder")}
                  />
                </InputVertical>

                <InputVertical title={t("primaryColorLabel")} withLabel>
                  <InputTypeIn
                    value={form.primary_color}
                    onChange={(e) =>
                      setForm({ ...form, primary_color: e.target.value })
                    }
                    placeholder={t("primaryColorPlaceholder")}
                  />
                </InputVertical>

                <InputVertical title={t("secondaryColorLabel")} withLabel>
                  <InputTypeIn
                    value={form.accent_color}
                    onChange={(e) =>
                      setForm({ ...form, accent_color: e.target.value })
                    }
                    placeholder={t("secondaryColorPlaceholder")}
                  />
                </InputVertical>

                <InputVertical title={t("customDomainLabel")} withLabel>
                  <InputTypeIn
                    value={form.custom_domain}
                    onChange={(e) =>
                      setForm({ ...form, custom_domain: e.target.value })
                    }
                    placeholder={t("customDomainPlaceholder")}
                  />
                </InputVertical>

                <Section
                  flexDirection="row"
                  justifyContent="between"
                  alignItems="center"
                  gap={1}
                >
                  <Button
                    type="button"
                    prominence="secondary"
                    disabled={isLoading || isSaving}
                    onClick={handleReset}
                  >
                    {t("resetButton")}
                  </Button>
                  <Button
                    type="submit"
                    prominence="primary"
                    disabled={isLoading || isSaving}
                  >
                    {isSaving ? t("savingButton") : t("saveButton")}
                  </Button>
                </Section>
              </Section>
            </form>
          </Card>
        </Section>
      </SettingsLayouts.Body>
    </SettingsLayouts.Root>
  );
}

export default AdminBrandingPage;
