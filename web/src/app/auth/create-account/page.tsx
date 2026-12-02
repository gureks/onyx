"use client";

import { NavLink, useNavigation } from "@opal/navigation";
import AuthFlowContainer from "@/components/auth/AuthFlowContainer";
import { Button } from "@opal/components";
import { SvgImport } from "@opal/icons";
import { useTranslations } from "next-intl";
import { useSettings } from "@/lib/settings/hooks";

export default function Page() {
  const t = useTranslations("auth");
  const navigation = useNavigation();
  const { appName } = useSettings();

  return (
    <AuthFlowContainer>
      <div className="flex flex-col space-y-6">
        <h2 className="text-2xl font-bold text-text-900 text-center">
          {t("createAccount.heading.title")}
        </h2>
        <p className="text-text-700 max-w-md text-center">
          {t("createAccount.notFound.description", { appName })}
        </p>
        <ul className="list-disc text-start text-text-600 w-full ps-6 mx-auto">
          <li>{t("createAccount.inviteOption.text", { appName })}</li>
          <li>{t("createAccount.createTeamOption.text", { appName })}</li>
        </ul>
        <div className="flex justify-center">
          <Button
            {...navigation.linkTo("/auth/signup")}
            width="full"
            icon={SvgImport}
          >
            {t("createAccount.createOrgButton.label")}
          </Button>
        </div>
        <p className="text-sm text-text-500 text-center">
          {t("createAccount.differentEmailPrompt.text")}{" "}
          <NavLink
            href="/auth/login"
            className="text-action-selection-05 hover:underline"
          >
            {t("createAccount.signInLink.label")}
          </NavLink>
        </p>
      </div>
    </AuthFlowContainer>
  );
}
