import { expect, test } from "@playwright/test";

test("runs a forecast end to end", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Exécuter le modèle" }).click();
  await expect(page.getByText(/Erreur quadratique moyenne/)).toBeVisible({ timeout: 150_000 });
  await expect(page.getByRole("row")).toHaveCount(4);
});
