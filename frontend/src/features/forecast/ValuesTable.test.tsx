import { render, screen } from "@testing-library/react";
import { ValuesTable } from "./ValuesTable";

it("renders one row per step with 4-decimal values", () => {
  render(
    <ValuesTable
      result={{
        type: "result",
        a: 4,
        horizon: 2,
        actual: [0.5, 0.25],
        predicted: [0.4, 0.3],
        mse: 0.01,
      }}
    />,
  );
  expect(screen.getByRole("row", { name: /Étape 1.*0\.5000.*0\.4000/ })).toBeInTheDocument();
  expect(screen.getByRole("row", { name: /Étape 2.*0\.2500.*0\.3000/ })).toBeInTheDocument();
});
