import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ControlsPanel } from "./ControlsPanel";

describe("ControlsPanel", () => {
  it("submits the defaults (A = 4, 3 steps)", async () => {
    const onRun = vi.fn();
    render(<ControlsPanel disabled={false} onRun={onRun} />);
    await userEvent.click(screen.getByRole("button", { name: "Exécuter le modèle" }));
    expect(onRun).toHaveBeenCalledWith({ a: 4, horizon: 3 });
  });

  it("submits the selected values", async () => {
    const onRun = vi.fn();
    render(<ControlsPanel disabled={false} onRun={onRun} />);
    await userEvent.click(screen.getByLabelText("A = 2"));
    await userEvent.click(screen.getByLabelText("20"));
    await userEvent.click(screen.getByRole("button"));
    expect(onRun).toHaveBeenCalledWith({ a: 2, horizon: 20 });
  });

  it("disables the button while running", () => {
    render(<ControlsPanel disabled onRun={vi.fn()} />);
    expect(screen.getByRole("button")).toBeDisabled();
  });
});
