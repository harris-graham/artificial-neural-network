import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { App } from "./App";
import * as client from "./api/client";

vi.mock("./api/client");

function renderApp() {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <App />
    </QueryClientProvider>,
  );
}

describe("App", () => {
  it("shows progress, then the table with the result", async () => {
    vi.mocked(client.startForecast).mockResolvedValue("job-1");
    vi.mocked(client.subscribeToEvents).mockImplementation((_id, onEvent) => {
      onEvent({ type: "progress", epoch: 5, total: 10, loss: 0.1 });
      onEvent({
        type: "result",
        a: 4,
        horizon: 3,
        actual: [0.1, 0.2, 0.3],
        predicted: [0.1, 0.2, 0.3],
        mse: 0,
      });
      return vi.fn();
    });

    renderApp();
    await userEvent.click(screen.getByRole("button", { name: "Exécuter le modèle" }));

    expect(await screen.findByText(/Erreur quadratique moyenne/)).toBeInTheDocument();
    expect(screen.getAllByRole("row")).toHaveLength(4); // header + 3 steps
  });

  it("shows an alert when the request fails", async () => {
    vi.mocked(client.startForecast).mockRejectedValue(new Error("HTTP 500"));

    renderApp();
    await userEvent.click(screen.getByRole("button", { name: "Exécuter le modèle" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("HTTP 500");
  });
});
