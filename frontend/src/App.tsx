import { ControlsPanel } from "./features/forecast/ControlsPanel";
import { ForecastChart } from "./features/forecast/ForecastChart";
import { useForecastRun } from "./features/forecast/useForecastRun";
import { ValuesTable } from "./features/forecast/ValuesTable";
import { fr } from "./i18n/fr";

export function App() {
  const { state, run } = useForecastRun();

  return (
    <main>
      <h1>{fr.title}</h1>
      <ControlsPanel disabled={state.status === "running"} onRun={run} />
      {state.status === "running" && (
        <p role="status">
          {state.total > 0 ? fr.epoch(state.epoch, state.total) : fr.running}
          {state.total > 0 && <progress value={state.epoch} max={state.total} />}
        </p>
      )}
      {state.status === "error" && <p role="alert">{fr.error(state.message)}</p>}
      {state.status === "done" && (
        <>
          <p>{fr.mse(state.result.mse.toExponential(2))}</p>
          <ValuesTable result={state.result} />
          <ForecastChart result={state.result} />
        </>
      )}
    </main>
  );
}
