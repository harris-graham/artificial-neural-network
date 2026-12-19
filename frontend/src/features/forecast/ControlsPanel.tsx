import { useState } from "react";
import type { ForecastRequest } from "../../api/client";
import { fr } from "../../i18n/fr";

const A_VALUES = [2, 4] as const;
const HORIZONS = [3, 10, 20] as const;

interface Props {
  disabled: boolean;
  onRun: (request: ForecastRequest) => void;
}

export function ControlsPanel({ disabled, onRun }: Props) {
  const [a, setA] = useState<number>(4);
  const [horizon, setHorizon] = useState<ForecastRequest["horizon"]>(3);

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        onRun({ a, horizon });
      }}
    >
      <fieldset>
        <legend>{fr.chooseA}</legend>
        {A_VALUES.map((value) => (
          <label key={value}>
            <input
              type="radio"
              name="a"
              checked={a === value}
              onChange={() => {
                setA(value);
              }}
            />
            A = {value}
          </label>
        ))}
      </fieldset>
      <fieldset>
        <legend>{fr.chooseHorizon}</legend>
        {HORIZONS.map((value) => (
          <label key={value}>
            <input
              type="radio"
              name="horizon"
              checked={horizon === value}
              onChange={() => {
                setHorizon(value);
              }}
            />
            {value}
          </label>
        ))}
      </fieldset>
      <button type="submit" disabled={disabled}>
        {fr.run}
      </button>
    </form>
  );
}
