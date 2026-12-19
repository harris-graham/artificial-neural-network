import { useMutation } from "@tanstack/react-query";
import { useCallback, useEffect, useReducer, useRef } from "react";
import {
  startForecast,
  subscribeToEvents,
  type ForecastEvent,
  type ForecastRequest,
  type ResultEvent,
} from "../../api/client";

export type RunState =
  | { status: "idle" }
  | { status: "running"; epoch: number; total: number }
  | { status: "done"; result: ResultEvent }
  | { status: "error"; message: string };

type Action =
  | { type: "started" }
  | { type: "event"; event: ForecastEvent }
  | { type: "failed"; message: string };

function reducer(_state: RunState, action: Action): RunState {
  switch (action.type) {
    case "started":
      return { status: "running", epoch: 0, total: 0 };
    case "failed":
      return { status: "error", message: action.message };
    case "event": {
      const { event } = action;
      if (event.type === "progress") {
        return { status: "running", epoch: event.epoch, total: event.total };
      }
      if (event.type === "result") {
        return { status: "done", result: event };
      }
      return { status: "error", message: event.message };
    }
  }
}

export function useForecastRun() {
  const [state, dispatch] = useReducer(reducer, { status: "idle" });
  const closeStream = useRef<(() => void) | null>(null);
  const mutation = useMutation({ mutationFn: startForecast });

  useEffect(
    () => () => {
      closeStream.current?.();
    },
    [],
  );

  const run = useCallback(
    (request: ForecastRequest) => {
      closeStream.current?.();
      dispatch({ type: "started" });
      mutation.mutate(request, {
        onSuccess: (jobId) => {
          closeStream.current = subscribeToEvents(
            jobId,
            (event) => {
              dispatch({ type: "event", event });
            },
            () => {
              dispatch({ type: "failed", message: "Connexion perdue" });
            },
          );
        },
        onError: (error) => {
          dispatch({ type: "failed", message: error.message });
        },
      });
    },
    [mutation],
  );

  return { state, run };
}
