import type { components } from "./schema";

type Schemas = components["schemas"];

export type ForecastRequest = Schemas["ForecastRequest"];
export type ProgressEvent = Schemas["ProgressEvent"];
export type ResultEvent = Schemas["ResultEvent"];
export type ForecastErrorEvent = Schemas["ErrorEvent"];
export type ForecastEvent = ProgressEvent | ResultEvent | ForecastErrorEvent;

export async function startForecast(request: ForecastRequest): Promise<string> {
  const response = await fetch("/api/forecast", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  if (!response.ok) {
    throw new Error(`HTTP ${String(response.status)}`);
  }
  const created = (await response.json()) as Schemas["JobCreated"];
  return created.id;
}

/** Subscribe to a job's events. Returns a function that closes the stream. */
export function subscribeToEvents(
  jobId: string,
  onEvent: (event: ForecastEvent) => void,
  onConnectionError: () => void,
): () => void {
  const source = new EventSource(`/api/forecast/${jobId}/events`);
  source.onmessage = (message: MessageEvent<string>) => {
    const event = JSON.parse(message.data) as ForecastEvent;
    onEvent(event);
    if (event.type !== "progress") {
      source.close();
    }
  };
  source.onerror = () => {
    source.close();
    onConnectionError();
  };
  return () => {
    source.close();
  };
}
