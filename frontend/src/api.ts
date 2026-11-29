// All URLs are relative, so the app works at "/" or under a path such as "/defects/".
import type { Info, Result } from "./types";

async function readJson<T>(response: Response): Promise<T> {
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    // The server sent something that isn't JSON (for example a proxy error page).
  }
  if (!response.ok) {
    const message =
      body && typeof body === "object" && "error" in body && typeof body.error === "string"
        ? body.error
        : response.status === 502 || response.status === 504
          ? "The app is restarting. Try again in a minute."
          : `The server returned an error (${response.status}).`;
    throw new Error(message);
  }
  return body as T;
}

export async function getInfo(): Promise<Info> {
  return readJson<Info>(await fetch("api/info"));
}

/** Asks the server to wake the model. Failures don't matter here. */
export function warmModel(): void {
  fetch("api/warm", { method: "POST" }).catch(() => undefined);
}

export async function check(input: { file: File } | { sample: string }): Promise<Result> {
  const form = new FormData();
  if ("file" in input) form.append("image", input.file);
  else form.append("sample", input.sample);
  let response: Response;
  try {
    response = await fetch("api/predict", { method: "POST", body: form });
  } catch {
    throw new Error("Couldn't reach the server. Check your connection and try again.");
  }
  return readJson<Result>(response);
}

export function sampleUrl(file: string): string {
  return `samples/${encodeURIComponent(file)}`;
}
