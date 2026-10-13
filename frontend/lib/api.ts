const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const TOKEN_KEY = "access_token";

function getToken(): string | null {
  if (typeof window === "undefined") return null;
  return localStorage.getItem(TOKEN_KEY);
}

/** status 0 means the request never reached the server. */
export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

interface ValidationIssue {
  loc?: (string | number)[];
  msg?: string;
}

/** FastAPI's `detail` is a string for our own errors and a list for 422s. */
export function describeDetail(detail: unknown, fallback: string): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length > 0) {
    return (detail as ValidationIssue[])
      .map(({ loc, msg }) => {
        const field = (loc ?? []).filter((part) => part !== "body").join(".").replaceAll("_", " ");
        const text = (msg ?? "is invalid").replace(/^Value error, /, "");
        return field ? `${field}: ${text}` : text;
      })
      .join("; ");
  }
  return fallback;
}

export function errorMessage(err: unknown, fallback: string): string {
  return err instanceof ApiError ? err.message : fallback;
}

async function send(path: string, options: RequestInit): Promise<Response> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, options);
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(0, "Can't reach the server. Check your connection and try again.");
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new ApiError(res.status, describeDetail(body?.detail, res.statusText || "Request failed"));
  }
  return res;
}

async function authorized(path: string, options: RequestInit = {}): Promise<Response> {
  const token = getToken();
  const headers = new Headers(options.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (options.body && !(options.body instanceof FormData)) headers.set("Content-Type", "application/json");

  try {
    return await send(path, { ...options, headers });
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      // the token expired or was revoked mid-session
      logout();
      // a full load, not a router push: it also drops the old session's state
      // eslint-disable-next-line @next/next/no-location-assign-relative-destination
      if (!window.location.pathname.startsWith("/login")) window.location.assign("/login");
    }
    throw err;
  }
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const res = await authorized(path, options);
  return (res.status === 204 ? undefined : await res.json()) as T;
}

function serializeBody(body: unknown): BodyInit | undefined {
  if (body === undefined) return undefined;
  // FormData (file uploads) must pass through untouched: JSON.stringify
  // silently turns it into "{}"
  if (body instanceof FormData) return body;
  return JSON.stringify(body);
}

export const api = {
  get: <T>(path: string, signal?: AbortSignal) => request<T>(path, { signal }),
  post: <T>(path: string, body?: unknown, signal?: AbortSignal) =>
    request<T>(path, { method: "POST", body: serializeBody(body), signal }),
  patch: <T>(path: string, body?: unknown) => request<T>(path, { method: "PATCH", body: serializeBody(body) }),
  delete: <T>(path: string) => request<T>(path, { method: "DELETE" }),
};

/** A plain link can't send the Authorization header, so fetch and save the file. */
export async function download(path: string, filename: string): Promise<void> {
  const res = await authorized(path);
  const url = URL.createObjectURL(await res.blob());
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function login(email: string, password: string): Promise<void> {
  // not authorized(): a 401 here means wrong password, not an expired session
  const res = await send("/api/v1/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ username: email, password }),
  });
  const data = (await res.json()) as { access_token: string };
  localStorage.setItem(TOKEN_KEY, data.access_token);
}

export function logout(): void {
  localStorage.removeItem(TOKEN_KEY);
}

export function isAuthenticated(): boolean {
  return getToken() !== null;
}
