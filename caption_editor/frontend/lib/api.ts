// Every backend call goes through here. Mutating requests carry X-Caption-Editor, which the
// backend requires (it has no CORS, so pages on other sites cannot send it).

export type Status = "captioned" | "uncaptioned" | "read_error" | "conflict";

export interface Item {
  rel: string;
  name: string;
  dir: string;
  size: number;
  status: Status;
  caption: string;
  etag: string;
  error: string | null;
  multiline: boolean;
}

export interface Counts {
  total: number;
  captioned: number;
  uncaptioned: number;
  problem: number;
}

export interface Op {
  kind: "add" | "remove" | "replace";
  text: string;
  replacement?: string;
  position?: "start" | "end";
  case_sensitive?: boolean;
}

export interface PreviewRow {
  rel: string;
  etag: string;
  before: string;
  after: string;
  changed: boolean;
  blocked: string | null;
}

export interface Skipped {
  rel: string;
  reason: string;
}

export interface DirEntry {
  name: string;
  path: string;
}

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
    public detail: Record<string, unknown> = {},
  ) {
    super(message);
  }
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, {
      method,
      headers: { "Content-Type": "application/json", "X-Caption-Editor": "1" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(0, "network", "無法連線到後端（127.0.0.1:7865），請確認啟動視窗還開著");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = data?.detail;
    if (detail && typeof detail === "object" && !Array.isArray(detail)) {
      throw new ApiError(res.status, detail.code ?? "error", detail.message ?? `錯誤 ${res.status}`, detail);
    }
    throw new ApiError(res.status, "error", `請求失敗（${res.status}）`);
  }
  return data as T;
}

const q = (params: Record<string, string>) => new URLSearchParams(params).toString();

export const thumbUrl = (root: string, item: Item) => `/api/thumb?${q({ root, rel: item.rel, v: String(item.size) })}`;
export const imageUrl = (root: string, item: Item) => `/api/image?${q({ root, rel: item.rel, v: String(item.size) })}`;

export const api = {
  recent: () => request<{ folders: string[] }>("GET", "/api/recent"),
  listDir: (path: string) =>
    request<{ path: string; parent: string | null; dirs: DirEntry[]; images_here?: number }>(
      "GET",
      `/api/fs/list?${q({ path })}`,
    ),
  open: (root: string) =>
    request<{ root: string; items: Item[]; counts: Counts; last_rel: string | null }>("POST", "/api/folder/open", {
      root,
    }),
  setLast: (root: string, rel: string) => request<{ ok: boolean }>("POST", "/api/folder/last", { root, rel }),
  meta: (root: string, rel: string) =>
    request<{ width: number; height: number; format: string; size: number }>("GET", `/api/meta?${q({ root, rel })}`),
  reload: (root: string, rel: string) =>
    request<{ item: Item; counts: Counts }>("GET", `/api/caption?${q({ root, rel })}`),
  save: (root: string, rel: string, text: string, etag: string, force = false) =>
    request<{ item: Item; counts: Counts }>("PUT", "/api/caption", { root, rel, text, etag, force }),
  transform: (text: string, op: Op) =>
    request<{ text: string; changed: boolean; matches: number | null }>("POST", "/api/caption/transform", { text, op }),
  preview: (root: string, rels: string[], op: Op) =>
    request<{ items: PreviewRow[] }>("POST", "/api/batch/preview", { root, rels, op }),
  apply: (root: string, op: Op, items: { rel: string; etag: string }[]) =>
    request<{ applied: string[]; skipped: Skipped[]; items: Item[]; counts: Counts }>("POST", "/api/batch/apply", {
      root,
      op,
      items,
    }),
  export: (root: string, target: string, onlyCaptioned: boolean) =>
    request<{ target: string; exported: number; skipped: Skipped[]; flattened: string[] }>("POST", "/api/export", {
      root,
      target,
      only_captioned: onlyCaptioned,
    }),
};

export const STATUS_LABEL: Record<Status, string> = {
  captioned: "已標註",
  uncaptioned: "未標註",
  read_error: "讀取錯誤",
  conflict: "同名衝突",
};

export const errorMessage = (e: unknown) => (e instanceof Error ? e.message : String(e));
