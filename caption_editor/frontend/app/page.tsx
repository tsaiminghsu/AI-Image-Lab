"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api, errorMessage, type Counts, type Item, type Op } from "@/lib/api";
import { BatchDialog } from "@/components/BatchDialog";
import { CaptionPanel } from "@/components/CaptionPanel";
import { Dialog } from "@/components/Dialog";
import { ExportDialog } from "@/components/ExportDialog";
import { FolderPicker } from "@/components/FolderPicker";
import { Preview } from "@/components/Preview";
import { ThumbList } from "@/components/ThumbList";

type Filter = "all" | "captioned" | "uncaptioned" | "problem";
type Message = { text: string; kind: "info" | "error" };

const EMPTY_COUNTS: Counts = { total: 0, captioned: 0, uncaptioned: 0, problem: 0 };

const matchesFilter = (item: Item, filter: Filter) =>
  filter === "all" ||
  (filter === "captioned" && item.status === "captioned") ||
  (filter === "uncaptioned" && item.status === "uncaptioned") ||
  (filter === "problem" && (item.status === "read_error" || item.status === "conflict" || item.multiline));

export default function Workspace() {
  const [rootInput, setRootInput] = useState("");
  const [recent, setRecent] = useState<string[]>([]);
  const [root, setRoot] = useState<string | null>(null);
  const [items, setItems] = useState<Item[]>([]);
  const [counts, setCounts] = useState<Counts>(EMPTY_COUNTS);
  const [currentRel, setCurrentRel] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [anchor, setAnchor] = useState<string | null>(null);
  const [message, setMessage] = useState<Message | null>(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [dialog, setDialog] = useState<null | "picker" | "batch" | "export">(null);
  const [pending, setPending] = useState<null | { action: () => void }>(null);
  const [conflict, setConflict] = useState<null | { text: string }>(null);

  // Actions can run after an awaited save, so they read items through a ref, not a stale closure.
  const itemsRef = useRef<Item[]>([]);
  itemsRef.current = items;

  const current = useMemo(() => items.find((i) => i.rel === currentRel) ?? null, [items, currentRel]);
  const dirty = current !== null && draft !== current.caption;

  const visible = useMemo(() => {
    const s = search.trim().toLowerCase();
    // The open image stays listed even when it stops matching (e.g. saved while filtering
    // "未標註"), so "下一張" still knows where it is.
    return items.filter(
      (i) =>
        i.rel === currentRel ||
        (matchesFilter(i, filter) && (!s || i.rel.toLowerCase().includes(s) || i.caption.toLowerCase().includes(s))),
    );
  }, [items, filter, search, currentRel]);
  const position = current ? visible.findIndex((i) => i.rel === current.rel) : -1;

  const notify = useCallback((text: string, kind: Message["kind"] = "info") => setMessage({ text, kind }), []);

  useEffect(() => {
    if (message?.kind !== "info") return;
    const t = setTimeout(() => setMessage(null), 4000);
    return () => clearTimeout(t);
  }, [message]);

  useEffect(() => {
    api
      .recent()
      .then((r) => {
        setRecent(r.folders);
        if (r.folders[0]) setRootInput((v) => v || r.folders[0]);
      })
      .catch((e) => notify(errorMessage(e), "error"));
  }, [notify]);

  useEffect(() => {
    if (!dirty) return;
    const onUnload = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener("beforeunload", onUnload);
    return () => window.removeEventListener("beforeunload", onUnload);
  }, [dirty]);

  // ---- unsaved-change guard ----------------------------------------------------------------

  const guard = (action: () => void) => (dirty ? setPending({ action }) : action());

  const mergeItems = (updated: Item[]) => {
    const byRel = new Map(updated.map((i) => [i.rel, i]));
    setItems((prev) => prev.map((i) => byRel.get(i.rel) ?? i));
  };

  const save = async (force = false): Promise<boolean> => {
    if (!root || !current) return true;
    setSaving(true);
    try {
      const r = await api.save(root, current.rel, draft, current.etag, force);
      mergeItems([r.item]);
      setCounts(r.counts);
      setDraft(r.item.caption);
      setConflict(null);
      notify(`已儲存 ${current.rel.replace(/\.[^.]+$/, ".txt")}`);
      return true;
    } catch (e) {
      if (e instanceof ApiError && e.code === "conflict") {
        setConflict({ text: String(e.detail.current_text ?? "") });
      } else {
        notify(errorMessage(e), "error");
      }
      return false;
    } finally {
      setSaving(false);
    }
  };

  // ---- navigation --------------------------------------------------------------------------

  const openRel = (rel: string) =>
    guard(() => {
      const item = itemsRef.current.find((i) => i.rel === rel);
      setCurrentRel(rel);
      setDraft(item?.caption ?? "");
      if (root) api.setLast(root, rel).catch(() => {});
    });

  const step = (delta: number) => {
    const target = visible[position + delta];
    if (target) openRel(target.rel);
  };

  const loadFolder = (path: string) =>
    guard(async () => {
      if (!path.trim()) return notify("請先輸入或選擇資料夾", "error");
      setLoading(true);
      try {
        const r = await api.open(path.trim());
        setRoot(r.root);
        setRootInput(r.root);
        setItems(r.items);
        setCounts(r.counts);
        setSelected(new Set());
        setAnchor(null);
        const first = r.last_rel ?? r.items[0]?.rel ?? null;
        setCurrentRel(first);
        setDraft(r.items.find((i) => i.rel === first)?.caption ?? "");
        notify(`已載入 ${r.counts.total} 張圖片`);
        api
          .recent()
          .then((x) => setRecent(x.folders))
          .catch(() => {});
      } catch (e) {
        notify(errorMessage(e), "error");
      } finally {
        setLoading(false);
      }
    });

  // ---- selection ---------------------------------------------------------------------------

  const toggle = (rel: string, range: boolean) => {
    setSelected((prev) => {
      const next = new Set(prev);
      const a = anchor ? visible.findIndex((i) => i.rel === anchor) : -1;
      const b = visible.findIndex((i) => i.rel === rel);
      if (range && a >= 0 && b >= 0) {
        const [lo, hi] = a < b ? [a, b] : [b, a];
        for (const item of visible.slice(lo, hi + 1)) next.add(item.rel);
      } else if (next.has(rel)) {
        next.delete(rel);
      } else {
        next.add(rel);
      }
      return next;
    });
    setAnchor(rel);
  };

  const selectedRels = items.filter((i) => selected.has(i.rel)).map((i) => i.rel);

  // ---- caption tools -----------------------------------------------------------------------

  const transform = async (op: Op) => {
    try {
      const r = await api.transform(draft, op);
      setDraft(r.text);
      return { changed: r.changed, matches: r.matches };
    } catch (e) {
      notify(errorMessage(e), "error");
      return null;
    }
  };

  const takeDiskVersion = async () => {
    if (!root || !current) return;
    try {
      const r = await api.reload(root, current.rel);
      mergeItems([r.item]);
      setCounts(r.counts);
      setDraft(r.item.caption);
      setConflict(null);
      setPending(null);
    } catch (e) {
      notify(errorMessage(e), "error");
    }
  };

  // ---- keyboard ----------------------------------------------------------------------------

  const keyHandler = useRef<(e: KeyboardEvent) => void>(() => {});
  keyHandler.current = (e: KeyboardEvent) => {
    if (dialog || pending || conflict) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
      e.preventDefault();
      if (dirty && !saving) void save();
      return;
    }
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      step(-1);
    } else if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      e.preventDefault();
      step(1);
    }
  };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => keyHandler.current(e);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const percent = counts.total ? Math.round((counts.captioned / counts.total) * 100) : 0;

  return (
    <div className="app">
      <header className="topbar">
        <div className="folder">
          <input
            className="folder-input"
            list="recent-folders"
            value={rootInput}
            onChange={(e) => setRootInput(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && loadFolder(rootInput)}
            placeholder="圖片資料夾完整路徑，例如 D:\AI-Image-Lab\datasets\ruoxi"
            spellCheck={false}
          />
          <datalist id="recent-folders">
            {recent.map((f) => (
              <option key={f} value={f} />
            ))}
          </datalist>
          <button className="btn" onClick={() => setDialog("picker")}>
            瀏覽…
          </button>
          <button className="btn btn-primary" onClick={() => loadFolder(rootInput)} disabled={loading}>
            {loading ? "載入中…" : root && rootInput === root ? "重新掃描" : "載入"}
          </button>
        </div>
        <div className="filters">
          <input
            className="search"
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="搜尋檔名或 caption"
          />
          <select value={filter} onChange={(e) => setFilter(e.target.value as Filter)}>
            <option value="all">全部</option>
            <option value="captioned">已標註</option>
            <option value="uncaptioned">未標註</option>
            <option value="problem">有問題（錯誤／衝突／多行）</option>
          </select>
        </div>
        <div className="counts">
          <span>總數 {counts.total}</span>
          <span className="ok">已標註 {counts.captioned}</span>
          <span className="warn">未標註 {counts.uncaptioned}</span>
          {counts.problem > 0 && <span className="bad">有問題 {counts.problem}</span>}
        </div>
        <button className="btn" onClick={() => guard(() => setDialog("export"))} disabled={!root || !counts.total}>
          匯出資料集…
        </button>
      </header>

      <main className="workspace">
        {root ? (
          <>
            <ThumbList
              root={root}
              items={visible}
              currentRel={currentRel}
              selected={selected}
              dirtyRel={dirty ? currentRel : null}
              onOpen={openRel}
              onToggle={toggle}
              onSelectAll={() => setSelected(new Set([...selected, ...visible.map((i) => i.rel)]))}
              onClearSelection={() => setSelected(new Set())}
            />
            <Preview root={root} item={current} />
            <CaptionPanel
              item={current}
              draft={draft}
              dirty={dirty}
              onDraft={setDraft}
              onTransform={transform}
              onSave={() => void save()}
              onRevert={() => current && setDraft(current.caption)}
              onBatch={() => guard(() => setDialog("batch"))}
              selectedCount={selectedRels.length}
            />
          </>
        ) : (
          <div className="welcome">
            <h1>SDXL LoRA Caption Editor Lite</h1>
            <p>輸入或瀏覽一個圖片資料夾（JPG／PNG／WebP，含子資料夾），Caption 會讀寫在圖片旁的同名 TXT。</p>
            <p className="muted">原始圖片永遠不會被修改；匯出時會複製到另一個資料夾。</p>
          </div>
        )}
      </main>

      <footer className="bottombar">
        <button className="btn" onClick={() => step(-1)} disabled={position <= 0}>
          ← 上一張
        </button>
        <button className="btn" onClick={() => step(1)} disabled={position < 0 || position >= visible.length - 1}>
          下一張 →
        </button>
        <button className="btn btn-primary" onClick={() => void save()} disabled={!dirty || saving}>
          {saving ? "儲存中…" : "儲存"}
        </button>
        <span className="position">{position >= 0 ? `第 ${position + 1} / ${visible.length} 張` : ""}</span>
        <div className="progress" title={`已標註 ${percent}%`}>
          <div className="progress-bar" style={{ width: `${percent}%` }} />
        </div>
        <span className="muted">{percent}% 已標註</span>
        {message && <span className={`message message-${message.kind}`}>{message.text}</span>}
      </footer>

      {dialog === "picker" && (
        <FolderPicker
          start={rootInput}
          onClose={() => setDialog(null)}
          onPick={(p) => {
            setDialog(null);
            setRootInput(p);
            loadFolder(p);
          }}
        />
      )}
      {dialog === "batch" && root && (
        <BatchDialog
          root={root}
          rels={selectedRels}
          onClose={() => setDialog(null)}
          onApplied={(updated, c) => {
            mergeItems(updated);
            setCounts(c);
            const mine = updated.find((i) => i.rel === currentRel);
            if (mine) setDraft(mine.caption);
          }}
        />
      )}
      {dialog === "export" && root && <ExportDialog root={root} counts={counts} onClose={() => setDialog(null)} />}

      {pending && (
        <Dialog
          title="有未儲存的變更"
          onClose={() => setPending(null)}
          buttons={[
            { label: "取消", onClick: () => setPending(null) },
            {
              label: "放棄變更",
              kind: "danger",
              onClick: () => {
                const { action } = pending;
                setPending(null);
                if (current) setDraft(current.caption);
                action();
              },
            },
            {
              label: "儲存後繼續",
              kind: "primary",
              disabled: saving,
              onClick: async () => {
                const { action } = pending;
                const ok = await save();
                setPending(null);
                if (ok) action();
              },
            },
          ]}
        >
          <p>
            <strong>{current?.rel}</strong> 的 caption 還沒儲存。
          </p>
        </Dialog>
      )}

      {conflict && (
        <Dialog
          title="TXT 已被其他程式修改"
          onClose={() => setConflict(null)}
          wide
          buttons={[
            { label: "取消", onClick: () => setConflict(null) },
            { label: "改用磁碟上的版本", onClick: () => void takeDiskVersion() },
            { label: "用我的內容覆寫", kind: "danger", onClick: () => void save(true) },
          ]}
        >
          <p>載入之後，這個 TXT 在磁碟上被改過。覆寫前舊內容會先備份。</p>
          <div className="compare">
            <div>
              <h3>磁碟上的內容</h3>
              <pre>{conflict.text || "（空）"}</pre>
            </div>
            <div>
              <h3>你的內容</h3>
              <pre>{draft || "（空）"}</pre>
            </div>
          </div>
        </Dialog>
      )}
    </div>
  );
}
