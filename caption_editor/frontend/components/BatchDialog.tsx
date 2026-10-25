"use client";

import { useState } from "react";
import { api, errorMessage, type Counts, type Item, type Op, type PreviewRow, type Skipped } from "@/lib/api";
import { Dialog } from "./Dialog";

type Phase = "edit" | "preview" | "done";

const KIND_LABEL: Record<Op["kind"], string> = { add: "新增文字", remove: "移除 tag", replace: "查找取代" };

// Nothing is written until the user has seen the preview; apply re-checks each file's etag on
// the server, so a TXT changed after the preview is skipped instead of overwritten.
export function BatchDialog({
  root,
  rels,
  onApplied,
  onClose,
}: {
  root: string;
  rels: string[];
  onApplied: (items: Item[], counts: Counts) => void;
  onClose: () => void;
}) {
  const [kind, setKind] = useState<Op["kind"]>("add");
  const [text, setText] = useState("");
  const [replacement, setReplacement] = useState("");
  const [position, setPosition] = useState<"start" | "end">("start");
  const [caseSensitive, setCaseSensitive] = useState(false);
  const [phase, setPhase] = useState<Phase>("edit");
  const [rows, setRows] = useState<PreviewRow[]>([]);
  const [result, setResult] = useState<{ applied: string[]; skipped: Skipped[] } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const op: Op = { kind, text, replacement, position, case_sensitive: caseSensitive };
  const changed = rows.filter((r) => r.changed);
  const blocked = rows.filter((r) => r.blocked);
  const valid = kind === "replace" ? text.length > 0 : text.trim().replace(/,/g, "").trim().length > 0;

  const preview = async () => {
    setBusy(true);
    setError("");
    try {
      setRows((await api.preview(root, rels, op)).items);
      setPhase("preview");
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };

  const apply = async () => {
    setBusy(true);
    setError("");
    try {
      const r = await api.apply(
        root,
        op,
        changed.map((row) => ({ rel: row.rel, etag: row.etag })),
      );
      setResult({ applied: r.applied, skipped: r.skipped });
      onApplied(r.items, r.counts);
      setPhase("done");
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };

  const buttons =
    phase === "edit"
      ? [
          { label: "取消", onClick: onClose },
          { label: busy ? "產生預覽中…" : "預覽變更", kind: "primary" as const, onClick: preview, disabled: !valid || busy },
        ]
      : phase === "preview"
        ? [
            { label: "返回修改", onClick: () => setPhase("edit") },
            {
              label: busy ? "套用中…" : `確認套用到 ${changed.length} 個 TXT`,
              kind: "danger" as const,
              onClick: apply,
              disabled: changed.length === 0 || busy,
            },
          ]
        : [{ label: "關閉", kind: "primary" as const, onClick: onClose }];

  return (
    <Dialog title={`批次修改（已選 ${rels.length} 張）`} onClose={busy ? () => {} : onClose} buttons={buttons} wide>
      {error && <div className="banner banner-error">{error}</div>}

      {phase === "edit" && (
        <div className="form">
          <label>
            操作
            <select value={kind} onChange={(e) => setKind(e.target.value as Op["kind"])}>
              {(Object.keys(KIND_LABEL) as Op["kind"][]).map((k) => (
                <option key={k} value={k}>
                  {KIND_LABEL[k]}
                </option>
              ))}
            </select>
          </label>
          <label>
            {kind === "replace" ? "查找" : kind === "add" ? "要新增的 tag（逗號分隔多個）" : "要移除的 tag（逗號分隔多個）"}
            <input value={text} onChange={(e) => setText(e.target.value)} autoFocus />
          </label>
          {kind === "replace" && (
            <label>
              取代為（可留空＝刪除）
              <input value={replacement} onChange={(e) => setReplacement(e.target.value)} />
            </label>
          )}
          {kind === "add" && (
            <label>
              位置
              <select value={position} onChange={(e) => setPosition(e.target.value as "start" | "end")}>
                <option value="start">加在開頭（觸發詞建議放這裡）</option>
                <option value="end">加在結尾</option>
              </select>
            </label>
          )}
          <label className="check">
            <input type="checkbox" checked={caseSensitive} onChange={(e) => setCaseSensitive(e.target.checked)} />
            區分大小寫
          </label>
          <p className="muted">下一步只產生預覽，不會寫入任何檔案。</p>
        </div>
      )}

      {phase === "preview" && (
        <>
          <p>
            {changed.length} 個 TXT 會變更，{rows.length - changed.length - blocked.length} 個沒有變化
            {blocked.length > 0 && `，${blocked.length} 個無法修改（會略過）`}。
          </p>
          <div className="preview-table-wrap">
            <table className="preview-table">
              <thead>
                <tr>
                  <th>圖片</th>
                  <th>修改前</th>
                  <th>修改後</th>
                </tr>
              </thead>
              <tbody>
                {changed.map((r) => (
                  <tr key={r.rel}>
                    <td>{r.rel}</td>
                    <td className="before">{r.before || <span className="muted">（空）</span>}</td>
                    <td className="after">{r.after || <span className="muted">（空）</span>}</td>
                  </tr>
                ))}
                {blocked.map((r) => (
                  <tr key={r.rel} className="row-blocked">
                    <td>{r.rel}</td>
                    <td colSpan={2}>略過：{r.blocked}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {phase === "done" && result && (
        <>
          <p>已更新 {result.applied.length} 個 TXT（覆寫前的舊內容已備份到 backend\data\backups）。</p>
          {result.skipped.length > 0 && (
            <>
              <p>略過 {result.skipped.length} 個：</p>
              <ul className="skipped">
                {result.skipped.map((s) => (
                  <li key={s.rel}>
                    {s.rel}：{s.reason}
                  </li>
                ))}
              </ul>
            </>
          )}
        </>
      )}
    </Dialog>
  );
}
