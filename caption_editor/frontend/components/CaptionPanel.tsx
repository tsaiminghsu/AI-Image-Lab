"use client";

import { useEffect, useState } from "react";
import { STATUS_LABEL, type Item, type Op } from "@/lib/api";

const splitTags = (text: string) =>
  text
    .split(",")
    .map((t) => t.trim())
    .filter(Boolean);

export function CaptionPanel({
  item,
  draft,
  dirty,
  onDraft,
  onTransform,
  onSave,
  onRevert,
  onBatch,
  selectedCount,
}: {
  item: Item | null;
  draft: string;
  dirty: boolean;
  onDraft: (text: string) => void;
  onTransform: (op: Op) => Promise<{ changed: boolean; matches: number | null } | null>;
  onSave: () => void;
  onRevert: () => void;
  onBatch: () => void;
  selectedCount: number;
}) {
  const [addText, setAddText] = useState("");
  const [position, setPosition] = useState<"start" | "end">("end");
  const [removeText, setRemoveText] = useState("");
  const [find, setFind] = useState("");
  const [replacement, setReplacement] = useState("");
  const [caseSensitive, setCaseSensitive] = useState(false);
  const [note, setNote] = useState("");

  const blocked = item?.status === "conflict" || item?.status === "read_error";
  const tags = splitTags(draft);
  const disabled = !item || blocked;

  useEffect(() => setNote(""), [item?.rel]);

  const run = async (op: Op, done: string) => {
    const result = await onTransform(op);
    if (!result) return;
    if (op.kind === "replace") setNote(result.matches ? `取代了 ${result.matches} 處（尚未儲存）` : "找不到相符的文字");
    else setNote(result.changed ? `${done}（尚未儲存）` : "沒有變更");
  };

  return (
    <section className="caption-panel">
      <div className="panel-head">
        <h2>Caption</h2>
        {item && <span className={`badge badge-${item.status}`}>{STATUS_LABEL[item.status]}</span>}
        {dirty && <span className="badge badge-dirty">未儲存</span>}
      </div>

      {item?.error && <div className="banner banner-error">{item.error}</div>}
      {draft.trim().includes("\n") && (
        <div className="banner banner-warn">Caption 有多行：kohya sd-scripts 只會讀第一行。</div>
      )}

      <textarea
        className="caption-text"
        value={draft}
        onChange={(e) => onDraft(e.target.value)}
        readOnly={disabled}
        spellCheck={false}
        placeholder={item ? "輸入英文 caption，例如：photo of ruoxi, 1girl, smile, outdoors" : ""}
      />
      <div className="caption-stats muted">
        {draft.trim().length} 字元 · {tags.length} 個 tag
      </div>

      <div className="row">
        <button className="btn btn-primary" onClick={onSave} disabled={disabled || !dirty}>
          儲存（Ctrl+S）
        </button>
        <button className="btn" onClick={onRevert} disabled={!dirty}>
          還原
        </button>
      </div>

      {tags.length > 0 && !disabled && (
        <div className="chips">
          {tags.map((t, i) => (
            <span className="chip" key={`${t}-${i}`}>
              {t}
              <button
                aria-label={`移除 ${t}`}
                onClick={() => run({ kind: "remove", text: t, case_sensitive: true }, `已移除「${t}」`)}
              >
                ×
              </button>
            </span>
          ))}
        </div>
      )}

      <fieldset disabled={disabled}>
        <legend>新增文字</legend>
        <div className="row">
          <input value={addText} onChange={(e) => setAddText(e.target.value)} placeholder="tag，可用逗號分隔多個" />
          <select value={position} onChange={(e) => setPosition(e.target.value as "start" | "end")}>
            <option value="end">加在結尾</option>
            <option value="start">加在開頭</option>
          </select>
          <button
            className="btn"
            disabled={!addText.trim()}
            onClick={() => run({ kind: "add", text: addText, position }, "已新增（已存在的 tag 不會重複）")}
          >
            新增
          </button>
        </div>
      </fieldset>

      <fieldset disabled={disabled}>
        <legend>移除 tag（完全符合）</legend>
        <div className="row">
          <input value={removeText} onChange={(e) => setRemoveText(e.target.value)} placeholder="要移除的 tag" />
          <button
            className="btn"
            disabled={!removeText.trim()}
            onClick={() => run({ kind: "remove", text: removeText, case_sensitive: caseSensitive }, "已移除")}
          >
            移除
          </button>
        </div>
      </fieldset>

      <fieldset disabled={disabled}>
        <legend>查找取代</legend>
        <div className="row">
          <input value={find} onChange={(e) => setFind(e.target.value)} placeholder="查找" />
          <input value={replacement} onChange={(e) => setReplacement(e.target.value)} placeholder="取代為（可留空）" />
        </div>
        <div className="row">
          <label className="check">
            <input type="checkbox" checked={caseSensitive} onChange={(e) => setCaseSensitive(e.target.checked)} />
            區分大小寫
          </label>
          <button
            className="btn"
            disabled={!find}
            onClick={() =>
              run({ kind: "replace", text: find, replacement, case_sensitive: caseSensitive }, "")
            }
          >
            全部取代
          </button>
        </div>
      </fieldset>
      {note && <div className="muted">{note}</div>}

      <div className="batch-box">
        <button className="btn btn-accent" onClick={onBatch} disabled={selectedCount === 0}>
          批次修改已選的 {selectedCount} 張…
        </button>
        {selectedCount === 0 && <div className="muted">在左側勾選圖片（Shift 可連選）後使用</div>}
      </div>
    </section>
  );
}
