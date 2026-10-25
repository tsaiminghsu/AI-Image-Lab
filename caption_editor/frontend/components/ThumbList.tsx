"use client";

import { useEffect, useRef } from "react";
import { STATUS_LABEL, thumbUrl, type Item } from "@/lib/api";

export function ThumbList({
  root,
  items,
  currentRel,
  selected,
  dirtyRel,
  onOpen,
  onToggle,
  onSelectAll,
  onClearSelection,
}: {
  root: string;
  items: Item[];
  currentRel: string | null;
  selected: Set<string>;
  dirtyRel: string | null;
  onOpen: (rel: string) => void;
  onToggle: (rel: string, range: boolean) => void;
  onSelectAll: () => void;
  onClearSelection: () => void;
}) {
  const currentRef = useRef<HTMLLIElement | null>(null);

  useEffect(() => {
    currentRef.current?.scrollIntoView({ block: "nearest" });
  }, [currentRel]);

  return (
    <aside className="thumbs">
      <div className="thumbs-toolbar">
        <span>已選 {selected.size} 張</span>
        <button className="btn btn-small" onClick={onSelectAll} disabled={items.length === 0}>
          全選目前清單
        </button>
        <button className="btn btn-small" onClick={onClearSelection} disabled={selected.size === 0}>
          清除選取
        </button>
      </div>
      <ul className="thumbs-list">
        {items.map((item) => {
          const current = item.rel === currentRel;
          return (
            <li
              key={item.rel}
              ref={current ? currentRef : undefined}
              className={`thumb ${current ? "thumb-current" : ""} ${selected.has(item.rel) ? "thumb-selected" : ""}`}
              onClick={() => onOpen(item.rel)}
              title={item.rel}
            >
              <input
                type="checkbox"
                checked={selected.has(item.rel)}
                aria-label={`選取 ${item.name}`}
                onClick={(e) => {
                  e.stopPropagation();
                  onToggle(item.rel, e.shiftKey);
                }}
                onChange={() => {}}
              />
              <img
                src={thumbUrl(root, item)}
                alt=""
                loading="lazy"
                decoding="async"
                width={64}
                height={64}
                onError={(e) => (e.currentTarget.style.visibility = "hidden")}
              />
              <div className="thumb-text">
                <div className="thumb-name">
                  {item.dir && <span className="muted">{item.dir}/</span>}
                  {item.name}
                </div>
                <div className="thumb-badges">
                  <span className={`badge badge-${item.status}`}>{STATUS_LABEL[item.status]}</span>
                  {item.multiline && <span className="badge badge-warn">多行</span>}
                  {dirtyRel === item.rel && <span className="badge badge-dirty">未儲存</span>}
                </div>
              </div>
            </li>
          );
        })}
        {items.length === 0 && <li className="muted empty">沒有符合條件的圖片</li>}
      </ul>
    </aside>
  );
}
