/** Small pieces the Module 06 labs share. */
import type { ReactNode } from "react";
import { IDS, METHODS } from "../../data/lesson";

export function Pick({ label, value, options, onChange }: { label: string; value: string; options: { value: string; label: string }[]; onChange: (v: string) => void }) {
  return (
    <label className="block text-sm">
      <span className="text-slate-300">{label}</span>
      <select aria-label={label} value={value} onChange={(e) => onChange(e.target.value)} className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-sm text-slate-200">
        {options.map((o) => (
          <option key={o.value} value={o.value}>{o.label}</option>
        ))}
      </select>
    </label>
  );
}
export const METHOD_OPTIONS = METHODS.map((m) => ({ value: m.id, label: m.label }));
export const LABEL_OPTIONS = IDS.map((l, i) => ({ value: String(i), label: l }));

export const Status = ({ children }: { children: ReactNode }) => <p role="status" className="mt-2 text-sm text-slate-100">{children}</p>;
export const Note = ({ children }: { children: ReactNode }) => <p className="mt-1 text-xs text-slate-400">{children}</p>;

export function DataTable({ label, head, rows, active }: { label: string; head: string[]; rows: (string | number)[][]; active?: number }) {
  return (
    <div className="mt-2 overflow-x-auto">
      <table aria-label={label} className="w-full text-left text-xs">
        <thead>
          <tr>{head.map((h) => <th key={h} scope="col" className="px-2 py-1 font-normal text-slate-400">{h}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className={i === active ? "bg-sky-500/15 text-slate-100" : "text-slate-300"}>
              {r.map((c, j) => <td key={j} className="px-2 py-1 font-mono">{c}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
