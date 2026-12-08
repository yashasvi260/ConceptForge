import { Segmented } from "../../../components/ui";
import { MODELS, type ModelChoice } from "../useExperiment";
import { TICKETS } from "../prompts";

export function TicketPicker({ value, onChange }: { value: string; onChange: (id: string) => void }) {
  return (
    <label className="block text-sm">
      <span className="text-slate-300">Ticket</span>
      <select aria-label="Ticket" value={value} onChange={(e) => onChange(e.target.value)} className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-sm text-slate-200">
        {TICKETS.map((t) => (
          <option key={t.id} value={t.id}>
            {t.text}
          </option>
        ))}
      </select>
    </label>
  );
}

export function ModelPicker({ value, onChange }: { value: ModelChoice; onChange: (m: ModelChoice) => void }) {
  return <Segmented label="Model" value={value} options={(Object.keys(MODELS) as ModelChoice[]).map((m) => ({ value: m, label: MODELS[m].label }))} onChange={onChange} />;
}

export function LoadError({ retry }: { retry: () => void }) {
  return (
    <p role="alert" className="mt-3 rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5 text-sm text-amber-200">
      Couldn't download the recorded runs. Check your connection, then{" "}
      <button type="button" onClick={retry} className="underline">
        retry
      </button>{" "}
      (or reload the page).
    </p>
  );
}
