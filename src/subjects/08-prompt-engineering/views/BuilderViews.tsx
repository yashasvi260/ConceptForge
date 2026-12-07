import { Microscope } from "lucide-react";
import { useState } from "react";
import { Panel } from "../../../components/ui";
import { findRecording } from "../../../llm/recordings";
import { comboKey, recordingKey, type Combo } from "../prompts";
import { tokenProbs } from "../probs";
import { useExperiment, type ModelChoice } from "../useExperiment";
import { LoadError, ModelPicker, TicketPicker } from "./shared";

export function InspectorView({ combo, ticketId, setTicketId, model, setModel }: { combo: Combo; ticketId: string; setTicketId: (id: string) => void; model: ModelChoice; setModel: (m: ModelChoice) => void }) {
  const { file, error, retry } = useExperiment(model);
  const rec = file ? findRecording(file, recordingKey(combo, ticketId, 0)) : undefined;
  const toks = rec?.tokens ? tokenProbs(rec.tokens) : [];
  const [sel, setSel] = useState(0);
  const cur = toks[Math.min(sel, toks.length - 1)];
  const shade = (p: number) => (p > 0.9 ? "border-slate-700" : p > 0.5 ? "border-amber-500/60 bg-amber-500/10" : "border-rose-500/60 bg-rose-500/15");
  return (
    <Panel title="Probability inspector (temperature-0 run)" icon={<Microscope size={14} />}>
      <div className="grid gap-3 md:grid-cols-2">
        <ModelPicker value={model} onChange={setModel} />
        <TicketPicker value={ticketId} onChange={setTicketId} />
      </div>
      <p className="mt-2 font-mono text-[11px] text-slate-500">combination {comboKey(combo)} (the plain prompt: no role, examples, reasoning or schema)</p>
      {error ? (
        <LoadError retry={retry} />
      ) : !file ? (
        <p className="mt-3 text-sm text-slate-500">Loading the recorded runs…</p>
      ) : (
        <div className="mt-3 grid gap-3 lg:grid-cols-[minmax(0,1fr)_16rem]">
          <div className="flex max-h-80 flex-wrap gap-0.5 overflow-auto rounded-lg bg-slate-950 p-2 font-mono text-xs">
            {toks.map((t, i) => (
              <button
                key={i}
                type="button"
                data-testid="token-chip"
                onClick={() => setSel(i)}
                title={`${(t.p * 100).toFixed(1)}%`}
                className={`whitespace-pre rounded border px-0.5 text-slate-200 ${shade(t.p)} ${i === sel ? "ring-1 ring-cyan-400" : ""}`}
              >
                {t.token.replace(/\n/g, "↵")}
              </button>
            ))}
          </div>
          <section aria-label="Token alternatives" className="space-y-1 rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-sm">
            {cur ? (
              <>
                <p className="text-xs text-slate-400">
                  Chosen: <span className="font-mono text-slate-100">{JSON.stringify(cur.token)}</span> · {(cur.p * 100).toFixed(1)}%
                </p>
                {cur.alternatives.map((a) => (
                  <div key={a.token} data-testid="alternative" className="flex justify-between gap-2 font-mono text-xs">
                    <span className="text-slate-300">{JSON.stringify(a.token)}</span>
                    <span className="text-slate-400">{(a.p * 100).toFixed(2)}%</span>
                  </div>
                ))}
              </>
            ) : (
              <p className="text-xs text-slate-500">No token probabilities recorded for this run.</p>
            )}
          </section>
        </div>
      )}
      <p className="mt-2 text-xs text-slate-500">
        Real log-probabilities returned by Ollama with the answer (top 5 alternatives per position). Amber and red tokens are where the model hesitated.
      </p>
    </Panel>
  );
}
