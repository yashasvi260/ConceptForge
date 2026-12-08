import { Link2 } from "lucide-react";
import { Panel } from "../../../components/ui";
import { GenerationPanel } from "../../../llm/GenerationPanel";
import { findRecording, type RecordingFile } from "../../../llm/recordings";
import chainRec from "../data/recordings/chain.json";
import { TicketPicker } from "./shared";

const CHAIN = chainRec as RecordingFile;

export function ChainView({ ticketId, setTicketId }: { ticketId: string; setTicketId: (id: string) => void }) {
  const s1 = findRecording(CHAIN, `chain:${ticketId}:1`);
  const s2 = findRecording(CHAIN, `chain:${ticketId}:2`);
  return (
    <Panel title="Prompt chaining: extract, then reply" icon={<Link2 size={14} />}>
      <TicketPicker value={ticketId} onChange={setTicketId} />
      <div className="mt-3 grid gap-3 lg:grid-cols-2">
        <section aria-label="Step 1: extract">
          <GenerationPanel title="Step 1 · extract fields" file={CHAIN} recording={s1} />
        </section>
        <section aria-label="Step 2: reply">
          <GenerationPanel title="Step 2 · draft the reply (uses step 1's JSON)" file={CHAIN} recording={s2} />
          {s2 && <pre className="mt-2 whitespace-pre-wrap rounded-lg bg-slate-950 p-2 font-mono text-[10px] text-slate-500">{s2.prompt}</pre>}
        </section>
      </div>
    </Panel>
  );
}

export function RecapView() {
  return (
    <Panel title="What you can now do">
      <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-300">
        <li>Build a prompt from parts: role, examples, instruction, reasoning, input, output format.</li>
        <li>Measure a prompt change on a test set instead of trusting one good-looking answer.</li>
        <li>Use JSON schemas to make outputs machine-readable, and token probabilities to spot hesitation.</li>
        <li>Split a job into a chain of smaller prompts.</li>
      </ul>
      <p className="mt-3 text-sm text-slate-400">
        Module 09 goes further: retrieving the right passages from your own documents and making the model answer from them, with citations (RAG).
      </p>
    </Panel>
  );
}
