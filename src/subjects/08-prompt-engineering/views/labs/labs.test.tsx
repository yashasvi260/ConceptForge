import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { OllamaProvider } from "../../../../llm/OllamaContext";
import { Stage } from "../../Stage";
import { cost, partCounts, partsOf, promptFor, render as renderTemplate } from "../../data/anatomy";
import { KINDS, M08, MODELS } from "../../data/lesson";
import { content } from "../../deep";
import { steps } from "../../steps";

const open = (view: string) =>
  render(
    <OllamaProvider>
      <Stage step={{ ...steps[0]!, view }} stepIndex={0} />
    </OllamaProvider>,
  );
const status = () => screen.getByRole("status");

describe("Module 08 templates agree with the official renderings", () => {
  it.each(MODELS)("%s: every recorded conversation renders identically", (m) => {
    for (const c of M08.templates.models[m].cases) {
      expect(renderTemplate(m, c.messages, c.options.add_generation_prompt, c.options.enable_thinking ?? false), c.id).toBe(c.text);
    }
  });
  it("the recorded sample texts are Module 06's prompts in each template", () => {
    for (const m of MODELS) for (const k of KINDS) expect(renderTemplate(m, [{ role: "user", content: promptFor(k, 0) }])).toBe(M08.samples[m][k].text);
  });
  it("the part spans cover each prompt exactly", () => {
    for (const k of KINDS) {
      const c = promptFor(k, 7), spans = partsOf(c);
      expect(spans.map((s) => c.slice(s.start, s.end)).join("")).toBe(c);
      expect(spans.some((s) => s.part === "examples")).toBe(k === "fewshot");
    }
  });
  it("part counts add up to the recorded totals, which equal Ollama's counts", () => {
    for (const m of MODELS) for (const k of KINDS) {
      const a = M08.anatomy[m][k];
      a.total.forEach((t, i) => expect(Object.values(partCounts(m, k, i)).reduce((s, n) => s + n!, 0)).toBe(t));
      expect(cost(m, k).ollamaMatches).toBe(400);
    }
  });
  it("cost() reproduces the worked table", () => {
    const t = content.lessons["prompt-anatomy"]!.worked.find((w) => w.kind === "table" && w.caption.startsWith("What each prompt cost"));
    if (t?.kind !== "table") throw new Error("missing table");
    const rows = MODELS.flatMap((m) => KINDS.map((k) => {
      const c = cost(m, k);
      return [m, k, +c.promptTokens.toFixed(1), +c.outputTokens.toFixed(2), `${(c.outsideMessage * 100).toFixed(1)}%`, c.medianMs, `${(c.accuracy * 100).toFixed(1)}%`];
    }));
    expect(rows).toEqual(t.rows);
  });
});

describe("Module 08 lesson 1 labs", () => {
  it("every lab view named in the lesson renders", () => {
    const views = content.lessons["prompt-anatomy"]!.concept.flatMap((c) => (c.lab ? [c.lab.view] : []));
    for (const v of new Set(views)) {
      const { unmount } = open(v);
      expect(status()).toBeInTheDocument();
      unmount();
    }
  });

  it("template lab: a lone user message gets Qwen's default system prompt, 29 template tokens", () => {
    open("anatomy-template");
    fireEvent.change(screen.getByRole("combobox", { name: "Conversation" }), { target: { value: "user" } });
    expect(screen.getByLabelText("Rendered prompt")).toHaveTextContent(/You are Qwen, created by Alibaba Cloud/);
    expect(status()).toHaveTextContent("35 tokens, 29 of them added by the template");
  });

  it("template lab: your own messages render live with the chosen template", () => {
    open("anatomy-template");
    fireEvent.click(screen.getByRole("radio", { name: "write your own" }));
    fireEvent.change(screen.getByRole("textbox", { name: "User message" }), { target: { value: "  Where is my refund?  " } });
    expect(screen.getByLabelText("Rendered prompt").textContent).toContain("<|im_start|>user↵\n  Where is my refund?  <|im_end|>");
    fireEvent.click(screen.getByRole("radio", { name: "gemma4:12b" }));
    expect(screen.getByLabelText("Rendered prompt").textContent).toContain("<|turn>user↵\nWhere is my refund?<turn|>");
  });

  it("parts lab: per-part counts match Ollama for the selected query", () => {
    open("anatomy-parts");
    fireEvent.change(screen.getByRole("combobox", { name: "Prompt" }), { target: { value: "fewshot" } });
    const pt = M08.m06.runs["gemma4:12b"].fewshot.pt[0]!;
    expect(status()).toHaveTextContent(`${pt} tokens`);
    expect(status()).toHaveTextContent(`Ollama counted ${pt}`);
    expect(screen.getByRole("table", { name: "Tokens per part" })).toHaveTextContent("examples467");
  });

  it("cost lab: picking a prompt compares it with the names prompt", () => {
    open("anatomy-cost");
    fireEvent.change(screen.getByRole("combobox", { name: "Prompt" }), { target: { value: "qwen2.5-coder:1.5b|descriptions" } });
    expect(status()).toHaveTextContent("71.8% accurate against 55.8% for the names prompt");
  });
});
