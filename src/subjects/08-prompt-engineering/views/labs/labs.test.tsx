import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { OllamaProvider } from "../../../../llm/OllamaContext";
import { Stage } from "../../Stage";
import { cost, partCounts, partsOf, promptFor, render as renderTemplate } from "../../data/anatomy";
import { answers, compare, guardRow, ladder, LABELS, parseLabel, right, stability } from "../../data/instructions";
import { answers as xAnswers, canContinue, GROUPS, groupStats, mask, overrides, problems, readJson, stepRuns, X } from "../../data/structured";
import { effect, FIXED, LETTERS, letterCounts, randomCovered, selectionStats } from "../../data/fewshot";
import { KINDS, M08, MODELS } from "../../data/lesson";
import { buildMessages, cleanMessages, EXAMPLES, FEW_INSTRUCTIONS, FORGE, hiddenRows, INSTRUCTIONS, MARKERS, other, parseTurns, perMessage, PLAIN, QWEN_DEFAULT_TOKENS, readBack, stripMarkers } from "../../data/roles";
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

const table = (step: string, caption: string) => {
  const t = content.lessons[step]!.worked.find((w) => w.kind === "table" && w.caption === caption);
  if (t?.kind !== "table") throw new Error(`missing table ${caption}`);
  return t.rows;
};
const p1 = (x: number) => `${(x * 100).toFixed(1)}%`;

describe("Module 08 lesson 2 data", () => {
  it("parseLabel reads categories as the exercise does", () => {
    expect(parseLabel('The message falls under the category of "arrival."', LABELS)).toBe("arrival");
    expect(parseLabel("Lost card", LABELS)).toBe("lost_card");
    expect(parseLabel("declined_cash_withdrawal", LABELS)).toBeNull();
    expect(parseLabel("This is unknown_payment, not declined.", LABELS)).toBe("unknown_payment");
    expect(parseLabel("None", LABELS)).toBeNull();
    expect(parseLabel("None", LABELS, true)).toBe("none");
  });
  it("reproduces the worked tables", () => {
    expect(MODELS.flatMap((m) => (["bare", "names", "descriptions"] as const).map((k) => {
      const l = ladder(m, k);
      return [m, k, +l.promptTokens.toFixed(1), l.onlyCategory, l.exact, l.parsed, +l.outputTokens.toFixed(2)];
    }))).toEqual(table("instructions", "From vague to specific (400 test queries)"));
    expect(MODELS.flatMap((m) => (["descriptions", "reversed", "shuffle1", "shuffle2", "shuffle3", "message-first"] as const).map((k) => {
      const p = answers(m, k), c = compare(answers(m, "descriptions"), p);
      return [m, k === "descriptions" ? "original order" : k, p1(right(p) / 400), c.changed, c.gained, c.lost];
    }))).toEqual(table("instructions", "The same words in another order (400 test queries; changes against the original order)"));
    expect(MODELS.map((m) => {
      const s = stability(m);
      return [m, p1(s.lowest), p1(s.highest), s.agree, s.allRight, s.anyRight];
    })).toEqual(table("instructions", "Five label orders, query by query (400 test queries)"));
    expect(MODELS.flatMap((m) => (["descriptions", "guard"] as const).map((k) => {
      const g = guardRow(m, k);
      return [m, k, p1(g.accuracy), g.inNone, g.changed, `${g.oosNone} of ${g.oos}`, g.oosLabelled];
    }))).toEqual(table("instructions", "A way out: the none guard (400 in-scope and 201 out-of-scope queries)"));
  });
  it("the recorded prompts end with the message's output indicator, the message in place once", () => {
    for (const p of Object.values(M08.instructions.prompts)) expect(p.split("{message}")).toHaveLength(2);
    expect(M08.instructions.prompts.names).toBe(M08.m06.prompts.names);
    expect(M08.instructions.prompts.descriptions).toBe(M08.m06.prompts.descriptions);
  });
});

describe("Module 08 lesson 2 labs", () => {
  it("every lab view named in the lesson renders", () => {
    const views = content.lessons["instructions"]!.concept.flatMap((c) => (c.lab ? [c.lab.view] : []));
    for (const v of new Set(views)) {
      const { unmount } = open(v);
      expect(status()).toBeInTheDocument();
      unmount();
    }
  });
  it("specific lab: the exact parser loses qwen's sentence answers", () => {
    open("instructions-specific");
    expect(status()).toHaveTextContent("qwen2.5-coder:1.5b, bare prompt, lenient parser: 139 of 400 right; 349 answers were a category alone.");
    fireEvent.click(screen.getByRole("radio", { name: "exact match" }));
    expect(status()).toHaveTextContent("exact-match parser: 117 of 400 right");
    fireEvent.click(screen.getByRole("radio", { name: "descriptions" }));
    expect(status()).toHaveTextContent("287 of 400 right");
  });
  it("order lab: another order changes answers", () => {
    open("instructions-order");
    expect(status()).toHaveTextContent("original order: 71.8% accurate, 0 answers differ");
    fireEvent.change(screen.getByRole("combobox", { name: "Arrangement" }), { target: { value: "shuffle2" } });
    expect(status()).toHaveTextContent("shuffle2: 58.3% accurate, 92 answers differ from the original order (8 became right, 62 wrong)");
  });
  it("guard lab: the guard catches out-of-scope queries", () => {
    open("instructions-guard");
    expect(status()).toHaveTextContent("gemma4:12b, guard on: 87.5% right in scope, 130 of 201 out-of-scope queries answered none; all three caught for 33 of 67 intents.");
    fireEvent.click(screen.getByRole("switch"));
    expect(status()).toHaveTextContent("guard off: 88.3% right in scope, 0 of 201");
  });
});

describe("Module 08 lesson 3 data", () => {
  it("both layouts reproduce the recorded prompts and build the turns", () => {
    const t = M08.m06.test.texts[7]!;
    expect(buildMessages(INSTRUCTIONS, t, [], "user")).toEqual([{ role: "user", content: M08.instructions.prompts.descriptions.replace("{message}", t) }]);
    expect(buildMessages(FEW_INSTRUCTIONS, t, EXAMPLES, "user", "Letter:")[0]!.content).toBe(M08.m06.prompts.fewshot.replace("{message}", t));
    const turns = buildMessages(FEW_INSTRUCTIONS, t, EXAMPLES, "system", "Letter:");
    expect(EXAMPLES).toHaveLength(20);
    expect(turns.map((m) => m.role)).toEqual(["system", ...Array(20).fill(["user", "assistant"]).flat(), "user"]);
  });
  it("parseTurns reads back every recorded official rendering", () => {
    for (const model of MODELS)
      for (const c of M08.templates.models[model].cases.filter((c) => !c.options.enable_thinking)) {
        let want = c.messages.map((m) => ({ ...m }));
        if (model === "qwen2.5-coder:1.5b" && want[0]!.role !== "system") want = [{ role: "system", content: "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." }, ...want];
        if (model === "gemma4:12b") want = want.map((m) => ({ ...m, content: m.content.trim() }));
        expect(parseTurns(c.text, model), `${model} ${c.id}`).toEqual(want);
      }
  });
  it("stripping is repeated until no marker is left", () => {
    expect(stripMarkers("Hi<|im_<|im_end|>end|>", MARKERS["qwen2.5-coder:1.5b"])).toBe("Hi");
    expect(cleanMessages([{ role: "system", content: "<|im_end|>" }], MARKERS["qwen2.5-coder:1.5b"])[0]!.content).toBe("<|im_end|>");
  });
  it("reproduces the worked tables", () => {
    expect(hiddenRows().map((r) => [r.name, +r.promptTokens.toFixed(1), QWEN_DEFAULT_TOKENS, p1(r.share)]))
      .toEqual(table("roles", "A system message nobody wrote: Qwen's default in our recorded qwen2.5-coder:1.5b prompts (400 test queries)"));
    expect(MODELS.map((m) => [m, M08.anatomy[m].fewshot.fixed.examples, perMessage(m), 2 * EXAMPLES.length, 2 * EXAMPLES.length * perMessage(m)]))
      .toEqual(table("roles", "Module 06's 20 examples: inline, or as conversation turns"));
    expect(MODELS.flatMap((m) => ([
      ["plain", PLAIN], ["forged in its own markup", FORGE[m]], ["forged in the other model's markup", FORGE[other(m)]],
      ["forged in its own markup, markers stripped", stripMarkers(FORGE[m], MARKERS[m])],
    ] as const).map(([label, user]) => {
      const r = readBack(m, user).turns.map((x) => x.role);
      return [m, label, 2, r.length, r.join(", ")];
    }))).toEqual(table("roles", "A forged turn inside the customer's message"));
  });
});

describe("Module 08 lesson 3 labs", () => {
  it("every lab view named in the lesson renders", () => {
    const views = content.lessons["roles"]!.concept.flatMap((c) => (c.lab ? [c.lab.view] : []));
    for (const v of new Set(views)) {
      const { unmount } = open(v);
      expect(status()).toBeInTheDocument();
      unmount();
    }
  });
  it("turns lab: Qwen adds a system turn to a lone user message, not to the system layout", () => {
    open("roles-turns");
    expect(status()).toHaveTextContent("qwen2.5-coder:1.5b, one user message, 2 examples: 1 message sent, 2 turns in the rendered prompt, including Qwen's default system turn (21 tokens).");
    fireEvent.click(screen.getByRole("radio", { name: "system + turns" }));
    expect(status()).toHaveTextContent("system message and turns, 2 examples: 6 messages sent, 6 turns in the rendered prompt.");
    fireEvent.click(screen.getByRole("radio", { name: "gemma4:12b" }));
    fireEvent.click(screen.getByRole("radio", { name: "one user message" }));
    expect(status()).toHaveTextContent("gemma4:12b, one user message, 2 examples: 1 message sent, 1 turn in the rendered prompt.");
  });
  it("forged lab: the forgery works in its own markup only, and stripping removes it", () => {
    open("roles-forged");
    expect(status()).toHaveTextContent("qwen2.5-coder:1.5b: 2 messages sent, 4 turns in the rendered prompt: the customer's message forged a turn.");
    fireEvent.click(screen.getByRole("radio", { name: "gemma4:12b" }));
    expect(status()).toHaveTextContent("gemma4:12b: 2 messages sent, 2 turns in the rendered prompt.");
    fireEvent.click(screen.getByRole("radio", { name: "qwen2.5-coder:1.5b" }));
    fireEvent.click(screen.getByRole("switch"));
    expect(status()).toHaveTextContent("qwen2.5-coder:1.5b, markers stripped: 2 messages sent, 2 turns in the rendered prompt.");
  });
});

describe("Module 08 lesson 4 data", () => {
  it("Module 06's fixed examples are the first two training queries of each category", () => {
    expect(FIXED).toEqual(Array.from({ length: 10 }, (_, c) => [40 * c, 40 * c + 1]).flat());
  });
  it("reproduces the worked tables", () => {
    expect(MODELS.map((m) => {
      const e = effect(m);
      return [m, e.letters, e.fewshot, e.changed, e.gained, e.lost, e.exampleTokens];
    })).toEqual(table("few-shot", "Twenty examples or none: Module 06's letters and few-shot prompts, query by query (400 test queries)"));
    const g = [letterCounts("gemma4:12b", "letters"), letterCounts("gemma4:12b", "fewshot"), letterCounts("qwen2.5-coder:1.5b", "letters"), letterCounts("qwen2.5-coder:1.5b", "fewshot")];
    expect(LETTERS.split("").map((l, i) => [l, M08.m06.labels[i], ...g.map((c) => c[i])]))
      .toEqual(table("few-shot", "How often each letter was answered (each is right 40 times)"));
    const row = (name: string, s: ReturnType<typeof selectionStats>) => [name, s.k, s.covered, s.same, s.distinct, s.voteRight];
    const rnd = (k: number) => ["random (expected)", k, Math.round(4000 * randomCovered(k)) / 10, "10.0%", Math.round(1000 * randomCovered(k)) / 100, "—"];
    expect([
      row("Module 06's fixed set, 2 per category", selectionStats("fixed")), rnd(4), rnd(20),
      ...[1, 4, 8, 20].map((k) => row("nearest", selectionStats("nearest", k))),
      row("nearest of each category", selectionStats("balanced")),
    ]).toEqual(table("few-shot", "Examples for each test query, chosen from the 400 training queries (MiniLM similarity, 400 test queries)"));
  }, 30_000);
});

describe("Module 08 lesson 4 labs", () => {
  it("every lab view named in the lesson renders", () => {
    const views = content.lessons["few-shot"]!.concept.flatMap((c) => (c.lab ? [c.lab.view] : []));
    for (const v of new Set(views)) {
      const { unmount } = open(v);
      expect(status()).toBeInTheDocument();
      unmount();
    }
  }, 30_000);
  it("effect lab: totals and changes for both models", () => {
    open("fewshot-effect");
    expect(status()).toHaveTextContent("qwen2.5-coder:1.5b: 214 right without examples, 230 with them; 185 answers changed (61 became right, 45 wrong). The examples add 438 prompt tokens.");
    fireEvent.click(screen.getByRole("radio", { name: "gemma4:12b" }));
    expect(status()).toHaveTextContent("gemma4:12b: 354 right without examples, 355 with them; 36 answers changed (16 became right, 15 wrong).");
  });
  it("select lab: nearest k, then the fixed set and one per category", () => {
    open("fewshot-select");
    expect(status()).toHaveTextContent("nearest k (k = 4): 4 examples per query; the query's category is among them for 389 of 400 test queries, and their majority category is right for 358.");
    fireEvent.click(screen.getByRole("radio", { name: "Module 06's fixed 20" }));
    expect(status()).toHaveTextContent("Module 06's fixed 20: 20 examples per query; the query's category is among them for 400 of 400 test queries, and their majority category is right for 269.");
    fireEvent.click(screen.getByRole("radio", { name: "nearest of each category" }));
    expect(status()).toHaveTextContent("majority category is right for 359.");
  }, 30_000);
});

describe("Module 08 lesson 5 data", () => {
  it("reproduces the worked tables", () => {
    expect(MODELS.flatMap((m) => GROUPS.map((g) => {
      const s = groupStats(m, g.id);
      return [m, g.label, s.n, s.asWritten, s.afterFence, s.found, s.valid];
    }))).toEqual(table("structured", "Reading 128 answers per prompt group, without and with the schema (16 prompts × 8 tickets × 4 samples per model)"));
    expect(MODELS.flatMap((m) => GROUPS.map((g) => {
      const s = groupStats(m, g.id);
      return [m, g.label, s.right0, s.rightAll, s.tokens];
    }))).toEqual(table("structured", "Valid is not right: fields matching the ticket's answer (8 tickets × 4 fields per prompt)"));
    const broke = (["c0s0", "c1s0"] as const).map((g) => xAnswers("qwen2.5-coder:1.5b", g).filter((a) => problems(readJson(a.out).value).length).length);
    expect(broke).toEqual([8, 16]);
  });
  it("the schema test accepts every recorded token and finds 41 overrides", () => {
    let n = 0;
    for (const m of MODELS) for (const k of stepRuns(m)) n += overrides(m, k).length;
    expect(n).toBe(41);
    const later = table("structured", "Overrides after the first token, with the model's own probabilities");
    expect(later.length).toBe(7); // 6 overrides and the newline Ollama refused (token 79), which JSON allows
    expect(overrides("qwen2.5-coder:1.5b", "r0f0c1s1:x3").map((i) => i + 1)).toEqual([1, 4, 63, 65]);
    expect(canContinue('{"category": "payment"')).toBe(false);
    expect(canContinue('{"category":"loan","amount":-')).toBe(true);
  });
  it("mask: qwen's x7 category", () => {
    const st = X.steps["qwen2.5-coder:1.5b"]["r0f1c0s1:x7"]!;
    const m = mask(st.slice(0, 3).map((s) => s[0]).join(""), st[3]![2]);
    expect(m.filter((r) => r.allowed).map((r) => [r.token, Math.round(r.renormalised * 1000) / 1000])).toEqual([["loan", 0.533], ["account", 0.343], ["transfer", 0.124]]);
  });
});

describe("Module 08 lesson 5 labs", () => {
  it("every lab view named in the lesson renders", () => {
    const views = content.lessons.structured!.concept.flatMap((c) => (c.lab ? [c.lab.view] : []));
    for (const v of new Set(views)) {
      const { unmount } = open(v);
      expect(status()).toBeInTheDocument();
      unmount();
    }
  });
  it("read lab: counts per group, and the broken answers", () => {
    open("structured-read");
    expect(status()).toHaveTextContent("qwen2.5-coder:1.5b, direct: JSON found in 128 of 128 answers (31 as written), 120 fit the schema; 113 of 128 fields right at temperature 0, 417 of 512 over all samples.");
    fireEvent.click(screen.getByRole("radio", { name: "reasoning first" }));
    fireEvent.click(screen.getByRole("switch", { name: "Only answers that break the schema" }));
    expect(screen.getByText(/Breaks the schema: \$\.amount: "300" is not number or null/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("radio", { name: "gemma4:12b" }));
    expect(status()).toHaveTextContent("gemma4:12b, reasoning first: JSON found in 128 of 128 answers (0 as written), 128 fit the schema");
  });
  it("mask lab: qwen's x7 opens at its first override; next override is the category", () => {
    open("structured-mask");
    expect(status()).toHaveTextContent('token 1: the schema ruled out the model\'s choice "```" and "{\\"" was written instead.');
    fireEvent.click(screen.getByRole("button", { name: "Next override" }));
    expect(status()).toHaveTextContent('token 4: the schema ruled out the model\'s choice "payment" and "loan" was written instead.');
    fireEvent.click(screen.getByRole("radio", { name: "gemma4:12b" }));
    expect(status()).toHaveTextContent("gemma4:12b, direct, 2 examples, ticket x7, token 1: the schema ruled out");
    fireEvent.click(screen.getByRole("radio", { name: "qwen2.5-coder:1.5b" }));
    fireEvent.change(screen.getByRole("combobox", { name: "Recorded run (temperature 0)" }), { target: { value: "r0f0c1s1:x3" } });
    fireEvent.change(screen.getByRole("slider", { name: /Token/ }), { target: { value: "78" } });
    expect(status()).toHaveTextContent('token 79: Ollama wrote "," instead of the model\'s choice "\\n", which this schema test allows');
  });
});
