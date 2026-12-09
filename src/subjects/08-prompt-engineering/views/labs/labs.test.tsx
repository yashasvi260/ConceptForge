import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { OllamaProvider } from "../../../../llm/OllamaContext";
import { Stage } from "../../Stage";
import { cost, partCounts, partsOf, promptFor, render as renderTemplate } from "../../data/anatomy";
import { answers, compare, guardRow, ladder, LABELS, parseLabel, right, stability } from "../../data/instructions";
import { answers as xAnswers, canContinue, GROUPS, groupStats, mask, overrides, problems, readJson, stepRuns, X } from "../../data/structured";
import { answerPrompt, checkSteps, compareStats, EXAMPLES as GSM_EXAMPLES, fewShot, FIELDS, fieldsRight as fieldsRightOf, firstNumber, GSM, lastNumber, pairs, readAnswer, zeroShotCot } from "../../data/cot";
import { agreement, cases, majority, review, samplesNeeded, signalRows, valueProb, valueSpan, vote, votes, voteStats } from "../../data/selfConsistency";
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

describe("Module 08 lesson 6 data", () => {
  it("reproduces the worked tables", () => {
    const lines = new Map<number, number>();
    for (const p of GSM) { const n = p.solution.split("\n").length; lines.set(n, (lines.get(n) ?? 0) + 1); }
    expect([...lines].sort((a, b) => a[0] - b[0])).toEqual(table("cot", "Lines of reasoning in the 200 GSM8K reference solutions"));
    const readers = [
      GSM.filter((p) => firstNumber(p.solution) === p.answer).length,
      GSM.filter((p) => lastNumber(p.solution) === p.answer).length,
      GSM.filter((p) => readAnswer(`${p.solution}\nThe answer is ${p.answer}.`) === p.answer).length,
    ];
    expect(readers).toEqual(table("cot", "Reading the final answer out of the 200 reference solutions").map((r) => r[1]));
    const steps = GSM.map((p) => checkSteps(p.solution)), flat = steps.flat();
    expect([[GSM.reduce((s, p) => s + (p.solution.match(/=/g) ?? []).length, 0), flat.length, flat.filter((x) => x.ok).length, flat.filter((x) => !x.ok).length, steps.filter((s) => s.length).length]])
      .toEqual(table("cot", "Checking the arithmetic in the 200 reference solutions"));
    const fields = MODELS.flatMap((m) => {
      const s = compareStats(m);
      const t0 = pairs(m).filter((p) => p.sample === 0);
      return FIELDS.map((f, j) => {
        const r = (k: "direct" | "reasoning") => t0.filter((p) => fieldsRightOf(p[k].out, p.ticket)[j]).length;
        return [m, f, s.fields[j]!.direct, s.fields[j]!.reasoning, s.fields[j]!.gained, s.fields[j]!.lost, `${r("direct")} → ${r("reasoning")}`];
      });
    });
    expect(fields).toEqual(table("cot", "Field by field: direct vs reasoning first, the same prompt, ticket and sample (128 pairs per field)"));
    const cost = table("cot", "Reasoning first on the 8 extraction tickets: what it cost (128 answers per model and prompt)");
    expect(MODELS.flatMap((m) => {
      const s = compareStats(m);
      return [[m, "direct", Math.round(s.direct.tokens), s.direct.ms.toFixed(1)], [m, "reasoning first", Math.round(s.reasoning.tokens), s.reasoning.ms.toFixed(1)]];
    })).toEqual(cost.map((r) => r.slice(0, 4)));
  });
  it("the prompts match the exercise's", () => {
    expect(zeroShotCot("How many?")).toBe("Q: How many?\nA: Let's think step by step.");
    expect(answerPrompt("How many?", " 2 + 3 = 5.\n")).toBe("Q: How many?\nA: Let's think step by step. 2 + 3 = 5.\nTherefore, the answer (arabic numerals) is");
    expect([fewShot(GSM[0]!.question, GSM_EXAMPLES, false).length, fewShot(GSM[0]!.question).length]).toEqual([1744, 3100]);
  });
  it("the step checker's edge cases", () => {
    expect(checkSteps("He has 5+3=8 and 8*2=16.").map((s) => s.ok)).toEqual([true, true]);
    expect(checkSteps("so 40%*$100,000 = $40,000 and 45 + 21 + 28 = 94%").map((s) => s.ok)).toEqual([true, true]);
    expect(checkSteps("3 x 0.1 = 0.3 but 3 * 25 = 85").map((s) => [s.text, s.ok])).toEqual([["3 x 0.1 = 0.3", true], ["3 * 25 = 85", false]]);
    expect(checkSteps("24 feet/story * 3 stories = 72 feet")).toEqual([]);
    expect(checkSteps("8 - 2 * 3 + 6 / 2 = 5")[0]!.ok).toBe(true);
  });
});

describe("Module 08 lesson 6 labs", () => {
  it("every lab view named in the lesson renders", () => {
    const views = content.lessons.cot!.concept.flatMap((c) => (c.lab ? [c.lab.view] : []));
    for (const v of new Set(views)) {
      const { unmount } = open(v);
      expect(status()).toBeInTheDocument();
      unmount();
    }
  });
  it("steps lab: problem 1, then an edited step is caught", () => {
    open("cot-steps");
    expect(status()).toHaveTextContent("Problem 1 (GSM8K test 89): 2 steps checked, 0 wrong; the last number is 24, the reference answer 24.");
    const box = screen.getByRole("textbox", { name: "Reasoning" });
    fireEvent.change(box, { target: { value: (box as HTMLTextAreaElement).value.replace("12 x 2 = 24", "12 x 2 = 26") } });
    expect(status()).toHaveTextContent("2 steps checked, 1 wrong; the last number is 26");
    fireEvent.click(screen.getByRole("button", { name: "Restore the reference solution" }));
    expect(status()).toHaveTextContent("0 wrong");
    fireEvent.change(screen.getByRole("slider", { name: "Problem" }), { target: { value: "108" } });
    expect(status()).toHaveTextContent("Problem 109 (GSM8K test 1117): 2 steps checked, 0 wrong; the last number is 459, the reference answer 9.");
  });
  it("tickets lab: qwen's x1 at temperature 0, and gemma never changes", () => {
    open("cot-tickets");
    expect(status()).toHaveTextContent("qwen2.5-coder:1.5b, ticket x1, no system role, no examples, sample 0: direct 4 of 4 fields right, reasoning first 2 of 4.");
    expect(screen.getByLabelText("Reasoning first")).toHaveTextContent("at home in Leeds, so they don't need help immediately");
    fireEvent.click(screen.getByRole("radio", { name: "gemma4:12b" }));
    fireEvent.click(screen.getByRole("switch", { name: "Only pairs where a field changed" }));
    expect(status()).toHaveTextContent("gemma4:12b: reasoning first changed no field in any of the 128 pairs.");
  });
});

describe("Module 08 lesson 7 data", () => {
  const Q = "qwen2.5-coder:1.5b" as const;
  it("votes field by field as the exercise does: unreadable answers don't vote, ties go to the first value", () => {
    expect(vote(["fraud", "card", "card", "fraud"])).toBe("fraud");
    expect(vote([null, null, 50])).toBeNull();
    expect(vote([])).toBe("no answer");
    expect(votes([["card", null, null, true], null, ["fraud", 50, "EUR", true]], 1)).toEqual([null, 50]);
    expect(agreement(null, [null, null, null], 0)).toBe(0);
  });
  it("matches the worked tables: votes, agreement, and both signals", () => {
    const fmt = (m: typeof Q | "gemma4:12b") => voteStats(m).map((s) => [s.field, s.greedy, s.single.toFixed(1), s.vote]);
    expect(fmt(Q)).toEqual([["category", 86, "76.7", 87], ["amount", 122, "114.3", 124], ["currency", 116, "109.3", 117], ["urgent", 105, "100.3", 112]]);
    expect(fmt("gemma4:12b").every((r) => r[1] === 128 && r[3] === 128)).toBe(true);
    expect(voteStats(Q).reduce((s, x) => [s[0]! + x.fixed, s[1]! + x.broken], [0, 0])).toEqual([33, 22]);
    const rows = signalRows(Q);
    expect([0, 1, 2, 3].map((k) => [rows.filter((r) => r.agree === k).length, rows.filter((r) => r.agree === k && r.ok).length])).toEqual([[30, 3], [53, 30], [134, 107], [295, 289]]);
    const a = review(Q, "agree", 217), p = review(Q, "prob", 217);
    expect([a.wrong, a.caught, a.auc!.toFixed(3), p.caught, p.auc!.toFixed(3)]).toEqual([83, 77, "0.874", 52, "0.718"]);
    expect(rows.filter((r) => !r.ok && r.prob > 0.9).length).toBe(35);
    expect(review("gemma4:12b", "agree", 10)).toMatchObject({ wrong: 0, auc: null });
  });
  it("gives x1's reasoning-first category its token probability, and the binomial matches the exercise", () => {
    const c = cases(Q).find((x) => x.combo === "r0f0c1s0" && x.ticket === 0)!;
    const [lengths, logprobs] = M08.extraction.lp[Q]["r0f0c1s0"]![0]!;
    const span = valueSpan(c.outs[0]!, "category")!;
    expect(c.outs[0]!.slice(...span)).toBe('"transfer"');
    expect(valueProb(lengths, logprobs, span)).toBeCloseTo(0.9991, 4);
    expect(c.fields.map((f) => [f.greedy, f.vote, f.agree])).toEqual([["transfer", "fraud", 0], [300, 300, 2], ["GBP", "GBP", 2], [false, true, 0]]);
    expect([majority(0.7, 3), majority(0.6, 2), majority(0.4, 9)].map((x) => x.toFixed(3))).toEqual(["0.784", "0.600", "0.267"]);
    expect([samplesNeeded(0.7, 0.95), samplesNeeded(0.6, 0.9), samplesNeeded(0.5, 0.6)]).toEqual([17, 41, null]);
  });
  it("every temperature-0 run's tokens join back to its output", () => {
    for (const m of MODELS) {
      for (const [combo, runs] of Object.entries(M08.extraction.lp[m])) {
        runs.forEach(([lengths, logprobs], t) => {
          expect(lengths.reduce((s, n) => s + n, 0), `${m} ${combo} ${t}`).toBe(M08.extraction.runs[m][combo]!.out[t * 4]!.length);
          expect(logprobs).toHaveLength(lengths.length);
        });
      }
    }
  });
});

describe("Module 08 lesson 7 labs", () => {
  it("every lab view named in the lesson renders", () => {
    const views = content.lessons["self-consistency"]!.concept.flatMap((c) => (c.lab ? [c.lab.view] : []));
    for (const v of new Set(views)) {
      const { unmount } = open(v);
      expect(status()).toBeInTheDocument();
      unmount();
    }
  });
  it("vote lab: x1 reasoning first is fixed by the vote; gemma's samples never disagree", () => {
    open("sc-vote");
    fireEvent.change(screen.getByRole("combobox", { name: "Prompt" }), { target: { value: "r0f0c1s0" } });
    expect(status()).toHaveTextContent("qwen2.5-coder:1.5b, ticket x1, no role, no examples, reasoning first, no schema: temperature 0 got 2 of 4 fields right, the vote 4 of 4.");
    expect(screen.getByRole("table", { name: "All 128 prompts and tickets" })).toHaveTextContent("urgent105100.311214");
    fireEvent.click(screen.getByRole("radio", { name: "gemma4:12b" }));
    fireEvent.click(screen.getByRole("switch", { name: "Only where a sample disagrees with temperature 0" }));
    expect(status()).toHaveTextContent("gemma4:12b: the samples never disagreed with the temperature-0 answer.");
  });
  it("jury lab: a vote helps above one half and hurts below it", () => {
    open("sc-jury");
    expect(status()).toHaveTextContent("At 0.70 per answer: one answer 70.0%, a vote of 5 83.7%, of 41 99.6%.");
    fireEvent.change(screen.getByRole("slider", { name: "Chance one answer is right" }), { target: { value: "0.4" } });
    expect(status()).toHaveTextContent("At 0.40 per answer: one answer 40.0%, a vote of 5 31.7%, of 41 9.7%.");
    expect(screen.getByText("never")).toBeInTheDocument();
  });
  it("review lab: at 217 fields, agreement catches 77 of 83 and probability 52; gemma has nothing to catch", () => {
    open("sc-review");
    fireEvent.change(screen.getByRole("slider", { name: "Fields a person checks" }), { target: { value: "217" } });
    expect(status()).toHaveTextContent("qwen2.5-coder:1.5b, checking 217 of 512 fields: agreement catches 77 of 83 wrong fields, token probability 52.");
    fireEvent.click(screen.getByRole("radio", { name: "gemma4:12b" }));
    expect(status()).toHaveTextContent("gemma4:12b: none of its 512 temperature-0 fields is wrong, so there is nothing to catch.");
  });
});
