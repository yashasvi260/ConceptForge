import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import subject from ".";
import type { RecordingFile } from "../../llm/recordings";
import { OllamaProvider } from "../../llm/OllamaContext";
import experiment from "./data/recordings/experiment.json";
import { Stage } from "./Stage";
import { steps } from "./steps";

const renderStep = (view: string) => {
  const i = steps.findIndex((s) => s.view === view);
  expect(i, view).toBeGreaterThanOrEqual(0);
  return render(
    <OllamaProvider>
      <Stage step={steps[i]!} stepIndex={i} />
    </OllamaProvider>,
  );
};
const FILE = experiment as RecordingFile;

describe("Module 08 content", () => {
  it("is a complete module with bridges from 07 and to 09", () => {
    expect(subject.moduleNumber).toBe(8);
    expect(steps.length).toBeGreaterThanOrEqual(8);
    for (const s of steps) {
      expect(s.tryIt, s.id).toBeTruthy();
      expect(s.keyTakeaway, s.id).toBeTruthy();
    }
    expect(subject.challenges.length).toBeGreaterThanOrEqual(4);
    expect(subject.challenges.every((c) => c.hint && steps.some((s) => s.id === c.relatedStepId))).toBe(true);
    expect(subject.bridge.buildsOn).toMatch(/Module 0[67]/);
    expect(subject.bridge.leadsTo).toMatch(/Module 09/);
  });

  it("every combination was recorded for every ticket and sample", () => {
    expect(FILE.items).toHaveLength(16 * 8 * 4);
  });
});

describe("Module 06 views", () => {
  it("probability inspector lists alternatives for a clicked token", async () => {
    renderStep("inspector");
    const chips = await screen.findAllByTestId("token-chip");
    fireEvent.click(chips[Math.min(3, chips.length - 1)]!);
    const panel = screen.getByRole("region", { name: "Token alternatives" });
    expect(within(panel).getAllByTestId("alternative").length).toBeGreaterThan(0);
    expect(panel).toHaveTextContent(/%/);
  });

  it("chain step shows both recorded steps", async () => {
    renderStep("chain");
    expect(await screen.findByRole("region", { name: "Step 1: extract" })).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "Step 2: reply" })).toHaveTextContent(/recorded from gemma4:12b/);
  });
});
