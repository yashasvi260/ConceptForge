import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import App from "../../App";
import subject from ".";
import { Stage } from "./Stage";
import { steps } from "./steps";
import { content } from "./deep";

describe("Module 05 content", () => {
  it("is Module 5, its steps in order, with hinted challenges tied to real steps", () => {
    expect(subject.moduleNumber).toBe(5);
    expect(steps.map((s) => s.view)).toEqual(["shift-targets", "slope", "descent", "adam-streams", "batch-size", "bytes-per-param", "compute", "samples"]);
    for (const s of steps) {
      expect(s.tryIt, s.id).toBeTruthy();
      expect(s.keyTakeaway, s.id).toBeTruthy();
    }
    expect(subject.challenges.every((c) => c.hint && c.relatedStepId && steps.some((s) => s.id === c.relatedStepId))).toBe(true);
  });

  it("every lab named in a lesson renders a view", () => {
    for (const s of steps) {
      for (const part of content.lessons[s.id]!.concept) {
        if (!part.lab) continue;
        const { container, unmount } = render(<Stage step={{ ...s, view: part.lab.view }} stepIndex={0} />);
        expect(container.textContent, `${s.id} → ${part.lab.view}`).not.toBe("");
        unmount();
      }
    }
  });

  it("ends with an up-next card pointing to the next module", async () => {
    window.location.hash = `#/05-how-models-learn/${steps.length}`;
    render(<App />);
    expect(await screen.findByRole("note", { name: "Up next" })).toHaveTextContent(/Module 06/);
  });
});
