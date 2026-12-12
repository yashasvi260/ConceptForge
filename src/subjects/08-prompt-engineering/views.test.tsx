import { describe, expect, it } from "vitest";
import subject from ".";
import type { RecordingFile } from "../../llm/recordings";
import experiment from "./data/recordings/experiment.json";
import { steps } from "./steps";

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
