import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { RUNS } from "../../data/runs";
import { AdamStreamsLab, OptimizersLab, ScheduleLab, WeightDecayLab, adamSteps, lrAt } from "./AdamLabs";

describe("Module 05 Adam labs (real runs)", () => {
  it("Adam's first step is exactly the learning rate, whatever the gradient", () => {
    expect(adamSteps([-50], 0.003)[0]).toBeCloseTo(0.003, 9);
    expect(adamSteps([1e-3], 0.003)[0]).toBeCloseTo(0.003, 7);
  });

  it("the page's schedule matches the learning rates the recorder logged", () => {
    for (const r of RUNS.groups.schedule) {
      for (const row of r.log) expect(lrAt(row.step - 1, r.lr, r.warmup, r.cosine, r.steps)).toBeCloseTo(row.lr, 5);
    }
  });

  it("SGD vs Adam steps: 172× vs 7.5× between three real weights", () => {
    render(<AdamStreamsLab />);
    expect(screen.getByRole("status")).toHaveTextContent("Typical SGD steps differ 172× between these weights; Adam's differ 7.5×.");
  });

  it("Optimisers: Adam 0.003 reaches 1.4518 against 1.9218 (SGD) and 1.5263 (momentum)", async () => {
    render(<OptimizersLab />);
    expect(screen.getByRole("status")).toHaveTextContent("After 1500 steps: Adam at lr 0.003 reaches 1.4518, against 1.9218 for the best plain SGD and 1.5263 with momentum.");
    await userEvent.click(screen.getByRole("radio", { name: "0.0003" }));
    expect(screen.getByRole("status")).toHaveTextContent("Adam at lr 0.0003 reaches 2.1581");
  });

  it("Weight decay: AdamW 0.1 shrinks the norm 101 → 80; Adam + L2 hurts most", async () => {
    render(<WeightDecayLab />);
    expect(screen.getByRole("status")).toHaveTextContent("AdamW wd 0.1: validation loss 1.4669, weight norm 101.449 → 79.659.");
    await userEvent.click(screen.getByRole("radio", { name: "Adam + L2 1e-3 in the loss" }));
    expect(screen.getByRole("status")).toHaveTextContent("Adam + L2 1e-3 in the loss: validation loss 1.8531, weight norm 101.229 → 20.608.");
  });

  it("Schedule: at peak 0.03, warm-up + cosine is best; at 0.003 cosine hurts", async () => {
    render(<ScheduleLab />);
    expect(screen.getByRole("status")).toHaveTextContent("Peak 0.03: no warm-up 1.5108; warm-up 1.4749; warm-up + cosine 1.3672.");
    await userEvent.click(screen.getByRole("radio", { name: "0.003" }));
    expect(screen.getByRole("status")).toHaveTextContent("Peak 0.003: no warm-up 1.4518; warm-up 1.448; warm-up + cosine 1.4919.");
  });
});
