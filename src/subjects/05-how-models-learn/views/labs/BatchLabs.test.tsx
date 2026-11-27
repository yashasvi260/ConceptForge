import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { BatchSizeLab, EarlyStopLab, GradAccumLab, OverfitLab, earlyStop } from "./BatchLabs";

describe("Module 05 batch labs (real runs)", () => {
  it("early stopping rule", () => {
    expect(earlyStop([3, 2.5, 2.2, 2.3, 2.4, 2.1, 2.6, 2.7], 2)).toEqual({ best: 2, stop: 4 });
    expect(earlyStop([3, 2, 1], 1)).toEqual({ best: 2, stop: 2 });
  });

  it("Batch size: batch 32 ends at 1.4518; batch 8 at 1.3752 on the same data", async () => {
    render(<BatchSizeLab />);
    expect(screen.getByRole("status")).toHaveTextContent("Batch 32: 1,500 steps of 2,048 characters each, validation loss 1.4518");
    await userEvent.click(screen.getByRole("radio", { name: "8 sequences" }));
    expect(screen.getByRole("status")).toHaveTextContent("Batch 8: 6,000 steps of 512 characters each, validation loss 1.3752");
  });

  it("Gradient accumulation: identical runs; the effective-batch arithmetic", () => {
    render(<GradAccumLab />);
    expect(screen.getByText(/Largest difference in any step's loss: 8.88e-16; in any final weight: 3.93e-12/)).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("4 × 8 × 1 = 32 sequences = 65,536 tokens per optimiser step");
    fireEvent.change(screen.getByRole("slider", { name: "Devices" }), { target: { value: "4" } });
    expect(screen.getByRole("status")).toHaveTextContent("4 × 8 × 4 = 128 sequences = 262,144 tokens");
  });

  it("Overfitting: 20,000 characters, best 1.9588 at step 500, ends at 4.7964", async () => {
    render(<OverfitLab />);
    expect(screen.getByRole("status")).toHaveTextContent("20,000 characters: 307.2 epochs; validation was best at step 500 (1.9588) and ends at 4.7964, with training loss 0.235.");
    await userEvent.click(screen.getByRole("radio", { name: "whole training set" }));
    expect(screen.getByRole("status")).toHaveTextContent("whole training set: 9.9 epochs; validation was best at step 3,000 (1.3342)");
  });

  it("Early stopping: patience 3 stops at 800 and keeps 500", () => {
    render(<EarlyStopLab />);
    expect(screen.getByRole("status")).toHaveTextContent("Patience 3: stop at step 800 and keep step 500 (validation 1.9588); training on to step 3,000 would end at 4.7964, after 2,200 more steps.");
  });
});
