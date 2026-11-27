import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { BatchNoiseLab, DescentLab, LrSweepLab, MomentumLab } from "./DescentLabs";
import { STABLE_LR, stepsToConverge } from "./ravine";

describe("Module 05 descent labs", () => {
  it("the toy ravine is stable below 2/20 = 0.1 only", () => {
    expect(STABLE_LR).toBe(0.1);
    expect(stepsToConverge(0.095, 0)).not.toBeNull();
    expect(stepsToConverge(0.1, 0)).toBeNull();
    expect(stepsToConverge(0.105, 0)).toBeNull();
  });

  it("Toy ravine: η 0.05 reaches 1e-6 in 155 steps; past 0.1 it diverges", () => {
    render(<DescentLab />);
    expect(screen.getByRole("status")).toHaveTextContent("η = 0.050: after 20 steps the loss is 1.03; it reaches 10⁻⁶ in 155 steps.");
    fireEvent.change(screen.getByRole("slider", { name: "Learning rate η" }), { target: { value: "0.105" } });
    expect(screen.getByRole("status")).toHaveTextContent("it diverges, because the steep direction overshoots more on every step.");
  });

  it("Learning-rate sweep (real): lr 1 ends at 1.9218; lr 3 blows up to 231 by step 7", async () => {
    render(<LrSweepLab />);
    expect(screen.getByRole("status")).toHaveTextContent("lr 1: validation loss 1.9218 after 1500 steps.");
    await userEvent.click(screen.getByRole("radio", { name: "3" }));
    expect(screen.getByRole("status")).toHaveTextContent("lr 3: diverged: the loss went from 4.6574 to 231.2983 by step 7.");
  });

  it("Mini-batch noise (real): 16 sequences give cosine 0.94 at the start, much less after 500 steps", async () => {
    render(<BatchNoiseLab />);
    expect(screen.getByRole("status")).toHaveTextContent("at initialisation, batch 16: cosine 0.940 with the 2,048-sequence gradient; the error is 37% of its length.");
    await userEvent.click(screen.getByRole("radio", { name: "after 500 Adam steps" }));
    expect(screen.getByRole("status")).toHaveTextContent("after 500 Adam steps, batch 16: cosine 0.436");
  });

  it("Momentum: 394 plain steps vs 131 with momentum at η 0.02; the real runs are drawn", () => {
    render(<MomentumLab />);
    expect(screen.getByRole("status")).toHaveTextContent("plain descent reaches 10⁻⁶ in 394 steps, momentum 0.9 in 131.");
    expect(screen.getByText(/lr 0.3 \+ momentum 0.9/)).toBeInTheDocument();
    expect(screen.getByText(/Momentum at lr 0.3 reaches 1.5263, better than any plain-SGD run \(best 1.9218\)/)).toBeInTheDocument();
  });
});
