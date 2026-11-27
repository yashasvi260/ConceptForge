import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { CeCurveLab, LossBaselinesLab, PerCharLab, ShiftTargetsLab } from "./ObjectiveLabs";

describe("Module 05 objective labs (real GPT-2 small)", () => {
  it("Inputs and targets: position 16 predicts ' fortune'; ' truth' was the big surprise", () => {
    render(<ShiftTargetsLab />);
    expect(screen.getByRole("status")).toHaveTextContent('Example 16: from the 16 blue tokens, predict " fortune". GPT-2 gave it 13.7% (rank 1), loss 1.988.');
    fireEvent.change(screen.getByRole("slider", { name: "Position" }), { target: { value: "2" } });
    expect(screen.getByRole("status")).toHaveTextContent('predict " truth". GPT-2 gave it 0.05% (rank 298), loss 7.526.');
    expect(screen.getByText(/26 tokens give 25 examples/)).toBeInTheDocument();
  });

  it("−ln p: p = 0.1 costs 2.303 nats; p = 0.01 costs 4.605", () => {
    render(<CeCurveLab />);
    expect(screen.getByRole("status")).toHaveTextContent("p = 0.100 → loss 2.303 nats (3.322 bits).");
    fireEvent.change(screen.getByRole("slider", { name: "p(right token)" }), { target: { value: "-2" } });
    expect(screen.getByRole("status")).toHaveTextContent("p = 0.0100 → loss 4.605 nats (6.644 bits).");
  });

  it("Baselines: trained 3.049 (ppl 21.1); shuffled GPT-2 is worse than word counts", async () => {
    render(<LossBaselinesLab />);
    expect(screen.getByRole("status")).toHaveTextContent("Trained GPT-2: 3.049 nats per token, perplexity 21.1.");
    await userEvent.click(screen.getByRole("button", { name: /GPT-2, shuffled text/ }));
    expect(screen.getByRole("status")).toHaveTextContent("GPT-2, shuffled text: 7.412 nats per token, perplexity 1,656.");
    await userEvent.click(screen.getByRole("button", { name: /Uniform guess/ }));
    expect(screen.getByRole("status")).toHaveTextContent("Uniform guess: 10.825 nats per token, perplexity 50,257.");
  });

  it("Per character: GPT-2 1.179 bits per character; word counts 2.440", async () => {
    render(<PerCharLab />);
    expect(screen.getByRole("status")).toHaveTextContent("1,023 predictions × 3.049 nats = 3118.8 nats over 3,815 characters: 1.179 bits per character.");
    await userEvent.click(screen.getByRole("radio", { name: "word counts" }));
    expect(screen.getByRole("status")).toHaveTextContent("2.440 bits per character");
    await userEvent.click(screen.getByRole("radio", { name: "first sentence" }));
    expect(screen.getByRole("status")).toHaveTextContent("Word counts were only measured on the full page.");
  });
});
