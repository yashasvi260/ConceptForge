import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { PlanRunLab, SamplesLab, TRAINING_ARGS, TrainArgsLab, TrainStepLab } from "./RecapLabs";

describe("Module 05 recap labs", () => {
  it("Samples: the tiny GPT's text after 1,500 and 1 steps", async () => {
    render(<SamplesLab />);
    expect(screen.getByRole("status")).toHaveTextContent('After 1,500 steps: 160 characters sampled at temperature 1 after the prompt "It is a truth".');
    expect(screen.getByText(/benied hishboleved/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("radio", { name: "1 step" }));
    expect(screen.getByRole("status")).toHaveTextContent("After 1 step:");
  });

  it("One training step: every stage names its lesson and a real number", async () => {
    render(<TrainStepLab />);
    expect(screen.getByRole("status")).toHaveTextContent("Batch (step 5): The tiny GPT: 32 sequences × 64 characters = 2,048 predictions per step.");
    await userEvent.click(screen.getByRole("button", { name: /Backward/ }));
    expect(screen.getByRole("status")).toHaveTextContent("Backward (step 2): GPT-2 small: forward 238.4 ms, backward 556.3 ms (2.3×), one gradient for each of 124,439,808 parameters.");
    await userEvent.click(screen.getByRole("button", { name: /Memory/ }));
    expect(screen.getByRole("status")).toHaveTextContent("474.7 + 474.7 + 949.4 MB = 16 bytes per parameter");
  });

  it("TrainingArguments: fifteen settings, filterable by step", async () => {
    expect(TRAINING_ARGS).toHaveLength(15);
    render(<TrainArgsLab />);
    expect(screen.getByRole("status")).toHaveTextContent("15 settings from steps 3–6.");
    await userEvent.click(screen.getByRole("radio", { name: "step 6" }));
    expect(screen.getByRole("status")).toHaveTextContent("Step 6: bf16, gradient_checkpointing.");
  });

  it("Plan a run: Llama 3 8B on a billion tokens with 8 sharded GPUs", async () => {
    render(<PlanRunLab />);
    expect(screen.getByRole("status")).toHaveTextContent("Llama 3 8B on 1B tokens with 8 GPUs: 16.1 GB per GPU before activations (fits in 80 GB), 4.8 × 10¹⁹ FLOPs, 4.18 hours.");
    expect(screen.getByText("0.12")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("radio", { name: "no" }));
    expect(screen.getByRole("status")).toHaveTextContent("128.5 GB per GPU before activations (does not fit in 80 GB)");
    fireEvent.change(screen.getByRole("slider", { name: "H100 GPUs (80 GB)" }), { target: { value: "1" } });
    expect(screen.getByRole("status")).toHaveTextContent("with 1 GPU:");
  });
});
