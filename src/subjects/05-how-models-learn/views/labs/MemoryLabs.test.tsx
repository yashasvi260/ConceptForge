import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { MEMORY } from "../../data/memory";
import { ActivationsLab, BytesPerParamLab, Gpt2MemoryLab, PrecisionLab, bytesPerParam, toBf16, toFp16 } from "./MemoryLabs";

describe("Module 05 memory labs", () => {
  it("16 bytes per parameter matches GPT-2's measured tensors", () => {
    expect(bytesPerParam("fp32")).toBe(16);
    expect(bytesPerParam("mixed")).toBe(16);
    const s = MEMORY.static;
    expect(((s.weights_mb + s.grads_mb + s.adam_mb) * 1024 ** 2) / s.params).toBeCloseTo(16, 2);
  });

  it("bf16 and fp16 rounding", () => {
    expect(toBf16(1 + 1 / 256)).toBe(1);
    expect(toBf16(Math.PI)).toBe(3.140625);
    expect(toBf16(70000)).toBe(70144);
    expect(toFp16(1 + 1 / 256)).toBe(1 + 1 / 256);
    expect(toFp16(65504)).toBe(65504);
    expect(toFp16(70000)).toBe(Infinity);
    expect(toFp16(2e-8)).toBe(0);
  });

  it("Bytes per parameter: Llama 3 8B needs 128 GB to train, 16.1 GB to run", async () => {
    render(<BytesPerParamLab />);
    expect(screen.getByRole("status")).toHaveTextContent("Llama 3 8B, mixed precision + Adam: 8,030,261,248 × 16 bytes = 128 GB, 8.0× more than a 16 GB GPU.");
    await userEvent.click(screen.getByRole("radio", { name: "inference, 16-bit" }));
    expect(screen.getByRole("status")).toHaveTextContent("8,030,261,248 × 2 bytes = 16.1 GB, 1.0× more than a 16 GB GPU.");
  });

  it("GPT-2 memory: activations are 29% at 512 tokens; checkpointing shrinks them", async () => {
    render(<Gpt2MemoryLab />);
    expect(screen.getByRole("status")).toHaveTextContent("512 tokens: 2,684 MB in all, of which activations 785 MB (29%).");
    fireEvent.change(screen.getByRole("slider", { name: "Sequence length" }), { target: { value: "3" } });
    await userEvent.click(screen.getByRole("switch", { name: "Gradient checkpointing" }));
    expect(screen.getByRole("status")).toHaveTextContent("1,024 tokens, checkpointing: 2,141 MB in all, of which activations 242 MB (11%).");
  });

  it("Activations: 7.7× less with checkpointing at 1,024 tokens", () => {
    render(<ActivationsLab />);
    expect(screen.getByRole("status")).toHaveTextContent("At 1,024 tokens: eager 1858.5 MB, SDPA 1283.1 MB, bf16 autocast 1641 MB (+235.6 MB of 16-bit weight copies), checkpointing 242.3 MB, 7.7× less.");
  });

  it("Precision: bf16 loses 1/256, fp16 overflows at 70,000", async () => {
    render(<PrecisionLab />);
    expect(screen.getByRole("status")).toHaveTextContent("bf16 1.0000000");
    await userEvent.click(screen.getByRole("radio", { name: "70,000" }));
    expect(screen.getByRole("status")).toHaveTextContent("70,000: fp32 70000.000, bf16 70144.000, fp16 inf.");
  });
});
