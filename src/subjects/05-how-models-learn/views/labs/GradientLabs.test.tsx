import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { BackpropNetLab, ChainLab, PMinusYLab, SlopeLab, gradCheck, lossAt, slopeAt } from "./GradientLabs";

describe("Module 05 gradient labs", () => {
  it("the slope of the loss in one logit is p − 1, and finite differences agree as h shrinks", () => {
    expect(lossAt(0)).toBeCloseTo(-Math.log(0.136942), 10);
    expect(slopeAt(0)).toBeCloseTo(0.136942 - 1, 10);
    const fd = (h: number) => (lossAt(h) - lossAt(-h)) / (2 * h);
    expect(Math.abs(fd(1e-3) - slopeAt(0))).toBeLessThan(1e-6);
  });

  it("Slope: exact −0.8631; h = 1 is off, h = 0.001 agrees", async () => {
    render(<SlopeLab />);
    expect(screen.getByRole("status")).toHaveTextContent("At +0.0: loss 1.988, slope -0.8631 exactly, -0.8629 by finite difference with h = 0.1.");
    await userEvent.click(screen.getByRole("radio", { name: "1" }));
    expect(screen.getByRole("status")).toHaveTextContent("-0.8491 by finite difference with h = 1.");
    await userEvent.click(screen.getByRole("radio", { name: "0.001" }));
    expect(screen.getByRole("status")).toHaveTextContent("-0.8631 by finite difference with h = 0.001.");
  });

  it("Chain rule: 0.5232 × 0.4200 × 1.5 = 0.3296; tanh saturates at w = 2", () => {
    render(<ChainLab />);
    expect(screen.getByRole("status")).toHaveTextContent("∂L/∂w = 0.5232 × 0.4200 × 1.5 = 0.3296 (finite difference: 0.3296).");
    fireEvent.change(screen.getByRole("slider", { name: "Weight w" }), { target: { value: "2" } });
    expect(screen.getByRole("status")).toHaveTextContent("∂L/∂w = 0.9853 × 0.0147 × 1.5 = 0.0217");
  });

  it("p − y: GPT-2's real autograd value at ' fortune'", () => {
    render(<PMinusYLab />);
    expect(screen.getByRole("status")).toHaveTextContent('" fortune": p = 0.1369, autograd -0.863058 = p − 1. Largest gap between autograd and p − y over all 50,257 logits: 1.73e-18.');
  });

  it("Backprop: the gradient check passes, and catches a forgotten tanh slope", async () => {
    expect(gradCheck(false)).toBeLessThan(1e-9);
    expect(gradCheck(true)).toBeGreaterThan(1e-3);
    render(<BackpropNetLab />);
    expect(screen.getByRole("status")).toHaveTextContent("backprop is right.");
    await userEvent.click(screen.getByRole("switch", { name: "Forget tanh's slope in the backward pass" }));
    expect(screen.getByRole("status")).toHaveTextContent("the backward pass has a bug.");
    expect(screen.getByText(/2.3× forward/)).toBeInTheDocument();
  });
});
