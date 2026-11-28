import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { BUDGETS, FITS, SCALING, fitLoss, fitOptimal, fitParabola, frontierFit, isoflopMinimum } from "../../data/scaling";
import { ComputeLab, FrontierLab, IsoflopLab, OvertrainLab, sci, si } from "./ScalingLabs";

describe("Module 05 scaling labs", () => {
  it("formats numbers", () => {
    expect(sci(3.79e25)).toBe("3.8 × 10²⁵");
    expect(sci(5.76e23, 3)).toBe("5.76 × 10²³");
    expect(sci(9.96e11)).toBe("1 × 10¹²");
    expect(si(8.03e9)).toBe("8.03B");
    expect(si(114899)).toBe("115K");
    expect(si(15e12)).toBe("15T");
  });

  it("the fitted laws: Eq. 4 is the minimum of the loss at a fixed budget", () => {
    for (const { fit } of Object.values(FITS)) {
      const C = 5.76e23;
      const { N, D } = fitOptimal(fit, C);
      expect(6 * N * D).toBeCloseTo(C, -10);
      const at = (n: number) => fitLoss(fit, n, C / (6 * n));
      expect(at(N)).toBeLessThan(at(N * 1.05));
      expect(at(N)).toBeLessThan(at(N / 1.05));
    }
    const h = fitOptimal(FITS.hoffmann.fit, 5.76e23);
    const r = fitOptimal(FITS.replication.fit, 5.76e23);
    expect(h.D / h.N).toBeCloseTo(92.6, 0);
    expect(r.D / r.N).toBeCloseTo(18.4, 0);
  });

  it("the parabola fit recovers a known parabola", () => {
    const xs = [3, 4, 5, 6, 7];
    const [c0, c1, c2] = fitParabola(xs, xs.map((x) => 2 - 0.5 * x + 0.25 * x * x));
    expect(c0).toBeCloseTo(2, 9);
    expect(c1).toBeCloseTo(-0.5, 9);
    expect(c2).toBeCloseTo(0.25, 9);
  });

  it("every budget of the sweep has its minimum inside the sizes it measured", () => {
    for (const C of BUDGETS) {
      const ps = SCALING.runs.filter((r) => r.budget === C).map((r) => r.params);
      const m = isoflopMinimum(C);
      expect(m.coef[2], `budget ${C}`).toBeGreaterThan(0);
      expect(m.N, `budget ${C}`).toBeGreaterThan(Math.min(...ps));
      expect(m.N, `budget ${C}`).toBeLessThan(Math.max(...ps));
    }
    expect(frontierFit().a).toBeGreaterThan(0);
  });

  it("Compute: 6ND for Chinchilla and Llama 3 405B", async () => {
    render(<ComputeLab />);
    expect(screen.getByRole("status")).toHaveTextContent("70B parameters × 1.4T tokens × 6 = 5.9 × 10²³ FLOPs, 20 tokens per parameter.");
    await userEvent.click(screen.getByRole("radio", { name: "Llama 3 405B" }));
    expect(screen.getByRole("status")).toHaveTextContent("405B parameters × 15.6T tokens × 6 = 3.8 × 10²⁵ FLOPs, 39 tokens per parameter.");
    await userEvent.click(screen.getByRole("radio", { name: "Llama 3 8B" }));
    expect(screen.getByRole("status")).toHaveTextContent("8.03B parameters × 15T tokens × 6 = 7.2 × 10²³ FLOPs, 1,868 tokens per parameter.");
  });

  it("Overtrain: Llama 3 8B against the compute-optimal model at its budget", async () => {
    render(<OvertrainLab />);
    expect(screen.getByRole("status")).toHaveTextContent(
      "Besiroglu et al. 2024 re-fit, 7.2 × 10²³ FLOPs: 8.03B parameters on 15T tokens predicts 2.022, 0.054 above the optimum (81.2B on 1.48T), at 0.10× its cost per generated token.",
    );
    await userEvent.click(screen.getByRole("radio", { name: "Hoffmann et al. 2022 (Eq. 10)" }));
    expect(screen.getByRole("status")).toHaveTextContent("Hoffmann et al. 2022 (Eq. 10), 7.2 × 10²³ FLOPs: 8.03B parameters on 15T tokens predicts 1.948, 0.026 above the optimum (35.7B on 3.38T)");
  });

  it("IsoFLOP and frontier labs render the real sweep", () => {
    render(<IsoflopLab />);
    expect(screen.getByRole("status")).toHaveTextContent("FLOPs: best measured model");
    render(<FrontierLab />);
    expect(screen.getAllByRole("status")[1]).toHaveTextContent(`Our sweep: N_opt ∝ C^${frontierFit().a.toFixed(2)}`);
  });
});
