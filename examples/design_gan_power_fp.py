#!/usr/bin/env python3
"""Example: Closed-loop GaN power HEMT field-plate optimization using DesignAgent.

Maximizes off-state breakdown voltage (BV) subject to an on-resistance constraint
(Ron <= 10 Ohm*mm) over gate field-plate length L_GFP, passivation thickness t_pass,
and gate-drain drift length L_gd.
"""

from simtcad.ai.design_agent import DesignAgent, DesignGoal


def main() -> None:
    agent = DesignAgent(provider="offline")
    goal = DesignGoal.from_natural_language(
        "Design a GaN field-plate HEMT with breakdown voltage 550 V and Ron <= 10 Ohm*mm",
        max_evals=6,
    )
    report = agent.design(goal)
    print(f"Target BV : {goal.target_value:.1f} V")
    print(f"Best BV   : {report.best_achieved:.1f} V (verified={report.verified_by_physics_solver})")
    print(f"Best params: {report.best_params}")
    print("\nGenerated TOML deck:")
    print(report.toml_deck)


if __name__ == "__main__":
    main()
