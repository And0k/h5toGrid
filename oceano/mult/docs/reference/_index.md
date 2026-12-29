# Reference

Stable internal contracts of the workbench.

- [Adding a control (and its captions)](adding_a_control.md) — step-by-step: keys in both languages, `Loc` not a language string, the sweep test that covers it
- [Fixed decisions](decisions.md) — the cross-cutting choices and their rationale, plus the build-order status. Link to a heading here rather than quoting a number.
- [Requirements and their tools](tooling.md) — library per requirement and how far it is verified
- [Visualization inventory](visualization.md) — what stays Veusz-based, what is added, what is still TODO
- [Module map](module_map.md) — module → the `tcm` entry point it calls

Contracts that belong to `tcm` (run YAML shape, `time_ranges` semantics, the one-shot
`coefficients.corrections` rule, the `cfg_from_args` phase stop) are documented in the
`tcm` documentation and are not restated here:
[`../../../tcm/docs/reference/`](../../../tcm/docs/reference/).
