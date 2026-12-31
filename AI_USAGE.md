# Use of generative AI

This file discloses how generative AI tools were used in the development of SimTCAD.

## Summary

Large parts of the SimTCAD code, tests and documentation were generated with AI coding agents working under the direction of the author, Jongpil Jeong. The author made the architecture and design decisions (scope, module structure, choice of physical models and numerical methods, validation strategy) and reviews and validates the results.

## Tools

| Item | Value |
|---|---|
| AI tools / models used | TBD by author |
| Tool versions | TBD by author |
| Period of use | TBD by author |

## Where AI was used

- **Code**: substantial portions of the solver, physics models, deck parsers, command-line interface, reports, web UI and native (Rust/C) bindings.
- **Tests**: substantial portions of the automated test suite.
- **Documentation**: substantial portions of the documentation, including this file's surrounding project documents.
- **Literature review**: AI tools helped locate published model references.

## Human review and validation

- The author directed the work, decided what to implement and how, and reviewed the generated code and documentation.
- Physical models are implemented from their original publications, which are cited in the documentation.
- Validation is performed against published literature data and analytic results, for example the DEVSIM reference results reported in the README and published mobility and charge-control data.
- The automated test suite is run before changes are accepted.

## Responsibility

The author takes responsibility for the correctness, licensing and originality of the released code and documentation.
