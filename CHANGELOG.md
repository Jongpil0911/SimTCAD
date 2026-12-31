# Changelog

All notable changes to SimTCAD are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses semantic versioning.

## [Unreleased]

### Added

- First public release of SimTCAD (alpha).
- 2D finite-volume Poisson and drift-diffusion solver with Scharfetter-Gummel discretisation and damped Newton iteration; 3D solver for planar structures.
- Boltzmann and Fermi-Dirac carrier statistics.
- Doping- and field-dependent mobility models, band-gap narrowing, SRH and Auger recombination.
- Band-to-band and Fowler-Nordheim tunnelling, impact ionisation and breakdown analysis.
- Transient and small-signal AC analysis.
- AlGaN/GaN HEMT models: heterojunction transport, polarisation charge, incomplete ionisation of Mg, traps.
- 1D/2D process simulation (oxidation, implantation, annealing, deposition, etching).
- Native command decks (`.otd`, `.ots`, `.otp`), TOML sweeps, and readers for existing commercial TCAD deck and project formats.
- Deck triage: classifies decks written for existing TCAD deck formats by whether SimTCAD can run them.
- Optional Rust kernel with a C ABI, optional GPU linear-solver backends, FastAPI web workbench, MCP server and AI-assisted design agent.

### Notes

- The project was formerly developed privately under the name OpenTCAD. It was renamed to SimTCAD before the public release.
