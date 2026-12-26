# Research Methodology & Reproducibility Standards

OpenDriveLab is developed as a master's-admission and research-paper engineering platform. Every experiment and benchmark must adhere to strict scientific integrity standards.

## Reproducibility Requirements
Every experiment record (`ExperimentResult`) must capture:
1. **Configuration**: Full serialized environment and experiment YAML config.
2. **Random Seed**: Explicit integer seed propagated to simulator and agent RNGs.
3. **Software State**: Python version, `opendrivelab` version, and key dependency versions.
4. **Code Provenance**: Git commit SHA (`git rev-parse --short HEAD`) when available.
5. **Runtime Metadata**: UTC ISO-8601 timestamp and actual compute device (`cpu` or `cuda`).

## Reporting Integrity
- Clearly distinguish between **implemented**, **tested**, **partially tested**, **blocked**, and **not started** capabilities.
- Never fabricate metrics, training curves, or simulator compatibility claims.
- Only report simulator results after executing a real run in that simulator backend.
