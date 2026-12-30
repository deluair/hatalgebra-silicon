# Codebase ledger

## 2026-12-25 | Local verification

The verifier clears inherited PYTHONOPTIMIZE before Python runs. With optimization requested in the parent environment, the child interpreter retained assertions.

The shell syntax check passed. This check covers the verification changes only.

## 2026-12-25 | Native compilation

Clang syntax and arm64 object compilation passed for 3 tracked C files. Scoped unused declarations to the matching preprocessor branches. Default, USE_LOG_EXP and USE_LOG_EXP with Darwin vector math passed -Wall -Wextra -Werror syntax checks. Each optimized object matched its main counterpart byte for byte. No native binaries were run.
