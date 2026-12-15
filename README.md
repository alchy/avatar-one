# avatar-one

Sjednocené SDK, fitovací workflow a budoucí nativní GUI pro tvorbu a věrnou animaci 3D avatara z běžných videí.
Spojuje čistá, ověřená jádra ze tří větví:
- **tělo, pohyb a orchestrace (`avatar3`)**: `sdk/core`, `sdk/fit/spacetime.py` (`spacetime/1`), `sdk/workflow`
- **neurální warm-start a modely (`avatar4`)**: `sdk/nn` (`fit-net`, `refine.py`, ONNX, `m2_train --teacher`)
- **3D hlava, obličej, 4K UV textura a C++ GUI (`avatar-head`)**: `sdk/core/head_bank.py`, `sdk/fit/head`, `sdk/fit/texture`, `ui/` (`ithaca-lib`)

## Architektura

Viz [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Rychlý test

```bash
PYTHONPATH=python/src pytest python/tests -v
```
