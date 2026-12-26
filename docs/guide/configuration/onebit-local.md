# Local 1bit serving

On Linux x86_64, select the onebit recipe with `onebit_backend` set to `cpu` for a GGUF that should run on the CPU. The server launches `1bit serve`. An embedded 1bit build runs the inference server in that process. Automatic routing also keeps the engine when its backend plan selects CPU. The health endpoint reports the selected CPU device for these routes. NPU packs still require an NPU.

For a deployment using locally validated Loom cards, set these variables in the environment of the Lemonade daemon. Leave the route override unset to keep the engine's built-in routes.

| Variable | Purpose |
| --- | --- |
| `LEMONADE_ONEBIT_BIN` | Path to the 1bit executable |
| `LEMONADE_ONEBIT_ONE_HOP=0` | Optional. Disable direct launch for other eligible GGUF backends |
| `LEMONADE_ONEBIT_LOOM_ROUTES` | Local JSON file replacing the engine route table for auto and HRX GGUF loads |
| `ONEBIT_LOOM_CARDS` | Base directory for relative card paths |
| `ONEBIT_LOOM_SERVE` | Matching Loom runtime executable |

Use the auto device for a SHA-256 matched Radeon card. For local registrations include the exact `user.` alias in the routes file. A Loom plan keeps `1bit serve` in the request path even with one hop enabled. The engine supervises a separate Loom process for these cards. Check the engine log for the selected card, the GPU child process and the inference response. The HTTP health label alone cannot prove placement. The route override is an operator setting. Request-level `onebit_args` cannot select a routes file.

## Offline ownership regression

Run `python3 test/server_onebit_plan_local.py build/lemond` on Linux with Python requests installed. The test starts an isolated daemon and a simulated engine. It checks that CPU and Loom plans stay with the engine while a direct HRX plan still launches its worker. This checks process selection only.

## Offline CPU regression

Use an instruction model that can answer simple arithmetic. Add a compatible projector for vision. The test creates a temporary registry and uses a dedicated loopback daemon. It checks missing-model recovery, discovery, loading, health, the backend executable, responses and full unload.

```sh
python3 test/server_onebit_cpu_local.py build/lemond /path/to/1bit /path/to/model.gguf
python3 test/server_onebit_cpu_local.py build/lemond /path/to/1bit /path/to/model.gguf --device auto
python3 test/server_onebit_cpu_local.py build/lemond /path/to/1bit /path/to/vision.gguf --mmproj /path/to/mmproj.gguf
```

The auto regression expects the engine to select CPU. Use a CPU test host or a CPU-only engine build.
