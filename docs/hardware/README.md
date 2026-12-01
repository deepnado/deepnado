# Hardware

The machines deepnado is trained on, with the power, thermal and memory limits that affect how
training jobs must be run. One page per machine.

| Machine | Hostname | Role | Page |
| --- | --- | --- | --- |
| Test rig | `ai` | Development and full training runs (6 Pascal GPUs) | [test-rig.md](test-rig.md) |

The MLflow tracking server and MinIO artifact store run on a separate host, `mnemosyne.local`
(ports 5555 and 9000). They are described from the client side in
[Architecture](../02-architecture.md#deployment-view) and [Operations](../06-operations.md).

When a machine's hardware, driver, power settings or limits change, update its page in the same
change. Add a new page (and a row above) for each new machine.
