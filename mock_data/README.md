# Multi-file dump fixtures

## `dump_demo/`

Machining / battery mix. Use **Sample: machining/battery** in the UI, or the `curl` recipes in [`TEST.md`](../TEST.md).

## `full_dump_demo/`

CNC coordinator mix: `spindle_telemetry.csv`, `cnc_console.log`, `materials_and_process.md`, `setup_fixture.svg`, `fixture_stub.stl`. Use **Sample: CNC full dump** in the UI, or [`TEST.md`](../TEST.md) section 5.

Both folders are copied into the Docker image (`COPY mock_data`).
