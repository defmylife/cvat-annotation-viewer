# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the App

**Directly (local Python):**
```bash
pip install -r requirements.txt
python cvat_data_retrieving_interface.py
```
App runs at `http://localhost:7860`.

**Via Docker (recommended for deployment):**
```bash
./run_gradio.sh           # Build image if missing, then run
./run_gradio.sh --rebuild  # Force rebuild before running
```
The script mounts the current directory into the container at `/app`, so local file changes are reflected without rebuilding.

## Environment Configuration

Copy `.env` and set credentials before running:
```
API_BASE_URL=http://<cvat-host>:<port>
CVAT_API_USERNAME=<username>
CVAT_API_PASSWORD=<password>
```
`API_BASE_URL` can also be overridden at runtime via the Gradio UI.

## Architecture

The entire application is a single file: `cvat_data_retrieving_interface.py`.

**Data flow:**
1. **API layer** — `fetch_task_detail`, `fetch_task_annotations`, `fetch_task_metadata` each try the CVAT v1 API (`/api/v1/tasks/...`) first, falling back to the legacy endpoint (`/api/tasks/...`) on 404. All use HTTP Basic Auth from the `.env`.
2. **Mapping layer** — `build_frame_to_job_map` handles two different CVAT API shapes: v2+ uses a paginated jobs endpoint, v1 embeds segments directly in task detail. `build_label_maps` similarly handles both API versions.
3. **Summarization layer** — Two output modes:
   - `summarize_detailed_annotations` → one row per frame/image, columns are label+type counts and checkbox attributes
   - `summarize_lesion_based_annotations` → one row per shape/bounding-box, with frame-level tag data merged in
4. **Output** — Results are saved as a temp CSV or JSON file and displayed in the Gradio UI.

**Key constants:**
- `FORMAT_BY_IMAGE` / `FORMAT_BY_LESION` — controls which summarization function runs
- `OUTPUT_CSV` / `OUTPUT_JSON` — controls the download file format

**Logging:** Writes to `<script_name>.log` (UTC timestamps) alongside console output.
