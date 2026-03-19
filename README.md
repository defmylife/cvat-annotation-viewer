# CVAT Annotation Viewer

A Gradio web app for fetching and exploring annotations from one or more [CVAT](https://www.cvat.ai/) instances. Given a Task ID, it retrieves annotation data via the CVAT REST API and presents it as a filterable table or JSON, with a downloadable CSV/JSON file.

## Features

- Fetch annotations by **Task ID** from any CVAT instance
- Two output modes:
  - **by Image Index** — one row per frame/image with label + type counts and checkbox attributes
  - **by Lesion [shape]** — one row per shape/bounding-box with frame-level tag data merged in
- Download results as **CSV** or **JSON**
- Multi-instance support — configure multiple CVAT URLs; the app auto-pings each on startup and shows availability in the dropdown
- Docker support for easy deployment

## Quick Start

### Local Python

```bash
cp .env.example .env   # fill in credentials
pip install -r requirements.txt
python cvat_data_retrieving_interface.py
```

App runs at `http://localhost:7860`.

### Docker (recommended)

```bash
./run_gradio.sh           # build image if missing, then run
./run_gradio.sh --rebuild  # force rebuild before running
```

The script mounts the current directory into the container at `/app`, so local file changes are reflected without rebuilding.

## Configuration

Copy `.env` and set your credentials:

```env
API_BASE_URL=http://<cvat-host>:<port>
CVAT_API_USERNAME=<username>
CVAT_API_PASSWORD=<password>
```

`API_BASE_URL` is used as the default when `CVAT_URLS` (see below) is empty. It can also be overridden at runtime via the UI dropdown.

### Multiple CVAT Instances

Edit the `CVAT_URLS` list near the top of `cvat_data_retrieving_interface.py`:

```python
CVAT_URLS = [
    "http://perceptra.vronline.cloud:11020",
    "http://falcon.perceptra.tech:8080",
    # add more URLs here
]
```

On startup the app pings each URL (`GET /api/v1/server/about`) and labels them with a connectivity indicator in the dropdown. The first reachable URL is selected by default.

## Usage

1. Open `http://localhost:7860`
2. Select a CVAT instance from the **CVAT Instance** dropdown (or type a custom URL)
3. Enter the **Task ID** (e.g. for "Task #2330 …" enter `2330`)
4. Choose **Return Format** and click **Fetch Annotations**
5. Browse the results in the table or download the file

## Requirements

- Python 3.11+
- See `requirements.txt`: `gradio`, `pandas`, `requests`, `python-dotenv`, `Pillow`

## Logging

Logs are written to `cvat_data_retrieving_interface.log` (UTC timestamps) alongside console output. Startup ping results appear as:

```
[PING] http://perceptra.vronline.cloud:11020 → OK
[PING] http://falcon.perceptra.tech:8080 → UNREACHABLE
```
