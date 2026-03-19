from random import choices
import gradio as gr
import pandas as pd
import tempfile
import re
import logging
from pprint import pprint
from collections import defaultdict
import requests
from requests.auth import HTTPBasicAuth
from dotenv import load_dotenv
import os, sys
import time
from datetime import datetime
import base64
import io
from PIL import Image, ImageDraw, ImageChops

# --- Load environment variables ---
load_dotenv()
APP_VERSION = "0.3.beta"

# --- Constants & Configuration ---
DEFAULT_API_BASE_URL = os.getenv("API_BASE_URL", "http://perceptra.vronline.cloud:11020")
AUTH = HTTPBasicAuth(os.getenv("CVAT_API_USERNAME"), os.getenv("CVAT_API_PASSWORD"))

CVAT_URLS = [
    "http://perceptra.vronline.cloud:11020",
    "http://falcon.perceptra.tech:8080",
    # add more URLs here
]


def ping_cvat_url(url: str, timeout: int = 5) -> bool:
    """Try GET /api/v1/server/about to check if CVAT is reachable."""
    try:
        r = requests.get(f"{url.rstrip('/')}/api/v1/server/about", auth=AUTH, timeout=timeout)
        return r.status_code < 500
    except Exception:
        return False

# Return format options
FORMAT_BY_IMAGE = "by Image Index"
FORMAT_BY_LESION = "by Lesion [shape]"
FORMAT_SUFFIX_IMAGE = "by_image"
FORMAT_SUFFIX_LESION = "by_lesion"

# Output format options
OUTPUT_CSV = "DataFrame (CSV)"
OUTPUT_JSON = "JSON (API/n8n)"

# --- Get current script name without extension ---
script_name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
log_file_path = f"{script_name}.log"

# --- Configure logging ---
logging.Formatter.converter = time.gmtime  # Force UTC
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file_path, mode='a'),
        logging.StreamHandler()  # Optional: also print to console
    ]
)

# --- API Utilities ---
def fetch_json_from_api(api_base_url: str, endpoint: str = '', silent_404: bool = False):
    """Fetch JSON from an API endpoint with authentication.

    Args:
        api_base_url: Base URL for the API
        endpoint: API endpoint path
        silent_404: If True, don't log 404 errors (useful for fallback attempts)

    Returns:
        tuple: (data, status_code) where data is the JSON response or None
    """
    url = f"{api_base_url}{endpoint}"
    try:
        response = requests.get(url, auth=AUTH)
        response.raise_for_status()
        return response.json(), response.status_code
    except requests.exceptions.HTTPError as e:
        if response.status_code == 404 and silent_404:
            return None, 404
        logging.error(f"[HTTP Error] {e} - URL: {url}")
        return None, response.status_code if 'response' in locals() else None
    except requests.exceptions.RequestException as e:
        logging.error(f"[Request Error] {e} - URL: {url}")
        return None, None
    except ValueError:
        logging.error(f"[JSON Error] Invalid JSON response from {url}")
        return None, None


def fetch_task_detail(api_base_url: str, task_id: str):
    """Fetch task details with automatic fallback to non-v1 API."""
    # Try CVAT v1 endpoint first
    data, status = fetch_json_from_api(api_base_url, f"/api/v1/tasks/{task_id}", silent_404=True)
    if data is not None:
        return data

    # Fallback to older API version if v1 returns 404
    if status == 404:
        logging.info(f"v1 API not found, trying legacy endpoint for task {task_id}")
        data, _ = fetch_json_from_api(api_base_url, f"/api/tasks/{task_id}")
        return data

    return None


def fetch_task_annotations(api_base_url: str, task_id: str):
    """Fetch task annotations with automatic fallback to non-v1 API."""
    # Try CVAT v1 endpoint first
    data, status = fetch_json_from_api(api_base_url, f"/api/v1/tasks/{task_id}/annotations?action=download", silent_404=True)
    if data is not None:
        return data

    # Fallback to older API version if v1 returns 404
    if status == 404:
        logging.info(f"v1 API not found, trying legacy endpoint for task {task_id} annotations")
        data, _ = fetch_json_from_api(api_base_url, f"/api/tasks/{task_id}/annotations")
        return data

    return None


def fetch_task_metadata(api_base_url: str, task_id: str):
    """Fetch task metadata with automatic fallback to non-v1 API."""

    # Try CVAT v1 endpoint first
    data, status = fetch_json_from_api(api_base_url, f"/api/v1/tasks/{task_id}/data/meta", silent_404=True)
    if data is not None:
        return data

    # Fallback to older API version if v1 returns 404
    if status == 404:
        logging.info(f"v1 API not found, trying legacy endpoint for task {task_id} metadata")
        data, _ = fetch_json_from_api(api_base_url, f"/api/tasks/{task_id}/data/meta")
        return data

    return None

# --- CVAT Utilities ---
def build_frame_to_job_map(task_detail):
    """
    Creates a dictionary mapping each frame ID to its corresponding job ID.

    Args:
        task_detail (dict): A dictionary containing task details with frame ranges.

    Returns:
        dict: A mapping of frame_id (int) -> job_id (int)
    """
    frame_to_job = {}
    job_to_jobState = {}

    # CVAT v2+ API: They have different endpoint for jobs
    if 'segments' not in task_detail.keys() and 'jobs' in task_detail.keys():
        ## example of task_detail['jobs']: {'count': 2, 'completed': 0, 'validation': 0, 'url': 'http://perceptra.vronline.cloud:12020/api/jobs?task_id=8'}
        jobs = []
        data, res = fetch_json_from_api(task_detail['jobs']['url'])
        jobs.extend(data['results'])
        next_page = data['next']
        # CVAT v2+ API: They send jobs by batch
        while next_page is not None:
            # print(f'next_page: {next_page}')
            data, res = fetch_json_from_api(next_page)
            jobs.extend(data['results'])
            next_page = data['next']

        use_v1_api = False
    # CVAT v1 API: They use a different format for jobs
    else:
        jobs = task_detail['segments']
        use_v1_api = True

    for job_entry in jobs:
        ## Example of `job_entry` (CVAT v2+ API):
        #     {'assignee': None,
        #     'assignee_updated_date': None,
        #     'bug_tracker': '',
        #     'consensus_replicas': 0,
        #     'created_date': '2025-11-13T17:07:08.621657Z',
        #     'data_chunk_size': 2,
        #     'data_compressed_chunk_type': 'imageset',
        #     'data_original_chunk_type': 'imageset',
        #     'dimension': '2d',
        #     'frame_count': 5,
        #     'guide_id': None,
        #     'id': 18,
        #     'issues': {'count': 0,
        #                 'url': 'http://falcon.perceptra.tech:8080/api/issues?job_id=18'},
        #     'labels': {'url': 'http://falcon.perceptra.tech:8080/api/labels?job_id=18'},
        #     'mode': 'annotation',
        #     'organization': None,
        #     'parent_job_id': None,
        #     'project_id': 2,
        #     'source_storage': {'cloud_storage_id': None, 'id': 7, 'location': 'local'},
        #     'stage': 'annotation',
        #     'start_frame': 0,
        #     'state': 'completed',
        #     'status': 'annotation',
        #     'stop_frame': 4,
        #     'target_storage': {'cloud_storage_id': None, 'id': 8, 'location': 'local'},
        #     'task_id': 18,
        #     'type': 'annotation',
        #     'updated_date': '2025-11-27T09:35:58.442127Z',
        #     'url': 'http://falcon.perceptra.tech:8080/api/jobs/18'}

        job_id = job_entry.get('jobs', [{}])[0].get('id') if use_v1_api else job_entry['id']
        if job_id is not None:
            start = job_entry['start_frame']
            stop = job_entry['stop_frame']
            for frame_id in range(start, stop + 1):
                frame_to_job[frame_id] = job_id

            if not use_v1_api:
                job_to_jobState[job_id] = job_entry['state']

    return jobs, frame_to_job, job_to_jobState


def build_label_maps(labels):
    """Build label and attribute lookup maps."""

    # CVAT v2+ API: They use a different format for labels
    if isinstance(labels, dict) and labels.keys() == {'url'}:
        ## example of labels: {'url': 'http://perceptra.vronline.cloud:12020/api/labels?task_id=8'}
        data, res = fetch_json_from_api(labels['url'])
        labels = data['results']

    label_map = {label["id"]: label for label in labels}
    attr_map = {
        attr["id"]: attr
        for label in labels
        for attr in label.get("attributes", [])
    }
    return label_map, attr_map


def render_shape_mask(shape_type: str, points: list, width: int, height: int):
    """Render one CVAT shape as a full-canvas binary mask.
    Returns base64-encoded PNG string, or None on failure.
    """
    try:
        img = Image.new("L", (width, height), 0)
        _draw_shape(ImageDraw.Draw(img), shape_type, points)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception as exc:
        logging.warning(f"[render_shape_mask] Failed '{shape_type}': {exc}")
        return None


def _draw_shape(draw, shape_type: str, points: list):
    """Draw a CVAT shape onto a Pillow ImageDraw object (fill=255)."""
    if shape_type == "rectangle":
        draw.rectangle([points[0], points[1], points[2], points[3]], fill=255)
    elif shape_type == "polygon":
        coords = [(points[i], points[i+1]) for i in range(0, len(points)-1, 2)]
        draw.polygon(coords, fill=255)
    elif shape_type == "ellipse":
        draw.ellipse([points[0], points[1], points[2], points[3]], fill=255)
    else:
        # Unknown type: try polygon fallback, warn if it fails
        logging.warning(f"[_draw_shape] Unsupported type '{shape_type}', trying polygon fallback.")
        try:
            coords = [(points[i], points[i+1]) for i in range(0, len(points)-1, 2)]
            draw.polygon(coords, fill=255)
        except Exception as e:
            logging.warning(f"[_draw_shape] Polygon fallback failed for '{shape_type}': {e}")


# --- Data Processing ---
def _process_entity(frame_summary, entity, entity_type, job_map, frame_map, label_map, attr_map):
    frame = entity["frame"]
    label_id = entity["label_id"]
    label_name = f"{label_map[label_id]['name']}[{entity_type}]" if label_map else label_id
    frame_summary[frame][label_name] += 1

    mapping = {'true': 1, 'false': 0}

    for attr in entity.get("attributes", []):
        if attr_map:
            attr_info = attr_map.get(attr["spec_id"])

            if not attr_info:
                continue

            key = f"{label_name}/{attr_info['name']}"
            value = attr.get("value")

            if attr_info["input_type"] == "checkbox":
                frame_summary[frame][key] += mapping.get(value)

            elif attr_info["input_type"] in {"text", "number", "radio", "select"}:
                # Initialize or append value as string
                existing = frame_summary[frame].get(key, "")
                if existing:
                    frame_summary[frame][key] = f"{existing} / {value}"
                else:
                    frame_summary[frame][key] = str(value)

            else:
                logging.warning(f"Unsupported attribute type: '{attr_info['input_type']}' for {key} ({value=})")


def summarize_detailed_annotations(api_base_url, data, task_id=None, job_map=None, label_map=None, attr_map=None, frame_map=None, dimensions_map=None):
    """Detailed frame-level annotation summary by label and checkbox attributes."""
    # Initialize frame_summary keys by frame_map keys if frame_map is provided, else as empty
    if frame_map is not None:
        frame_summary = defaultdict(lambda: defaultdict(int), {frame: defaultdict(int) for frame in frame_map.keys()})
    else:
        frame_summary = defaultdict(lambda: defaultdict(int))

    for tag in data.get("tags", []):
        _process_entity(frame_summary, tag, "tag", job_map, frame_map, label_map, attr_map)
    for shape in data.get("shapes", []):
        _process_entity(frame_summary, shape, "shape", job_map, frame_map, label_map, attr_map)

    all_frames = sorted(frame_summary.keys())
    all_keys = sorted({k for frame_data in frame_summary.values() for k in frame_data})

    # print('job_map: ')
    # pprint(job_map)

    df = pd.DataFrame([
        {
            **({"Image Index": frame_map[frame]} if frame_map is not None else {}),

            **{key: frame_summary[frame].get(key, 0) for key in all_keys},

            **({"Task ID": int(task_id)} if task_id is not None else {}),
            **({"Job ID": job_map[frame]} if job_map is not None else {}),

            "Frame ID": frame,

            **({"CVAT Link": f"{api_base_url}/tasks/{task_id}/jobs/{job_map[frame]}?frame={frame}"} \
               if (task_id is not None) and (job_map is not None) and (api_base_url is not None) else {}),
        }
        for frame in all_frames
    ])

    # Build per-(frame, label) shape lists for merged mask generation
    frame_label_shapes = defaultdict(lambda: defaultdict(list))
    if dimensions_map is not None:
        for shape in data.get("shapes", []):
            base_label = label_map[shape["label_id"]]['name'] if label_map else str(shape["label_id"])
            frame_label_shapes[shape["frame"]][base_label].append(shape)

    logging.info(f"[mask-image] dimensions_map entries: {len(dimensions_map) if dimensions_map else 0}, "
                 f"frame_label_shapes populated: {bool(frame_label_shapes)}, "
                 f"shape count: {sum(len(shapes) for fd in frame_label_shapes.values() for shapes in fd.values())}")

    if dimensions_map is not None and frame_label_shapes:
        all_labels = sorted({lbl for fd in frame_label_shapes.values() for lbl in fd})
        logging.info(f"[mask-image] Generating masks for labels: {all_labels}")
        for base_label in all_labels:
            col_values = []
            for frame in all_frames:
                dims = dimensions_map.get(frame)
                if not dims or dims[0] is None or dims[1] is None:
                    logging.warning(f"Missing dims for frame {frame}; mask col '{base_label}_mask' = None.")
                    col_values.append(None)
                    continue
                w, h = int(dims[0]), int(dims[1])
                shapes_for_label = frame_label_shapes[frame].get(base_label, [])
                if not shapes_for_label:
                    col_values.append(None)
                    continue
                # Draw all shapes of this label onto one merged canvas
                merged = Image.new("L", (w, h), 0)
                draw = ImageDraw.Draw(merged)
                for s in shapes_for_label:
                    if s.get("points"):
                        try:
                            _draw_shape(draw, s.get("type", ""), s["points"])
                        except Exception as e:
                            logging.warning(f"Skipping shape in merged mask: {e}")
                buf = io.BytesIO()
                merged.save(buf, format="PNG")
                col_values.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
            df[f"{base_label}_mask"] = col_values
            non_null = sum(1 for v in col_values if v is not None)
            logging.info(f"[mask-image] '{base_label}_mask' done — {non_null}/{len(col_values)} non-null")

        # Reorder: mask cols go before metadata cols
        meta_cols = [c for c in ["Task ID", "Job ID", "Frame ID", "CVAT Link"] if c in df.columns]
        mask_cols = sorted(c for c in df.columns if c.endswith("_mask"))
        other_cols = [c for c in df.columns if c not in meta_cols and c not in mask_cols]
        df = df[other_cols + mask_cols + meta_cols]

    return df


def summarize_lesion_based_annotations(api_base_url, data, task_id=None, job_map=None, label_map=None, attr_map=None, frame_map=None, dimensions_map=None):
    """Lesion-level (shape-based) annotation summary where each row is one lesion/shape.

    Now includes frame-level tag data merged into each lesion row.
    """
    lesion_rows = []
    mapping = {'true': 1, 'false': 0}

    # --- Step 1: Extract and store frame-level tag data ---
    # Initialize frame_tags keys by frame_map keys if frame_map is provided, else as empty
    if frame_map is not None:
        frame_tags = defaultdict(lambda: defaultdict(int), {frame: defaultdict(int) for frame in frame_map.keys()})
    else:
        frame_tags = defaultdict(lambda: defaultdict(int))

    for tag in data.get("tags", []):
        _process_entity(frame_tags, tag, "tag", job_map, frame_map, label_map, attr_map)

    # --- Step 2: Process shapes (lesions) as before ---
    # Process only shapes (lesions), not tags
    for shape in data.get("shapes", []):
        ## Example of shape:
        # {'attributes': [{'spec_id': 5979, 'value': 'false'},
        #                 {'spec_id': 5975, 'value': 'Minimal Signs'},
        #                 {'spec_id': 5976, 'value': 'false'},
        #                 {'spec_id': 5977, 'value': '0'},
        #                 {'spec_id': 5978, 'value': '0'},
        #                 {'spec_id': 5980, 'value': 'false'},
        #                 {'spec_id': 5981, 'value': 'false'},
        #                 {'spec_id': 5982, 'value': 'true'},
        #                 {'spec_id': 5991, 'value': 'false'}],
        #  'frame': 0,
        #  'group': 0,
        #  'id': 458561,
        #  'label_id': 4005,
        #  'occluded': False,
        #  'points': [7568.80078125,
        #             2658.2999999999993,
        #             7680.3031188964815,
        #             2761.8656311035156],
        #  'source': 'manual',
        #  'type': 'rectangle',
        #  'z_order': 0}

        frame = shape["frame"]
        label_id = shape["label_id"]
        label_name = label_map[label_id]['name'] if label_map else label_id

        # Extract bounding box coordinates from points
        # For rectangle: [x1, y1, x2, y2]
        points = shape.get("points", [])
        x1, y1, x2, y2 = None, None, None, None
        if len(points) >= 4:
            x1, y1, x2, y2 = points[0], points[1], points[2], points[3]

        # Base row data
        row = {
            **({"Image Index": frame_map[frame]} if frame_map is not None else {}),
            **({"Task ID": int(task_id)} if task_id is not None else {}),
            **({"Job ID": job_map[frame]} if job_map is not None else {}),
            "Frame ID": frame,
            "Label": label_name,
            "X1": x1,
            "Y1": y1,
            "X2": x2,
            "Y2": y2,
            **({"CVAT Link": f"{api_base_url}/tasks/{task_id}/jobs/{job_map[frame]}?frame={frame}"} \
               if (task_id is not None) and (job_map is not None) and (api_base_url is not None) else {}),
        }

        # Add attributes for this specific shape
        for attr in shape.get("attributes", []):
            if attr_map:
                attr_info = attr_map.get(attr["spec_id"])

                if not attr_info:
                    continue

                attr_name = attr_info['name']
                value = attr.get("value")

                if attr_info["input_type"] == "checkbox":
                    row[attr_name] = mapping.get(value)
                elif attr_info["input_type"] in {"text", "number", "radio", "select"}:
                    row[attr_name] = value
                else:
                    logging.warning(f"Unknown attribute type: {attr_info['input_type']}\n{value = }")

        mask_b64 = None
        if dimensions_map is not None:
            dims = dimensions_map.get(frame)
            if dims and dims[0] is not None and dims[1] is not None:
                w, h = int(dims[0]), int(dims[1])
                if shape.get("points"):
                    mask_b64 = render_shape_mask(shape.get("type", ""), shape["points"], w, h)
            else:
                logging.warning(f"Missing dimensions for frame {frame}; skipping mask.")
        row["Mask"] = mask_b64

        lesion_rows.append(row)

    # --- Step 3: Convert to DataFrame and merge frame-level tag data ---
    if lesion_rows:
        df = pd.DataFrame(lesion_rows)

        # Merge frame-level tag data into the DataFrame
        if frame_tags:
            # Get all unique tag columns across all frames
            all_tag_columns = set()
            for tags in frame_tags.values():
                all_tag_columns.update(tags.keys())

            # Add tag columns to each row based on its Frame ID
            for tag_col in all_tag_columns:
                df[tag_col] = df["Frame ID"].apply(lambda frame_id: frame_tags.get(frame_id, {}).get(tag_col, None))

        # Reorder columns: Image Index, Label, Bounding Box, Attributes, then Metadata
        column_order = []
        if "Image Index" in df.columns:
            column_order.append("Image Index")
        if "Label" in df.columns:
            column_order.append("Label")

        # Add bounding box coordinates
        for coord in ["X1", "Y1", "X2", "Y2"]:
            if coord in df.columns:
                column_order.append(coord)

        # Add Mask column before sorted remaining attributes
        if "Mask" in df.columns:
            column_order.append("Mask")

        # Add remaining columns (shape attributes and tag data)
        remaining = [col for col in df.columns if col not in column_order and col not in ["Task ID", "Job ID", "Frame ID", "CVAT Link"]]
        column_order.extend(sorted(remaining))

        # Add metadata at the end
        if "Task ID" in df.columns:
            column_order.append("Task ID")
        if "Job ID" in df.columns:
            column_order.append("Job ID")
        if "Frame ID" in df.columns:
            column_order.append("Frame ID")
        if "CVAT Link" in df.columns:
            column_order.append("CVAT Link")

        df = df[[col for col in column_order if col in df.columns]]
        return df
    else:
        return pd.DataFrame()


# --- Main Pipeline ---
def fetch_and_prepare(api_base_url: str, task_id: str, return_format: str, output_format: str = OUTPUT_CSV, project_id: str = None):
    """Main processing pipeline for fetching and summarizing CVAT annotations."""
    if api_base_url is None or api_base_url.strip() == "":
        api_base_url = DEFAULT_API_BASE_URL

    logging.info(f"Fetch Task ID: {task_id} | Format: {return_format} | Output: {output_format} | API: {api_base_url}")

    task_detail = fetch_task_detail(api_base_url, task_id)
    annotations = fetch_task_annotations(api_base_url, task_id)
    metadata = fetch_task_metadata(api_base_url, task_id)

    if not task_detail or not annotations:
        logging.error(f"Failed to fetch Task ID: {task_id}")
        return "❌ Failed to fetch data", pd.DataFrame(), None

    label_map, attr_map = build_label_maps(task_detail['labels'])
    jobs, job_map, job_to_jobState = build_frame_to_job_map(task_detail)

    # Generate frame ID to image name mapping
    frameID2name_map = {frame_id: os.path.splitext(frame["name"])[0] for frame_id, frame in enumerate(metadata["frames"])}

    # Generate frame ID to (width, height) mapping
    frameID2dimensions_map = {
        frame_id: (frame.get("width"), frame.get("height"))
        for frame_id, frame in enumerate(metadata["frames"])
    }
    logging.info(f"[dimensions_map] Sample (first 3): { {k: frameID2dimensions_map[k] for k in list(frameID2dimensions_map)[:3]} }")

    # Optional: Print or inspect the result
    # pprint(task_detail)
    # pprint(metadata)
    # for frame_id, name in frameID2name_map.items():
    #     print(f"Frame {frame_id}: {name}")
    # pprint(label_map)
    # pprint(attr_map)
    # pprint(job_map)

    # Choose annotation format based on return_format parameter
    if return_format == FORMAT_BY_LESION:
        summary_df = summarize_lesion_based_annotations(api_base_url,
                                                        annotations,
                                                        task_id=task_id,
                                                        job_map=job_map,
                                                        label_map=label_map,
                                                        attr_map=attr_map,
                                                        frame_map=frameID2name_map,
                                                        dimensions_map=frameID2dimensions_map,
                                                        )
    else:
        # Default: FORMAT_BY_IMAGE
        summary_df = summarize_detailed_annotations(api_base_url,
                                                    annotations,
                                                    task_id=task_id,
                                                    job_map=job_map,
                                                    label_map=label_map,
                                                    attr_map=attr_map,
                                                    frame_map=frameID2name_map,
                                                    dimensions_map=frameID2dimensions_map,
                                                    )

    # Add job state column
        # example of `job_to_jobState`:
        # {18: 'completed',
        #  19: 'completed',
        #  20: 'completed', ...
    summary_df["Job State"] = summary_df["Job ID"].map(job_to_jobState).fillna("unknown")

    logging.debug(f"Summary (head=5) DataFrame:\n{summary_df.head()}")

    # ✅ Create a full temp file path
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    safe_task_name = task_detail.get("name", f"task_{task_id}").replace(" ", "_")
    format_suffix = FORMAT_SUFFIX_LESION if return_format == FORMAT_BY_LESION else FORMAT_SUFFIX_IMAGE

    # Determine file extension and save based on output format
    if output_format == OUTPUT_JSON:
        file_ext = "json"
    else:
        file_ext = "csv"

    filename = f"{timestamp}_task{task_id}_{safe_task_name}_{format_suffix}.{file_ext}"
    safe_filename = re.sub(r'[\\/:"*?<>|]+', '_', filename)
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, safe_filename)

    # Save in appropriate format
    if output_format == OUTPUT_JSON:
        summary_df.to_json(temp_path, orient='records', force_ascii=False, indent=2)
    else:
        summary_df.to_csv(temp_path, index=False)

    # ✅ Build task summary
    task_info = (
        f"📌 Task Name: {task_detail.get('name', 'Unknown')}\n"
        f"📂 Status: {task_detail.get('status', 'Unknown')}\n"
        f"🧩 Jobs: {len(jobs)}\n"
        f"🖼️ Frames: {task_detail.get('size', 'Unknown')}"
    )
    label_summary = '🏷️ Labels:\n' + ' / '.join(label["name"] for label in label_map.values())
    attr_summary = '🔖 Attributes:\n' + ' / '.join(attr["name"] for attr in attr_map.values())
    format_info = f"📊 Return Format: {return_format}\n🎯 Rows: {len(summary_df)}"
    summary_text = f"{task_info}\n\n{label_summary}\n\n{attr_summary}\n\n{format_info}"

    # summary_text += f'\n\n{metadata = }' #For Debug
    # summary_text += f'\n\n{task_detail['segments'] = }' #For Debug

    logging.info(f"[Done] Fetch Task ID: {task_id} | Rows: {len(summary_df)}")

    # Return data in appropriate format for display
    if output_format == OUTPUT_JSON:
        # Convert to JSON string for display
        import json
        display_data = json.dumps(summary_df.to_dict(orient='records'), ensure_ascii=False, indent=2)
    else:
        display_data = summary_df

    return summary_text, display_data, temp_path


# --- Gradio UI ---
def create_gradio_interface(cvat_url_choices=None, default_url=None):
    if cvat_url_choices is None:
        cvat_url_choices = [(DEFAULT_API_BASE_URL, DEFAULT_API_BASE_URL)]
    if default_url is None:
        default_url = DEFAULT_API_BASE_URL
    with gr.Blocks(title="CVAT Annotation Fetcher") as demo:
        gr.Markdown("# 🧠 CVAT Annotation Viewer")
        gr.Markdown(f"`v{APP_VERSION}`")
        api_base_url = gr.Dropdown(
            label="CVAT Instance",
            choices=cvat_url_choices,
            value=default_url,
            allow_custom_value=True,
        )
        gr.Markdown("Enter your CVAT **Task ID** to fetch and explore annotations:")

        with gr.Row():
            project_id = gr.Textbox(label="Project ID", visible=False)
            task_id = gr.Textbox(
                label="Task ID",
                placeholder='XXXX',
                info="Enter your CVAT Task ID from task page to fetch and explore annotations.\nFor example: \"Task #2330 Created by perceptra on July 23rd 2025\" => use \"2330\"",
            )
            # !New in v0.1+
            return_format = gr.Dropdown(
                choices=[FORMAT_BY_IMAGE, FORMAT_BY_LESION],
                value=FORMAT_BY_IMAGE,
                label="Return Format",
                info="by Image Index: return annotations by 1 row = 1 image index (frame)\nby Lesion: return annotations by 1 row = 1 lesion (bounding-box)",
            )
            output_format = gr.Dropdown(
                choices=[OUTPUT_CSV, OUTPUT_JSON],
                value=OUTPUT_CSV,
                label="Output Format",
                info="DataFrame (CSV): for web UI and Python usage\nJSON (API/n8n): for API integration and n8n workflows",
                visible=False,
            )
            
        fetch_btn = gr.Button("🔍 Fetch Annotations")

        summary_text = gr.Textbox(label="Task Summary")

        # DataFrame display for CSV format
        annotations_table = gr.Dataframe(
            label="Annotations (DataFrame)",
            wrap=True,
            show_search='filter',
            show_row_numbers=False,
            scale=5,
            max_chars=30,
            visible=False,
        )

        # JSON display for JSON format
        annotations_json = gr.Code(
            label="Annotations (JSON)",
            language="json",
            visible=False,
        )

        download_file = gr.File(label="Download File")

        def fetch_wrapper(api_base_url, project_id, task_id, return_format, output_format):
            summary, data, file_path = fetch_and_prepare(api_base_url, task_id, return_format, output_format, project_id)

            if output_format == OUTPUT_JSON:
                # Show JSON, hide DataFrame
                return (
                    summary,
                    gr.update(visible=False, value=None),
                    gr.update(visible=True, value=data),
                    file_path
                )
            else:
                # Show DataFrame, hide JSON
                return (
                    summary,
                    gr.update(visible=True, value=data),
                    gr.update(visible=False, value=None),
                    file_path
                )

        fetch_btn.click(
            fn=fetch_wrapper,
            inputs=[api_base_url, project_id, task_id, return_format, output_format],
            outputs=[summary_text, annotations_table, annotations_json, download_file]
        )

    return demo


# --- Entry Point ---
if __name__ == "__main__":
    urls_to_ping = CVAT_URLS if CVAT_URLS else [DEFAULT_API_BASE_URL]
    cvat_url_choices = []
    default_url = None
    for url in urls_to_ping:
        ok = ping_cvat_url(url)
        status = "OK" if ok else "UNREACHABLE"
        logging.info(f"[PING] {url} → {status}")
        # label = f"{url} {'✓' if ok else '✗'}"
        label = f"{url} {'' if ok else '- ✗Disconnected'}"
        cvat_url_choices.append((label, url))
        if ok and default_url is None:
            default_url = url
    if default_url is None:
        default_url = urls_to_ping[0]

    demo = create_gradio_interface(cvat_url_choices=cvat_url_choices, default_url=default_url)
    demo.launch(server_name="0.0.0.0", server_port=7860)
