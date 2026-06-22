from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image


ROOT = Path(__file__).resolve().parent
POOL_ROOT = ROOT.parent
BALL_PROCESS_ROOT = POOL_ROOT / "ball_detection_evolution_process"
MODEL_TRAINING_ROOT = POOL_ROOT / "YOLO model training"

DATASETS_ROOT = ROOT / "datasets"
LOCAL_RUNS_ROOT = ROOT / "runs"
TRAINING_DATASETS_ROOT = ROOT / "training_datasets"
ULTRALYTICS_CONFIG = ROOT / "Ultralytics"
IMPORT_UPLOAD_ROOT = ROOT / ".import_uploads"

FRAME_MANIFEST_NAME = "frame_manifest.csv"
CROP_MANIFEST_NAME = "crop_manifest.csv"
IMPORT_WIDTH = 1280
DEFAULT_CROP_SIZE = 224
DEFAULT_CROP_MARGIN = 0.15
DEFAULT_CLASSIFIER_MODEL = "yolo11n-cls.pt"
DEFAULT_CLASSIFY_CONF_THRESHOLD = 0.60
SEGMENT_SECONDS = 10.0
AUDIO_SAMPLE_RATE = 8000
AUDIO_CHANNELS = 2
AUDIO_WINDOW_SECONDS = 0.1
AUDIO_LOCAL_BASELINE_SECONDS = 30.0
AUDIO_LOCAL_BASELINE_PERCENTILE = 90.0
AUDIO_EVENT_MIN_GAP_SECONDS = 90.0
AUDIO_SAMPLE_ANCHORS_SECONDS = (0.1, 0.3, 0.5, 0.7, 1.0)
AUDIO_FRAMES_PER_ANCHOR = 2
AUDIO_FRAME_PAIR_GAP_SECONDS = 0.04
AUDIO_SAMPLE_OFFSETS_SECONDS = tuple(
    anchor + pair_index * AUDIO_FRAME_PAIR_GAP_SECONDS
    for anchor in AUDIO_SAMPLE_ANCHORS_SECONDS
    for pair_index in range(AUDIO_FRAMES_PER_ANCHOR)
)
AUDIO_PEAK_DB_THRESHOLD = -12.0
AUDIO_DELTA_DB_THRESHOLD = 3.5
AUDIO_CREST_DB_THRESHOLD = 4.0
DEFAULT_MAX_AUDIO_EVENTS = 24

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

TRAINING_CLASSES = [
    "cue_ball",
    "yellow_solid",
    "blue_solid",
    "red_solid",
    "purple_solid",
    "orange_solid",
    "green_solid",
    "maroon_solid",
    "black_solid",
    "yellow_stripe",
    "blue_stripe",
]

UI_LABELS = ["cue", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "ignore"]

NUMBER_TO_COLOR_PATTERN: dict[str, tuple[str, str, str]] = {
    "cue": ("white", "cue", "cue_ball"),
    "1": ("yellow", "solid", "yellow_solid"),
    "2": ("blue", "solid", "blue_solid"),
    "3": ("red", "solid", "red_solid"),
    "4": ("purple", "solid", "purple_solid"),
    "5": ("orange", "solid", "orange_solid"),
    "6": ("green", "solid", "green_solid"),
    "7": ("maroon", "solid", "maroon_solid"),
    "8": ("black", "solid", "black_solid"),
    "9": ("yellow", "stripe", "yellow_stripe"),
    "10": ("blue", "stripe", "blue_stripe"),
}

COLOR_PATTERN_TO_NUMBER: dict[str, str | int] = {
    "cue_ball": "cue",
    "yellow_solid": 1,
    "blue_solid": 2,
    "red_solid": 3,
    "purple_solid": 4,
    "orange_solid": 5,
    "green_solid": 6,
    "maroon_solid": 7,
    "black_solid": 8,
    "yellow_stripe": 9,
    "blue_stripe": 10,
}

QUALITY_VALUES = [
    "ok",
    "false_detection",
    "occluded",
    "blurry",
    "color_not_visible",
    "bad_crop",
    "unknown",
]

FRAME_FIELDS = [
    "dataset_id",
    "video_id",
    "frame_id",
    "frame_path",
    "source_video",
    "source_frame_index",
    "timestamp_sec",
    "sampling_mode",
    "audio_event_index",
    "audio_event_time_sec",
    "sample_offset_sec",
    "audio_peak_db",
    "audio_delta_db",
    "created_at",
]

CROP_FIELDS = [
    "crop_id",
    "dataset_id",
    "video_id",
    "frame_id",
    "frame_path",
    "crop_path",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "det_conf",
    "number_label",
    "color_label",
    "pattern_label",
    "color_pattern_class",
    "trainable",
    "quality",
    "label_source",
    "pred_label",
    "pred_conf",
    "created_at",
    "updated_at",
]

os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG))


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Pool Ball Number Labeler</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #101214;
      --panel: #181c1f;
      --panel-2: #20262a;
      --text: #eef3f5;
      --muted: #99a7ad;
      --accent: #47d18c;
      --warn: #f0bd4e;
      --danger: #ff6868;
      --line: #323b40;
      --button: #262e33;
      --selected: #325f79;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: Segoe UI, system-ui, sans-serif;
      overflow: hidden;
    }
    .app {
      display: grid;
      grid-template-columns: 310px minmax(560px, 1fr) 410px;
      height: 100vh;
      min-width: 1180px;
    }
    aside, .right {
      background: var(--panel);
      overflow-y: auto;
      overflow-x: hidden;
    }
    aside { border-right: 1px solid var(--line); }
    .right { border-left: 1px solid var(--line); padding: 12px; }
    header {
      padding: 12px 14px;
      border-bottom: 1px solid var(--line);
      background: var(--panel-2);
    }
    h1, h2 {
      margin: 0;
      font-size: 15px;
      font-weight: 650;
      letter-spacing: 0;
    }
    h2 {
      margin: 16px 0 8px;
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
    }
    .sub { margin-top: 5px; color: var(--muted); font-size: 12px; }
    .panel-block {
      display: grid;
      gap: 8px;
      padding: 12px;
      border-bottom: 1px solid var(--line);
    }
    label { display: grid; gap: 4px; color: var(--muted); font-size: 12px; }
    select, input, button {
      border: 1px solid var(--line);
      background: var(--button);
      color: var(--text);
      border-radius: 6px;
      padding: 7px 9px;
      font: inherit;
      min-width: 0;
    }
    select, input { width: 100%; }
    button { cursor: pointer; white-space: nowrap; }
    button:hover { border-color: #546068; }
    button.primary { background: #1f704e; border-color: #2a9668; }
    button.warn { background: #6f521d; border-color: #94702b; }
    button.danger { background: #773333; border-color: #9b4444; }
    button:disabled { opacity: .55; cursor: not-allowed; }
    .row { display: flex; gap: 6px; align-items: center; }
    .row > * { flex: 1; }
    .import-controls {
      display: grid;
      grid-template-columns: 86px minmax(0, 1fr);
      gap: 8px;
      align-items: end;
    }
    .import-controls button, .action-grid button { width: 100%; }
    .action-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px;
    }
    .import-progress-row {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 8px;
      align-items: start;
    }
    .import-progress-row .help { overflow-wrap: anywhere; }
    .check-row {
      display: flex;
      align-items: center;
      gap: 8px;
      color: var(--muted);
      font-size: 12px;
    }
    .check-row input { width: auto; }
    .frame-list {
      margin: 0;
      padding: 0;
      list-style: none;
      max-height: 32vh;
      overflow-y: auto;
      overflow-x: hidden;
    }
    .frame-list li {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 8px;
      align-items: center;
      padding: 8px 12px;
      border-bottom: 1px solid #22282c;
      color: var(--muted);
      cursor: pointer;
      font-size: 12px;
    }
    .frame-list li > span:first-child {
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .frame-list li:hover, .frame-list li.current { background: #252c30; color: var(--text); }
    .pill {
      min-width: 44px;
      text-align: center;
      border-radius: 999px;
      padding: 2px 7px;
      border: 1px solid var(--line);
      color: var(--muted);
    }
    .pill.done { color: var(--accent); border-color: #316d53; }
    .stage-wrap {
      height: calc(100vh - 84px);
      background: #070909;
      overflow: hidden;
    }
    canvas {
      display: block;
      width: 100%;
      height: 100%;
      cursor: crosshair;
    }
    .topbar {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 10px;
      align-items: center;
      padding: 9px 10px;
      border-bottom: 1px solid var(--line);
      background: var(--panel);
    }
    .status {
      color: var(--muted);
      font-size: 12px;
      text-align: right;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .status.danger { color: var(--danger); }
    .status.warn { color: var(--warn); }
    .status.ok { color: var(--accent); }
    .summary-box, .log {
      white-space: pre-wrap;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.35;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px;
      background: #121619;
      max-height: 180px;
      overflow: auto;
    }
    .log { max-height: 150px; }
    .label-buttons {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 6px;
    }
    .label-buttons button.selected {
      border-color: var(--accent);
      background: #1f704e;
    }
    .crop-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
    }
    .crop-card {
      border: 1px solid var(--line);
      border-radius: 6px;
      overflow: hidden;
      background: #111518;
      cursor: pointer;
    }
    .crop-card.selected { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
    .crop-card img {
      width: 100%;
      aspect-ratio: 1;
      object-fit: cover;
      display: block;
      background: #060808;
    }
    .crop-meta {
      display: grid;
      gap: 2px;
      padding: 6px;
      font-size: 11px;
      color: var(--muted);
      min-height: 62px;
    }
    .crop-label { color: var(--text); font-weight: 650; }
    .crop-label.empty { color: var(--warn); }
    .crop-label.ignore { color: var(--danger); }
    .pred.ok { color: var(--accent); }
    .pred.low { color: var(--warn); }
    progress { width: 100%; }
    .help {
      color: var(--muted);
      font-size: 12px;
      line-height: 1.35;
    }
    .hidden { display: none; }
  </style>
</head>
<body>
  <div class="app">
    <aside>
      <header>
        <h1>Pool Ball Number Labeler</h1>
        <div class="sub">Detect balls, label crops, train color-pattern classifier</div>
      </header>

      <div class="panel-block">
        <label>Dataset <select id="datasetSelect"></select></label>
        <label>Video <select id="videoSelect"></select></label>
      </div>

      <div class="panel-block">
        <h2>Import Video</h2>
        <input id="videoFileInput" type="file" accept="video/mp4,video/*">
        <label>Sampling
          <select id="samplingModeSelect">
            <option value="audio" selected>Break sound</option>
            <option value="uniform">Uniform</option>
          </select>
        </label>
        <div class="import-controls">
          <label id="audioEventsControl">Max events <input id="maxAudioEventsInput" type="number" min="1" value="24"></label>
          <label id="uniformFramesControl" class="hidden">Frames <input id="importFrameCount" type="number" min="1" value="100"></label>
          <button id="importBtn" class="primary">Import</button>
        </div>
        <div id="audioSamplingHint" class="help">2 frames at +0.1, +0.3, +0.5, +0.7, +1.0s. Events are at least 90s apart.</div>
        <div class="import-progress-row">
          <span id="importProgressText" class="help">No import in progress.</span>
          <span id="importProgressPercent" class="help">0%</span>
        </div>
        <progress id="importProgressBar" value="0" max="100"></progress>
      </div>

      <div class="panel-block">
        <h2>Ball Detector</h2>
        <label>Model <select id="ballModelSelect"></select></label>
        <div class="row">
          <label>Conf <input id="detConfInput" type="number" min="0.01" max="1" step="0.01" value="0.25"></label>
          <label>Imgsz <input id="detImgszInput" type="number" min="64" step="32" value="960"></label>
        </div>
        <div class="row">
          <label>Margin <input id="marginInput" type="number" min="0" max="0.5" step="0.01" value="0.15"></label>
          <label>Crop <input id="cropSizeInput" type="number" min="64" step="32" value="224"></label>
        </div>
        <label class="check-row"><input id="replaceCropsInput" type="checkbox"> Replace existing crops</label>
        <div class="action-grid">
          <button id="generateFrameBtn" title="Generate crops for the current frame">Current</button>
          <button id="generateAllBtn" title="Generate crops for every frame that has none">Missing</button>
        </div>
      </div>

      <ul id="frameList" class="frame-list"></ul>
    </aside>

    <main>
      <div class="topbar">
        <div class="help" id="frameInfo">No frame selected.</div>
        <div id="status" class="status">Ready</div>
      </div>
      <div class="stage-wrap">
        <canvas id="stage"></canvas>
      </div>
    </main>

    <section class="right">
      <h2>Crop Labels</h2>
      <div class="panel-block" style="padding: 0 0 12px; border-bottom: 0;">
        <div class="row">
          <label>Filter
            <select id="cropFilterSelect">
              <option value="all">All crops</option>
              <option value="unlabeled">Unlabeled</option>
              <option value="ignore">Ignore</option>
              <option value="low_det">Low det conf</option>
              <option value="mismatch">Human / prediction mismatch</option>
            </select>
          </label>
          <label>Quality
            <select id="qualitySelect">
              <option value="unknown">unknown</option>
              <option value="false_detection">false_detection</option>
              <option value="occluded">occluded</option>
              <option value="blurry">blurry</option>
              <option value="color_not_visible">color_not_visible</option>
              <option value="bad_crop">bad_crop</option>
            </select>
          </label>
        </div>
        <div class="label-buttons" id="labelButtons"></div>
        <div class="row">
          <label>Accept >= <input id="predictConfInput" type="number" min="0" max="1" step="0.01" value="0.60"></label>
        </div>
        <div class="row">
          <button id="predictCropsBtn">Predict</button>
          <button id="acceptPredictionsBtn">Accept</button>
          <button id="refreshCropsBtn">Refresh</button>
        </div>
        <div class="help">Shortcuts: 0 cue, 1-9 balls, T 10, I ignore, Space next, Backspace undo, S save.</div>
      </div>

      <div id="cropGrid" class="crop-grid"></div>

      <h2>Training</h2>
      <div class="panel-block" style="padding: 0 0 12px; border-bottom: 0;">
        <label>Classifier model <select id="classifierModelSelect"></select></label>
        <div class="row">
          <label>Epochs <input id="epochsInput" type="number" min="1" value="20"></label>
          <label>Batch <input id="batchInput" type="number" min="1" value="32"></label>
        </div>
        <div class="row">
          <label>Imgsz <input id="clsImgszInput" type="number" min="64" step="32" value="224"></label>
          <label>Device <input id="deviceInput" value="auto"></label>
        </div>
        <div id="trainPreview" class="summary-box">Loading training preview...</div>
        <div class="row">
          <button id="refreshPreviewBtn">Refresh Preview</button>
          <button id="trainBtn" class="warn">Train Classifier</button>
        </div>
        <div class="row">
          <span id="trainProgressText" class="help">No training in progress.</span>
          <span id="trainProgressPercent" class="help">0%</span>
        </div>
        <progress id="trainProgressBar" value="0" max="100"></progress>
        <div id="trainStatus" class="help">No training job yet.</div>
        <div id="trainLog" class="log"></div>
      </div>
    </section>
  </div>

<script>
const UI_LABELS = ['cue','1','2','3','4','5','6','7','8','9','10','ignore'];
const COLOR_PATTERN_TO_UI_LABEL = {
  cue_ball: 'cue',
  yellow_solid: '1',
  blue_solid: '2',
  red_solid: '3',
  purple_solid: '4',
  orange_solid: '5',
  green_solid: '6',
  maroon_solid: '7',
  black_solid: '8',
  yellow_stripe: '9',
  blue_stripe: '10'
};

const datasetSelect = document.getElementById('datasetSelect');
const videoSelect = document.getElementById('videoSelect');
const ballModelSelect = document.getElementById('ballModelSelect');
const classifierModelSelect = document.getElementById('classifierModelSelect');
const frameListEl = document.getElementById('frameList');
const cropGridEl = document.getElementById('cropGrid');
const statusEl = document.getElementById('status');
const frameInfoEl = document.getElementById('frameInfo');
const stage = document.getElementById('stage');
const ctx = stage.getContext('2d');
const cropFilterSelect = document.getElementById('cropFilterSelect');
const qualitySelect = document.getElementById('qualitySelect');
const samplingModeSelect = document.getElementById('samplingModeSelect');
const importProgressBarEl = document.getElementById('importProgressBar');
const importProgressTextEl = document.getElementById('importProgressText');
const importProgressPercentEl = document.getElementById('importProgressPercent');
const trainPreviewEl = document.getElementById('trainPreview');
const trainProgressBarEl = document.getElementById('trainProgressBar');
const trainProgressTextEl = document.getElementById('trainProgressText');
const trainProgressPercentEl = document.getElementById('trainProgressPercent');
const trainStatusEl = document.getElementById('trainStatus');
const trainLogEl = document.getElementById('trainLog');

let datasets = [];
let frames = [];
let crops = [];
let currentFrameId = '';
let selectedCropId = '';
let frameImage = new Image();
let canvasScale = 1;
let canvasOffsetX = 0;
let canvasOffsetY = 0;
let undoStack = [];
let importPoll = null;
let trainPoll = null;
let previewRefreshTimer = null;

function setStatus(message, kind='') {
  statusEl.textContent = message;
  statusEl.className = 'status ' + kind;
}

async function api(url, options = {}) {
  const res = await fetch(url, options);
  const text = await res.text();
  let data = {};
  try { data = text ? JSON.parse(text) : {}; } catch (err) { throw new Error(text || res.statusText); }
  if (!res.ok || data.error) throw new Error(data.error || res.statusText);
  return data;
}

function selectedDataset() { return datasetSelect.value; }
function currentFrame() { return frames.find(f => f.frame_id === currentFrameId) || null; }
function selectedCrop() { return crops.find(c => c.crop_id === selectedCropId) || null; }

function renderLabelButtons() {
  const buttons = [];
  for (const label of UI_LABELS) {
    buttons.push(`<button data-label="${label}" title="${label}">${label}</button>`);
  }
  document.getElementById('labelButtons').innerHTML = buttons.join('');
  for (const button of document.querySelectorAll('#labelButtons button')) {
    button.onclick = () => applyLabelToSelected(button.dataset.label);
  }
}

function cropIsVisible(crop) {
  const mode = cropFilterSelect.value;
  if (mode === 'unlabeled') return !crop.number_label;
  if (mode === 'ignore') return crop.number_label === 'ignore' || crop.trainable === 'false';
  if (mode === 'low_det') return Number(crop.det_conf || 0) < 0.5;
  if (mode === 'mismatch') {
    return crop.pred_label && crop.color_pattern_class && crop.pred_label !== crop.color_pattern_class;
  }
  return true;
}

function visibleCrops() {
  return crops.filter(cropIsVisible);
}

function predictionThreshold() {
  return Number(document.getElementById('predictConfInput').value || 0.60);
}

function formatTimestamp(value) {
  const total = Math.max(0, Math.round(Number(value || 0)));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = total % 60;
  if (hours) return `${hours}:${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
  return `${minutes}:${String(seconds).padStart(2, '0')}`;
}

function updateSamplingControls() {
  const audioMode = samplingModeSelect.value === 'audio';
  document.getElementById('audioEventsControl').classList.toggle('hidden', !audioMode);
  document.getElementById('uniformFramesControl').classList.toggle('hidden', audioMode);
  document.getElementById('audioSamplingHint').classList.toggle('hidden', !audioMode);
}

function renderFrames() {
  frameListEl.innerHTML = '';
  for (const frame of frames) {
    const total = Number(frame.crop_count || 0);
    const labeled = Number(frame.labeled_crop_count || 0);
    const pillText = total ? `${labeled}/${total}` : '0';
    const frameNumber = String(frame.source_frame_index || '').padStart(5, '0');
    const shortLabel = frame.sampling_mode === 'audio'
      ? `E${String(frame.audio_event_index || '').padStart(2, '0')} +${Number(frame.sample_offset_sec || 0).toFixed(2)}s · ${formatTimestamp(frame.timestamp_sec)}`
      : `#${frameNumber} · ${formatTimestamp(frame.timestamp_sec)}`;
    const li = document.createElement('li');
    li.className = frame.frame_id === currentFrameId ? 'current' : '';
    li.title = frame.frame_id;
    li.innerHTML = `<span>${shortLabel}</span><span class="pill ${labeled && labeled === total ? 'done' : ''}">${pillText}</span>`;
    li.onclick = () => selectFrame(frame.frame_id);
    frameListEl.appendChild(li);
  }
}

function updateCurrentFrameCounts() {
  const frame = currentFrame();
  if (!frame) return;
  frame.crop_count = crops.length;
  frame.labeled_crop_count = crops.filter(crop => crop.number_label).length;
  renderFrames();
}

function renderCrops() {
  const list = visibleCrops();
  cropGridEl.innerHTML = '';
  if (!selectedCropId && list.length) selectedCropId = list[0].crop_id;
  for (const crop of list) {
    const card = document.createElement('div');
    const label = crop.number_label || 'unlabeled';
    const cls = !crop.number_label ? 'empty' : (crop.number_label === 'ignore' ? 'ignore' : '');
    const predConf = Number(crop.pred_conf || 0);
    const mappedPred = COLOR_PATTERN_TO_UI_LABEL[crop.pred_label];
    const predState = crop.pred_label ? (mappedPred && predConf >= predictionThreshold() ? 'pred ok' : 'pred low') : 'pred';
    const pred = crop.pred_label ? `${mappedPred && predConf >= predictionThreshold() ? 'pred ok' : 'pred low'}: ${crop.pred_label} ${predConf.toFixed(2)}` : 'no prediction';
    card.className = 'crop-card ' + (crop.crop_id === selectedCropId ? 'selected' : '');
    card.innerHTML = `
      <img src="/crop?dataset=${encodeURIComponent(selectedDataset())}&crop_id=${encodeURIComponent(crop.crop_id)}&v=${encodeURIComponent(crop.updated_at || crop.created_at || '')}">
      <div class="crop-meta">
        <div class="crop-label ${cls}">${label}</div>
        <div>${crop.color_pattern_class || crop.quality || 'not trainable'}</div>
        <div>det ${Number(crop.det_conf || 0).toFixed(2)}</div>
        <div class="${predState}">${pred}</div>
      </div>`;
    card.onclick = () => {
      selectedCropId = crop.crop_id;
      renderCrops();
      drawStage();
    };
    cropGridEl.appendChild(card);
  }
  updateLabelButtonSelection();
  drawStage();
}

function updateLabelButtonSelection() {
  const crop = selectedCrop();
  for (const button of document.querySelectorAll('#labelButtons button')) {
    button.classList.toggle('selected', crop && button.dataset.label === crop.number_label);
  }
}

function fitCanvas() {
  const rect = stage.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  stage.width = Math.max(1, Math.round(rect.width * dpr));
  stage.height = Math.max(1, Math.round(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function drawStage() {
  fitCanvas();
  const rect = stage.getBoundingClientRect();
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (!frameImage.complete || !frameImage.naturalWidth) {
    ctx.fillStyle = '#99a7ad';
    ctx.fillText('No frame loaded', 20, 28);
    return;
  }
  const scale = Math.min(rect.width / frameImage.naturalWidth, rect.height / frameImage.naturalHeight);
  const drawW = frameImage.naturalWidth * scale;
  const drawH = frameImage.naturalHeight * scale;
  canvasScale = scale;
  canvasOffsetX = (rect.width - drawW) / 2;
  canvasOffsetY = (rect.height - drawH) / 2;
  ctx.drawImage(frameImage, canvasOffsetX, canvasOffsetY, drawW, drawH);

  for (const crop of crops) {
    const x1 = Number(crop.bbox_x1) * scale + canvasOffsetX;
    const y1 = Number(crop.bbox_y1) * scale + canvasOffsetY;
    const x2 = Number(crop.bbox_x2) * scale + canvasOffsetX;
    const y2 = Number(crop.bbox_y2) * scale + canvasOffsetY;
    const selected = crop.crop_id === selectedCropId;
    ctx.lineWidth = selected ? 3 : 2;
    ctx.strokeStyle = selected ? '#47d18c' : (crop.number_label ? '#f0bd4e' : '#ff6868');
    ctx.strokeRect(x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));
    ctx.fillStyle = 'rgba(0,0,0,.7)';
    const text = crop.number_label || '?';
    ctx.fillRect(x1, Math.max(0, y1 - 20), Math.max(34, text.length * 8 + 12), 18);
    ctx.fillStyle = '#eef3f5';
    ctx.fillText(text, x1 + 5, Math.max(12, y1 - 7));
  }
}

function cropAtCanvasPoint(x, y) {
  const imageX = (x - canvasOffsetX) / canvasScale;
  const imageY = (y - canvasOffsetY) / canvasScale;
  let best = null;
  for (const crop of crops) {
    const x1 = Number(crop.bbox_x1), y1 = Number(crop.bbox_y1), x2 = Number(crop.bbox_x2), y2 = Number(crop.bbox_y2);
    if (imageX >= x1 && imageX <= x2 && imageY >= y1 && imageY <= y2) best = crop;
  }
  return best;
}

stage.addEventListener('click', event => {
  const rect = stage.getBoundingClientRect();
  const crop = cropAtCanvasPoint(event.clientX - rect.left, event.clientY - rect.top);
  if (crop) {
    selectedCropId = crop.crop_id;
    renderCrops();
  }
});

async function loadDatasets() {
  const data = await api('/api/datasets');
  datasets = data.datasets || [];
  datasetSelect.innerHTML = '';
  for (const ds of datasets) {
    const option = document.createElement('option');
    option.value = ds.id;
    option.textContent = `${ds.id} (${ds.labeled_crop_count}/${ds.crop_count})`;
    datasetSelect.appendChild(option);
  }
  if (!datasets.length) {
    frames = [];
    crops = [];
    renderFrames();
    renderCrops();
    setStatus('Import a video to begin', 'warn');
    return;
  }
  populateVideos();
  await loadFrames();
}

function populateVideos() {
  const ds = datasets.find(item => item.id === selectedDataset());
  videoSelect.innerHTML = '';
  const all = document.createElement('option');
  all.value = '';
  all.textContent = 'All videos';
  videoSelect.appendChild(all);
  for (const video of (ds ? ds.videos : [])) {
    const option = document.createElement('option');
    option.value = video;
    option.textContent = video;
    videoSelect.appendChild(option);
  }
}

async function loadFrames() {
  if (!selectedDataset()) return;
  const qs = new URLSearchParams({dataset: selectedDataset(), video_id: videoSelect.value});
  const data = await api('/api/frames?' + qs.toString());
  frames = data.frames || [];
  currentFrameId = frames.length ? frames[0].frame_id : '';
  renderFrames();
  await loadCrops();
}

async function selectFrame(frameId) {
  currentFrameId = frameId;
  selectedCropId = '';
  renderFrames();
  await loadCrops();
}

async function loadCrops() {
  if (!selectedDataset() || !currentFrameId) {
    crops = [];
    renderCrops();
    return;
  }
  const frame = currentFrame();
  frameInfoEl.textContent = frame ? `${frame.frame_id} | ${frame.source_video} | ${Number(frame.timestamp_sec || 0).toFixed(2)}s` : '';
  frameImage = new Image();
  frameImage.onload = drawStage;
  frameImage.onerror = () => {
    setStatus(`Failed to load frame image: ${currentFrameId}`, 'danger');
    drawStage();
  };
  frameImage.src = '/frame?' + new URLSearchParams({dataset: selectedDataset(), frame_id: currentFrameId, v: Date.now()}).toString();
  const data = await api('/api/crops?' + new URLSearchParams({dataset: selectedDataset(), frame_id: currentFrameId}).toString());
  crops = data.crops || [];
  selectedCropId = crops.length ? crops[0].crop_id : '';
  renderCrops();
}

async function loadModels() {
  const ball = await api('/api/models/ball-detectors');
  ballModelSelect.innerHTML = '';
  for (const model of ball.models || []) {
    const option = document.createElement('option');
    option.value = model.id;
    option.textContent = model.label;
    ballModelSelect.appendChild(option);
  }
  const cls = await api('/api/models/classifiers');
  classifierModelSelect.innerHTML = '';
  for (const model of cls.models || []) {
    const option = document.createElement('option');
    option.value = model.id;
    option.textContent = model.label;
    if (model.role) option.dataset.role = model.role;
    classifierModelSelect.appendChild(option);
  }
  if (cls.default_model) classifierModelSelect.value = cls.default_model;
}

function renderImportJob(job) {
  const progress = Math.max(0, Math.min(100, Number(job.progress || 0)));
  importProgressBarEl.value = progress;
  importProgressPercentEl.textContent = `${Math.round(progress)}%`;
  if (job.total_frames) {
    importProgressTextEl.textContent = `${job.status}: ${job.message || ''} (${job.current_frame || 0}/${job.total_frames})`;
  } else {
    importProgressTextEl.textContent = `${job.status || 'idle'}: ${job.message || 'No import in progress.'}`;
  }
}

async function pollImport() {
  const data = await api('/api/import/status');
  const job = data.job || {};
  renderImportJob(job);
  if (importPoll && !['uploading', 'probing', 'analyzing_audio', 'extracting', 'writing'].includes(job.status)) {
    clearInterval(importPoll);
    importPoll = null;
  }
  return job;
}

async function importVideo() {
  const file = document.getElementById('videoFileInput').files[0];
  if (!file) throw new Error('Choose a video file first');
  setStatus('Uploading and extracting frames...', 'warn');
  renderImportJob({status: 'uploading', message: 'Receiving video...', progress: 0});
  if (!importPoll) importPoll = setInterval(() => pollImport().catch(() => {}), 500);
  const qs = new URLSearchParams({
    filename: file.name,
    sampling_mode: samplingModeSelect.value,
    frame_count: document.getElementById('importFrameCount').value || '100',
    max_events: document.getElementById('maxAudioEventsInput').value || '24'
  });
  try {
    const data = await api('/api/import-video-upload?' + qs.toString(), {
      method: 'POST',
      headers: {'Content-Type': 'application/octet-stream'},
      body: file
    });
    await pollImport().catch(() => {});
    await loadDatasets();
    datasetSelect.value = data.dataset_id;
    populateVideos();
    await loadFrames();
    setStatus(data.message || 'Imported video', 'ok');
  } finally {
    if (importPoll) {
      clearInterval(importPoll);
      importPoll = null;
    }
    pollImport().catch(() => {});
  }
}

async function generateCrops(allFrames=false) {
  if (!ballModelSelect.value) throw new Error('Select a ball detector model');
  setStatus(allFrames ? 'Generating missing crops...' : 'Generating frame crops...', 'warn');
  const payload = {
    dataset: selectedDataset(),
    frame_id: allFrames ? '' : currentFrameId,
    model_id: ballModelSelect.value,
    conf: Number(document.getElementById('detConfInput').value || 0.25),
    imgsz: Number(document.getElementById('detImgszInput').value || 960),
    margin: Number(document.getElementById('marginInput').value || 0.15),
    crop_size: Number(document.getElementById('cropSizeInput').value || 224),
    replace_existing: document.getElementById('replaceCropsInput').checked
  };
  const data = await api('/api/generate-crops', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  await loadFrames();
  if (payload.frame_id) await selectFrame(payload.frame_id);
  await refreshTrainingPreview();
  setStatus(data.message, 'ok');
}

async function applyLabelToSelected(label) {
  const crop = selectedCrop();
  if (!crop) return;
  undoStack.push({...crop});
  const quality = label === 'ignore' ? qualitySelect.value : 'ok';
  const data = await api('/api/crop-labels', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      dataset: selectedDataset(),
      labels: [{crop_id: crop.crop_id, number_label: label, quality}]
    })
  });
  const updated = data.crops[0];
  Object.assign(crop, updated);
  updateCurrentFrameCounts();
  scheduleTrainingPreviewRefresh();
  moveSelection(1);
  renderCrops();
  setStatus(`Saved ${label}`, 'ok');
}

async function undoLabel() {
  const previous = undoStack.pop();
  if (!previous) return;
  await api('/api/crop-labels', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      dataset: selectedDataset(),
      labels: [{
        crop_id: previous.crop_id,
        number_label: previous.number_label || '',
        quality: previous.quality || 'unknown',
        restore: previous
      }]
    })
  });
  await loadCrops();
  selectedCropId = previous.crop_id;
  updateCurrentFrameCounts();
  scheduleTrainingPreviewRefresh();
  renderCrops();
}

function moveSelection(delta) {
  const list = visibleCrops();
  if (!list.length) return;
  const index = Math.max(0, list.findIndex(c => c.crop_id === selectedCropId));
  const next = Math.min(list.length - 1, Math.max(0, index + delta));
  selectedCropId = list[next].crop_id;
}

async function predictVisibleCrops() {
  const list = visibleCrops();
  if (!list.length) return;
  const selectedOption = classifierModelSelect.options[classifierModelSelect.selectedIndex];
  if (selectedOption && selectedOption.dataset.role === 'training_starter') {
    throw new Error('yolo11n-cls.pt is only a training starter. Select a trained best.pt classifier before predicting.');
  }
  setStatus('Predicting visible crops...', 'warn');
  const threshold = predictionThreshold();
  const data = await api('/api/predict/crops', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      dataset: selectedDataset(),
      model_id: classifierModelSelect.value,
      crop_ids: list.map(c => c.crop_id),
      conf_threshold: threshold,
      imgsz: Number(document.getElementById('clsImgszInput').value || 224)
    })
  });
  let confidentCount = 0;
  for (const result of data.results || []) {
    const crop = crops.find(c => c.crop_id === result.crop_id);
    if (crop) {
      crop.pred_label = result.class_name;
      crop.pred_conf = String(result.cls_conf);
      crop.pred_status = result.status;
      crop.pred_number = result.number;
      if (result.status === 'ok') confidentCount += 1;
    }
  }
  renderCrops();
  setStatus(`Predicted ${data.results.length} crop(s); ${confidentCount} >= ${threshold.toFixed(2)}`, confidentCount ? 'ok' : 'warn');
}

async function acceptConfidentPredictions() {
  const threshold = predictionThreshold();
  const labels = visibleCrops()
    .filter(crop => !crop.number_label)
    .map(crop => ({
      crop,
      number_label: COLOR_PATTERN_TO_UI_LABEL[crop.pred_label],
      pred_conf: Number(crop.pred_conf || 0)
    }))
    .filter(item => item.number_label && item.pred_conf >= threshold);
  if (!labels.length) {
    setStatus(`No unlabeled predictions are >= ${threshold.toFixed(2)}`, 'warn');
    return;
  }
  const data = await api('/api/crop-labels', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      dataset: selectedDataset(),
      labels: labels.map(item => ({
        crop_id: item.crop.crop_id,
        number_label: item.number_label,
        quality: 'ok',
        label_source: 'model'
      }))
    })
  });
  for (const updated of data.crops || []) {
    const crop = crops.find(c => c.crop_id === updated.crop_id);
    if (crop) Object.assign(crop, updated);
  }
  updateCurrentFrameCounts();
  scheduleTrainingPreviewRefresh();
  renderCrops();
  setStatus(`Accepted ${labels.length} confident prediction(s)`, 'ok');
}

async function refreshTrainingPreview() {
  const data = await api('/api/train/preview');
  const summary = data.summary || {};
  const lines = [
    `Total crops: ${summary.total_crop_count || 0}`,
    `Labeled crops: ${summary.labeled_crop_count || 0}`,
    `Trainable crops: ${summary.trainable_crop_count || 0}`,
    `Ignore crops: ${summary.ignore_crop_count || 0}`,
    `Minimum class count: ${summary.minimum_class_count || 0}`,
    `Meets POC minimum: ${summary.meets_poc_minimum ? 'yes' : 'no'}`,
    '',
    'Class counts:'
  ];
  for (const item of summary.class_counts || []) {
    lines.push(`- ${item.class_name}: ${item.count} (train ${item.train || 0}, val ${item.val || 0})`);
  }
  if ((summary.warnings || []).length) {
    lines.push('', 'Warnings:');
    for (const warning of summary.warnings) lines.push(`- ${warning}`);
  }
  trainPreviewEl.textContent = lines.join('\n');
}

function scheduleTrainingPreviewRefresh() {
  if (previewRefreshTimer) clearTimeout(previewRefreshTimer);
  previewRefreshTimer = setTimeout(() => {
    previewRefreshTimer = null;
    refreshTrainingPreview().catch(err => setStatus(err.message, 'danger'));
  }, 250);
}

async function startTraining() {
  setStatus('Starting classifier training...', 'warn');
  const data = await api('/api/train', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      model_id: classifierModelSelect.value,
      epochs: Number(document.getElementById('epochsInput').value || 20),
      batch: Number(document.getElementById('batchInput').value || 32),
      imgsz: Number(document.getElementById('clsImgszInput').value || 224),
      device: document.getElementById('deviceInput').value || 'auto'
    })
  });
  renderTrainingJob(data.job);
  if (!trainPoll) trainPoll = setInterval(pollTraining, 2500);
}

async function pollTraining() {
  try {
    const data = await api('/api/train/status');
    renderTrainingJob(data.job);
    if (!['preparing', 'running'].includes(data.job.status)) {
      clearInterval(trainPoll);
      trainPoll = null;
      refreshTrainingPreview().catch(() => {});
      loadModels().catch(() => {});
    }
  } catch (err) {
    trainStatusEl.textContent = err.message;
  }
}

function renderTrainingJob(job) {
  const progress = Number(job.progress || 0);
  trainProgressBarEl.value = progress;
  trainProgressPercentEl.textContent = `${Math.round(progress)}%`;
  if (job.total_epochs) trainProgressTextEl.textContent = `Epoch ${job.current_epoch || 0} / ${job.total_epochs}`;
  else trainProgressTextEl.textContent = job.status || 'idle';
  trainStatusEl.textContent = `${job.status}: ${job.message || ''}`;
  trainLogEl.textContent = (job.log || []).join('\n');
}

document.getElementById('importBtn').onclick = () => importVideo().catch(err => setStatus(err.message, 'danger'));
document.getElementById('generateFrameBtn').onclick = () => generateCrops(false).catch(err => setStatus(err.message, 'danger'));
document.getElementById('generateAllBtn').onclick = () => generateCrops(true).catch(err => setStatus(err.message, 'danger'));
document.getElementById('predictCropsBtn').onclick = () => predictVisibleCrops().catch(err => setStatus(err.message, 'danger'));
document.getElementById('acceptPredictionsBtn').onclick = () => acceptConfidentPredictions().catch(err => setStatus(err.message, 'danger'));
document.getElementById('refreshCropsBtn').onclick = () => loadCrops().catch(err => setStatus(err.message, 'danger'));
document.getElementById('refreshPreviewBtn').onclick = () => refreshTrainingPreview().catch(err => setStatus(err.message, 'danger'));
document.getElementById('trainBtn').onclick = () => startTraining().catch(err => setStatus(err.message, 'danger'));
datasetSelect.onchange = async () => { populateVideos(); await loadFrames(); };
videoSelect.onchange = () => loadFrames().catch(err => setStatus(err.message, 'danger'));
cropFilterSelect.onchange = renderCrops;
samplingModeSelect.onchange = updateSamplingControls;
window.onresize = drawStage;

document.addEventListener('keydown', event => {
  if (event.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(event.target.tagName)) return;
  const key = event.key.toLowerCase();
  if (key >= '1' && key <= '9') applyLabelToSelected(key).catch(err => setStatus(err.message, 'danger'));
  else if (key === '0') applyLabelToSelected('cue').catch(err => setStatus(err.message, 'danger'));
  else if (key === 't') applyLabelToSelected('10').catch(err => setStatus(err.message, 'danger'));
  else if (key === 'i') applyLabelToSelected('ignore').catch(err => setStatus(err.message, 'danger'));
  else if (key === ' ') { event.preventDefault(); moveSelection(1); renderCrops(); }
  else if (key === 'backspace') { event.preventDefault(); undoLabel().catch(err => setStatus(err.message, 'danger')); }
  else if (key === 's') setStatus('Labels are saved immediately.', 'ok');
});

renderLabelButtons();
updateSamplingControls();
loadModels().catch(err => setStatus(err.message, 'danger'));
loadDatasets().catch(err => setStatus(err.message, 'danger'));
refreshTrainingPreview().catch(() => {});
pollImport().catch(() => {});
pollTraining().catch(() => {});
</script>
</body>
</html>
"""


@dataclass
class DatasetInfo:
    dataset_id: str
    path: Path


def safe_print(*args: object) -> None:
    print(*args, flush=True)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def slugify(value: str, fallback: str = "item") -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._-")
    return slug or fallback


def compact_slug(value: str, max_length: int = 64, fallback: str = "item") -> str:
    slug = slugify(value, fallback)
    if len(slug) <= max_length:
        return slug
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]
    return f"{slug[: max_length - len(digest) - 1].rstrip('._-')}_{digest}"


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def is_true(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def read_json_body(handler: BaseHTTPRequestHandler) -> dict[str, object]:
    length = int(handler.headers.get("Content-Length", "0"))
    if length <= 0:
        return {}
    return json.loads(handler.rfile.read(length).decode("utf-8"))


def read_csv_rows(path: Path, fields: list[str]) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as file:
        rows = []
        for row in csv.DictReader(file):
            normalized = {field: str(row.get(field, "") or "") for field in fields}
            rows.append(normalized)
        return rows


def write_csv_rows(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: str(row.get(field, "") or "") for field in fields})


def read_frames(dataset_path: Path) -> list[dict[str, str]]:
    return read_csv_rows(dataset_path / FRAME_MANIFEST_NAME, FRAME_FIELDS)


def write_frames(dataset_path: Path, rows: list[dict[str, str]]) -> None:
    write_csv_rows(dataset_path / FRAME_MANIFEST_NAME, FRAME_FIELDS, rows)


def read_crops(dataset_path: Path) -> list[dict[str, str]]:
    return read_csv_rows(dataset_path / CROP_MANIFEST_NAME, CROP_FIELDS)


def write_crops(dataset_path: Path, rows: list[dict[str, str]]) -> None:
    write_csv_rows(dataset_path / CROP_MANIFEST_NAME, CROP_FIELDS, rows)


def windows_extended_path(path: Path) -> str:
    resolved = str(path.resolve())
    if os.name == "nt" and not resolved.startswith("\\\\?\\"):
        return f"\\\\?\\{resolved}"
    return resolved


def repair_legacy_frame_paths() -> int:
    repaired = 0
    if not DATASETS_ROOT.exists():
        return repaired
    for dataset_dir in DATASETS_ROOT.iterdir():
        manifest_path = dataset_dir / FRAME_MANIFEST_NAME
        if not dataset_dir.is_dir() or not manifest_path.exists():
            continue
        frames = read_frames(dataset_dir)
        if not frames or all(Path(row["frame_path"]).exists() for row in frames):
            continue
        updated_paths: dict[str, str] = {}
        for position, row in enumerate(frames, start=1):
            frame_number = str(row.get("source_frame_index") or position)
            frame_number = frame_number.zfill(5) if frame_number.isdigit() else f"{position:05d}"
            target = dataset_dir / "frames" / f"frame_{frame_number}.jpg"
            source = Path(row["frame_path"])
            if not target.exists():
                source_extended = windows_extended_path(source)
                if os.path.exists(source_extended):
                    os.replace(source_extended, windows_extended_path(target))
            if target.exists():
                row["frame_path"] = str(target)
                updated_paths[row["frame_id"]] = str(target)
                repaired += 1
        write_frames(dataset_dir, frames)
        crops = read_crops(dataset_dir)
        changed_crops = False
        for crop in crops:
            repaired_path = updated_paths.get(crop.get("frame_id", ""))
            if repaired_path and crop.get("frame_path") != repaired_path:
                crop["frame_path"] = repaired_path
                changed_crops = True
        if changed_crops:
            write_crops(dataset_dir, crops)
    return repaired


def model_id_for_path(path: Path) -> str:
    return hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:16]


def ensure_video_dependency():
    try:
        import imageio_ffmpeg  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Video import needs imageio-ffmpeg. Run setup_env.ps1 first.") from exc
    return imageio_ffmpeg


def probe_duration(ffmpeg: str, video_path: Path) -> float:
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(video_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
    if not match:
        raise RuntimeError("Could not read video duration with ffmpeg.")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def extract_frame(ffmpeg: str, video_path: Path, output_path: Path, timestamp: float, width: int = IMPORT_WIDTH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{timestamp:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        f"scale={width}:-2",
        "-q:v",
        "2",
        "-y",
        str(output_path),
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"ffmpeg failed for {output_path.name}")


def unique_dataset_dir(base_name: str) -> Path:
    DATASETS_ROOT.mkdir(parents=True, exist_ok=True)
    stem = compact_slug(base_name, 64, "dataset")
    candidate = DATASETS_ROOT / stem
    counter = 2
    while candidate.exists():
        candidate = DATASETS_ROOT / f"{stem}_{counter}"
        counter += 1
    return candidate


def dataset_path(dataset_id: str) -> Path:
    root = DATASETS_ROOT.resolve()
    candidates = [DATASETS_ROOT / str(dataset_id), DATASETS_ROOT / slugify(dataset_id)]
    for candidate in candidates:
        path = candidate.resolve()
        if root not in path.parents and path != root:
            continue
        if path.exists():
            return path
    raise ValueError(f"Unknown dataset: {dataset_id}")


import_state_lock = threading.Lock()
import_active_lock = threading.Lock()
import_job: dict[str, object] = {
    "status": "idle",
    "message": "No import in progress.",
    "progress": 0.0,
    "current_frame": 0,
    "total_frames": 0,
    "dataset_id": "",
    "video_id": "",
    "started_at": "",
    "finished_at": "",
}


def update_import_job(**values: object) -> None:
    with import_state_lock:
        import_job.update(values)


def current_import_job() -> dict[str, object]:
    with import_state_lock:
        return dict(import_job)


def analyze_audio_events(
    ffmpeg: str,
    video_path: Path,
    duration: float,
    max_events: int,
) -> list[dict[str, float | int]]:
    if max_events <= 0:
        raise ValueError("max_events must be positive")
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Break-sound sampling needs numpy. Run setup_env.ps1 first.") from exc

    update_import_job(
        status="analyzing_audio",
        message="Scanning audio for loud break-like sounds...",
        progress=5.0,
        current_frame=0,
        total_frames=0,
    )
    samples_per_window = max(1, round(AUDIO_SAMPLE_RATE * AUDIO_WINDOW_SECONDS))
    bytes_per_window = samples_per_window * AUDIO_CHANNELS * 4
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        str(AUDIO_CHANNELS),
        "-ar",
        str(AUDIO_SAMPLE_RATE),
        "-acodec",
        "pcm_f32le",
        "-f",
        "f32le",
        "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if process.stdout is None or process.stderr is None:
        process.kill()
        raise RuntimeError("Could not start ffmpeg audio analysis.")

    peak_values: list[float] = []
    rms_values: list[float] = []
    pending = b""
    last_progress_second = -1
    while True:
        chunk = process.stdout.read(bytes_per_window * 256)
        if not chunk:
            break
        pending += chunk
        usable_size = len(pending) - (len(pending) % bytes_per_window)
        if usable_size <= 0:
            continue
        samples = np.frombuffer(pending[:usable_size], dtype="<f4").reshape(
            -1, samples_per_window, AUDIO_CHANNELS
        )
        pending = pending[usable_size:]
        channel_energy = np.sum(np.square(samples), axis=2)
        peak_energy = np.maximum(np.max(channel_energy, axis=1), 1e-24)
        rms_energy = np.maximum(np.mean(channel_energy, axis=1), 1e-24)
        peak_values.extend((10.0 * np.log10(peak_energy)).tolist())
        rms_values.extend((10.0 * np.log10(rms_energy)).tolist())
        processed_seconds = len(peak_values) * AUDIO_WINDOW_SECONDS
        progress_second = int(processed_seconds)
        if progress_second >= last_progress_second + 5:
            last_progress_second = progress_second
            update_import_job(
                status="analyzing_audio",
                message=f"Scanned {processed_seconds / 60:.1f} of {duration / 60:.1f} minutes of audio...",
                progress=5.0 + min(1.0, processed_seconds / max(duration, 0.1)) * 52.0,
            )

    stderr = process.stderr.read().decode("utf-8", errors="replace").strip()
    return_code = process.wait()
    if return_code != 0:
        if "matches no streams" in stderr.lower() or "does not contain any stream" in stderr.lower():
            raise RuntimeError("This video has no readable audio track. Choose Uniform sampling and import again.")
        raise RuntimeError(stderr or "ffmpeg could not analyze the video audio.")
    if not peak_values:
        raise RuntimeError("This video has no readable audio samples. Choose Uniform sampling and import again.")

    peak_db = np.asarray(peak_values, dtype=np.float32)
    rms_db = np.asarray(rms_values, dtype=np.float32)
    baseline_windows = max(1, round(AUDIO_LOCAL_BASELINE_SECONDS / AUDIO_WINDOW_SECONDS))
    raw_candidates: list[dict[str, float]] = []
    latest_event_time = max(0.0, duration - max(AUDIO_SAMPLE_OFFSETS_SECONDS) - 0.1)
    for index in np.flatnonzero((peak_db >= AUDIO_PEAK_DB_THRESHOLD) & ((peak_db - rms_db) >= AUDIO_CREST_DB_THRESHOLD)):
        position = int(index)
        start = max(0, position - baseline_windows)
        baseline_slice = rms_db[start:position]
        if baseline_slice.size < 10:
            continue
        local_baseline_db = float(np.percentile(baseline_slice, AUDIO_LOCAL_BASELINE_PERCENTILE))
        delta_db = float(peak_db[position] - local_baseline_db)
        event_time = position * AUDIO_WINDOW_SECONDS
        if delta_db < AUDIO_DELTA_DB_THRESHOLD or event_time > latest_event_time:
            continue
        crest_db = float(peak_db[position] - rms_db[position])
        raw_candidates.append(
            {
                "time_sec": event_time,
                "peak_db": float(peak_db[position]),
                "delta_db": delta_db,
                "crest_db": crest_db,
                "score": float(peak_db[position]) + 1.5 * delta_db + 0.25 * crest_db,
            }
        )

    selected: list[dict[str, float]] = []
    for candidate in sorted(raw_candidates, key=lambda item: item["score"], reverse=True):
        if all(abs(candidate["time_sec"] - item["time_sec"]) >= AUDIO_EVENT_MIN_GAP_SECONDS for item in selected):
            selected.append(candidate)
    selected = sorted(selected, key=lambda item: item["score"], reverse=True)[:max_events]
    selected.sort(key=lambda item: item["time_sec"])
    if not selected:
        raise RuntimeError(
            "No loud break-like sound was found in this video. "
            "Choose Uniform sampling and import again, or use a video with a clear audio track."
        )
    events: list[dict[str, float | int]] = []
    for event_index, candidate in enumerate(selected, start=1):
        events.append({"event_index": event_index, **candidate})
    update_import_job(
        status="analyzing_audio",
        message=f"Found {len(events)} sound event(s). Preparing {len(events) * len(AUDIO_SAMPLE_OFFSETS_SECONDS)} frames...",
        progress=60.0,
        current_frame=0,
        total_frames=len(events) * len(AUDIO_SAMPLE_OFFSETS_SECONDS),
    )
    return events


def create_import_dataset(
    video_path: Path,
    frame_count: int,
    dataset_name: str | None,
    source_video_name: str,
    sampling_mode: str = "audio",
    max_events: int = DEFAULT_MAX_AUDIO_EVENTS,
) -> dict[str, object]:
    sampling_mode = sampling_mode.strip().lower()
    if sampling_mode not in {"audio", "uniform"}:
        raise ValueError("sampling_mode must be audio or uniform")
    if sampling_mode == "uniform" and frame_count <= 0:
        raise ValueError("frame_count must be positive")
    update_import_job(
        status="probing",
        message="Reading video duration...",
        progress=2.0,
        current_frame=0,
        total_frames=frame_count if sampling_mode == "uniform" else 0,
    )
    imageio_ffmpeg = ensure_video_dependency()
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    duration = probe_duration(ffmpeg, video_path)
    events: list[dict[str, float | int]] = []
    if sampling_mode == "audio":
        events = analyze_audio_events(ffmpeg, video_path, duration, max_events)

    dataset_dir = unique_dataset_dir(dataset_name or Path(source_video_name).stem)
    frames_dir = dataset_dir / "frames"
    crops_dir = dataset_dir / "crops"
    try:
        frames_dir.mkdir(parents=True, exist_ok=True)
        crops_dir.mkdir(parents=True, exist_ok=True)
        dataset_id = dataset_dir.name
        video_id = compact_slug(Path(source_video_name).stem, 48, "video")
        rows: list[dict[str, str]] = []
        created_at = now_iso()
        if sampling_mode == "uniform":
            specs = [
                {
                    "timestamp": (index + 0.5) * duration / frame_count,
                    "frame_id": f"{video_id}_{index + 1:05d}",
                    "image_name": f"frame_{index + 1:05d}.jpg",
                    "event_index": "",
                    "event_time": "",
                    "offset": "",
                    "peak_db": "",
                    "delta_db": "",
                }
                for index in range(frame_count)
            ]
            progress_start = 5.0
            progress_span = 90.0
            extraction_message = f"Extracting {frame_count} evenly spaced frames..."
        else:
            specs = []
            for event in events:
                event_index = int(event["event_index"])
                for offset in AUDIO_SAMPLE_OFFSETS_SECONDS:
                    offset_ms = round(offset * 1000)
                    specs.append(
                        {
                            "timestamp": float(event["time_sec"]) + offset,
                            "frame_id": f"{video_id}_e{event_index:03d}_o{offset_ms:04d}ms",
                            "image_name": f"event_{event_index:03d}_{offset_ms:04d}ms.jpg",
                            "event_index": str(event_index),
                            "event_time": f"{float(event['time_sec']):.3f}",
                            "offset": f"{offset:.3f}",
                            "peak_db": f"{float(event['peak_db']):.3f}",
                            "delta_db": f"{float(event['delta_db']):.3f}",
                        }
                    )
            progress_start = 62.0
            progress_span = 33.0
            extraction_message = f"Extracting {len(specs)} frames from {len(events)} sound event(s)..."

        total_frames = len(specs)
        update_import_job(
            status="extracting",
            message=extraction_message,
            progress=progress_start,
            current_frame=0,
            total_frames=total_frames,
            dataset_id=dataset_id,
            video_id=video_id,
        )
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = []
            for index, spec in enumerate(specs, start=1):
                frame_path = frames_dir / str(spec["image_name"])
                rows.append(
                    {
                        "dataset_id": dataset_id,
                        "video_id": video_id,
                        "frame_id": str(spec["frame_id"]),
                        "frame_path": str(frame_path),
                        "source_video": source_video_name,
                        "source_frame_index": str(index),
                        "timestamp_sec": f"{float(spec['timestamp']):.3f}",
                        "sampling_mode": sampling_mode,
                        "audio_event_index": str(spec["event_index"]),
                        "audio_event_time_sec": str(spec["event_time"]),
                        "sample_offset_sec": str(spec["offset"]),
                        "audio_peak_db": str(spec["peak_db"]),
                        "audio_delta_db": str(spec["delta_db"]),
                        "created_at": created_at,
                    }
                )
                tasks.append(pool.submit(extract_frame, ffmpeg, video_path, frame_path, float(spec["timestamp"]), IMPORT_WIDTH))
            completed = 0
            for task in as_completed(tasks):
                task.result()
                completed += 1
                update_import_job(
                    status="extracting",
                    message=f"Extracted frame {completed} of {total_frames}.",
                    progress=progress_start + completed * progress_span / max(1, total_frames),
                    current_frame=completed,
                    total_frames=total_frames,
                )
        missing_frames = [row["frame_path"] for row in rows if not Path(row["frame_path"]).exists()]
        if missing_frames:
            raise RuntimeError(f"Frame extraction completed but {len(missing_frames)} image file(s) are not readable.")
        update_import_job(status="writing", message="Writing manifests...", progress=97.0)
        write_frames(dataset_dir, rows)
        write_crops(dataset_dir, [])
        sampling_note = (
            f"Sampling: break-sound events at anchors {AUDIO_SAMPLE_ANCHORS_SECONDS}, "
            f"{AUDIO_FRAMES_PER_ANCHOR} frames per anchor\n"
            if sampling_mode == "audio"
            else f"Sampling: {frame_count} evenly spaced frames\n"
        )
        (dataset_dir / "README_number_labeling.md").write_text(
            "# Number Recognition Crop Dataset\n\n"
            f"Source video: `{source_video_name}`\n\n"
            f"{sampling_note}\n"
            "Frames: `frames/`\n"
            "Crops: `crops/`\n"
            "Frame manifest: `frame_manifest.csv`\n"
            "Crop manifest: `crop_manifest.csv`\n",
            encoding="utf-8",
        )
        event_count = len(events) if sampling_mode == "audio" else 0
        message = (
            f"Imported {len(rows)} frames from {event_count} sound event(s) into {dataset_id}."
            if sampling_mode == "audio"
            else f"Imported {len(rows)} evenly spaced frames into {dataset_id}."
        )
        return {
            "dataset_id": dataset_id,
            "video_id": video_id,
            "frame_count": len(rows),
            "event_count": event_count,
            "sampling_mode": sampling_mode,
            "message": message,
        }
    except Exception:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise


def write_request_body_to_file(handler: BaseHTTPRequestHandler, target: Path) -> None:
    length = int(handler.headers.get("Content-Length", "0"))
    if length <= 0:
        raise ValueError("No video bytes were uploaded.")
    target.parent.mkdir(parents=True, exist_ok=True)
    remaining = length
    uploaded = 0
    update_import_job(
        status="uploading",
        message="Receiving uploaded video...",
        progress=0.0,
        current_frame=0,
        total_frames=0,
    )
    with target.open("wb") as file:
        while remaining > 0:
            chunk = handler.rfile.read(min(1024 * 1024, remaining))
            if not chunk:
                break
            file.write(chunk)
            remaining -= len(chunk)
            uploaded += len(chunk)
            update_import_job(
                status="uploading",
                message=f"Received {uploaded / (1024 * 1024):.1f} MB of {length / (1024 * 1024):.1f} MB.",
                progress=min(4.0, uploaded * 4.0 / max(1, length)),
            )


def import_uploaded_video(handler: BaseHTTPRequestHandler, query: dict[str, list[str]]) -> dict[str, object]:
    if not import_active_lock.acquire(blocking=False):
        raise RuntimeError("Another video import is already running. Wait for it to finish before starting a new one.")
    source_video_name = query.get("filename", ["uploaded_video.mp4"])[0] or "uploaded_video.mp4"
    suffix = Path(source_video_name).suffix or ".mp4"
    temp_path = IMPORT_UPLOAD_ROOT / f"upload_{time.time_ns()}{suffix}"
    try:
        update_import_job(
            status="uploading",
            message="Starting video import...",
            progress=0.0,
            current_frame=0,
            total_frames=0,
            dataset_id="",
            video_id="",
            started_at=now_iso(),
            finished_at="",
            traceback="",
        )
        write_request_body_to_file(handler, temp_path)
        result = create_import_dataset(
            temp_path,
            int(query.get("frame_count", ["100"])[0]),
            query.get("dataset_name", [""])[0].strip() or None,
            source_video_name,
            query.get("sampling_mode", ["audio"])[0],
            int(query.get("max_events", [str(DEFAULT_MAX_AUDIO_EVENTS)])[0]),
        )
        update_import_job(
            status="done",
            message=result["message"],
            progress=100.0,
            current_frame=result["frame_count"],
            total_frames=result["frame_count"],
            dataset_id=result["dataset_id"],
            video_id=result["video_id"],
            finished_at=now_iso(),
        )
        return result
    except Exception as exc:
        update_import_job(
            status="error",
            message=str(exc),
            progress=0.0,
            finished_at=now_iso(),
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        temp_path.unlink(missing_ok=True)
        import_active_lock.release()


class RepositoryView:
    def dataset_ids(self) -> list[str]:
        if not DATASETS_ROOT.exists():
            return []
        return sorted(
            path.name
            for path in DATASETS_ROOT.iterdir()
            if path.is_dir() and (path / FRAME_MANIFEST_NAME).exists()
        )

    def dataset_path(self, dataset_id: str) -> Path:
        return dataset_path(dataset_id)

    def frame_rows(self, dataset_id: str) -> list[dict[str, str]]:
        return read_frames(self.dataset_path(dataset_id))

    def crop_rows(self, dataset_id: str) -> list[dict[str, str]]:
        return read_crops(self.dataset_path(dataset_id))

    def frame_by_id(self, dataset_id: str, frame_id: str) -> dict[str, str]:
        for row in self.frame_rows(dataset_id):
            if row["frame_id"] == frame_id:
                return row
        raise ValueError(f"Unknown frame in dataset {dataset_id}: {frame_id}")

    def crop_by_id(self, dataset_id: str, crop_id: str) -> dict[str, str]:
        for row in self.crop_rows(dataset_id):
            if row["crop_id"] == crop_id:
                return row
        raise ValueError(f"Unknown crop in dataset {dataset_id}: {crop_id}")

    def list_datasets(self) -> list[dict[str, object]]:
        items: list[dict[str, object]] = []
        for dataset_id in self.dataset_ids():
            dataset_dir = self.dataset_path(dataset_id)
            frames = read_frames(dataset_dir)
            crops = read_crops(dataset_dir)
            videos = sorted({row.get("video_id", "") for row in frames if row.get("video_id", "")})
            labeled = sum(1 for row in crops if row.get("number_label"))
            trainable = sum(1 for row in crops if crop_is_trainable(row))
            items.append(
                {
                    "id": dataset_id,
                    "path": str(dataset_dir),
                    "frame_count": len(frames),
                    "crop_count": len(crops),
                    "labeled_crop_count": labeled,
                    "trainable_crop_count": trainable,
                    "videos": videos,
                }
            )
        return items

    def list_frames(self, dataset_id: str, video_id: str | None = None) -> list[dict[str, object]]:
        dataset_dir = self.dataset_path(dataset_id)
        crops = read_crops(dataset_dir)
        crop_counts: dict[str, int] = {}
        labeled_counts: dict[str, int] = {}
        for crop in crops:
            crop_counts[crop["frame_id"]] = crop_counts.get(crop["frame_id"], 0) + 1
            if crop.get("number_label"):
                labeled_counts[crop["frame_id"]] = labeled_counts.get(crop["frame_id"], 0) + 1
        rows: list[dict[str, object]] = []
        for row in read_frames(dataset_dir):
            if video_id and row.get("video_id") != video_id:
                continue
            item: dict[str, object] = dict(row)
            item["crop_count"] = crop_counts.get(row["frame_id"], 0)
            item["labeled_crop_count"] = labeled_counts.get(row["frame_id"], 0)
            rows.append(item)
        return rows

    def list_crops(self, dataset_id: str, frame_id: str | None = None) -> list[dict[str, str]]:
        crops = self.crop_rows(dataset_id)
        if frame_id:
            crops = [row for row in crops if row["frame_id"] == frame_id]
        return crops

    def frame_path(self, dataset_id: str, frame_id: str) -> Path:
        row = self.frame_by_id(dataset_id, frame_id)
        path = Path(row["frame_path"])
        if not path.exists():
            raise ValueError(f"Frame image is missing: {path}")
        return path

    def crop_path(self, dataset_id: str, crop_id: str) -> Path:
        row = self.crop_by_id(dataset_id, crop_id)
        path = Path(row["crop_path"])
        if not path.exists():
            raise ValueError(f"Crop image is missing: {path}")
        return path


repo_view = RepositoryView()
model_cache: dict[str, object] = {}


def crop_is_trainable(row: dict[str, str]) -> bool:
    return (
        is_true(row.get("trainable", ""))
        and row.get("quality") == "ok"
        and row.get("color_pattern_class") in TRAINING_CLASSES
    )


def apply_number_label(row: dict[str, str], number_label: str, quality: str = "unknown", label_source: str = "human") -> dict[str, str]:
    updated = dict(row)
    updated["number_label"] = str(number_label)
    updated["updated_at"] = now_iso()
    updated["label_source"] = label_source
    if number_label == "ignore" or not number_label:
        updated["color_label"] = ""
        updated["pattern_label"] = ""
        updated["color_pattern_class"] = ""
        updated["trainable"] = "false"
        updated["quality"] = quality if quality in QUALITY_VALUES and quality != "ok" else "unknown"
        return updated
    if number_label not in NUMBER_TO_COLOR_PATTERN:
        raise ValueError(f"Unknown UI label: {number_label}")
    color_label, pattern_label, color_pattern_class = NUMBER_TO_COLOR_PATTERN[number_label]
    updated["color_label"] = color_label
    updated["pattern_label"] = pattern_label
    updated["color_pattern_class"] = color_pattern_class
    updated["trainable"] = "true"
    updated["quality"] = "ok"
    return updated


def detector_model_roots() -> list[Path]:
    return [
        MODEL_TRAINING_ROOT / "models",
        MODEL_TRAINING_ROOT / "runs",
        BALL_PROCESS_ROOT / "runs",
        ROOT / "detectors",
    ]


def classifier_model_roots() -> list[Path]:
    return [
        LOCAL_RUNS_ROOT,
        ROOT / "classifiers",
    ]


def scan_pt_models(roots: list[Path], source_name: str, include_cls: bool | None = None) -> list[dict[str, object]]:
    models: list[dict[str, object]] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.pt")):
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            name = path.name.lower()
            if include_cls is True and "cls" not in name and "class" not in str(path.parent).lower():
                continue
            if include_cls is False and ("cls" in name or "class" in str(path.parent).lower()):
                continue
            try:
                rel = path.relative_to(root)
            except ValueError:
                rel = path
            models.append(
                {
                    "id": model_id_for_path(path),
                    "label": f"{source_name}: {rel}",
                    "path": str(path),
                }
            )
    return models


def scan_ball_detectors() -> list[dict[str, object]]:
    return scan_pt_models(detector_model_roots(), "ball detector", include_cls=False)


def scan_classifiers() -> list[dict[str, object]]:
    trained_models = scan_pt_models(classifier_model_roots(), "classifier", include_cls=None)
    for model in trained_models:
        model["role"] = "trained_classifier"
    default_model = {
        "id": "default:yolo11n-cls.pt",
        "label": "Training starter only: yolo11n-cls.pt",
        "path": DEFAULT_CLASSIFIER_MODEL,
        "role": "training_starter",
    }
    models = trained_models + [default_model]
    return models


def assert_allowed_model(model_ref: str, models: list[dict[str, object]]) -> str:
    for model in models:
        if model["id"] == model_ref or model["path"] == model_ref:
            return str(model["path"])
    raise ValueError("Unknown model. Refresh the model list and try again.")


def default_classifier_model_id() -> str:
    models = scan_classifiers()
    for model in models:
        if model.get("role") == "trained_classifier" and str(model.get("path", "")).lower().endswith("best.pt"):
            return str(model["id"])
    for model in models:
        if model.get("role") == "trained_classifier":
            return str(model["id"])
    return "default:yolo11n-cls.pt"


def assert_predict_classifier(model_ref: str) -> str:
    models = scan_classifiers()
    selected = next((model for model in models if model["id"] == model_ref or model["path"] == model_ref), None)
    if not selected:
        raise ValueError("Unknown classifier. Refresh the model list and try again.")
    if selected.get("role") == "training_starter":
        raise ValueError("yolo11n-cls.pt is only a training starter. Train a classifier first, then select the resulting best.pt for prediction.")
    return str(selected["path"])


def load_yolo_model(model_ref: str):
    key = model_ref
    if key not in model_cache:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("ultralytics is not installed. Run setup_env.ps1 first.") from exc
        model_cache[key] = YOLO(model_ref)
    return model_cache[key]


def torch_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def clamp_square(x1: float, y1: float, x2: float, y2: float, image_w: int, image_h: int, margin: float) -> tuple[int, int, int, int]:
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    side = max(w, h) * (1 + margin * 2)
    side = min(side, float(max(image_w, image_h)))
    left = cx - side / 2
    right = cx + side / 2
    top = cy - side / 2
    bottom = cy + side / 2

    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > image_w:
        left -= right - image_w
        right = image_w
    if bottom > image_h:
        top -= bottom - image_h
        bottom = image_h
    left = max(0, left)
    top = max(0, top)
    right = min(image_w, right)
    bottom = min(image_h, bottom)
    if right - left < 2 or bottom - top < 2:
        raise ValueError("Crop is too small.")
    return int(round(left)), int(round(top)), int(round(right)), int(round(bottom))


def delete_crop_file(row: dict[str, str]) -> None:
    path = Path(row.get("crop_path", ""))
    if path.exists() and DATASETS_ROOT.resolve() in path.resolve().parents:
        path.unlink(missing_ok=True)


def generate_ball_crops(payload: dict[str, object]) -> dict[str, object]:
    dataset_id = str(payload["dataset"])
    frame_id = str(payload.get("frame_id") or "")
    model_ref = assert_allowed_model(str(payload.get("model_id") or ""), scan_ball_detectors())
    conf = float(payload.get("conf", 0.25))
    iou = float(payload.get("iou", 0.7))
    imgsz = int(payload.get("imgsz", 960))
    margin = float(payload.get("margin", DEFAULT_CROP_MARGIN))
    crop_size = int(payload.get("crop_size", DEFAULT_CROP_SIZE))
    replace_existing = bool(payload.get("replace_existing", False))

    dataset_dir = repo_view.dataset_path(dataset_id)
    frame_rows = repo_view.frame_rows(dataset_id)
    if frame_id:
        frame_rows = [row for row in frame_rows if row["frame_id"] == frame_id]
    if not frame_rows:
        raise ValueError("No frames matched the crop generation request.")
    target_frame_ids = {row["frame_id"] for row in frame_rows}
    crop_rows = read_crops(dataset_dir)
    existing_by_frame: dict[str, list[dict[str, str]]] = {}
    for crop in crop_rows:
        existing_by_frame.setdefault(crop["frame_id"], []).append(crop)

    if replace_existing:
        kept: list[dict[str, str]] = []
        for crop in crop_rows:
            if crop["frame_id"] in target_frame_ids:
                delete_crop_file(crop)
            else:
                kept.append(crop)
        crop_rows = kept
        existing_by_frame = {frame: rows for frame, rows in existing_by_frame.items() if frame not in target_frame_ids}

    model = load_yolo_model(model_ref)
    crops_dir = dataset_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    created: list[dict[str, str]] = []
    skipped_frames = 0

    for frame in frame_rows:
        if existing_by_frame.get(frame["frame_id"]) and not replace_existing:
            skipped_frames += 1
            continue
        frame_path = Path(frame["frame_path"])
        if not frame_path.exists():
            continue
        with Image.open(frame_path) as image:
            source_image = image.convert("RGB")
            image_w, image_h = source_image.size
            results = model.predict(source=str(frame_path), conf=conf, iou=iou, imgsz=imgsz, verbose=False)
            if not results or results[0].boxes is None:
                continue
            result = results[0]
            xyxy = result.boxes.xyxy.cpu().tolist()
            classes = result.boxes.cls.cpu().tolist()
            confidences = result.boxes.conf.cpu().tolist()
            detections: list[tuple[float, float, float, float, float]] = []
            for values, class_id, det_conf in zip(xyxy, classes, confidences):
                if int(class_id) != 0:
                    continue
                x1, y1, x2, y2 = (float(value) for value in values)
                if x2 <= x1 or y2 <= y1:
                    continue
                detections.append((x1, y1, x2, y2, float(det_conf)))
            detections.sort(key=lambda item: (item[1], item[0]))
            for index, (x1, y1, x2, y2, det_conf) in enumerate(detections, start=1):
                try:
                    crop_left, crop_top, crop_right, crop_bottom = clamp_square(x1, y1, x2, y2, image_w, image_h, margin)
                except ValueError:
                    continue
                digest = hashlib.sha1(f"{frame['frame_id']}|{index}|{x1:.1f}|{y1:.1f}|{x2:.1f}|{y2:.1f}".encode("utf-8")).hexdigest()[:8]
                video_digest = hashlib.sha1(frame["video_id"].encode("utf-8")).hexdigest()[:6]
                frame_part = str(frame.get("source_frame_index") or frame["frame_id"][-5:])
                frame_part = frame_part.zfill(5) if frame_part.isdigit() else slugify(frame_part, "frame")[-12:]
                crop_id = f"v{video_digest}_f{frame_part}_c{index:02d}_{digest}"
                crop_path = crops_dir / f"{crop_id}.jpg"
                cropped = source_image.crop((crop_left, crop_top, crop_right, crop_bottom))
                cropped = cropped.resize((crop_size, crop_size), Image.Resampling.LANCZOS)
                cropped.save(crop_path, quality=92)
                created_at = now_iso()
                row = {
                    "crop_id": crop_id,
                    "dataset_id": dataset_id,
                    "video_id": frame["video_id"],
                    "frame_id": frame["frame_id"],
                    "frame_path": frame["frame_path"],
                    "crop_path": str(crop_path),
                    "bbox_x1": f"{x1:.3f}",
                    "bbox_y1": f"{y1:.3f}",
                    "bbox_x2": f"{x2:.3f}",
                    "bbox_y2": f"{y2:.3f}",
                    "det_conf": f"{det_conf:.6f}",
                    "number_label": "",
                    "color_label": "",
                    "pattern_label": "",
                    "color_pattern_class": "",
                    "trainable": "false",
                    "quality": "unknown",
                    "label_source": "",
                    "pred_label": "",
                    "pred_conf": "",
                    "created_at": created_at,
                    "updated_at": created_at,
                }
                created.append(row)
                crop_rows.append(row)
    write_crops(dataset_dir, crop_rows)
    return {
        "created_count": len(created),
        "skipped_frame_count": skipped_frames,
        "message": f"Generated {len(created)} crop(s); skipped {skipped_frames} frame(s) with existing crops.",
        "crops": created,
    }


def update_crop_labels(payload: dict[str, object]) -> dict[str, object]:
    dataset_id = str(payload["dataset"])
    labels = payload.get("labels", [])
    if not isinstance(labels, list):
        raise ValueError("labels must be a list")
    dataset_dir = repo_view.dataset_path(dataset_id)
    rows = read_crops(dataset_dir)
    by_id = {row["crop_id"]: index for index, row in enumerate(rows)}
    updated_rows: list[dict[str, str]] = []
    for item in labels:
        if not isinstance(item, dict):
            continue
        crop_id = str(item.get("crop_id", ""))
        if crop_id not in by_id:
            raise ValueError(f"Unknown crop: {crop_id}")
        index = by_id[crop_id]
        if isinstance(item.get("restore"), dict):
            restored = {field: str(item["restore"].get(field, rows[index].get(field, "")) or "") for field in CROP_FIELDS}
            restored["updated_at"] = now_iso()
            rows[index] = restored
        else:
            rows[index] = apply_number_label(
                rows[index],
                str(item.get("number_label", "")),
                str(item.get("quality", "unknown")),
                str(item.get("label_source", "human")),
            )
        updated_rows.append(rows[index])
    write_crops(dataset_dir, rows)
    return {"ok": True, "crops": updated_rows}


def frame_lookup_by_dataset() -> dict[tuple[str, str], dict[str, str]]:
    lookup: dict[tuple[str, str], dict[str, str]] = {}
    for dataset_id in repo_view.dataset_ids():
        for frame in repo_view.frame_rows(dataset_id):
            lookup[(dataset_id, frame["frame_id"])] = frame
    return lookup


def collect_trainable_crops(dataset_ids: list[str] | None = None) -> list[dict[str, object]]:
    selected = set(dataset_ids or repo_view.dataset_ids())
    frame_lookup = frame_lookup_by_dataset()
    samples: list[dict[str, object]] = []
    for dataset_id in repo_view.dataset_ids():
        if dataset_id not in selected:
            continue
        dataset_dir = repo_view.dataset_path(dataset_id)
        for crop in read_crops(dataset_dir):
            if not crop_is_trainable(crop):
                continue
            crop_path = Path(crop["crop_path"])
            if not crop_path.exists():
                continue
            frame = frame_lookup.get((dataset_id, crop["frame_id"]), {})
            sample = {
                "dataset_id": dataset_id,
                "crop": crop,
                "crop_path": crop_path,
                "frame": frame,
            }
            samples.append(sample)
    return assign_training_splits(samples)


def assign_training_splits(samples: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, int], list[dict[str, object]]] = {}
    for sample in samples:
        crop = sample["crop"]
        frame = sample.get("frame") or {}
        timestamp = 0.0
        try:
            timestamp = float(frame.get("timestamp_sec", 0) if isinstance(frame, dict) else 0)
        except ValueError:
            timestamp = 0.0
        group_key = (
            str(crop.get("dataset_id", "")),
            str(crop.get("video_id", "")),
            int(timestamp // SEGMENT_SECONDS),
        )
        groups.setdefault(group_key, []).append(sample)

    sorted_groups = sorted(groups.items(), key=lambda item: item[0])
    if not sorted_groups:
        return samples
    val_count = 0 if len(sorted_groups) < 5 else max(1, round(len(sorted_groups) * 0.2))
    train_cutoff = len(sorted_groups) - val_count
    for group_index, (_, group_samples) in enumerate(sorted_groups):
        split = "val" if group_index >= train_cutoff else "train"
        for sample in group_samples:
            sample["training_split"] = split
    if len(sorted_groups) > 1 and not any(sample.get("training_split") == "val" for sample in samples):
        last_key, last_group = sorted_groups[-1]
        for sample in last_group:
            sample["training_split"] = "val"
    return samples


def summarize_training_samples(samples: list[dict[str, object]]) -> dict[str, object]:
    all_crop_count = 0
    labeled_crop_count = 0
    ignore_crop_count = 0
    number_counts: dict[str, int] = {}
    class_counts: dict[str, dict[str, int | str]] = {
        class_name: {"class_name": class_name, "count": 0, "train": 0, "val": 0}
        for class_name in TRAINING_CLASSES
    }
    for dataset_id in repo_view.dataset_ids():
        for crop in repo_view.crop_rows(dataset_id):
            all_crop_count += 1
            number_label = crop.get("number_label", "")
            if number_label:
                labeled_crop_count += 1
                number_counts[number_label] = number_counts.get(number_label, 0) + 1
            if number_label == "ignore" or crop.get("trainable") == "false":
                ignore_crop_count += 1
    for sample in samples:
        crop = sample["crop"]
        class_name = str(crop["color_pattern_class"])
        split = str(sample.get("training_split", ""))
        item = class_counts[class_name]
        item["count"] = int(item["count"]) + 1
        if split in {"train", "val"}:
            item[split] = int(item[split]) + 1

    class_list = [dict(value) for value in class_counts.values()]
    nonzero_counts = [int(item["count"]) for item in class_list if int(item["count"]) > 0]
    minimum_class_count = min(nonzero_counts) if nonzero_counts else 0
    warnings = []
    for item in class_list:
        count = int(item["count"])
        if count == 0:
            warnings.append(f"Warning: class {item['class_name']} has no trainable samples.")
        elif count < 30:
            warnings.append(f"Warning: class {item['class_name']} has only {count} samples. Validation metrics may be unreliable.")
    split_counts = {
        "train": sum(1 for sample in samples if sample.get("training_split") == "train"),
        "val": sum(1 for sample in samples if sample.get("training_split") == "val"),
    }
    return {
        "total_crop_count": all_crop_count,
        "labeled_crop_count": labeled_crop_count,
        "trainable_crop_count": len(samples),
        "ignore_crop_count": ignore_crop_count,
        "number_counts": [{"number_label": key, "count": value} for key, value in sorted(number_counts.items())],
        "class_counts": class_list,
        "split_counts": split_counts,
        "minimum_class_count": minimum_class_count,
        "meets_poc_minimum": bool(nonzero_counts) and minimum_class_count >= 30,
        "warnings": warnings,
    }


def training_preview() -> dict[str, object]:
    samples = collect_trainable_crops()
    return summarize_training_samples(samples)


def build_training_output_name(sample: dict[str, object], used_names: set[str]) -> str:
    crop = sample["crop"]
    source = Path(str(crop["crop_path"]))
    suffix = source.suffix or ".jpg"
    dataset_part = slugify(str(crop["dataset_id"]), "dataset")[:20]
    crop_part = slugify(str(crop["crop_id"]), "crop")[:36]
    digest = hashlib.sha1(f"{crop['dataset_id']}|{crop['crop_id']}".encode("utf-8")).hexdigest()[:8]
    output_name = f"{dataset_part}_{crop_part}_{digest}{suffix}"
    counter = 2
    while output_name in used_names:
        output_name = f"{dataset_part}_{crop_part}_{digest}_{counter}{suffix}"
        counter += 1
    used_names.add(output_name)
    return output_name


def write_classify_data_yaml(dataset_dir: Path) -> Path:
    yaml_path = dataset_dir / "data.yaml"
    class_lines = "\n".join(f"  {index}: {name}" for index, name in enumerate(TRAINING_CLASSES))
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {dataset_dir.resolve().as_posix()}",
                "train: train",
                "val: val",
                "",
                "names:",
                class_lines,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return yaml_path


def create_classify_dataset(export_name: str, dataset_ids: list[str] | None = None, export_root: Path | None = None) -> dict[str, object]:
    samples = collect_trainable_crops(dataset_ids)
    if not samples:
        raise RuntimeError("No trainable crops were found.")
    root = export_root or (TRAINING_DATASETS_ROOT / export_name)
    dataset_dir = root / "dataset"
    if dataset_dir.exists():
        raise RuntimeError(f"Training dataset already exists: {dataset_dir}")
    for split in ("train", "val"):
        for class_name in TRAINING_CLASSES:
            (dataset_dir / split / class_name).mkdir(parents=True, exist_ok=True)

    used_names: set[str] = set()
    manifest: list[dict[str, object]] = []
    split_counts = {"train": 0, "val": 0}
    class_counts = {class_name: {"train": 0, "val": 0} for class_name in TRAINING_CLASSES}
    for sample in samples:
        crop = sample["crop"]
        split = str(sample.get("training_split", "train"))
        class_name = str(crop["color_pattern_class"])
        output_name = build_training_output_name(sample, used_names)
        dest = dataset_dir / split / class_name / output_name
        shutil.copy2(Path(str(crop["crop_path"])), dest)
        split_counts[split] += 1
        class_counts[class_name][split] += 1
        manifest.append(
            {
                "output_image": str(dest),
                "training_split": split,
                "class_name": class_name,
                "number_label": crop.get("number_label", ""),
                "dataset_id": crop.get("dataset_id", ""),
                "video_id": crop.get("video_id", ""),
                "frame_id": crop.get("frame_id", ""),
                "crop_id": crop.get("crop_id", ""),
                "source_crop": crop.get("crop_path", ""),
            }
        )
    if split_counts["train"] == 0 or split_counts["val"] == 0:
        raise RuntimeError(f"Need at least one train and one val crop. Current split counts: {split_counts}")
    data_yaml = write_classify_data_yaml(dataset_dir)
    (root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "dataset_dir": str(dataset_dir),
        "data_yaml": str(data_yaml),
        "crop_count": len(manifest),
        "split_counts": split_counts,
        "class_counts": class_counts,
    }


def export_classify_dataset(payload: dict[str, object]) -> dict[str, object]:
    dataset_id = str(payload.get("dataset") or "")
    if not dataset_id:
        raise ValueError("dataset is required")
    export_id = slugify(str(payload.get("export_id") or f"classify_{time.strftime('%Y%m%d_%H%M%S')}"))
    dataset_dir = repo_view.dataset_path(dataset_id)
    export_root = dataset_dir / "exports" / export_id
    return create_classify_dataset(export_id, [dataset_id], export_root)


def latest_results_metrics(save_dir: Path) -> dict[str, float]:
    results_csv = save_dir / "results.csv"
    if not results_csv.exists():
        return {}
    try:
        rows = list(csv.DictReader(results_csv.open("r", newline="", encoding="utf-8")))
    except Exception:
        return {}
    if not rows:
        return {}
    metrics: dict[str, float] = {}
    for key, value in rows[-1].items():
        try:
            metrics[key.strip()] = float(str(value).strip())
        except (TypeError, ValueError):
            continue
    return metrics


train_lock = threading.Lock()
train_job: dict[str, object] = {
    "status": "idle",
    "message": "No training job yet.",
    "log": [],
    "progress": 0.0,
    "current_epoch": 0,
    "total_epochs": 0,
    "latest_metrics": {},
}


def update_train_job(**values: object) -> None:
    with train_lock:
        train_job.update(values)


def append_train_log(message: str) -> None:
    with train_lock:
        log = list(train_job.get("log", []))
        log.append(str(message))
        train_job["log"] = log[-120:]


def current_train_job() -> dict[str, object]:
    with train_lock:
        return dict(train_job)


def build_training_callbacks(run_name: str, total_epochs: int):
    def on_train_start(trainer) -> None:
        save_dir = Path(trainer.save_dir)
        update_train_job(
            status="running",
            message="Training classifier...",
            save_dir=str(save_dir),
            current_epoch=0,
            total_epochs=int(getattr(trainer, "epochs", total_epochs)),
            progress=0.0,
        )
        append_train_log(f"Output: {save_dir}")
        append_train_log(f"Device: {getattr(trainer, 'device', 'unknown')}")

    def on_fit_epoch_end(trainer) -> None:
        current_epoch = int(getattr(trainer, "epoch", -1)) + 1
        epoch_total = int(getattr(trainer, "epochs", total_epochs))
        save_dir = Path(trainer.save_dir)
        metrics = latest_results_metrics(save_dir)
        progress = min(100.0, max(0.0, current_epoch * 100.0 / max(1, epoch_total)))
        update_train_job(
            status="running",
            message=f"Epoch {current_epoch}/{epoch_total}",
            current_epoch=current_epoch,
            total_epochs=epoch_total,
            progress=progress,
            latest_metrics=metrics,
        )
        append_train_log(f"Epoch {current_epoch}/{epoch_total} complete")

    return {
        "on_train_start": on_train_start,
        "on_fit_epoch_end": on_fit_epoch_end,
    }


def train_worker(payload: dict[str, object]) -> None:
    try:
        run_name = slugify(str(payload.get("name") or f"classify_train_{time.strftime('%Y%m%d_%H%M%S')}"))
        update_train_job(status="preparing", message="Building classify dataset...", progress=0.0, log=[])
        dataset_info = create_classify_dataset(run_name)
        append_train_log(f"Dataset: {dataset_info['dataset_dir']}")
        append_train_log(f"Crops: {dataset_info['crop_count']}")

        model_id = str(payload.get("model_id") or default_classifier_model_id())
        model_ref = assert_allowed_model(model_id, scan_classifiers())
        model = load_yolo_model(model_ref)
        epochs = int(payload.get("epochs", 20))
        train_args: dict[str, object] = {
            "data": str(dataset_info["dataset_dir"]),
            "epochs": epochs,
            "imgsz": int(payload.get("imgsz", DEFAULT_CROP_SIZE)),
            "batch": int(payload.get("batch", 32)),
            "project": str(LOCAL_RUNS_ROOT),
            "name": run_name,
            "exist_ok": False,
            "verbose": False,
        }
        device = str(payload.get("device") or "auto").strip().lower()
        if device and device != "auto":
            train_args["device"] = device
        elif torch_cuda_available():
            train_args["device"] = "0"
        else:
            train_args["device"] = "cpu"
            append_train_log("CUDA is not available. Falling back to CPU.")

        callbacks = build_training_callbacks(run_name, epochs)
        for event, callback in callbacks.items():
            model.add_callback(event, callback)
        update_train_job(status="running", message="Starting classifier training...", total_epochs=epochs, current_epoch=0)
        append_train_log(f"Starting from model: {model_ref}")
        results = model.train(**train_args)
        save_dir = Path(getattr(getattr(results, "trainer", None), "save_dir", LOCAL_RUNS_ROOT / run_name))
        update_train_job(
            status="done",
            message=f"Training complete: {save_dir}",
            progress=100.0,
            current_epoch=epochs,
            total_epochs=epochs,
            save_dir=str(save_dir),
            latest_metrics=latest_results_metrics(save_dir),
            dataset=dataset_info,
        )
        append_train_log(f"Finished: {save_dir}")
        best_model = save_dir / "weights" / "best.pt"
        if best_model.exists():
            append_train_log(f"Best model: {best_model}")
    except Exception as exc:
        update_train_job(status="error", message=str(exc), traceback=traceback.format_exc())
        append_train_log(str(exc))


def start_training(payload: dict[str, object]) -> dict[str, object]:
    with train_lock:
        if train_job.get("status") in {"preparing", "running"}:
            raise RuntimeError("A training job is already running.")
    update_train_job(
        status="preparing",
        message="Queued classifier training...",
        log=[],
        progress=0.0,
        current_epoch=0,
        total_epochs=int(payload.get("epochs", 20)),
        latest_metrics={},
    )
    thread = threading.Thread(target=train_worker, args=(dict(payload),), daemon=True)
    thread.start()
    return current_train_job()


def predict_crops(payload: dict[str, object]) -> dict[str, object]:
    dataset_id = str(payload["dataset"])
    model_id = str(payload.get("model_id") or default_classifier_model_id())
    model_ref = assert_predict_classifier(model_id)
    crop_ids = payload.get("crop_ids", [])
    if not isinstance(crop_ids, list) or not crop_ids:
        raise ValueError("crop_ids must be a non-empty list")
    conf_threshold = float(payload.get("conf_threshold", DEFAULT_CLASSIFY_CONF_THRESHOLD))
    imgsz = int(payload.get("imgsz", DEFAULT_CROP_SIZE))
    rows = read_crops(repo_view.dataset_path(dataset_id))
    row_by_id = {row["crop_id"]: row for row in rows}
    paths: list[Path] = []
    selected_rows: list[dict[str, str]] = []
    for crop_id in crop_ids:
        crop_id_str = str(crop_id)
        if crop_id_str not in row_by_id:
            continue
        path = Path(row_by_id[crop_id_str]["crop_path"])
        if path.exists():
            paths.append(path)
            selected_rows.append(row_by_id[crop_id_str])
    if not paths:
        raise ValueError("No crop images were found for prediction.")

    model = load_yolo_model(model_ref)
    results = model.predict(source=[str(path) for path in paths], imgsz=imgsz, verbose=False)
    response: list[dict[str, object]] = []
    updated_at = now_iso()
    for row, result in zip(selected_rows, results):
        class_name = ""
        cls_conf = 0.0
        if getattr(result, "probs", None) is not None:
            top1 = int(result.probs.top1)
            cls_conf = float(result.probs.top1conf)
            names = getattr(result, "names", {}) or {}
            class_name = str(names.get(top1, top1))
        status = "ok" if class_name in COLOR_PATTERN_TO_NUMBER and cls_conf >= conf_threshold else "uncertain"
        number = COLOR_PATTERN_TO_NUMBER[class_name] if status == "ok" else None
        row["pred_label"] = class_name
        row["pred_conf"] = f"{cls_conf:.6f}"
        row["updated_at"] = updated_at
        response.append(
            {
                "crop_id": row["crop_id"],
                "bbox": [
                    float(row["bbox_x1"]),
                    float(row["bbox_y1"]),
                    float(row["bbox_x2"]),
                    float(row["bbox_y2"]),
                ],
                "det_conf": float(row["det_conf"] or 0),
                "class_name": class_name,
                "number": number,
                "cls_conf": cls_conf,
                "status": status,
            }
        )
    write_crops(repo_view.dataset_path(dataset_id), rows)
    return {"results": response}


def send_json(handler: BaseHTTPRequestHandler, data: object, status: int = 200) -> None:
    body = json.dumps(data).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def send_text(handler: BaseHTTPRequestHandler, text: str, content_type: str = "text/html; charset=utf-8") -> None:
    body = text.encode("utf-8")
    handler.send_response(200)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def send_file(handler: BaseHTTPRequestHandler, path: Path) -> None:
    suffix = path.suffix.lower()
    content_type = "image/jpeg"
    if suffix == ".png":
        content_type = "image/png"
    elif suffix == ".webp":
        content_type = "image/webp"
    body = path.read_bytes()
    handler.send_response(200)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        safe_print(f"{self.address_string()} - {fmt % args}")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path == "/":
                send_text(self, INDEX_HTML)
            elif parsed.path == "/api/datasets":
                send_json(self, {"datasets": repo_view.list_datasets()})
            elif parsed.path == "/api/frames":
                dataset_id = query["dataset"][0]
                video_id = query.get("video_id", [""])[0] or None
                send_json(self, {"frames": repo_view.list_frames(dataset_id, video_id)})
            elif parsed.path == "/api/crops":
                dataset_id = query["dataset"][0]
                frame_id = query.get("frame_id", [""])[0] or None
                send_json(self, {"crops": repo_view.list_crops(dataset_id, frame_id)})
            elif parsed.path == "/api/models/ball-detectors":
                models = scan_ball_detectors()
                send_json(self, {"models": models, "default_model": models[0]["id"] if models else ""})
            elif parsed.path == "/api/models/classifiers":
                models = scan_classifiers()
                send_json(self, {"models": models, "default_model": default_classifier_model_id()})
            elif parsed.path == "/api/label-stats":
                send_json(self, {"summary": training_preview()})
            elif parsed.path == "/api/import/status":
                send_json(self, {"job": current_import_job()})
            elif parsed.path == "/api/train/preview":
                send_json(self, {"summary": training_preview()})
            elif parsed.path == "/api/train/status":
                send_json(self, {"job": current_train_job()})
            elif parsed.path == "/frame":
                send_file(self, repo_view.frame_path(query["dataset"][0], query["frame_id"][0]))
            elif parsed.path == "/crop":
                send_file(self, repo_view.crop_path(query["dataset"][0], query["crop_id"][0]))
            else:
                send_json(self, {"error": "not found"}, status=404)
        except Exception as exc:
            send_json(self, {"error": str(exc), "traceback": traceback.format_exc()}, status=500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/import-video-upload":
                result = import_uploaded_video(self, parse_qs(parsed.query))
                send_json(self, result)
                return
            payload = read_json_body(self)
            if parsed.path == "/api/generate-crops":
                send_json(self, generate_ball_crops(payload))
            elif parsed.path == "/api/crop-labels":
                send_json(self, update_crop_labels(payload))
            elif parsed.path == "/api/export/classify-dataset":
                send_json(self, export_classify_dataset(payload))
            elif parsed.path == "/api/predict/crops":
                send_json(self, predict_crops(payload))
            elif parsed.path == "/api/train":
                send_json(self, {"job": start_training(payload)})
            else:
                send_json(self, {"error": "not found"}, status=404)
        except Exception as exc:
            send_json(self, {"error": str(exc), "traceback": traceback.format_exc()}, status=500)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the pool ball number recognition labeling tool.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8788)
    args = parser.parse_args()

    DATASETS_ROOT.mkdir(parents=True, exist_ok=True)
    LOCAL_RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    TRAINING_DATASETS_ROOT.mkdir(parents=True, exist_ok=True)
    ULTRALYTICS_CONFIG.mkdir(parents=True, exist_ok=True)
    IMPORT_UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)

    repaired_frames = repair_legacy_frame_paths()
    if repaired_frames:
        safe_print(f"Repaired {repaired_frames} legacy long frame path(s).")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    safe_print(f"Number labeler running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
