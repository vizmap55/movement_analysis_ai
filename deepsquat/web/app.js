const STALL_MS = 3000;
const MAX_IN_FLIGHT = 2;
const RECONNECT_MS = 2000;
const NOTICE_MS = 3500;
const FPS_WINDOW_MS = 1000;
const TICK_DEG = 10;

const TIPS = {
  side: [
    "몸의 옆면이 카메라를 향하도록 서세요.",
    "머리부터 발끝까지 화면에 들어오도록 2~3m 떨어지세요.",
    "카메라는 허리 높이에 두고, 화면에 다른 사람이 없으면 더 정확해요.",
  ],
  front: [
    "몸의 정면이 카메라를 향하도록 서세요.",
    "머리부터 발끝까지 화면에 들어오도록 2~3m 떨어지세요.",
    "발은 어깨너비로 벌리고, 카메라는 허리 높이에 두세요.",
  ],
};

const COLORS = {
  bone: "#deecfa",
  joint: "#2b6cb0",
  measure: "#5b9be0",
  measureFill: "rgba(43, 108, 176, 0.28)",
  error: "#e5383b",
  errorFill: "rgba(229, 56, 59, 0.28)",
  ok: "#3ccf8e",
  shadow: "rgba(26, 38, 51, 0.6)",
};

const VERDICT_LABELS = { pass: "통과", fail: "교정 필요", unknown: "판정 불가" };

const $ = (id) => document.getElementById(id);

const els = {
  frame: $("frame"),
  video: $("video"),
  overlay: $("overlay"),
  cue: $("cue"),
  hud: $("hud"),
  repCount: $("rep-count"),
  phaseLabel: $("phase-label"),
  kneeReadout: $("knee-readout"),
  fps: $("fps"),
  placeholder: $("placeholder"),
  tips: $("tips"),
  cameraError: $("camera-error"),
  cameraBtn: $("camera-btn"),
  fileInput: $("file-input"),
  endSetBtn: $("end-set-btn"),
  banner: $("connection-banner"),
  liveHint: $("live-hint"),
  liveList: $("live-list"),
  coachSection: $("coach-section"),
  coach: $("coach"),
  repsEmpty: $("reps-empty"),
  repList: $("rep-list"),
  repTemplate: $("rep-template"),
  viewButtons: document.querySelectorAll(".segmented button"),
};

const state = {
  config: null,
  view: "side",
  ws: null,
  source: null,
  stream: null,
  objectUrl: null,
  running: false,
  inFlight: 0,
  sentAt: 0,
  repCount: 0,
  setFinished: false,
  timedCue: null,
  cueTimer: null,
  liveRows: {},
  fpsFrames: 0,
  fpsStamp: performance.now(),
};

const ctx = els.overlay.getContext("2d");
const capture = document.createElement("canvas");
const captureCtx = capture.getContext("2d");

function segmentKey(a, b) {
  return a < b ? `${a}-${b}` : `${b}-${a}`;
}

function sendControl(message) {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify(message));
  }
}

function connect() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${protocol}://${location.host}/ws`);
  state.ws = ws;
  ws.onopen = () => {
    els.banner.hidden = true;
    state.inFlight = 0;
    sendControl({ type: "view", view: state.view });
  };
  ws.onmessage = (event) => handleMessage(JSON.parse(event.data));
  ws.onclose = () => {
    state.inFlight = 0;
    els.banner.textContent =
      "서버와 연결이 끊겼어요. 터미널에서 python -m deepsquat 이 실행 중인지 확인하세요. 다시 연결하는 중…";
    els.banner.hidden = false;
    setTimeout(connect, RECONNECT_MS);
  };
}

function handleMessage(message) {
  switch (message.type) {
    case "frame":
      onFrame(message);
      break;
    case "rep":
      onRep(message);
      break;
    case "set_end":
      onSetEnd(message);
      break;
    case "coach":
      onCoach(message);
      break;
    case "status":
      state.view = message.view;
      renderViewButtons();
      break;
    case "notice":
      setTimedCue(message.message, "info", NOTICE_MS);
      break;
    case "error":
      setTimedCue(message.message, "error", NOTICE_MS);
      break;
  }
}

function fitFrame() {
  const width = els.video.videoWidth || 16;
  const height = els.video.videoHeight || 9;
  const ratio = width / height;
  const stage = els.frame.parentElement;
  const style = getComputedStyle(stage);
  const availWidth = stage.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
  const availHeight = stage.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom);
  const stacked = window.matchMedia("(max-width: 960px)").matches;
  let w = availWidth;
  let h = w / ratio;
  if (!stacked && h > availHeight) {
    h = availHeight;
    w = h * ratio;
  }
  els.frame.style.width = `${Math.floor(w)}px`;
  els.frame.style.height = `${Math.floor(h)}px`;
}

function setView(view) {
  state.view = view;
  renderViewButtons();
  renderTips();
  buildLiveRows();
}

function renderViewButtons() {
  els.viewButtons.forEach((button) => {
    button.setAttribute("aria-checked", String(button.dataset.view === state.view));
  });
  if (Object.keys(state.liveRows).join() !== state.config.checks[state.view].map((c) => c.key).join()) {
    renderTips();
    buildLiveRows();
  }
}

function renderTips() {
  els.tips.replaceChildren(
    ...TIPS[state.view].map((tip) => {
      const li = document.createElement("li");
      li.textContent = tip;
      return li;
    }),
  );
}

function buildLiveRows() {
  state.liveRows = {};
  const items = state.config.checks[state.view].map((check) => {
    const li = document.createElement("li");
    li.className = "live-item";
    const name = document.createElement("span");
    name.className = "live-name";
    name.textContent = check.title;
    const value = document.createElement("span");
    value.className = "live-value";
    value.textContent = "–";
    const rule = document.createElement("span");
    rule.className = "live-rule";
    rule.textContent = ruleText(check.key);
    li.append(name, value, rule);
    state.liveRows[check.key] = { li, value };
    return li;
  });
  els.liveList.replaceChildren(...items);
}

function kneeLevel(value) {
  const percent = Math.round(Math.abs(value) * 100);
  if (percent === 0) return "무릎 높이";
  return `무릎보다 ${percent}% ${value > 0 ? "아래" : "위"}`;
}

function ruleText(key) {
  const t = state.config.thresholds;
  if (key === "depth") return `가장 낮은 지점에서 엉덩이가 ${kneeLevel(t.depth)}까지 내려가야 해요`;
  if (key === "torso_lean") return `가장 낮은 지점에서 상체 기울기 ${t.torso_lean}° 이하`;
  return `무릎 간격이 발목 간격의 ${t.knee_valgus.toFixed(2)}배 이상`;
}

function liveValue(key, metrics) {
  if (!metrics) return "–";
  if (key === "depth") {
    const v = metrics.hip_below_knee;
    return v === null ? "–" : kneeLevel(v);
  }
  if (key === "torso_lean") {
    return metrics.torso_lean === null ? "–" : `${Math.round(metrics.torso_lean)}°`;
  }
  return metrics.knee_ankle_ratio === null ? "–" : `${metrics.knee_ankle_ratio.toFixed(2)}배`;
}

function renderLive(message) {
  if (!message) {
    els.liveHint.textContent = "카메라를 켜면 여기에 실시간 측정값이 보여요.";
    els.liveHint.hidden = false;
    buildLiveRows();
    return;
  }
  const person = Boolean(message.keypoints);
  els.liveHint.hidden = person;
  els.liveHint.textContent = "몸 전체가 화면에 보이게 서 주세요.";
  for (const [key, row] of Object.entries(state.liveRows)) {
    row.value.textContent = liveValue(key, person ? message.metrics : null);
    row.li.classList.toggle("is-bad", message.live.includes(key));
  }
}

function setTimedCue(text, kind, duration) {
  state.timedCue = { text, kind, until: performance.now() + duration };
  clearTimeout(state.cueTimer);
  state.cueTimer = setTimeout(() => renderCue(null), duration + 50);
  renderCue(null);
}

function renderCue(message) {
  let text = null;
  let kind = "info";
  const now = performance.now();
  if (message && message.live.length) {
    text = state.config.live_messages[message.live[0]];
    kind = "error";
  } else if (state.timedCue && now < state.timedCue.until) {
    ({ text, kind } = state.timedCue);
  } else if (message && state.running && !message.keypoints) {
    text = "몸 전체가 화면에 보이게 서 주세요";
  }
  els.cue.hidden = !text;
  if (text) {
    els.cue.textContent = text;
    els.cue.className = `cue is-${kind}`;
  }
}

function onFrame(message) {
  state.inFlight = Math.max(0, state.inFlight - 1);
  drawOverlay(message);
  renderLive(message);
  renderCue(message);
  if (message.rep_count !== state.repCount) {
    state.repCount = message.rep_count;
    els.repCount.textContent = String(message.rep_count);
    els.repCount.classList.remove("bump");
    void els.repCount.offsetWidth;
    els.repCount.classList.add("bump");
  }
  els.phaseLabel.textContent = state.config.phases[message.phase];
  const knee = message.metrics ? message.metrics.knee_angle : null;
  els.kneeReadout.textContent = knee === null ? "" : `무릎 ${Math.round(knee)}°`;
  state.fpsFrames += 1;
  const now = performance.now();
  if (now - state.fpsStamp >= FPS_WINDOW_MS) {
    els.fps.textContent = `${Math.round((state.fpsFrames * 1000) / (now - state.fpsStamp))} FPS`;
    state.fpsFrames = 0;
    state.fpsStamp = now;
  }
}

function onRep(message) {
  if (state.setFinished) {
    els.repList.replaceChildren();
    els.coachSection.hidden = true;
    state.setFinished = false;
  }
  addRepCard(message);
  const duration = state.config.highlight_sec * 1000;
  if (message.verdict === "pass") {
    setTimedCue(`${message.index}회 통과`, "ok", duration);
  } else if (message.verdict === "fail") {
    const titles = message.checks.filter((c) => c.verdict === "fail").map((c) => c.title).join(", ");
    setTimedCue(`${message.index}회: ${titles} 교정 필요`, "error", duration);
  } else {
    setTimedCue(`${message.index}회: 판정하지 못했어요`, "info", duration);
  }
}

function addRepCard(message) {
  const node = els.repTemplate.content.firstElementChild.cloneNode(true);
  node.classList.add(`is-${message.verdict}`, "is-new");
  node.querySelector(".rep-index").textContent = `#${message.index}`;
  node.querySelector(".rep-verdict").textContent = VERDICT_LABELS[message.verdict];
  node.querySelector(".rep-time").textContent = `${message.duration_sec.toFixed(1)}초`;
  const list = node.querySelector(".rep-checks");
  if (!message.checks.length) {
    const li = document.createElement("li");
    li.className = "check-detail";
    li.textContent = "이 촬영 방향에서 켜져 있는 판정 항목이 없어요.";
    list.append(li);
  }
  for (const check of message.checks) {
    const li = document.createElement("li");
    li.className = `check is-${check.verdict}`;
    const title = document.createElement("div");
    title.className = "check-title";
    title.textContent = check.title;
    const detail = document.createElement("p");
    detail.className = "check-detail";
    detail.textContent = check.detail;
    li.append(title, detail);
    if (check.cue) {
      const cue = document.createElement("p");
      cue.className = "check-cue";
      cue.textContent = check.cue;
      li.append(cue);
    }
    list.append(li);
  }
  const image = node.querySelector(".rep-keyframe");
  if (message.verdict === "fail" && message.keyframe) {
    image.src = message.keyframe;
    image.alt = `${message.index}번째 반복의 가장 낮은 지점. 빨간 선이 기준을 벗어난 부위예요.`;
    image.hidden = false;
  }
  els.repList.prepend(node);
  els.repsEmpty.hidden = true;
}

function onSetEnd(message) {
  state.setFinished = true;
  state.repCount = 0;
  els.coachSection.hidden = false;
  const unknown = message.unknown_count ? `, ${message.unknown_count}회 판정 불가` : "";
  const result = `${message.rep_count}회 중 ${message.pass_count}회 통과${unknown}`;
  const pending = document.createElement("p");
  pending.className = "coach-pending";
  pending.textContent = `세트가 끝났어요. ${result}. 코칭을 준비하고 있어요…`;
  els.coach.replaceChildren(pending);
  setTimedCue(`세트 종료: ${result}`, "info", NOTICE_MS);
}

function onCoach(message) {
  els.coachSection.hidden = false;
  const parts = [];
  const source = document.createElement("span");
  source.className = "coach-source";
  source.textContent = message.source === "gemini" ? "Gemini 코칭" : "규칙 기반 요약";
  parts.push(source);
  const summary = document.createElement("p");
  summary.className = "coach-summary";
  summary.textContent = message.summary;
  parts.push(summary);
  if (message.reps.length) {
    const list = document.createElement("ul");
    list.className = "coach-reps";
    for (const rep of message.reps) {
      const li = document.createElement("li");
      li.append(`#${rep.rep} ${rep.explanation}`);
      const cue = document.createElement("span");
      cue.className = "coach-cue";
      cue.textContent = rep.cue;
      li.append(cue);
      list.append(li);
    }
    parts.push(list);
  }
  const tip = document.createElement("p");
  tip.className = "coach-tip";
  tip.textContent = `다음 세트: ${message.next_set_tip}`;
  parts.push(tip);
  if (message.note) {
    const note = document.createElement("p");
    note.className = "coach-note";
    note.textContent = message.note;
    parts.push(note);
  }
  if (message.saved) {
    const saved = document.createElement("p");
    saved.className = "coach-saved";
    saved.textContent = `기록 저장: ${message.saved.split(/[\\/]/).slice(-2).join("/")}`;
    parts.push(saved);
  }
  if (message.save_error) {
    const failed = document.createElement("p");
    failed.className = "coach-note";
    failed.textContent = message.save_error;
    parts.push(failed);
  }
  els.coach.replaceChildren(...parts);
}

function resizeOverlay() {
  const rect = els.overlay.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const width = Math.round(rect.width * dpr);
  const height = Math.round(rect.height * dpr);
  if (els.overlay.width !== width || els.overlay.height !== height) {
    els.overlay.width = width;
    els.overlay.height = height;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return rect;
}

function clearOverlay() {
  const rect = resizeOverlay();
  ctx.clearRect(0, 0, rect.width, rect.height);
}

function label(text, x, y, color, size = 15) {
  ctx.save();
  ctx.translate(x, y);
  if (els.frame.classList.contains("mirrored")) ctx.scale(-1, 1);
  ctx.font = `700 ${size}px Bahnschrift, "Malgun Gothic", sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.lineWidth = 4;
  ctx.strokeStyle = COLORS.shadow;
  ctx.strokeText(text, 0, 0);
  ctx.fillStyle = color;
  ctx.fillText(text, 0, 0);
  ctx.restore();
}

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function sweep(from, to) {
  let diff = to - from;
  while (diff > Math.PI) diff -= 2 * Math.PI;
  while (diff <= -Math.PI) diff += 2 * Math.PI;
  return diff;
}

function drawGoniometer(center, startAngle, diff, radius, color, fill, text) {
  ctx.beginPath();
  ctx.moveTo(center.x, center.y);
  ctx.arc(center.x, center.y, radius, startAngle, startAngle + diff, diff < 0);
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.beginPath();
  ctx.arc(center.x, center.y, radius, startAngle, startAngle + diff, diff < 0);
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.stroke();
  const step = (TICK_DEG * Math.PI) / 180;
  const ticks = Math.floor(Math.abs(diff) / step);
  ctx.lineWidth = 1.5;
  for (let i = 1; i <= ticks; i += 1) {
    const angle = startAngle + Math.sign(diff) * step * i;
    const inner = i % 3 === 0 ? radius * 0.72 : radius * 0.84;
    ctx.beginPath();
    ctx.moveTo(center.x + Math.cos(angle) * inner, center.y + Math.sin(angle) * inner);
    ctx.lineTo(center.x + Math.cos(angle) * radius, center.y + Math.sin(angle) * radius);
    ctx.stroke();
  }
  const mid = startAngle + diff / 2;
  label(text, center.x + Math.cos(mid) * (radius + 20), center.y + Math.sin(mid) * (radius + 20), color);
}

function dashedLine(a, b, color, width = 2) {
  ctx.save();
  ctx.setLineDash([7, 6]);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x, b.y);
  ctx.stroke();
  ctx.restore();
}

function drawSideGuides(points, message, visible) {
  const metrics = message.metrics;
  if (!metrics || !metrics.leg) return;
  const [shoulder, hip, knee, ankle] = state.config.legs[metrics.leg];
  const bad = new Set(message.live);
  if (visible(hip) && visible(knee) && metrics.hip_below_knee !== null && message.phase !== "standing") {
    const thigh = distance(points[hip], points[knee]);
    const target = state.config.thresholds.depth;
    const y = points[knee].y + target * thigh;
    const color = metrics.hip_below_knee >= target ? COLORS.ok : COLORS.bone;
    dashedLine({ x: points[knee].x - thigh, y }, { x: points[knee].x + thigh, y }, color);
  }
  if (visible(shoulder) && visible(hip) && metrics.torso_lean !== null) {
    const torso = distance(points[shoulder], points[hip]);
    const color = bad.has("torso_lean") ? COLORS.error : COLORS.measure;
    const fill = bad.has("torso_lean") ? COLORS.errorFill : COLORS.measureFill;
    dashedLine(points[hip], { x: points[hip].x, y: points[hip].y - torso }, COLORS.bone, 1.5);
    const up = -Math.PI / 2;
    const toShoulder = Math.atan2(points[shoulder].y - points[hip].y, points[shoulder].x - points[hip].x);
    drawGoniometer(points[hip], up, sweep(up, toShoulder), Math.max(22, torso * 0.32), color, fill, `상체 ${Math.round(metrics.torso_lean)}°`);
  }
  if (visible(hip) && visible(knee) && visible(ankle) && metrics.knee_angle !== null) {
    const toHip = Math.atan2(points[hip].y - points[knee].y, points[hip].x - points[knee].x);
    const toAnkle = Math.atan2(points[ankle].y - points[knee].y, points[ankle].x - points[knee].x);
    const radius = Math.min(80, Math.max(20, 0.42 * Math.min(distance(points[hip], points[knee]), distance(points[ankle], points[knee]))));
    drawGoniometer(points[knee], toHip, sweep(toHip, toAnkle), radius, COLORS.measure, COLORS.measureFill, `${Math.round(metrics.knee_angle)}°`);
  }
}

function drawFrontGuides(points, message, visible) {
  const metrics = message.metrics;
  const { left, right } = state.config.legs;
  const [lk, rk, la, ra] = [left[2], right[2], left[3], right[3]];
  if (!metrics || ![lk, rk, la, ra].every(visible) || metrics.knee_ankle_ratio === null) return;
  const color = message.live.includes("knee_valgus") ? COLORS.error : COLORS.measure;
  dashedLine(points[lk], points[rk], color, 2.5);
  dashedLine(points[la], points[ra], COLORS.bone, 1.5);
  const midX = (points[lk].x + points[rk].x) / 2;
  const midY = Math.min(points[lk].y, points[rk].y) - 18;
  label(`${metrics.knee_ankle_ratio.toFixed(2)}배`, midX, midY, color);
}

function drawOverlay(message) {
  const rect = resizeOverlay();
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (!message.keypoints) return;
  const scale = rect.width / message.w;
  const minScore = state.config.min_score;
  const points = message.keypoints.map(([x, y, score]) => ({ x: x * scale, y: y * scale, score }));
  const visible = (i) => points[i].score >= minScore;
  const red = new Set(message.highlight.map(([a, b]) => segmentKey(a, b)));

  if (state.view === "side") drawSideGuides(points, message, visible);
  else drawFrontGuides(points, message, visible);

  ctx.lineCap = "round";
  for (const [a, b] of state.config.skeleton) {
    if (!visible(a) || !visible(b)) continue;
    const bad = red.has(segmentKey(a, b));
    ctx.beginPath();
    ctx.moveTo(points[a].x, points[a].y);
    ctx.lineTo(points[b].x, points[b].y);
    ctx.strokeStyle = COLORS.shadow;
    ctx.lineWidth = bad ? 11 : 7;
    ctx.stroke();
    ctx.strokeStyle = bad ? COLORS.error : COLORS.bone;
    ctx.lineWidth = bad ? 7 : 4;
    ctx.stroke();
  }
  for (const point of points) {
    if (point.score < minScore) continue;
    ctx.beginPath();
    ctx.arc(point.x, point.y, 4.5, 0, 2 * Math.PI);
    ctx.fillStyle = COLORS.joint;
    ctx.fill();
    ctx.strokeStyle = COLORS.bone;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}

function sendFrame() {
  const ws = state.ws;
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  if (state.inFlight >= MAX_IN_FLIGHT) {
    if (performance.now() - state.sentAt < STALL_MS) return;
    state.inFlight = 0;
  }
  const videoWidth = els.video.videoWidth;
  const videoHeight = els.video.videoHeight;
  if (!videoWidth || !videoHeight) return;
  const width = Math.min(state.config.frame_width, videoWidth);
  const height = Math.round((videoHeight * width) / videoWidth);
  if (capture.width !== width || capture.height !== height) {
    capture.width = width;
    capture.height = height;
  }
  captureCtx.drawImage(els.video, 0, 0, width, height);
  state.inFlight += 1;
  state.sentAt = performance.now();
  capture.toBlob(
    (blob) => {
      if (blob && ws.readyState === WebSocket.OPEN && state.running) ws.send(blob);
      else state.inFlight = Math.max(0, state.inFlight - 1);
    },
    "image/jpeg",
    state.config.jpeg_quality,
  );
}

function scheduleNext() {
  if (!state.running) return;
  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
    els.video.requestVideoFrameCallback(onVideoFrame);
  } else {
    requestAnimationFrame(onVideoFrame);
  }
}

function onVideoFrame() {
  if (!state.running) return;
  sendFrame();
  scheduleNext();
}

function beginRun() {
  state.running = true;
  state.inFlight = 0;
  state.repCount = 0;
  els.repCount.textContent = "0";
  sendControl({ type: "reset" });
  els.placeholder.hidden = true;
  els.cameraError.hidden = true;
  els.hud.hidden = false;
  els.fps.hidden = false;
  els.fps.textContent = "";
  els.endSetBtn.disabled = false;
  fitFrame();
  scheduleNext();
}

function finishFile() {
  state.running = false;
  state.inFlight = 0;
  sendControl({ type: "end_set" });
  els.fps.hidden = true;
  els.endSetBtn.disabled = true;
}

function stopSource() {
  if (state.running && state.repCount > 0) sendControl({ type: "end_set" });
  state.running = false;
  state.inFlight = 0;
  if (state.stream) {
    state.stream.getTracks().forEach((track) => track.stop());
    state.stream = null;
  }
  els.video.pause();
  els.video.srcObject = null;
  els.video.removeAttribute("src");
  els.video.load();
  if (state.objectUrl) {
    URL.revokeObjectURL(state.objectUrl);
    state.objectUrl = null;
  }
  state.source = null;
  els.frame.classList.remove("mirrored");
  els.placeholder.hidden = false;
  els.hud.hidden = true;
  els.fps.hidden = true;
  els.endSetBtn.disabled = true;
  els.cameraBtn.textContent = "카메라 켜기";
  els.cameraBtn.setAttribute("aria-pressed", "false");
  clearOverlay();
  renderLive(null);
  renderCue(null);
  fitFrame();
}

function cameraErrorMessage(error) {
  if (!navigator.mediaDevices) {
    return "카메라는 http://127.0.0.1 또는 http://localhost 주소로 접속했을 때만 켤 수 있어요.";
  }
  switch (error && error.name) {
    case "NotAllowedError":
      return "카메라 권한이 거부됐어요. 주소창 왼쪽의 아이콘을 눌러 카메라를 허용한 뒤 다시 눌러 주세요.";
    case "NotFoundError":
      return "연결된 카메라를 찾지 못했어요. 웹캠이 연결되어 있는지 확인하세요.";
    case "NotReadableError":
      return "다른 프로그램이 카메라를 쓰고 있어요. 화상회의 앱 등을 닫고 다시 눌러 주세요.";
    default:
      return `카메라를 켜지 못했어요 (${error && error.name ? error.name : "알 수 없는 오류"}).`;
  }
}

async function startCamera() {
  stopSource();
  try {
    if (!navigator.mediaDevices) throw new Error("insecure");
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    state.stream = stream;
    state.source = "camera";
    els.video.srcObject = stream;
    els.frame.classList.toggle("mirrored", state.config.mirror_webcam);
    await els.video.play();
    els.cameraBtn.textContent = "카메라 끄기";
    els.cameraBtn.setAttribute("aria-pressed", "true");
    beginRun();
  } catch (error) {
    stopSource();
    els.cameraError.textContent = cameraErrorMessage(error);
    els.cameraError.hidden = false;
  }
}

async function startFile(file) {
  stopSource();
  state.objectUrl = URL.createObjectURL(file);
  state.source = "file";
  els.video.src = state.objectUrl;
  try {
    await els.video.play();
    beginRun();
  } catch (error) {
    stopSource();
    els.cameraError.textContent = "이 영상 파일을 재생하지 못했어요. mp4 또는 webm 파일을 사용해 보세요.";
    els.cameraError.hidden = false;
  }
}

function bindEvents() {
  els.cameraBtn.addEventListener("click", () => {
    if (state.source === "camera") stopSource();
    else startCamera();
  });
  els.fileInput.addEventListener("change", () => {
    const [file] = els.fileInput.files;
    if (file) startFile(file);
    els.fileInput.value = "";
  });
  els.endSetBtn.addEventListener("click", () => sendControl({ type: "end_set" }));
  els.viewButtons.forEach((button) => {
    button.addEventListener("click", () => {
      if (button.dataset.view === state.view) return;
      setView(button.dataset.view);
      sendControl({ type: "view", view: state.view });
    });
  });
  els.video.addEventListener("loadedmetadata", fitFrame);
  els.video.addEventListener("ended", () => {
    if (state.source === "file" && state.running) finishFile();
  });
  window.addEventListener("resize", fitFrame);
}

async function init() {
  const response = await fetch("/api/config");
  state.config = await response.json();
  setView(state.config.view);
  bindEvents();
  fitFrame();
  connect();
}

init();
