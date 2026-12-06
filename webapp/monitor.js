/* Burn monitor replay. Reads window.MONITOR (from monitor_data.js, written by
   export_monitor.py) and replays one flight window by window: the fire call, the
   AI routing and tool calls, spread direction over the rolling 10-min memory,
   alerts, and the end-of-burn report. Each flight is its own unit (direction and
   memory never cross a flight). Pause on a window and "Play decision" to watch
   that window's cascade step through. Only reads saved pipeline output. */
(function () {
  "use strict";
  var M = window.MONITOR;
  var $ = function (id) { return document.getElementById(id); };

  if (!M || !M.gates || !M.gates.length) {
    document.querySelector(".main").innerHTML =
      '<div class="panel" style="padding:16px">No monitor data. Run <code>python3 webapp/export_monitor.py</code>, then reload.</div>';
    return;
  }

  var DIRVEC = {
    "toward right of frame": [1, 0], "toward top-right of frame": [1, -1], "toward top of frame": [0, -1],
    "toward top-left of frame": [-1, -1], "toward left of frame": [-1, 0], "toward bottom-left of frame": [-1, 1],
    "toward bottom of frame": [0, 1], "toward bottom-right of frame": [1, 1]
  };
  var BASELINE_MIN = 10, MIN_SPAN_MIN = 5;

  function stClass(s) { return s === "fire" ? "fire" : s === "smoke only" ? "smoke" : s === "indeterminate" ? "ind" : "none"; }
  function stShort(s) { return s === "fire" ? "FIRE" : s === "smoke only" ? "SMOKE" : s === "indeterminate" ? "UNCLEAR" : "NO FIRE"; }
  function esc(s) { return (s == null ? "" : String(s)).replace(/[&<>]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]; }); }
  function isNamed(d) { return d && d.direction_supported && d.direction !== "indeterminate" && d.direction !== "no clear movement"; }

  // ---- state ----
  var curGate = M.gates.filter(function (g) { return g.id === M.default_gate; })[0] || M.gates[0];
  var fl = curGate.flights[0];  // current flight (the replay unit)
  var i = 0;                 // windows revealed (0..fl.windows.length)
  var timer = null;          // window-stream play
  var steps = [], ci = 0, dcTimer = null;  // per-window cascade playback

  // ---- gate toggle ----
  function buildGateToggle() {
    var seg = $("gate-seg");
    seg.innerHTML = "";
    M.gates.forEach(function (g) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "segbtn";
      b.setAttribute("data-gate", g.id);
      b.setAttribute("aria-current", g.id === curGate.id ? "true" : "false");
      b.textContent = g.label;
      if (g.gate_note) b.title = g.gate_note;   // hover: where the gate comes from and whether its weights are public
      b.addEventListener("click", function () { selectGate(g.id); });
      seg.appendChild(b);
    });
  }
  function selectGate(id) {
    var g = M.gates.filter(function (x) { return x.id === id; })[0];
    if (!g) return;
    var keepIdx = curGate.flights.indexOf(fl), keepWin = i;   // stay on the same flight/window when switching models
    curGate = g;
    Array.prototype.forEach.call($("gate-seg").querySelectorAll(".segbtn"), function (b) {
      b.setAttribute("aria-current", b.getAttribute("data-gate") === id ? "true" : "false");
    });
    buildPicker();
    selectFlight(keepIdx >= 0 ? Math.min(keepIdx, g.flights.length - 1) : 0, keepWin);
  }

  // ---- flight picker ----
  function buildPicker() {
    var ul = $("burn-list");
    ul.innerHTML = "";
    curGate.flights.forEach(function (f, idx) {
      var li = document.createElement("li");
      var b = document.createElement("button");
      b.className = "burn-item";
      b.type = "button";
      b.setAttribute("aria-current", idx === 0 ? "true" : "false");
      b.innerHTML =
        '<span class="name">' + esc(f.label) + '</span>' +
        '<span class="meta">' +
          '<span class="tag">' + esc(f.phase_label) + '</span>' +
        '</span>';
      b.addEventListener("click", function () {
        selectFlight(idx);
        closeFlightMenu();
      });
      li.appendChild(b);
      ul.appendChild(li);
    });
  }

  function closeFlightMenu() { $("burn-list").hidden = true; $("flight-btn").setAttribute("aria-expanded", "false"); }

  function selectFlight(idx, keepWin) {
    stopDc(); stop();
    fl = curGate.flights[idx];
    Array.prototype.forEach.call($("burn-list").querySelectorAll(".burn-item"), function (el, k) {
      el.setAttribute("aria-current", k === idx ? "true" : "false");
    });
    $("flight-label").textContent = fl.label + " · " + fl.phase_label;
    $("scrub").max = fl.windows.length;
    i = keepWin ? Math.min(Math.max(1, keepWin), fl.windows.length) : 1;   // keep the window when switching models, else land on the first
    $("scrub").value = i;
    render();
  }

  // ---- viewer: real drone frame (thermal overlay baked in) + the spread-direction arrow on top ----
  var imgCache = {};
  var verTok = "?v=" + (M.generated || "").replace(/[^0-9]/g, "");  // bust the browser cache on every re-export
  var thermalOn = localStorage.getItem("mon-thermal") !== "0";   // thermal shown by default (it's the truth layer)
  function hasHot(u) { return !!(u.thermal && u.thermal.hot_percent_max > 0); }
  function frameSrc(u) {
    var base = (M.frames_dir || "frames/monitor") + "/" + u.source_id;
    return ((thermalOn && hasHot(u)) ? base + ".hot.jpg" : base + ".jpg") + verTok;
  }
  function getImg(src) {
    var im = imgCache[src];
    if (!im) {
      im = imgCache[src] = new Image();
      im.onload = function () { if (lastU && frameSrc(lastU) === src) drawFrame(lastU); };
      im.onerror = function () { if (lastU && frameSrc(lastU) === src) drawFrame(lastU); };  // redraw so a missing overlay can fall back
      im.src = src;
    }
    return im;
  }
  var lastU = null;

  function drawFrame(u) {
    lastU = u;
    var cv = $("frame"), ctx = cv.getContext("2d");
    var dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== W * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (W < 4 || H < 4) return;
    ctx.fillStyle = document.documentElement.dataset.theme === "light" ? "#e8e8ea" : "#0a0b0d";
    ctx.fillRect(0, 0, W, H);
    if (!u) return;

    var real = M.footage === "real" && u.source_id;
    var im = null;
    if (real) {
      var src = frameSrc(u);
      im = getImg(src);
      if (im.complete && !im.naturalWidth && src.indexOf(".hot.jpg") !== -1) im = getImg(src.replace(".hot.jpg", ".jpg"));  // no thermal overlay for this window: show the RGB frame
    }
    var ix = 0, iy = 0, iw = W, ih = H;
    if (real && im.complete && im.naturalWidth) {
      var s = Math.min(W / im.naturalWidth, H / im.naturalHeight);
      iw = im.naturalWidth * s; ih = im.naturalHeight * s; ix = (W - iw) / 2; iy = (H - ih) / 2;
      ctx.drawImage(im, ix, iy, iw, ih);
    } else {
      // frame not drawn yet (loading, or stand-in build): faint grid placeholder
      ctx.strokeStyle = "rgba(255,255,255,.05)"; ctx.lineWidth = 1;
      for (var gx = W / 12; gx < W; gx += W / 12) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke(); }
      for (var gy = H / 7; gy < H; gy += H / 7) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke(); }
      if (!real) {
        ctx.save(); ctx.translate(W / 2, H / 2); ctx.rotate(-Math.atan2(H, W));
        ctx.font = "700 " + Math.round(W / 11) + "px 'IBM Plex Mono', monospace";
        ctx.fillStyle = "rgba(255,255,255,.045)"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText("STAND-IN", 0, 0); ctx.restore();
      }
    }

    // spread-direction arrow, drawn over the image from its centre (frame-relative direction)
    var d = u.direction, th = u.thermal || {};
    if (isNamed(d) && DIRVEC[d.direction]) {
      var cx = ix + iw / 2, cy = iy + ih / 2;
      var v = DIRVEC[d.direction], m = Math.hypot(v[0], v[1]) || 1, L = Math.min(iw, ih) * 0.28;
      var ex = cx + v[0] / m * L, ey = cy + v[1] / m * L;
      ctx.lineCap = "round";
      ctx.strokeStyle = "rgba(0,0,0,.55)"; ctx.lineWidth = 6; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(ex, ey); ctx.stroke();
      ctx.strokeStyle = "#ff7a4d"; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(ex, ey); ctx.stroke();
      var a = Math.atan2(ey - cy, ex - cx); ctx.fillStyle = "#ff7a4d"; ctx.beginPath(); ctx.moveTo(ex, ey);
      ctx.lineTo(ex - 13 * Math.cos(a - 0.4), ey - 13 * Math.sin(a - 0.4));
      ctx.lineTo(ex - 13 * Math.cos(a + 0.4), ey - 13 * Math.sin(a + 0.4)); ctx.closePath(); ctx.fill();
    } else if (real && (!th.frames || !th.hot_percent_max)) {
      ctx.fillStyle = "rgba(255,255,255,.4)"; ctx.font = "600 12px 'IBM Plex Mono', monospace";
      ctx.textAlign = "right"; ctx.fillText("RGB only · no thermal", W - 12, H - 12);
    }
  }

  function drawCompass(d) {
    var named = isNamed(d), cx = 38, cy = 38, col = named ? "var(--bad)" : "var(--muted)", arrow = "";
    if (d && DIRVEC[d.direction]) {
      var v = DIRVEC[d.direction], m = Math.hypot(v[0], v[1]) || 1, L = 24;
      arrow = '<line x1="' + cx + '" y1="' + cy + '" x2="' + (cx + v[0] / m * L) + '" y2="' + (cy + v[1] / m * L) +
        '" stroke="' + col + '" stroke-width="3" marker-end="url(#mh)"/>';
    }
    $("compass").innerHTML =
      '<defs><marker id="mh" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="' + col + '"/></marker></defs>' +
      '<rect x="6" y="6" width="64" height="64" rx="9" fill="none" stroke="var(--border)"/>' +
      '<text x="38" y="16" fill="var(--muted)" font-size="7.5" text-anchor="middle">TOP</text>' +
      '<text x="38" y="66" fill="var(--muted)" font-size="7.5" text-anchor="middle">BOT</text>' +
      '<text x="12" y="41" fill="var(--muted)" font-size="7.5" text-anchor="middle">L</text>' +
      '<text x="64" y="41" fill="var(--muted)" font-size="7.5" text-anchor="middle">R</text>' +
      '<circle cx="' + cx + '" cy="' + cy + '" r="2.5" fill="var(--muted)"/>' + arrow;
  }

  // ---- cascade (per-window): a spine that fills in as it plays, with the escalation forking up ----
  function buildSteps(u) {
    var s = [], tc = u.tools_called || [];
    var escalated = tc.some(function (t) { return t.tool === "deep_look"; });
    s.push({ node: "detect_fire" });
    s.push({ node: "decision_model", routing: true });   // the node appears in the spine
    s.push({ node: "decision_expand" });                 // then it drops down and expands
    s.push({ node: "gate", gate: escalated ? "fail" : "pass" });
    if (escalated) {
      s.push({ node: "deep_look" });                     // qwen appears above the gate
      s.push({ node: "deep_expand" });                   // then drops down and expands
    }
    s.push({ node: "result" });
    return s;
  }

  function modelName() { return esc((curGate.label || "").replace(/\s*\(hosted\)\s*/i, "")); }
  function gateChecksHTML(u) {
    var conf = u.confidence || 0, pct = Math.round(conf * 100);
    var th = u.thermal || {}, hasThermal = th.max_c != null, mc = Math.round(th.max_c || 0), isHot = hasThermal && mc >= 80;
    var callShort = stShort(u.status);
    var c1 = conf >= 0.80, c2 = u.status !== "indeterminate", c3 = !(u.status !== "fire" && isHot);
    var rows = [
      { pass: c1, label: "confidence", expr: "<b>" + pct + "%</b> <i>" + (c1 ? "&ge;" : "&lt;") + "</i> 80%" },
      { pass: c2, label: "call", expr: "<b>" + callShort + "</b> <i>" + (c2 ? "&ne;" : "=") + "</i> unclear" }
    ];
    // only show the thermal check when the window actually has thermal; then show the real hottest pixel vs 80C
    if (hasThermal) rows.push({ pass: c3, label: "thermal", expr: "<b>" + mc + "&deg;C</b> <i>" + (isHot ? "&ge;" : "&lt;") + "</i> 80&deg;C" });
    return '<div class="gchecks">' + rows.map(function (c) {
      return '<div class="gchk ' + (c.pass ? "ok" : "no") + '"><span class="gi">' + (c.pass ? "✓" : "✗") +
        '</span><span class="gl">' + c.label + '</span><span class="gx">' + c.expr + "</span></div>";
    }).join("") + "</div>";
  }
  var STLBL = { fire: "fire", smoke_only: "smoke", none: "no fire", unclear: "unclear" };
  function topStatusKey(u) {   // the decision model's own call = argmax of its probabilities
    var sp = u.status_probabilities || {}, best = "none", bv = -1;
    ["fire", "smoke_only", "none", "unclear"].forEach(function (k) { if ((sp[k] || 0) > bv) { bv = sp[k] || 0; best = k; } });
    return best;
  }
  function callChoicesHTML(u) {
    var sp = u.status_probabilities || {}, topKey = topStatusKey(u);
    return ["fire", "smoke_only", "none", "unclear"].map(function (k) {
      var p = sp[k] || 0;
      return '<div class="choice' + (k === topKey ? " sel" : "") + '"><span class="cn"><b>' + STLBL[k] +
        "</b><span>" + Math.round(p * 100) + "%</span></span><span class=\"cbar\"><span style=\"width:" + Math.round(p * 100) + "%\"></span></span></div>";
    }).join("");
  }
  function nextChoicesHTML(u) {
    var na = u.next_action; if (!na) return "";
    return ["continue", "look_closer", "track_spread", "alert"].map(function (a) {
      var p = (na.probabilities || {})[a] || 0;
      return '<div class="choice' + (na.choice === a ? " sel" : "") + '"><span class="cn"><b>' + a.replace("_", " ") +
        "</b><span>" + Math.round(p * 100) + "%</span></span><span class=\"cbar\"><span style=\"width:" + Math.round(p * 100) + "%\"></span></span></div>";
    }).join("");
  }
  function deepDetailHTML(u) {
    var dl = u.deep_look || {}, tc = u.tools_called || [];
    var decides = tc.filter(function (t) { return t.tool === "decide"; }).length;
    var st = dl.status || u.status;
    var calls = tc.filter(function (t) { return t.tool === "decide" || t.tool === "finish"; })
      .map(function (c) { return "qwen." + (c.tool === "decide" ? ("decide(" + esc(c.frame || "frame") + ")") : "finish()"); }).join("  ");
    var rows = [
      '<div class="xrow"><div class="xlbl">what</div><div class="xtext">Qwen re-inspects the frames one at a time, makes its own call, then writes a short brief.</div></div>',
      '<div class="xrow"><div class="xlbl">checks</div><div class="xtext">' + decides + " per-frame decide call" + (decides === 1 ? "" : "s") + " then finish</div></div>",
      '<div class="xrow"><div class="xlbl">result</div><div class="xval"><span class="stt ' + stClass(st) + '">' + stShort(st) + "</span></div></div>"
    ];
    if (u.summary) rows.push('<div class="xrow"><div class="xlbl">brief</div><div class="xtext">' + esc(u.summary) + "</div></div>");
    if (calls) rows.push('<div class="xrow"><div class="xlbl">tool calls</div><div class="xtext tcalls">' + calls + "</div></div>");
    var corr = dl.policy_corrections || [];
    if (corr.length) rows.push('<div class="xrow"><div class="xlbl">corrections</div><div class="xtext">' + corr.map(function (c) { return esc(typeof c === "string" ? c : JSON.stringify(c)); }).join("<br>") + "</div></div>");
    return rows.join("");
  }
  function cascVals(u) {
    var tc = u.tools_called || [], escalated = tc.some(function (t) { return t.tool === "deep_look"; });
    var th = u.thermal || {}, pct = Math.round((u.confidence || 0) * 100);
    var stt = '<span class="stt ' + stClass(u.status) + '">' + stShort(u.status) + "</span>";
    var subs = tc.filter(function (t) { return t.tool === "decide" || t.tool === "finish"; })
      .map(function (c) { return "<span>&rsaquo; qwen." + (c.tool === "decide" ? ("decide(" + esc(c.frame || "frame") + ")") : "finish()") + "</span>"; }).join("");
    var modelChose = escalated && u.escalated_by === "model";
    return {
      escalated: escalated,
      detectV: th.max_c != null
        ? ('8 frames RGB<span class="subln">hot area ' + (th.hot_percent_max != null ? th.hot_percent_max : 0) + '%</span><span class="subln">hottest ' + Math.round(th.max_c) + "&deg;C</span>")
        : "8 frames RGB",
      decisionV: stt + " &middot; " + pct + "%",
      gateV: gateChecksHTML(u) + (modelChose ? '<div class="gnote">model chose a closer look</div>' : ""),
      callV: stt + " &middot; " + (u.decided_by === "deep look" ? "deeper look" : esc(u.decided_by)),
      gateChip: '<span class="gatep ' + (escalated ? "fail" : "pass") + '">' + (escalated ? "ESCALATE" : "PASS") + "</span>",
      deepV: escalated
        ? ("Qwen re-checks the frames" + (subs ? '<div class="subs">' + subs + "</div>" : ""))
        : '<span class="muted">runs when the call isn\'t confident</span>'
    };
  }
  function nodeEl(dn, cls, label, val, on, chip) {
    return '<div class="node' + (cls ? " " + cls : "") + (on ? " on" : "") + '" data-node="' + dn + '">' +
      '<div class="nk">' + label + '</div><div class="nv">' + val + "</div>" + (chip || "") + "</div>";
  }
  function connEl(dc, on) { return '<div class="conn' + (on ? " on" : "") + '" data-conn="' + dc + '"><i class="ln"></i></div>'; }

  // Build the DOM once per window (so connectors/nodes persist and CSS transitions can play on reveal).
  var cascadeU = null;
  function buildCascadeDOM(u, seen) {
    var V = cascVals(u), h = "";
    var deepState = seen.gate ? (V.escalated ? " up" : " blocked") : "";
    var deepNodeV = V.escalated
      ? ('Qwen<span class="subln">call: ' + stShort((u.deep_look || {}).status || u.status) + "</span>")
      : 'Qwen<span class="subln">not triggered</span>';
    h += nodeEl("deep_look", "deep" + (V.escalated ? "" : " idle") + deepState, "deeper look", deepNodeV, !!seen.deep_look);
    h += nodeEl("detect_fire", "", "inputs", V.detectV, !!seen.detect_fire);
    h += connEl("decision_model", !!seen.decision_model);
    var na2 = u.next_action;
    var decNodeV = '<span class="oline">call: ' + STLBL[topStatusKey(u)] + "</span>"
      + (na2 ? '<span class="oline">next: ' + esc(na2.choice.replace(/_/g, " ")) + "</span>" : "")
      + '<span class="nfoot">decision model: ' + modelName() + "</span>";
    h += nodeEl("decision_model", "", "outputs", decNodeV, !!seen.decision_model);
    h += connEl("gate", !!seen.gate);
    h += nodeEl("gate", "gate", "confident?", V.gateV, !!seen.gate, V.gateChip);
    h += connEl("result", !!seen.result);
    h += nodeEl("result", "call", "final call", V.callV, !!seen.result);
    $("tools").innerHTML = h;
    // decision box: fills in call + next action, both as side-by-side bars
    var na = u.next_action;
    if (na) {
      $("routing").hidden = false;
      $("choices").innerHTML = nextChoicesHTML(u);
      if ($("dbox-model")) $("dbox-model").textContent = modelName();
      if ($("dbox-call")) $("dbox-call").innerHTML = callChoicesHTML(u);
    } else { $("routing").hidden = true; $("choices").innerHTML = ""; }
    // qwen box: what the deeper look does + its result
    if ($("deepbox")) {
      if (V.escalated) { $("deepbox").hidden = false; if ($("deepbox-body")) $("deepbox-body").innerHTML = deepDetailHTML(u); }
      else { $("deepbox").hidden = true; }
    }
  }
  function pulseCall() {
    var c = document.querySelector(".card.status");
    if (!c || !c.classList) return;
    c.classList.remove("pulse"); if (c.offsetWidth !== undefined) void c.offsetWidth; c.classList.add("pulse");
  }
  function revealCascade(seen) {
    var t = $("tools");
    var resultEl = t.querySelector ? t.querySelector('.node[data-node="result"]') : null;
    var wasOn = !!(resultEl && resultEl.classList.contains("on"));
    Array.prototype.forEach.call(t.querySelectorAll(".node"), function (el) { el.classList.toggle("on", !!seen[el.getAttribute("data-node")]); });
    Array.prototype.forEach.call(t.querySelectorAll(".conn"), function (el) { el.classList.toggle("on", !!seen[el.getAttribute("data-conn")]); });
    var deepEl = t.querySelector ? t.querySelector(".node.deep") : null;
    if (deepEl && cascadeU) {
      var esc2 = (cascadeU.tools_called || []).some(function (x) { return x.tool === "deep_look"; });
      deepEl.classList.toggle("up", !!seen.gate && esc2);
      deepEl.classList.toggle("blocked", !!seen.gate && !esc2);
    }
    if (resultEl && resultEl.classList.contains("on") && !wasOn) pulseCall();
  }
  // ---- stage motion: on its step the spine node slides down and expands into one full-width box ----
  function spineNode(name) { var t = $("tools"); return t.querySelector ? t.querySelector('.node[data-node="' + name + '"]') : null; }
  function stageOpen(stage, source) {
    if (!stage || stage.hidden || stage.classList.contains("open")) return;
    if (!source || !stage.getBoundingClientRect || !source.getBoundingClientRect) { stage.classList.add("open"); if (source && source.style) source.style.visibility = "hidden"; return; }
    stage.classList.add("open");
    var f = source.getBoundingClientRect(), l = stage.getBoundingClientRect();
    source.style.visibility = "hidden";                       // the node moves down into this box, so hide it in the spine
    stage.style.transformOrigin = "top left"; stage.style.transition = "none";
    stage.style.transform = "translate(" + (f.left - l.left) + "px," + (f.top - l.top) + "px) scale(" + (f.width / l.width) + "," + (f.height / l.height) + ")";
    stage.style.opacity = "0"; void stage.offsetWidth;
    stage.style.transition = "transform .45s cubic-bezier(.2,.7,.3,1), opacity .25s ease";
    stage.style.transform = "none"; stage.style.opacity = "1";
    var fin = function () { stage.style.transition = ""; stage.style.transform = ""; stage.style.opacity = ""; stage.style.transformOrigin = ""; stage.removeEventListener("transitionend", fin); };
    stage.addEventListener("transitionend", fin);
  }
  function stageClose(stage, source) {
    if (!stage || !stage.classList.contains("open")) return;
    if (!source || !stage.getBoundingClientRect || !source.getBoundingClientRect) { stage.classList.remove("open"); if (source && source.style) source.style.visibility = ""; return; }
    var f = source.getBoundingClientRect(), l = stage.getBoundingClientRect();
    stage.style.transformOrigin = "top left";
    stage.style.transition = "transform .4s cubic-bezier(.4,0,.6,1), opacity .3s ease";
    stage.style.transform = "translate(" + (f.left - l.left) + "px," + (f.top - l.top) + "px) scale(" + (f.width / l.width) + "," + (f.height / l.height) + ")";
    stage.style.opacity = "0";
    var done = function () { stage.classList.remove("open"); source.style.visibility = ""; stage.style.transition = ""; stage.style.transform = ""; stage.style.opacity = ""; stage.style.transformOrigin = ""; stage.removeEventListener("transitionend", done); };
    stage.addEventListener("transitionend", done);
  }
  function stageStatic() {   // not playing: both boxes sit open below the spine (decision, then Qwen if it ran)
    var rbox = $("routing"), dbox = $("deepbox");
    if (rbox && !rbox.hidden) { rbox.style.transform = ""; rbox.style.opacity = ""; rbox.style.transition = ""; rbox.classList.add("open"); }
    if (dbox && !dbox.hidden) { dbox.style.transform = ""; dbox.style.opacity = ""; dbox.style.transition = ""; dbox.classList.add("open"); }
    else if (dbox) dbox.classList.remove("open");
    var dec = spineNode("decision_model"), deep = spineNode("deep_look");
    if (dec && dec.style) dec.style.visibility = "";
    if (deep && deep.style) deep.style.visibility = "";
  }
  function playbackFX() {
    var curNode = (steps[ci - 1] || {}).node || null;
    var rbox = $("routing"), dbox = $("deepbox");
    if (curNode === "decision_expand") stageOpen(rbox, spineNode("decision_model")); else stageClose(rbox, spineNode("decision_model"));
    if (dbox && !dbox.hidden) { if (curNode === "deep_expand") stageOpen(dbox, spineNode("deep_look")); else stageClose(dbox, spineNode("deep_look")); }
  }
  function renderCascade(u) {
    var seen = {}; steps.slice(0, ci).forEach(function (s) { seen[s.node] = true; });
    if (u !== cascadeU) { cascadeU = u; buildCascadeDOM(u, seen); $("tools").classList.remove("dcp"); stageStatic(); }  // static view: box open, nodes in place
    else { revealCascade(seen); $("tools").classList.add("dcp"); playbackFX(); }                                       // playback: node FLIPs out into its box
  }

  function stopDc() { if (dcTimer) { clearInterval(dcTimer); dcTimer = null; } $("dc-play").textContent = "▶ Play decision"; }
  function dcPlay() {
    if (i === 0) return;
    if (dcTimer) { stopDc(); return; }
    stop(); ci = 0; renderCascade(curWindow());
    $("dc-play").textContent = "Pause";
    dcTimer = setInterval(function () {
      if (ci >= steps.length) { stopDc(); return; }
      ci++; renderCascade(curWindow());
    }, 750);
  }
  function dcStep() { stop(); stopDc(); ci = ci >= steps.length ? 1 : ci + 1; renderCascade(curWindow()); }
  function dcBack() { stop(); stopDc(); ci = Math.max(0, ci - 1); renderCascade(curWindow()); }
  function dcReset() { stop(); stopDc(); ci = 0; renderCascade(curWindow()); }
  function curWindow() { return fl.windows[Math.max(0, i - 1)]; }

  function renderSidebar(rel, u) {
    $("statusbig").innerHTML =
      '<span class="s ' + stClass(u.status) + '">' + stShort(u.status) + "</span>";
    var th = u.thermal || {}, hasThermal = th.max_c != null;
    $("kv-hot-row").hidden = !hasThermal;
    $("kv-max-row").hidden = !hasThermal;
    if (hasThermal) {
      $("kv-hot").textContent = (th.hot_percent_max != null ? th.hot_percent_max : 0) + "%";
      $("kv-max").textContent = Math.round(th.max_c) + " C";
    }
    // percentages are the decision model's distribution; Qwen has no distribution, so on a deeper-look call show just the call
    if (u.decided_by === "deep look") {
      $("probs").style.display = "none";
      $("probs").innerHTML = "";
    } else {
      $("probs").style.display = "";
      var sp = u.status_probabilities || {}, topKey = { "fire": "fire", "smoke only": "smoke_only", "no fire or smoke": "none", "indeterminate": "unclear" }[u.status];
      $("probs").innerHTML = ["fire", "smoke_only", "none", "unclear"].filter(function (k) { return sp[k] != null; }).map(function (k) {
        return '<div class="pb ' + k + (k === topKey ? " win" : "") + '"><span class="pl">' + k.replace("_", " ") + '</span><span class="track"><span style="width:' + Math.round(sp[k] * 100) + '%"></span></span><span class="pv">' + Math.round(sp[k] * 100) + "%</span></div>";
      }).join("");
    }

    var d = u.direction; drawCompass(d);
    var named = isNamed(d), dn = $("dname");
    if (named) { dn.className = "dname named"; dn.textContent = d.direction; }
    else if (d && d.direction === "no clear movement") { dn.className = "dname flat"; dn.textContent = "no clear movement"; }
    else { dn.className = "dname flat"; dn.textContent = "not measurable this window"; }
    $("dreason").textContent = d && d.reason ? d.reason + (d.compared_span_s ? "  ·  over " + (d.compared_span_s / 60).toFixed(1) + " min, trend " + d.trend : "") : "";
    var last = d && d.last_supported;
    if (!named && last) { $("dlast").hidden = false; $("dlast").textContent = "last seen spreading " + last.direction + ", " + Math.round(last.age_s / 60) + " min ago"; }
    else { $("dlast").hidden = true; }
    var histMin = (u.t_end - fl.windows[0].t_start) / 60;
    $("dir-min").textContent = histMin.toFixed(1) + " / " + MIN_SPAN_MIN + " min";
    $("dir-fill").style.width = Math.min(100, histMin / MIN_SPAN_MIN * 100) + "%";
    $("dir-fill").className = histMin >= MIN_SPAN_MIN ? "ok" : "";

    var al = [];
    for (var k = 0; k <= rel; k++) (fl.windows[k].alerts || []).forEach(function (a) { al.push({ a: a, now: k === rel }); });
    $("alerts").innerHTML = al.length ? al.map(function (x) {
      var a = x.a;
      return '<div class="alertcard' + (a.delivered === false ? " quiet" : "") + (x.now ? " pop" : "") + '"><span class="at">⚠ ' + esc(a.at) + (a.delivered === false ? " (not delivered)" : "") + "</span> &middot; " + esc(a.why) + ' <span style="color:var(--muted)">(' + esc(a.by) + ")</span></div>";
    }).join("") : '<div class="alerts-empty">No alerts this flight.</div>';

    // last window of the flight: the end-of-burn report takes over the whole right column
    // last window of the flight: the end-of-burn report takes over the whole right column
    var isLast = rel === fl.windows.length - 1 && !!fl.report;
    $("status-card").hidden = isLast;
    $("direction-card").hidden = isLast;
    $("alerts-card").hidden = isLast;
    if (isLast) renderReport(fl.report); else $("report-card").hidden = true;
  }

  function renderReport(r) {
    var n = r.narrative || {}, f = r.facts || {};
    $("report-card").hidden = false;
    var idx = 0;
    function line(html, cls) { return '<div class="rline ' + (cls || "") + '" style="animation-delay:' + (idx++ * 0.09).toFixed(2) + 's">' + html + "</div>"; }
    var parts = [];
    if (n.headline) parts.push(line(esc(n.headline), "rhead"));
    if (n.summary) parts.push(line(esc(n.summary), "rsum"));
    if ((n.timeline || []).length) {
      parts.push(line("Timeline", "rk"));
      n.timeline.forEach(function (x) { parts.push(line("&bull; " + esc(typeof x === "string" ? x : (x.time ? x.time + ": " : "") + (x.event || JSON.stringify(x))), "ritem")); });
    }
    if (n.spread) { parts.push(line("Spread", "rk")); parts.push(line(esc(n.spread), "rsum")); }
    if (n.confidence) { parts.push(line("Confidence", "rk")); parts.push(line(esc(n.confidence), "rsum")); }
    if ((n.limitations || []).length) {
      parts.push(line("Limitations", "rk"));
      n.limitations.forEach(function (x) { parts.push(line("&bull; " + esc(x), "ritem")); });
    }
    var by = r.narrative_by && r.narrative_by !== "model" ? r.narrative_by : "Qwen";
    parts.push(line("narrated by " + esc(by) + " · " + esc(f.observed_minutes) + " min · " + esc(f.fire_windows) + " fire windows · cumulative through this flight", "rmeta"));
    $("report-body").innerHTML = '<div class="report">' + parts.join("") + "</div>";
  }

  // ---- main render ----
  function render() {
    stopDc();
    $("counter").textContent = "window " + i + " / " + fl.windows.length;
    $("scrub").value = i;
    var rel = i - 1, u = fl.windows[rel];
    $("stamp-l").innerHTML = esc(fl.label + " · " + fl.phase_label) + "<br>" + esc(u.clock);
    $("thermal-tg").hidden = !(u.thermal && u.thermal.max_c != null);   // no thermal on this window: no toggle
    drawFrame(u);
    steps = buildSteps(u); ci = steps.length;   // cascade shown complete while stepping the stream
    renderCascade(u);
    renderSidebar(rel, u);
  }

  // ---- transport ----
  function step() { if (i < fl.windows.length) { i++; render(); } else stop(); }
  function stop() { if (timer) { clearInterval(timer); timer = null; } $("play").textContent = "Play"; }
  function play() { if (timer) { stop(); return; } $("play").textContent = "Pause"; timer = setInterval(step, +$("speed").value); }

  $("step").addEventListener("click", function () { stop(); step(); });
  $("back").addEventListener("click", function () { stop(); if (i > 1) { i--; $("scrub").value = i; render(); } });
  $("reset").addEventListener("click", function () { stop(); i = 1; $("scrub").value = 1; render(); });
  $("play").addEventListener("click", play);
  $("scrub").addEventListener("input", function () { stop(); i = +$("scrub").value; render(); });
  $("speed").addEventListener("input", function () { if (timer) { stop(); play(); } });
  $("dc-play").addEventListener("click", dcPlay);
  $("dc-step").addEventListener("click", dcStep);
  $("dc-back").addEventListener("click", dcBack);
  $("dc-reset").addEventListener("click", dcReset);
  $("flight-btn").addEventListener("click", function (e) {
    e.stopPropagation();
    var menu = $("burn-list"), willOpen = menu.hidden;
    menu.hidden = !willOpen;
    this.setAttribute("aria-expanded", willOpen ? "true" : "false");
  });
  document.addEventListener("click", function (e) {
    if (!(e.target.closest && e.target.closest(".flight-dd"))) closeFlightMenu();
  });
  $("thermal-tg").setAttribute("aria-pressed", thermalOn ? "true" : "false");
  $("thermal-tg").addEventListener("click", function () {
    thermalOn = !thermalOn;
    localStorage.setItem("mon-thermal", thermalOn ? "1" : "0");
    this.setAttribute("aria-pressed", thermalOn ? "true" : "false");
    if (lastU) drawFrame(lastU);
  });
  window.addEventListener("keydown", function (e) {
    if (e.key === " " || e.key === "ArrowRight") { e.preventDefault(); stop(); step(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); stop(); if (i > 1) { i--; $("scrub").value = i; render(); } }
    else if (e.key === "r") { stop(); i = 1; $("scrub").value = 1; render(); }
    else if (e.key === "d") { dcPlay(); }
  });
  window.addEventListener("resize", function () { drawFrame(i > 0 ? fl.windows[i - 1] : null); });

  buildGateToggle();
  selectGate(curGate.id);
})();
