"use strict";
const $ = (id) => document.getElementById(id);
function fail(e) {
  $("err").textContent = e.message;
  $("err").hidden = false;
}
window.addEventListener("unhandledrejection", (e) => fail(e.reason));
async function api(url, body) {
  $("err").hidden = true;
  const r = await fetch(
    url,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  if (!r.ok) {
    let msg = await r.json().catch(() => ({}));
    throw Error(
      typeof msg.detail === "string"
        ? msg.detail
        : "Request failed (" + r.status + "). Check your input.",
    );
  }
  return r.json();
}

let policy,
  tickets = [],
  active = 0,
  sequence = 0;
const pct = (n) => (100 * n).toFixed(1) + "%",
  nice = (s) => s.replaceAll("_", " "),
  delta = (n) => (n >= 0 ? "+" : "") + n.toFixed(3);
const samples = [
  "Can I use my card in Japan?",
  "I sent money yesterday and it is still missing",
  "Why was I charged twice for this purchase?",
  "My card has not arrived yet",
  "There is a problem with this payment",
  "I want to change my PIN",
  "What is the exchange rate?",
  "My transfer did not work",
];
const config = () =>
  policy.policies.find((p) => p.target === +$("target").value);
const status = (t) =>
  t.decision
    ? "Resolved"
    : t.margin < config().gap || t.unknown
      ? "Review"
      : "Auto";
async function batch(lines) {
  const results = await api("/analyze", {
    tickets: lines.map((text) => ({ text })),
    target: +$("target").value,
  });
  tickets.unshift(
    ...results.map((r, i) => ({ ...r, text: lines[i], id: ++sequence })),
  );
  active = tickets[0].id;
  $("filter").value = "All";
  draw();
}
function draw() {
  const p = config();
  $("acc").textContent = pct(p.accuracy);
  $("cov").textContent = pct(p.coverage);
  $("gap").textContent = p.gap.toFixed(3);
  const points = policy.policies.map((v, i) => [
    6 + i * 20,
    55 - 130 * (v.coverage - 0.65),
  ]);
  $("curve").innerHTML =
    '<svg viewBox="0 0 195 64" aria-label="Automation by target accuracy"><path d="M' +
    points.join(" L") +
    ' L186 63 H6Z" fill="#8d74ff" opacity=".19"/><polyline points="' +
    points.join(" ") +
    '" stroke="#b09bff" stroke-width="2.5" fill="none"/>' +
    points
      .map(
        ([x, y], i) =>
          '<circle cx="' +
          x +
          '" cy="' +
          y +
          '" r="' +
          (p === policy.policies[i] ? 5 : 2) +
          '" fill="' +
          (p === policy.policies[i] ? "white" : "#ae9aff") +
          '"/>',
      )
      .join("") +
    "</svg>";
  let visible = tickets.filter(
    (t) => $("filter").value === "All" || $("filter").value === status(t),
  );
  if (!visible.some((t) => t.id === active)) active = visible[0]?.id;
  $("count").textContent = visible.length;
  $("list").replaceChildren();
  for (const t of visible) {
    let b = document.createElement("button");
    b.className = t.id === active ? "selected" : "";
    b.innerHTML =
      '<div class="row"><small>TK–' +
      String(t.id).padStart(3, "0") +
      '</small><mark class="' +
      status(t) +
      '">' +
      status(t) +
      "</mark></div><p></p>";
    b.querySelector("p").textContent = t.text;
    b.onclick = () => {
      active = t.id;
      draw();
    };
    $("list").append(b);
  }
  const t = visible.find((t) => t.id === active);
  if (!t) {
    $("detail").textContent = "No tickets in this view.";
    return;
  }
  const e = t.explanation;
  $("detail").innerHTML =
    '<div class="row"><small>TK–' +
    String(t.id).padStart(3, "0") +
    ' &nbsp; / &nbsp; ENGLISH</small><mark class="' +
    status(t) +
    '">' +
    status(t) +
    '</mark></div><blockquote></blockquote><hr><div class="row"><h2>Predicted intents</h2><small>Margin &nbsp;' +
    t.margin.toFixed(3) +
    "</small></div>" +
    t.ranking
      .map(
        (r, i) =>
          '<div class="rank ' +
          (i === 0 ? "best" : "") +
          '"><span>' +
          nice(r.label) +
          '</span><div class="track"><div style="width:' +
          pct(r.prob) +
          '"></div></div><b>' +
          pct(r.prob) +
          "</b></div>",
      )
      .join("") +
    '<div class="hint"><b>95% prediction set</b> &nbsp; ' +
    (t.set.map(nice).join(" · ") || "Empty set") +
    '</div><h3>TOP WORD CONTRIBUTIONS</h3><div id="words"></div><p>Words ' +
    delta(e.words) +
    " &nbsp;·&nbsp; Characters " +
    delta(e.chars) +
    " &nbsp;·&nbsp; Bias " +
    delta(e.bias) +
    ' &nbsp;·&nbsp; Top two margin</p><hr><div class="row decision"><select id="choice" aria-label="Final label"></select><button class="primary" id="resolve">' +
    (t.decision ? "Update" : "Confirm label") +
    " ✓</button></div>";
  $("detail").querySelector("blockquote").textContent = t.text;
  for (let { term, delta: w } of e.terms) {
    const node = document.createElement("span");
    node.className = "term " + (w < 0 ? "neg" : "");
    node.textContent = term + " " + delta(w);
    $("words").append(node);
  }
  for (let label of [...policy.classes, "out_of_scope"])
    $("choice").add(new Option(nice(label), label));
  $("choice").value = t.decision || t.ranking[0].label;
  $("resolve").onclick = () => {
    t.decision = $("choice").value;
    draw();
  };
}
function report() {
  let { before, after, sets } = policy;
  $("report").innerHTML =
    "<h2>Calibration on 3,080 unseen tickets</h2><p>Temperature scaling reduced the 10-bin expected calibration error from " +
    pct(before.ece) +
    " to " +
    pct(after.ece) +
    ". Raw SVM scores were passed through softmax for the comparison. Each row shows observed accuracy within a confidence bin.</p>" +
    after.bins
      .map(
        (r) =>
          '<div class="rank">' +
          r.bin * 10 +
          "–" +
          (r.bin + 1) * 10 +
          '%<div class="track"><div style="width:' +
          pct(r.accuracy) +
          '"></div></div><b>' +
          pct(r.accuracy) +
          " · " +
          r.n +
          "</b></div>",
      )
      .join("") +
    "<hr><h2>Conformal prediction sets</h2><p>Target → measured coverage · average number of labels. Coverage applies across exchangeable examples, not to an individual ticket. Empty sets are possible.</p>" +
    Object.entries(sets)
      .map(
        ([k, v]) =>
          '<div class="rank">' +
          k +
          '%<div class="track"><div style="width:' +
          pct(v.coverage) +
          '"></div></div><b>' +
          pct(v.coverage) +
          " · " +
          v.size.toFixed(2) +
          "</b></div>",
      )
      .join("");
}
async function init() {
  policy = await api("/policy");
  policy.policies.forEach((p) =>
    $("target").add(new Option(p.target + "%", p.target)),
  );
  $("target").value = "95";
  $("target").onchange = $("filter").onchange = draw;
  report();
  for (const n of ["desk", "policyTab"])
    $(n).onclick = () => {
      let on = n === "desk";
      $("workspace").hidden = !on;
      $("report").hidden = on;
      $("desk").classList.toggle("active", on);
      $("policyTab").classList.toggle("active", !on);
      $("title").textContent = on ? "Routing inbox" : "Model report";
    };
  $("add").onclick = () => $("dialog").showModal();
  $("cancel").onclick = () => $("dialog").close();
  $("form").onsubmit = async (e) => {
    e.preventDefault();
    let lines = $("input")
      .value.split("\n")
      .map((l) => l.trim())
      .filter(Boolean);
    if (
      !lines.length ||
      lines.length > 64 ||
      lines.some((l) => l.length < 3 || l.length > 1500)
    ) {
      $("validation").textContent =
        "Enter 1–64 tickets of 3–1,500 characters each.";
      return;
    }
    $("submit").disabled = true;
    try {
      await batch(lines);
      $("desk").click();
      $("dialog").close();
      $("input").value = "";
      $("validation").textContent = "";
      $("list").scrollTop = 0;
    } catch (e) {
      $("validation").textContent = e.message;
    } finally {
      $("submit").disabled = false;
    }
  };
  $("download").onclick = () => {
    const a = document.createElement("a");
    a.download = "decisions.json";
    a.href = URL.createObjectURL(
      new Blob(
        [
          JSON.stringify(
            {
              policy: config(),
              tickets: tickets.map((t) => ({ ...t, status: status(t) })),
            },
            null,
            2,
          ),
        ],
        { type: "application/json" },
      ),
    );
    a.click();
    URL.revokeObjectURL(a.href);
  };
  await batch(samples);
}
init();
